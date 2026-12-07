from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Sequence
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from nanorts import kernels
from nanorts.nanorts.core import kinds, unit_tables, window
from nanorts.nanorts.model import (
    ACTION_KIND_COUNT,
    DIRECTION_COUNT,
    KIND_ABSENT,
    PLAYER_COUNT,
    BucketSpec,
    GameConfig,
    Legality,
    State,
    host_arrays,
)

_ROWS_KERNEL = "nanorts_legality"
_WORDS_KERNEL = "nanorts_legality_words"
_MASK_KERNEL = "nanorts_legality_mask"
_WORDS_GROUPS_KERNEL = "nanorts_legality_words_groups"

_BITS_PER_WORD = 32
_WORDS_PER_ROW = 3
_EXTENT_RESULT = jax.ShapeDtypeStruct((PLAYER_COUNT,), jnp.int32)

_SHARED_BYTES = 48 * 1024
_WARPS_PER_BLOCK = 8
_LISTING_BYTES = 4 * _WARPS_PER_BLOCK + 32 * 16 + 16
_SMALLEST_WINDOW_BYTES = 3 * 32 * _WARPS_PER_BLOCK
_FIELD_PLANES = 2 * PLAYER_COUNT


def derive(state: State, game: GameConfig) -> Legality:
    bucket = game.bucket
    available = _available(state, bucket)
    if _derives_on_window(game):
        words = window.on_live_slots(_words_below, state, game)
        factors = _factors_from_rows(_unpack_words(words), bucket)
    else:
        factors = _factors_below(bucket.per_player_capacity, state, game)
    return Legality(available=available, **factors)


def kernels_serve(game: GameConfig) -> bool:
    return not unit_tables.extended(game) or (
        unit_tables.encodes_extension(game)
        and _pattern_spans_window(game)
        and _fields_fit(game.bucket)
    )


def _pattern_spans_window(game: GameConfig) -> bool:
    pattern = host_arrays(game.unit_types)["unit_attack_pattern"]
    return pattern.shape[1] == game.bucket.attack_offset_capacity


def _fields_fit(bucket: BucketSpec) -> bool:
    words = -(-bucket.cell_count // _BITS_PER_WORD)
    field_bytes = _FIELD_PLANES * 4 * words
    return field_bytes + _LISTING_BYTES + _SMALLEST_WINDOW_BYTES <= _SHARED_BYTES


def _derives_on_window(game: GameConfig) -> bool:
    bucket = game.bucket
    return (
        not (kernels.selected() and kernels_serve(game))
        and _rows_fit_words(bucket)
        and window.narrows_rows(bucket)
    )


def _factors_below(rung: int, state: State, game: GameConfig) -> dict[str, Array]:
    bucket = game.bucket

    def owned(field: Array) -> Array:
        return _owned(field, bucket)[:, :rung]

    active = owned(state.active)
    actor_type = jnp.clip(owned(state.unit_type), 0, bucket.unit_type_capacity - 1)
    owner, carried, cell = map(
        owned, (state.owner, state.carried_resources, state.cell)
    )
    directions = np.arange(DIRECTION_COUNT, dtype=np.int32)
    unit_types = np.arange(bucket.unit_type_capacity, dtype=np.int32)
    boards = kinds.Boards.of(state, game)
    kind_bits = []
    factors: dict[str, Array] = {}
    for action_kind in kinds.KINDS:
        grid = kinds.LegalityGrid(
            state=state,
            game=game,
            active=active,
            actor_type=actor_type,
            owner=owner,
            carried=carried,
            cell=cell,
            directions=directions,
            unit_types=unit_types,
            is_valid=action_kind.is_valid,
            boards=boards,
        )
        kind_bit, kind_factors = action_kind.legality(grid)
        kind_bits.append(kind_bit)
        factors |= kind_factors
    return {"kind": jnp.stack(kind_bits, axis=-1), **factors}


def _words_below(rung: int, state: State, game: GameConfig) -> Array:
    factors = _factors_below(rung, state, game)
    bits = [
        factors[name][..., column]
        for name, width in _factor_widths(game.bucket).items()
        for column in range(width)
    ]
    zero_word = jnp.zeros(factors["kind"].shape[:-1], jnp.uint32)
    return jnp.stack(
        [
            _packed_word(bits[first : first + _BITS_PER_WORD], zero_word)
            for first in range(0, _WORDS_PER_ROW * _BITS_PER_WORD, _BITS_PER_WORD)
        ],
        axis=-1,
    )


def _derive_on_device(state: State, game: GameConfig, *, stored: str) -> Legality:
    bucket = game.bucket
    rows = _kernel_rows(state, game, stored)
    available = _available(state, bucket)
    return Legality(available=available, **_factors_from_rows(rows, bucket))


KERNEL_PATHS: Final[dict[str, Callable[[State, GameConfig], Legality]]] = {
    form: functools.partial(_derive_on_device, stored=form)
    for form in ("rows", "words")
}


def _kernel_rows(state: State, game: GameConfig, stored: str) -> Array:
    bucket = game.bucket
    if stored == "words" and _rows_fit_words(bucket):
        return _unpack_words(_kernel_words(state, game))
    rows, extent = kernels.call(
        _ROWS_KERNEL,
        [*_kernel_operands(state, game), *_extension_operands(game)],
        [
            jax.ShapeDtypeStruct(
                (PLAYER_COUNT, bucket.per_player_capacity, _row_width(bucket)),
                jnp.bool_,
            ),
            _EXTENT_RESULT,
        ],
    )
    return _below_extent(rows, extent)


def _kernel_words(state: State, game: GameConfig) -> Array:
    bucket = game.bucket
    (words,) = kernels.call(
        _WORDS_KERNEL,
        [*_kernel_operands(state, game), *_extension_operands(game)],
        [
            jax.ShapeDtypeStruct(
                (PLAYER_COUNT, bucket.per_player_capacity, _WORDS_PER_ROW), jnp.uint32
            )
        ],
        attributes={"offsets": bucket.attack_offset_capacity},
    )
    return words


def words_together(games: Sequence[GameConfig]) -> bool:
    return (
        kernels.selected()
        and len(games) > 1
        and len({game.bucket for game in games}) == 1
        and _rows_fit_words(games[0].bucket)
        and kernels_serve(games[0])
    )


def legal_words_groups(requests: Sequence[tuple[State, GameConfig]]) -> list[Legality]:
    return kernels.dispatch(
        list(requests), kernel=_words_in_groups, program=_words_apart
    )


def _words_apart(requests: list[tuple[State, GameConfig]]) -> list[Legality]:
    return [
        jax.vmap(functools.partial(derive, game=game))(state)
        for state, game in requests
    ]


def _words_in_groups(requests: list[tuple[State, GameConfig]]) -> list[Legality]:
    if not words_together([game for _, game in requests]):
        return [
            jax.vmap(functools.partial(_derive_on_device, game=game, stored="words"))(
                state
            )
            for state, game in requests
        ]
    bucket = requests[0][1].bucket
    operands: list[Array] = []
    results: list[jax.ShapeDtypeStruct] = []
    for state, game in requests:
        operands.extend(
            [
                state.birth,
                state.unit_type,
                state.owner,
                state.carried_resources,
                state.cell,
                state.entity_at,
                state.player_resources,
                game.terrain[None],
                jnp.asarray(unit_tables.unit_table(game))[None],
                *(row[None] for row in _extension_operands(game)),
            ]
        )
        results.append(
            jax.ShapeDtypeStruct(
                (
                    state.time.shape[0],
                    PLAYER_COUNT,
                    bucket.per_player_capacity,
                    _WORDS_PER_ROW,
                ),
                jnp.uint32,
            )
        )
    words = jax.ffi.ffi_call(
        _WORDS_GROUPS_KERNEL, results, vmap_method="sequential"
    )(
        *operands,
        build_id=kernels.build_id(),
        offsets=bucket.attack_offset_capacity,
    )
    return [
        jax.vmap(functools.partial(_legality_of_words, bucket=bucket))(state, grid)
        for (state, _), grid in zip(requests, words, strict=True)
    ]


def _legality_of_words(state: State, words: Array, bucket: BucketSpec) -> Legality:
    return Legality(
        available=_available(state, bucket),
        **_factors_from_rows(_unpack_words(words), bucket),
    )


def packed_mask_on_device(state: State, game: GameConfig) -> Array:
    bucket = game.bucket
    (words,) = kernels.call(
        _MASK_KERNEL,
        [*_kernel_operands(state, game), state.pending_kind, *_extension_operands(game)],
        [
            jax.ShapeDtypeStruct(
                (PLAYER_COUNT, bucket.per_player_capacity, _WORDS_PER_ROW), jnp.uint32
            )
        ],
        attributes={"offsets": bucket.attack_offset_capacity},
    )
    return words


def _below_extent(rows: Array, extent: Array) -> Array:
    live = lax.iota(jnp.int32, rows.shape[1])[None, :, None] < extent[:, None, None]
    return jnp.where(live, rows, jnp.zeros((), rows.dtype))


def _kernel_operands(state: State, game: GameConfig) -> list[Array]:
    return [
        state.birth,
        state.unit_type,
        state.owner,
        state.carried_resources,
        state.cell,
        state.entity_at,
        state.player_resources,
        game.terrain,
        jnp.asarray(unit_tables.unit_table(game)),
    ]


def _extension_operands(game: GameConfig) -> list[Array]:
    if not unit_tables.extended(game):
        return []
    return [jnp.asarray(unit_tables.extension_row(game))]


def _factor_widths(bucket: BucketSpec) -> dict[str, int]:
    return {
        "kind": ACTION_KIND_COUNT,
        "move_direction": DIRECTION_COUNT,
        "harvest_direction": DIRECTION_COUNT,
        "return_direction": DIRECTION_COUNT,
        "produce_direction": DIRECTION_COUNT,
        "produce_type": bucket.unit_type_capacity,
        "attack_offset": bucket.attack_offset_capacity,
    }


def _row_width(bucket: BucketSpec) -> int:
    return sum(_factor_widths(bucket).values())


def _rows_fit_words(bucket: BucketSpec) -> bool:
    return _row_width(bucket) <= _WORDS_PER_ROW * _BITS_PER_WORD


def _packed_word(bits: list[Array], zero_word: Array) -> Array:
    return functools.reduce(
        operator.or_,
        (bit.astype(jnp.uint32) << shift for shift, bit in enumerate(bits)),
        zero_word,
    )


def _unpack_words(words: Array) -> Array:
    shifts = lax.iota(jnp.uint32, _BITS_PER_WORD)
    bits = ((words[..., None] >> shifts) & 1) != 0
    return bits.reshape(*words.shape[:-1], _WORDS_PER_ROW * _BITS_PER_WORD)


def _factors_from_rows(rows: Array, bucket: BucketSpec) -> dict[str, Array]:
    widths = _factor_widths(bucket)
    ends = np.cumsum(list(widths.values()))
    return {
        name: rows[..., end - width : end]
        for (name, width), end in zip(widths.items(), ends, strict=True)
    }


def _owned(field: Array, bucket: BucketSpec) -> Array:
    return field[bucket.neutral_capacity :].reshape(
        PLAYER_COUNT, bucket.per_player_capacity
    )


def _available(state: State, bucket: BucketSpec) -> Array:
    return _owned(state.active, bucket) & (
        _owned(state.pending_kind, bucket) == KIND_ABSENT
    )
