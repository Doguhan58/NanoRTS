from __future__ import annotations

import dataclasses
from typing import Final

import jax
import jax.numpy as jnp
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic import core, observations
from nanorts.nanorts_classic.adapters import factors
from nanorts.nanorts_classic.adapters.gridnet.layout import PLANE_WIDTHS, GridNetLayout
from nanorts.nanorts_classic.core.legality import packed_mask_on_device
from nanorts.nanorts_classic.model import (
    ABSENT,
    KIND_ABSENT,
    KIND_NONE,
    PLAYER_COUNT,
    GameConfig,
    Legality,
    State,
    board_view,
)

_CODE_BITS: Final[tuple[int, ...]] = tuple(
    (width - 1).bit_length() for width in PLANE_WIDTHS[:-1]
)

_CODE_SHIFTS: Final[tuple[int, ...]] = factors.offsets(_CODE_BITS)

_OWNER_GROUP: Final[int] = 2

_AVAILABLE_SHIFT: Final[int] = sum(_CODE_BITS)

_CODE_DTYPE: Final[jnp.dtype] = jnp.dtype(jnp.uint16)

if jnp.iinfo(_CODE_DTYPE).bits <= _AVAILABLE_SHIFT:
    raise ImportError(
        "every occupant fact the Plane indices read must fit one cell code"
    )


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GridNetObservation:
    planes: Array

    source_mask: Array

    action_mask: Array


def observe(state: State, game: GameConfig, *, layout: GridNetLayout) -> GridNetObservation:
    legality = core.legal_commands(
        state, game, stored="words" if layout.mask_form == "packed" else "rows"
    )
    codes = cell_codes(state, game) if layout.planes_form == "indices" else None
    source_mask, action_mask = _masks(state, legality, game, layout, codes)
    return GridNetObservation(
        planes=(
            planes(state, game, layout=layout)
            if codes is None
            else plane_indices(codes, game, layout=layout)
        ),
        source_mask=source_mask,
        action_mask=action_mask,
    )


def planes(state: State, game: GameConfig, *, layout: GridNetLayout) -> Array:
    if layout.planes_form == "indices":
        return plane_indices(cell_codes(state, game), game, layout=layout)
    widths = jnp.asarray(layout.plane_widths, jnp.int32)
    offsets = jnp.asarray(layout.plane_offsets, jnp.int32)
    feature_maps = jnp.stack(
        [
            observations.symbolic(
                game, state, observer=player, partial_observability=False
            ).feature_maps
            for player in range(PLAYER_COUNT)
        ]
    )
    clipped = jnp.clip(feature_maps, 0, widths - 1)
    return jnp.sum(
        jax.nn.one_hot(clipped + offsets, layout.plane_count, dtype=jnp.int32), axis=-2
    ).astype(layout.planes_dtype)


def cell_codes(state: State, game: GameConfig) -> Array:
    codes = _slot_codes(state)[_occupied_slots(state, game)]
    return jnp.where(state.entity_at != ABSENT, codes, jnp.asarray(0, _CODE_DTYPE))


def plane_indices(codes: Array, game: GameConfig, *, layout: GridNetLayout) -> Array:
    hit_points, carried_resources, owner, unit_type, pending_kind = (
        _code_group(codes, group) for group in range(len(_CODE_BITS))
    )
    return jnp.stack(
        [
            jnp.stack(
                [
                    hit_points,
                    carried_resources,
                    jnp.where(owner > 0, ((owner - 1 + player) % PLAYER_COUNT) + 1, 0),
                    unit_type,
                    pending_kind,
                    game.terrain,
                ],
                axis=-1,
            )
            for player in range(PLAYER_COUNT)
        ]
    ).astype(layout.planes_dtype)


def _slot_codes(state: State) -> Array:
    groups = (
        jnp.clip(state.hit_points, 0, PLANE_WIDTHS[0] - 1),
        jnp.clip(state.carried_resources, 0, PLANE_WIDTHS[1] - 1),
        state.owner + 1,
        jnp.clip(state.unit_type + 1, 0, PLANE_WIDTHS[3] - 1),
        jnp.clip(state.pending_kind, KIND_NONE, PLANE_WIDTHS[4] - 1),
    )
    available = (state.owner >= 0) & (state.pending_kind == KIND_ABSENT)
    code = available.astype(_CODE_DTYPE) << _AVAILABLE_SHIFT
    for group, shift in zip(groups, _CODE_SHIFTS, strict=True):
        code = code | (group.astype(_CODE_DTYPE) << shift)
    return code


def _code_group(codes: Array, group: int) -> Array:
    return (codes >> _CODE_SHIFTS[group]) & ((1 << _CODE_BITS[group]) - 1)


def _masks(state: State, legality: Legality, game: GameConfig, layout: GridNetLayout, codes: Array | None) -> tuple[Array, Array]:
    bucket = game.bucket
    cells = bucket.cell_count
    slots = PLAYER_COUNT * bucket.per_player_capacity

    slot, available, owner = _occupants(state, game, codes)
    index = jnp.clip(slot.reshape(cells) - bucket.neutral_capacity, 0, slots - 1)
    player = jnp.arange(PLAYER_COUNT, dtype=jnp.int8)[:, None]

    rows = factors.concatenated(legality).reshape(slots, layout.mask_width)
    source = available.reshape(cells) & (owner.reshape(cells) == player)
    if layout.mask_form == "packed":
        mask = kernels.dispatch(
            state,
            game,
            source,
            index,
            _cell_words(source, index, factors.pack(rows, layout.action_factor_sizes)),
            kernel=_kernel_cell_words,
            program=_precomputed_cell_words,
        )
    else:
        mask = source[..., None] & rows[index]
    return (
        source.reshape(layout.source_shape),
        mask.astype(layout.mask_dtype).reshape(layout.mask_shape),
    )


def _cell_words(source: Array, index: Array, words: Array) -> Array:
    return jnp.where(source[..., None], words[index], jnp.uint32(0))


def _precomputed_cell_words(state: State, game: GameConfig, source: Array, index: Array, mask: Array) -> Array:
    return mask


def _kernel_cell_words(state: State, game: GameConfig, source: Array, index: Array, mask: Array) -> Array:
    words = packed_mask_on_device(state, game).reshape(-1, factors.MASK_WORDS)
    return _cell_words(source, index, words)


def _occupants(state: State, game: GameConfig, codes: Array | None) -> tuple[Array, Array, Array]:
    if codes is None:
        board = board_view(state, game)
        return board.slot, board.available, board.owner
    return (
        _occupied_slots(state, game),
        (codes >> _AVAILABLE_SHIFT) == 1,
        _code_group(codes, _OWNER_GROUP).astype(jnp.int8) - 1,
    )


def _occupied_slots(state: State, game: GameConfig) -> Array:
    return jnp.clip(state.entity_at, 0, game.bucket.entity_capacity - 1)


def unpack_mask(action_mask: Array, *, layout: GridNetLayout) -> Array:
    if layout.mask_form == "packed":
        return factors.unpack(action_mask, layout.action_factor_sizes)
    return action_mask != 0
