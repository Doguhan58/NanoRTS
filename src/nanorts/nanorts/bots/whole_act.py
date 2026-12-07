from __future__ import annotations

import dataclasses
import threading
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.extend.core import get_opaque_trace_state

from nanorts import kernels
from nanorts.nanorts import core
from nanorts.nanorts.core.legality import kernels_serve, packed_mask_on_device
from nanorts.nanorts.model import (
    ACTION_KIND_COUNT,
    DIRECTION_COUNT,
    PLAYER_COUNT,
    BucketSpec,
    Commands,
    GameConfig,
    Legality,
    State,
    host_arrays,
)

_STATE_LEAVES: Final[tuple[str, ...]] = (
    "birth",
    "unit_type",
    "owner",
    "cell",
    "carried_resources",
    "pending_kind",
    "pending_direction",
    "pending_produced_type",
    "entity_at",
    "player_resources",
)

_TABLE_COLUMNS: Final[tuple[str, ...]] = (
    "unit_can_harvest",
    "unit_is_resource",
    "unit_is_stockpile",
    "unit_can_attack",
    "unit_attack_range",
    "unit_cost",
)

_COMMAND_FIELDS: Final[tuple[str, ...]] = tuple(
    field.name for field in dataclasses.fields(Commands)
)

_SHARED_BYTES: Final[int] = 48 * 1024

_OPT_IN_SHARED_BYTES: Final[int] = 227 * 1024

_WARP: Final[int] = 32

_MIN_THREADS: Final[int] = 64

_MAX_THREADS: Final[int] = 256

BIG_MAX_THREADS: Final[int] = 1024

_KEY_PRNG: Final[str] = "threefry2x32"

_FLOAT_DRAWS_SHOWN_ON: Final[frozenset[str]] = frozenset({"8.9"})

_GUMBEL_TABLE_TARGET: Final[str] = "nanorts_gumbel_table"

_MANTISSAS: Final[int] = 1 << 23

_FLOAT_ONE_BITS: Final[int] = 0x3F800000

_FLOAT_DRAWS_PROVEN: Final[dict[int, bool]] = {}

_WORD_BITS: Final[int] = 32

_HEAD_COLUMNS: Final[int] = ACTION_KIND_COUNT + 4 * DIRECTION_COUNT


@dataclasses.dataclass(frozen=True)
class Grouping:
    target: str

    attributes: dict[str, int]

    serves: Callable[[Array, GameConfig], bool]

    operands: Callable[[Array, State, GameConfig], list[Array]]


@dataclasses.dataclass(frozen=True)
class GroupCall[Carry]:
    carry: Carry

    state: State

    game: GameConfig

    player: Array | int

    attributes: dict[str, int]

    operands: Sequence[Array] = ()


class Acting(NamedTuple):
    act: Callable[..., tuple[Any, Commands]]

    grouping: Grouping

    keys: Array

    carry: Any

    state: State

    game: GameConfig

    player: Array | int


_GROUPINGS: Final[dict[Callable[..., Any], Grouping]] = {}


def _threads(capacity: int) -> int:
    return max(_MIN_THREADS, -(-capacity // _WARP) * _WARP)


def fits(bucket: BucketSpec, *, bytes_per_cell: int, lane_bytes: int, bytes_per_slot: int, bytes_per_entity: int = 0, max_threads: int = _MAX_THREADS) -> bool:
    if not (
        _MAX_THREADS <= max_threads <= BIG_MAX_THREADS and max_threads % _WARP == 0
    ):
        raise ValueError(
            f"a whole act's thread bound is whole warps from {_MAX_THREADS} "
            f"to {BIG_MAX_THREADS}, not {max_threads}"
        )
    capacity = bucket.per_player_capacity
    shared = (
        bucket.cell_count * bytes_per_cell
        + lane_bytes
        + capacity * bytes_per_slot
        + bucket.entity_capacity * bytes_per_entity
    )
    return _threads(capacity) <= max_threads and (
        shared <= _SHARED_BYTES
        or shared <= min(_OPT_IN_SHARED_BYTES, kernels.shared_opt_in_bytes())
    )


def instance_threads(bucket: BucketSpec, max_threads: int) -> int:
    if _threads(bucket.per_player_capacity) <= _MAX_THREADS:
        return _MAX_THREADS
    return max_threads


def unit_table(game: GameConfig, columns: Sequence[str] = _TABLE_COLUMNS) -> Array:
    table = host_arrays(game.unit_types)
    return jnp.asarray(
        [
            [int(table[name][row]) for name in columns]
            for row in range(len(game.unit_types))
        ],
        jnp.int32,
    )


def legality_operand(state: State, game: GameConfig) -> Array:
    bucket = game.bucket
    head_columns = _HEAD_COLUMNS + bucket.unit_type_capacity
    mask_layout = (
        head_columns <= _WORD_BITS and bucket.attack_offset_capacity <= 2 * _WORD_BITS
    )
    if mask_layout and kernels_serve(game):
        return packed_mask_on_device(state, game)
    return _legality_words(
        core.legal_commands(state, game, stored="words"),
        _WORD_BITS - head_columns if mask_layout else 0,
    )


def _legality_words(grid: Legality, head_padding: int = 0) -> Array:
    head = [
        grid.kind,
        grid.move_direction,
        grid.harvest_direction,
        grid.return_direction,
        grid.produce_direction,
        grid.produce_type,
    ]
    if head_padding:
        head.append(jnp.zeros((*grid.kind.shape[:-1], head_padding), jnp.bool_))
    rows = jnp.concatenate([*head, grid.attack_offset], axis=-1)
    words = -(-rows.shape[-1] // _WORD_BITS)
    padded = jnp.pad(rows, [(0, 0)] * (rows.ndim - 1) + [(0, words * _WORD_BITS - rows.shape[-1])])
    bits = padded.reshape(*rows.shape[:-1], words, _WORD_BITS).astype(jnp.uint32)
    return jnp.sum(bits << lax.iota(jnp.uint32, _WORD_BITS), axis=-1, dtype=jnp.uint32)


def act[Carry](target: str, carry: Carry, state: State, game: GameConfig, player: Array | int, *, attributes: dict[str, int], operands: Sequence[Array] = ()) -> tuple[Carry, Commands]:
    carry, commands, _ = call(
        target,
        carry,
        state,
        game,
        player,
        attributes=attributes,
        operands=operands,
    )
    return carry, commands


def call[Carry](target: str, carry: Carry, state: State, game: GameConfig, player: Array | int, *, attributes: dict[str, int], operands: Sequence[Array] = (), results: Sequence[jax.ShapeDtypeStruct] = ()) -> tuple[Carry, Commands, list[Array]]:
    read = [
        *(getattr(state, name) for name in _STATE_LEAVES),
        game.terrain,
        unit_table(game),
        jnp.asarray(player, jnp.int32),
        *operands,
    ]
    leaves, tree = jax.tree.flatten(carry)
    capacity = game.bucket.per_player_capacity
    outs = kernels.call(
        target,
        [*read, *leaves],
        [
            *(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) for leaf in leaves),
            jax.ShapeDtypeStruct(
                (len(_COMMAND_FIELDS), PLAYER_COUNT, capacity), jnp.int32
            ),
            *results,
        ],
        aliases={len(read) + index: index for index in range(len(leaves))},
        attributes=attributes,
    )
    written, (commands, *extra) = outs[: len(leaves)], outs[len(leaves) :]
    issued: dict[str, Any] = {
        name: commands[index] for index, name in enumerate(_COMMAND_FIELDS)
    }
    return jax.tree.unflatten(tree, written), Commands(**issued), extra


def call_groups(target: str, calls: Sequence[GroupCall[Any]]) -> list[tuple[Any, Commands]]:
    operands: list[Array] = []
    results: list[jax.ShapeDtypeStruct] = []
    aliases: dict[int, int] = {}
    attributes: dict[str, int | str] = {
        "build_id": kernels.build_id(),
        "groups": len(calls),
    }
    trees = []
    for group, call in enumerate(calls):
        lanes = call.state.time.shape[0]
        read = [
            *(getattr(call.state, name) for name in _STATE_LEAVES),
            call.game.terrain[None],
            unit_table(call.game)[None],
            _lane_rows(jnp.asarray(call.player, jnp.int32)),
            *call.operands,
        ]
        leaves, tree = jax.tree.flatten(call.carry)
        aliases.update(
            {
                len(operands) + len(read) + index: len(results) + index
                for index in range(len(leaves))
            }
        )
        operands.extend([*read, *leaves])
        trees.append((tree, len(results), len(leaves)))
        results.extend(
            [
                *(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) for leaf in leaves),
                jax.ShapeDtypeStruct(
                    (
                        lanes,
                        len(_COMMAND_FIELDS),
                        PLAYER_COUNT,
                        call.game.bucket.per_player_capacity,
                    ),
                    jnp.int32,
                ),
            ]
        )
        attributes.update(
            {f"{name}_{group}": value for name, value in call.attributes.items()}
        )
    outputs = jax.ffi.ffi_call(
        target,
        results,
        input_output_aliases=aliases or None,
        vmap_method="sequential",
    )(*operands, **attributes)
    acted = []
    for tree, first, count in trees:
        commands = outputs[first + count]
        issued: dict[str, Any] = {
            name: commands[:, index] for index, name in enumerate(_COMMAND_FIELDS)
        }
        acted.append(
            (
                jax.tree.unflatten(tree, outputs[first : first + count]),
                Commands(**issued),
            )
        )
    return acted


def _lane_rows(player: Array) -> Array:
    return player[None] if player.ndim == 0 else player


def grouped[Act: Callable[..., Any]](act: Act, grouping: Grouping) -> Act:
    _GROUPINGS[act] = grouping
    return act


def grouping_of(act: Callable[..., Any]) -> Grouping | None:
    return _GROUPINGS.get(act)


def act_together(actings: Sequence[Acting]) -> list[tuple[Any, Commands]]:
    return kernels.dispatch(
        list(actings), kernel=_acted_in_groups, program=_acted_apart
    )


def _acted_in_groups(actings: list[Acting]) -> list[tuple[Any, Commands]]:
    members: dict[str, list[int]] = {}
    for index, acting in enumerate(actings):
        members.setdefault(acting.grouping.target, []).append(index)
    acted: dict[int, tuple[Any, Commands]] = {}
    for target, indices in members.items():
        calls = [
            GroupCall(
                carry=acting.carry,
                state=acting.state,
                game=acting.game,
                player=acting.player,
                attributes=acting.grouping.attributes,
                operands=acting.grouping.operands(
                    acting.keys, acting.state, acting.game
                ),
            )
            for acting in (actings[index] for index in indices)
        ]
        acted.update(zip(indices, call_groups(target, calls), strict=True))
    return [acted[index] for index in range(len(actings))]


def _acted_apart(actings: list[Acting]) -> list[tuple[Any, Commands]]:
    return [
        jax.vmap(
            acting.act,
            in_axes=(0, 0, 0, None, None if isinstance(acting.player, int) else 0),
        )(acting.keys, acting.carry, acting.state, acting.game, acting.player)
        for acting in actings
    ]


def no_operands(keys: Array, state: State, game: GameConfig) -> list[Array]:
    return []


def draws_valid(key: Array) -> bool:
    return (
        jnp.issubdtype(key.dtype, jax.dtypes.prng_key)
        and str(jax.random.key_impl(key)) == _KEY_PRNG
        and jax.config.jax_default_prng_impl == _KEY_PRNG
        and bool(jax.config.jax_threefry_partitionable)
        and not jax.config.jax_enable_x64
        and not jax.config.jax_high_dynamic_range_gumbel
    )


def float_draws_served() -> bool:
    prove_float_draws()
    verdicts = [_FLOAT_DRAWS_PROVEN.get(device.id) for device in _cuda_devices()]
    if verdicts and None not in verdicts:
        return all(verdicts)
    return kernels.devices_within(_FLOAT_DRAWS_SHOWN_ON)


def prove_float_draws() -> None:
    if not (_eager_on_main_thread() and kernels.selected()):
        return
    for device in _cuda_devices():
        if device.id in _FLOAT_DRAWS_PROVEN:
            continue
        with jax.default_device(device):
            proven = bool(jax.device_get(jax.jit(_gumbel_table_agrees)()))
        _FLOAT_DRAWS_PROVEN[device.id] = proven
        if not proven:
            warnings.warn(
                "nanoRTS runs the random bots' JAX acts and mayari's drawn rank "
                f"tables: the kernels' Gumbel draw differs from XLA's on {device} "
                f"(compute capability {device.compute_capability})",
                UserWarning,
                stacklevel=3,
            )


def _gumbel_table_agrees() -> Array:
    (table,) = kernels.call(
        _GUMBEL_TABLE_TARGET, [], [jax.ShapeDtypeStruct((_MANTISSAS,), jnp.float32)]
    )
    drawn = _gumbel_of_mantissas(lax.iota(jnp.uint32, _MANTISSAS))
    return jnp.array_equal(
        lax.bitcast_convert_type(drawn, jnp.uint32),
        lax.bitcast_convert_type(table, jnp.uint32),
    )


def _gumbel_of_mantissas(mantissas: Array) -> Array:
    least = jnp.float32(jnp.finfo(jnp.float32).tiny)
    floats = lax.bitcast_convert_type(
        mantissas | jnp.uint32(_FLOAT_ONE_BITS), jnp.float32
    ) - jnp.float32(1.0)
    uniform = lax.max(least, floats * (jnp.float32(1.0) - least) + least)
    return -jnp.log(-jnp.log(uniform))


def _cuda_devices() -> list[jax.Device]:
    try:
        return jax.local_devices(backend="cuda")
    except RuntimeError:
        return []


def _eager_on_main_thread() -> bool:
    with jax.core.eval_context():
        top = get_opaque_trace_state()
    return (
        threading.current_thread() is threading.main_thread()
        and get_opaque_trace_state() == top
    )
