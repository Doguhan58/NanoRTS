from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.custom_batching import custom_vmap
from jax.typing import DTypeLike

from nanorts import kernels
from nanorts.nanorts_classic.model import (
    ABSENT,
    ACTION_KIND_COUNT,
    KIND_NONE,
    PLAYER_COUNT,
    BoardView,
    GameConfig,
    Shape,
    State,
    board_view,
    leaf,
)
from nanorts.nanorts_classic.observations.visibility import (
    observer_index,
    visible_board,
    visible_cells,
)

GROUPS: Final[tuple[str, ...]] = (
    "hit_points",
    "carried_resources",
    "owner",
    "unit_type",
    "pending_action_kind",
    "terrain",
)

SCALARS: Final[tuple[str, ...]] = (
    "own_balance",
    "opponent_balance",
    "time",
    "alternating_conflict_count",
)

_FEATURE_MAPS: Final = Shape(
    "FEATURE_MAPS", lambda bucket: (bucket.height, bucket.width, len(GROUPS))
)

_SYMBOLIC_SCALARS: Final = Shape("SYMBOLIC_SCALARS", lambda bucket: (len(SCALARS),))

FEATURE_MAP_DTYPES: Final[tuple[jnp.dtype, ...]] = (
    jnp.dtype(jnp.int32),
    jnp.dtype(jnp.int16),
    jnp.dtype(jnp.uint8),
)

_TERRAIN_COLUMN_PADDING: Final[tuple[int, int]] = (
    GROUPS.index("terrain"),
    len(GROUPS) - 1 - GROUPS.index("terrain"),
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SymbolicObservation:
    feature_maps: Array = leaf(_FEATURE_MAPS, jnp.int32, fill=0)

    scalars: Array = leaf(_SYMBOLIC_SCALARS, jnp.int32, fill=0)


@dataclasses.dataclass(frozen=True)
class SymbolicLayout:
    feature_maps_shape: tuple[int, int, int]

    feature_maps_dtype: jnp.dtype

    groups: tuple[str, ...]

    bounds: tuple[int, ...]

    scalars_shape: tuple[int]

    scalars_dtype: jnp.dtype

    scalar_names: tuple[str, ...]

    partial_observability: bool

    @property
    def bound(self) -> dict[str, int]:
        return dict(zip(self.groups, self.bounds, strict=True))


def symbolic(game: GameConfig, state: State, *, observer: int, partial_observability: bool, dtype: DTypeLike = jnp.int32) -> SymbolicObservation:
    player = observer_index(observer)
    published = _feature_map_dtype(dtype)
    partial = partial_mode(partial_observability)
    if published == jnp.dtype(jnp.uint8):
        return SymbolicObservation(
            feature_maps=_byte_feature_maps(game, state, player, partial),
            scalars=scalar_vector(state, player),
        )
    board = (
        visible_board(game, state, observer=player)
        if partial
        else board_view(state, game)
    )
    groups = {
        **_occupant_groups(board, player),
        "terrain": game.terrain.astype(jnp.int32),
    }
    return SymbolicObservation(
        feature_maps=jnp.stack([groups[name] for name in GROUPS], axis=-1).astype(
            published
        ),
        scalars=scalar_vector(state, player),
    )


def symbolic_pair(game: GameConfig, state: State, *, partial_observability: bool, dtype: DTypeLike = jnp.int32) -> tuple[SymbolicObservation, ...]:
    partial = partial_mode(partial_observability)
    published = _feature_map_dtype(dtype)
    if (
        published != jnp.dtype(jnp.uint8)
        or partial
        or game.bucket.cell_count % 2
        or game.bucket.cell_count > _KERNEL_CELLS
    ):
        return tuple(
            symbolic(
                game,
                state,
                observer=player,
                partial_observability=partial,
                dtype=published,
            )
            for player in range(PLAYER_COUNT)
        )
    return kernels.dispatch(game, state, kernel=_byte_pair_by_size, program=_byte_pair)


def _byte_pair(game: GameConfig, state: State) -> tuple[SymbolicObservation, ...]:
    return tuple(
        symbolic(
            game, state, observer=player, partial_observability=False, dtype=jnp.uint8
        )
        for player in range(PLAYER_COUNT)
    )


_KERNEL_CELLS: Final[int] = 24 * 24

_KERNEL_MAP_BYTES: Final[int] = 48 * 2**20


@custom_vmap
def _byte_pair_by_size(game: GameConfig, state: State) -> tuple[SymbolicObservation, ...]:
    return _byte_pair_by_kernel(game, state)


@_byte_pair_by_size.def_vmap
def _byte_pair_by_size_batched(axis_size: int, in_batched: Sequence[Any], game: GameConfig, state: State) -> tuple[tuple[SymbolicObservation, ...], Any]:
    map_bytes = PLAYER_COUNT * math.prod(_FEATURE_MAPS.resolve(game.bucket))
    stage = (
        _byte_pair_by_kernel
        if axis_size * map_bytes <= _KERNEL_MAP_BYTES
        else _byte_pair
    )
    axes = jax.tree.map(lambda batched: 0 if batched else None, tuple(in_batched))
    pair = jax.vmap(stage, in_axes=axes)(game, state)
    return pair, jax.tree.map(lambda _: True, pair)


_FEATURE_MAPS_TARGET: Final[str] = "nanorts_classic_feature_maps"


def _byte_pair_by_kernel(game: GameConfig, state: State) -> tuple[SymbolicObservation, ...]:
    result = jax.ShapeDtypeStruct(_FEATURE_MAPS.resolve(game.bucket), jnp.uint8)
    maps = kernels.call(
        _FEATURE_MAPS_TARGET,
        [
            state.entity_at,
            state.hit_points,
            state.carried_resources,
            state.owner,
            state.unit_type,
            state.pending_kind,
            game.terrain,
        ],
        [result, result],
    )
    return tuple(
        SymbolicObservation(
            feature_maps=feature_maps, scalars=scalar_vector(state, player)
        )
        for player, feature_maps in enumerate(maps)
    )


def _byte_feature_maps(game: GameConfig, state: State, player: int, partial: bool) -> Array:
    capacity = game.bucket.entity_capacity
    occupant = state.entity_at
    row = jnp.clip(occupant, 0, capacity - 1).astype(jnp.int32)
    records = _slot_records(state, player)
    if partial:
        seen = visible_cells(game, state, observer=player)
        owned = jnp.where((state.owner == player)[:, None], records, 0)
        records = jnp.concatenate([records, owned])
        row = jnp.where(seen, row, row + capacity)
    present = occupant != ABSENT
    records = jnp.concatenate([records, jnp.zeros((1, len(GROUPS)), jnp.uint8)])
    facts = _take_rows(records, jnp.where(present, row, len(records) - 1))
    terrain = game.terrain.astype(jnp.uint8)[..., None]
    return facts | jnp.pad(terrain, ((0, 0), (0, 0), _TERRAIN_COLUMN_PADDING))


def _slot_records(state: State, player: int) -> Array:
    groups = {
        **_occupant_groups(state, player),
        "terrain": jnp.zeros_like(state.owner),
    }
    return jnp.stack([groups[name].astype(jnp.uint8) for name in GROUPS], axis=-1)


def _occupant_groups(occupants: State | BoardView, player: int) -> dict[str, Array]:
    owner = occupants.owner.astype(jnp.int32)
    return {
        "hit_points": occupants.hit_points,
        "carried_resources": occupants.carried_resources,
        "owner": jnp.where(owner >= 0, ((owner + player) % PLAYER_COUNT) + 1, 0),
        "unit_type": occupants.unit_type + 1,
        "pending_action_kind": jnp.maximum(occupants.pending_kind, KIND_NONE),
    }


@custom_vmap
def _take_rows(table: Array, index: Array) -> Array:
    return table[index]


@_take_rows.def_vmap
def _take_rows_batched(axis_size: int, in_batched: Sequence[bool], table: Array, index: Array) -> tuple[Array, bool]:
    table_batched, index_batched = in_batched
    if not table_batched:
        return _take_rows(table, index), index_batched
    if not index_batched:
        index = jnp.broadcast_to(index, (axis_size, *index.shape))
    rows = table.shape[1]
    first_rows = np.arange(0, axis_size * rows, rows, dtype=np.int32)
    flat = table.reshape(axis_size * rows, *table.shape[2:])
    lane_rows = first_rows.reshape((axis_size,) + (1,) * (index.ndim - 1))
    return _take_rows(flat, lane_rows + index), True


def scalar_vector(state: State, player: int) -> Array:
    opponent = (player + 1) % PLAYER_COUNT
    return jnp.stack(
        [
            state.player_resources[player],
            state.player_resources[opponent],
            state.time,
            state.alternating_conflict_count,
        ]
    ).astype(jnp.int32)


def symbolic_layout(game: GameConfig, *, partial_observability: bool, dtype: DTypeLike = jnp.int32) -> SymbolicLayout:
    partial = partial_mode(partial_observability)
    published = _feature_map_dtype(dtype)
    bucket = game.bucket
    height, width, groups = _FEATURE_MAPS.resolve(bucket)
    (scalars,) = _SYMBOLIC_SCALARS.resolve(bucket)
    bounds = {
        "hit_points": max(
            int(jnp.max(game.unit_hit_points)),
            int(jnp.max(game.initial_state.hit_points)),
        ),
        "carried_resources": max(
            int(jnp.max(game.unit_harvest_amount)),
            int(jnp.max(game.initial_state.carried_resources)),
        ),
        "owner": PLAYER_COUNT,
        "unit_type": bucket.unit_type_capacity,
        "pending_action_kind": ACTION_KIND_COUNT - 1,
        "terrain": 1,
    }
    ceiling = int(jnp.iinfo(published).max)
    exceeded = {name: bound for name, bound in bounds.items() if bound > ceiling}
    if exceeded:
        raise ValueError(
            f"symbolic_layout refuses dtype={published.name}: its maximum "
            f"{ceiling} is below the bound this content gives "
            + ", ".join(f"{name} ({bound})" for name, bound in exceeded.items())
        )
    return SymbolicLayout(
        feature_maps_shape=(height, width, groups),
        feature_maps_dtype=published,
        groups=GROUPS,
        bounds=tuple(bounds[name] for name in GROUPS),
        scalars_shape=(scalars,),
        scalars_dtype=jnp.dtype(jnp.int32),
        scalar_names=SCALARS,
        partial_observability=partial,
    )


def _feature_map_dtype(dtype: DTypeLike) -> jnp.dtype:
    try:
        published = jnp.dtype(dtype)
    except TypeError:
        published = None
    if published is None or published not in FEATURE_MAP_DTYPES:
        raise ValueError(
            f"the Feature map dtype is {dtype!r}, expected one of "
            f"{[accepted.name for accepted in FEATURE_MAP_DTYPES]}"
        )
    return published


def partial_mode(partial_observability: object) -> bool:
    if partial_observability is not True and partial_observability is not False:
        raise ValueError(
            f"partial_observability is {partial_observability!r}, expected a bool"
        )
    return partial_observability
