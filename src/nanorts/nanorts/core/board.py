from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts.nanorts.model import (
    ABSENT,
    DIRECTION_COUNT,
    DIRECTION_OFFSETS,
    OWNER_NEUTRAL,
    BucketSpec,
    GameConfig,
    State,
)

_DIRECTION_DX = tuple(offset[0] for offset in DIRECTION_OFFSETS)
_DIRECTION_DY = tuple(offset[1] for offset in DIRECTION_OFFSETS)


@dataclasses.dataclass(frozen=True)
class WindowBucket(BucketSpec):
    full_per_player_capacity: int


class Neighbour(NamedTuple):
    free: Array
    occupied: Array
    slot: Array
    unit_type: Array
    owner: Array


@dataclasses.dataclass(frozen=True)
class OccupantsByCell:
    state: State

    def __getitem__(self, cell: Array) -> Array:
        here = self.state.active & (self.state.cell == cell)
        return jnp.where(jnp.any(here), jnp.argmax(here), ABSENT).astype(
            self.state.entity_at.dtype
        )


@dataclasses.dataclass(frozen=True)
class OccupantsOnFullBoard:
    on_board: Array
    bucket: WindowBucket

    def __getitem__(self, cell: Array) -> Array:
        return slot_of_occupant(self.on_board[cell], self.bucket)


Occupants = Callable[[], Array | OccupantsByCell | OccupantsOnFullBoard]


def neighbour(state: State, cell: Array, direction: Array | np.ndarray, game: GameConfig, occupants: Occupants) -> Neighbour:
    bucket = game.bucket
    width, height, cells = bucket.width, bucket.height, bucket.cell_count
    x, y = cell % width, cell // width

    array_module = np if isinstance(direction, np.ndarray) else jnp

    known_direction = array_module.clip(direction, 0, DIRECTION_COUNT - 1)
    neighbour_x = (x + array_module.asarray(_DIRECTION_DX, array_module.int32)[known_direction])
    neighbour_y = (y + array_module.asarray(_DIRECTION_DY, array_module.int32)[known_direction])
    is_direction = (direction >= 0) & (direction < DIRECTION_COUNT)

    on_board = (
        is_direction
        & (neighbour_x >= 0)
        & (neighbour_x < width)
        & (neighbour_y >= 0)
        & (neighbour_y < height)
    )

    neighbour_cell = jnp.where(on_board, neighbour_y * width + neighbour_x, 0)
    occupant = occupants()[neighbour_cell]
    occupied = on_board & (occupant != ABSENT)
    slot = jnp.where(occupied, occupant, 0)

    return Neighbour(
        free=on_board
        & (occupant == ABSENT)
        & ~game.terrain.reshape(cells)[neighbour_cell],
        occupied=occupied,
        slot=slot,
        unit_type=jnp.clip(state.unit_type[slot], 0, bucket.unit_type_capacity - 1),
        owner=state.owner[slot],
    )


def occupants_on_board(state: State, game: GameConfig) -> Occupants:
    def occupants() -> Array | OccupantsOnFullBoard:
        return occupant_slots(state, game.bucket)

    return occupants


def occupant_slots(state: State, bucket: BucketSpec) -> Array | OccupantsOnFullBoard:
    on_board = state.entity_at.reshape(bucket.cell_count)
    if isinstance(bucket, WindowBucket):
        return OccupantsOnFullBoard(on_board, bucket)
    return on_board


def slot_of_occupant(occupant: Array, bucket: BucketSpec) -> Array:
    if not isinstance(bucket, WindowBucket):
        return occupant
    return _shifted(
        occupant,
        bucket.neutral_capacity + bucket.full_per_player_capacity,
        bucket.per_player_capacity - bucket.full_per_player_capacity,
    )


def owners_and_types(state: State, game: GameConfig) -> tuple[Array, Array]:
    bucket = game.bucket
    occupant = slot_of_occupant(state.entity_at, bucket)
    present = occupant != ABSENT
    slot = jnp.clip(occupant, 0, bucket.entity_capacity - 1)
    return (
        jnp.where(present, state.owner[slot], OWNER_NEUTRAL),
        jnp.where(present, state.unit_type[slot], ABSENT),
    )


def occupant_of_slot(slot: Array, bucket: BucketSpec) -> Array:
    if not isinstance(bucket, WindowBucket):
        return slot
    return _shifted(
        slot,
        bucket.player_slot_start(1),
        bucket.full_per_player_capacity - bucket.per_player_capacity,
    )


def _shifted(slots: Array, first_shifted: int, shift: int) -> Array:
    return jnp.where(slots >= first_shifted, slots + shift, slots)


def occupants_by_cell(state: State) -> Occupants:
    def occupants() -> OccupantsByCell:
        return OccupantsByCell(state)

    return occupants


def reserved_position(cell: Array, direction: Array, game: GameConfig) -> Array:
    width = game.bucket.width
    index_steps = jnp.asarray(
        [dx + dy * width for dx, dy in DIRECTION_OFFSETS], jnp.int32
    )
    return cell + index_steps[jnp.clip(direction, 0, DIRECTION_COUNT - 1)]


def position_is_blocked(state: State, game: GameConfig, position: Array) -> Array:
    cells = game.bucket.cell_count
    wall = game.terrain.reshape(cells)[position]
    occupant = state.entity_at.reshape(cells)[position]
    return wall | (occupant != ABSENT)
