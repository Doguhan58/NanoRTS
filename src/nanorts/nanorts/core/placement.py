from __future__ import annotations

import functools
import operator

import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts.nanorts.core import board
from nanorts.nanorts.model import (
    DIRECTION_OFFSETS,
    PLAYER_COUNT,
    GameConfig,
    State,
    host_arrays,
    table_rules,
)

_Offsets = tuple[tuple[int, int], ...]


def placeable(state: State, game: GameConfig) -> Array | None:
    if not table_rules(game.unit_types).placement:
        return None
    columns = host_arrays(game.unit_types)
    placed = int(np.flatnonzero(columns["unit_build_radius"] > 0)[0])
    owner, unit_type = board.owners_and_types(state, game)
    owned = jnp.stack([owner == player for player in range(PLAYER_COUNT)])
    zone = _dilated(
        owned & _is_one_of(unit_type, columns["unit_built_near"][placed]),
        _disc(int(columns["unit_build_radius"][placed])),
    )
    kept_away_from = columns["unit_not_next_to_enemy"][placed]
    if kept_away_from.any():
        next_to = _dilated(
            owned & _is_one_of(unit_type, kept_away_from), DIRECTION_OFFSETS
        )
        zone = zone & ~next_to[::-1]
    return zone.reshape(PLAYER_COUNT, game.bucket.cell_count)


def allows(placeable: Array, game: GameConfig, owner: Array, cell: Array, direction: Array | np.ndarray, produced_type: Array | np.ndarray) -> Array:
    target = jnp.clip(
        board.reserved_position(cell, direction, game), 0, game.bucket.cell_count - 1
    )
    placed = _is_one_of(
        produced_type, host_arrays(game.unit_types)["unit_build_radius"] > 0
    )
    return ~placed | placeable[jnp.clip(owner, 0, PLAYER_COUNT - 1), target]


def _is_one_of(unit_type: Array | np.ndarray, types: np.ndarray) -> Array:
    return functools.reduce(
        operator.or_, [unit_type == int(member) for member in np.flatnonzero(types)]
    )


def _disc(radius: int) -> _Offsets:
    return tuple(
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    )


def _dilated(anchors: Array, offsets: _Offsets) -> Array:
    reach = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
    height, width = anchors.shape[-2:]
    padded = jnp.pad(anchors, ((0, 0), (reach, reach), (reach, reach)))
    return functools.reduce(
        operator.or_,
        [
            padded[:, reach + dy : reach + dy + height, reach + dx : reach + dx + width]
            for dx, dy in offsets
        ],
    )
