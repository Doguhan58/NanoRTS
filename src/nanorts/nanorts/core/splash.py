from __future__ import annotations

import functools
import operator
from typing import Final

import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts.nanorts.core import board
from nanorts.nanorts.model import (
    PLAYER_COUNT,
    GameConfig,
    State,
    attack_offsets,
    host_arrays,
    table_rules,
)

_AREA: Final = tuple((dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1))

_CENTRES_PER_WORD: Final = 32 // PLAYER_COUNT


def targets(state: State, game: GameConfig) -> Array | None:
    if not table_rules(game.unit_types).splash:
        return None
    height, width = game.bucket.height, game.bucket.width
    owner, unit_type = board.owners_and_types(state, game)
    enemy_of = jnp.where(
        (owner >= 0) & _is_one_of(unit_type, _damaged_types(game)),
        jnp.left_shift(jnp.uint8(1), (PLAYER_COUNT - 1 - owner).astype(jnp.uint8)),
        jnp.uint8(0),
    )
    padded = jnp.pad(enemy_of, ((2, 2), (2, 2)))
    held = functools.reduce(
        operator.or_,
        [padded[1 + dy : 3 + dy + height, 1 + dx : 3 + dx + width] for dx, dy in _AREA],
    )
    return _packed(held.reshape(-1))


def holds_target(targets: Array, game: GameConfig, owner: Array, cell: Array, target_cell: Array) -> Array:
    centre = _padded_index(game, *_centre(game, cell, target_cell))
    return _bit(
        targets[centre // _CENTRES_PER_WORD],
        centre,
        jnp.clip(owner, 0, PLAYER_COUNT - 1),
    )


def aims_on_target(targets: Array, game: GameConfig, owner: Array, cell: Array) -> Array:
    bucket = game.bucket
    width, height = bucket.width, bucket.height
    x, y = cell % width, cell // width
    offsets = attack_offsets(bucket)
    player = jnp.clip(owner, 0, PLAYER_COUNT - 1)
    no_aim = jnp.zeros(cell.shape, jnp.bool_)
    by_column = {}
    for column in _aim_columns(game):
        dx, dy = (int(offset) for offset in offsets[column])
        near_x, near_y = x + dx, y + dy
        on_board = (near_x >= 0) & (near_x < width) & (near_y >= 0) & (near_y < height)
        centre = _padded_index(
            game, near_x + int(np.sign(dx)), near_y + int(np.sign(dy))
        )
        by_column[column] = on_board & _bit(
            targets[centre // _CENTRES_PER_WORD], centre, player
        )
    return jnp.stack(
        [by_column.get(column, no_aim) for column in range(len(offsets))], axis=-1
    )


def area(state: State, game: GameConfig, cell: Array, target_cell: Array) -> Array:
    width = game.bucket.width
    centre_x, centre_y = _centre(game, cell, target_cell)
    cells = state.cell.astype(jnp.int32)
    return (
        state.active
        & (jnp.abs(cells % width - centre_x) <= 1)
        & (jnp.abs(cells // width - centre_y) <= 1)
    )


def damage(game: GameConfig, actor_type: Array, unit_type: Array) -> Array:
    columns = host_arrays(game.unit_types)
    damage_against = columns["unit_damage_against"]
    dealt = jnp.zeros(unit_type.shape, jnp.int32)
    for splashing in np.flatnonzero(columns["unit_splashes"]):
        for damaged in np.flatnonzero(damage_against[splashing]):
            dealt = jnp.where(
                (actor_type == int(splashing)) & (unit_type == int(damaged)),
                int(damage_against[splashing, damaged]),
                dealt,
            )
    return dealt


def _packed(codes: Array) -> Array:
    count = codes.shape[0]
    words = -(-count // _CENTRES_PER_WORD)
    padded = jnp.pad(codes, (0, words * _CENTRES_PER_WORD - count))
    shifts = PLAYER_COUNT * jnp.arange(_CENTRES_PER_WORD, dtype=jnp.uint32)
    return jnp.sum(
        padded.reshape(words, _CENTRES_PER_WORD).astype(jnp.uint32) << shifts,
        axis=-1,
        dtype=jnp.uint32,
    )


def _bit(word: Array, centre: Array, player: Array | np.ndarray) -> Array:
    shift = PLAYER_COUNT * (centre % _CENTRES_PER_WORD) + player
    return ((word >> shift.astype(jnp.uint32)) & 1) != 0


def _centre(game: GameConfig, cell: Array, target_cell: Array) -> tuple[Array, Array]:
    width = game.bucket.width
    x, y = cell % width, cell // width
    near_x, near_y = target_cell % width, target_cell // width
    return near_x + jnp.sign(near_x - x), near_y + jnp.sign(near_y - y)


def _padded_index(game: GameConfig, x: Array, y: Array) -> Array:
    width, height = game.bucket.width, game.bucket.height
    return jnp.clip((y + 1) * (width + 2) + x + 1, 0, (height + 2) * (width + 2) - 1)


def _damaged_types(game: GameConfig) -> np.ndarray:
    columns = host_arrays(game.unit_types)
    splashing = int(np.flatnonzero(columns["unit_splashes"])[0])
    return columns["unit_damage_against"][splashing] > 0


def _aim_columns(game: GameConfig) -> np.ndarray:
    columns = host_arrays(game.unit_types)
    return np.flatnonzero(
        columns["unit_attack_pattern"][columns["unit_splashes"]].any(0)
    )


def _is_one_of(unit_type: Array, types: np.ndarray) -> Array:
    return functools.reduce(
        operator.or_, [unit_type == int(member) for member in np.flatnonzero(types)]
    )
