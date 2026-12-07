from __future__ import annotations

import dataclasses
import functools
from typing import Final

import jax.numpy as jnp
from jax import Array

from nanorts.nanorts.bots import abstraction, defense, pathfinding, rush
from nanorts.nanorts.bots.abstraction import LAST, AbstractActions, Units
from nanorts.nanorts.bots.bot import Bot
from nanorts.nanorts.model import (
    ABSENT,
    KIND_ATTACK,
    PLAYER_COUNT,
    TYPE_BARRACKS,
    TYPE_BASE,
    TYPE_LIGHT,
    TYPE_SIEGE,
    TYPE_WORKER,
    Commands,
    GameConfig,
    State,
    UnitTypeTableVersion,
)

_NAME: Final[str] = "siegePush"

_WORKERS: Final[int] = 2

_KINDS: Final[frozenset[int]] = rush.KINDS | frozenset((abstraction.MOVE,))

_AREA: Final[tuple[tuple[int, int], ...]] = tuple(
    (dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
)

_ENEMY_TARGET: Final[int] = 1

_ENEMY_BASE: Final[int] = 2

_OWN_TARGET: Final[int] = 4


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


@functools.cache
def _struck(aims: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple(
        (dx + _sign(dx) + across_x, dy + _sign(dy) + across_y)
        for dx, dy in aims
        for across_x, across_y in _AREA
    )


def _count(units: Units, unit_type: int) -> Array:
    return jnp.sum(units.present & (units.unit_type == unit_type), dtype=jnp.int32)


def _train(actions: AbstractActions, units: Units, game: GameConfig, resources: Array) -> AbstractActions:
    workers = _count(units, TYPE_WORKER)
    wants_worker = (workers < 1) | (
        (_count(units, TYPE_BARRACKS) > 0) & (workers < _WORKERS)
    )
    bases = (
        units.present
        & (units.unit_type == TYPE_BASE)
        & units.available
        & wants_worker
        & (resources >= game.unit_cost[TYPE_WORKER])
    )
    actions = abstraction.put(
        actions, units, bases, False, abstraction.TRAIN, unit_type=TYPE_WORKER
    )
    trained_type = jnp.where(
        _count(units, TYPE_SIEGE) <= _count(units, TYPE_LIGHT), TYPE_SIEGE, TYPE_LIGHT
    )
    barracks = (
        units.present
        & (units.unit_type == TYPE_BARRACKS)
        & units.available
        & (resources >= game.unit_cost[trained_type])
    )
    return abstraction.put(
        actions, units, barracks, False, abstraction.TRAIN, unit_type=trained_type
    )


def _targets(state: State, game: GameConfig, player: Array | int) -> Array:
    bucket = game.bucket
    occupant = state.entity_at.reshape(bucket.cell_count)
    slot = jnp.clip(occupant, 0, bucket.entity_capacity - 1)
    unit_type = jnp.clip(
        state.unit_type[slot].astype(jnp.int32), 0, bucket.unit_type_capacity - 1
    )
    owner = state.owner[slot].astype(jnp.int32)
    damaged = (occupant != ABSENT) & (
        game.unit_damage_against[TYPE_SIEGE][unit_type] > 0
    )
    own = owner == jnp.asarray(player)
    enemy = damaged & (owner != ABSENT) & ~own
    return (
        jnp.where(enemy, _ENEMY_TARGET, 0)
        | jnp.where(enemy & (unit_type == TYPE_BASE), _ENEMY_BASE, 0)
        | jnp.where(damaged & own, _OWN_TARGET, 0)
    )


def _shots(units: Units, state: State, game: GameConfig, player: Array | int) -> Array:
    bucket = game.bucket
    width, height = bucket.width, bucket.height
    aims = game.unit_types[TYPE_SIEGE].attack_pattern
    struck = _struck(aims)
    x = units.cell[:, None] % width + jnp.asarray(
        tuple(dx for dx, _ in struck), jnp.int32
    )
    y = units.cell[:, None] // width + jnp.asarray(
        tuple(dy for _, dy in struck), jnp.int32
    )
    on_board = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    held = jnp.where(
        on_board,
        _targets(state, game, player)[jnp.where(on_board, y * width + x, 0)],
        0,
    ).reshape(-1, len(aims), len(_AREA))
    near_x = units.cell[:, None] % width + jnp.asarray(
        tuple(dx for dx, _ in aims), jnp.int32
    )
    near_y = units.cell[:, None] // width + jnp.asarray(
        tuple(dy for _, dy in aims), jnp.int32
    )
    valid = (
        (near_x >= 0)
        & (near_x < width)
        & (near_y >= 0)
        & (near_y < height)
        & jnp.any((held & _ENEMY_TARGET) != 0, axis=-1)
        & ~jnp.any((held & _OWN_TARGET) != 0, axis=-1)
    )
    score = jnp.where(valid, 1 + jnp.any((held & _ENEMY_BASE) != 0, axis=-1), 0)
    aim = jnp.argmax(score, axis=-1)
    shoots = (
        units.available
        & (units.unit_type == TYPE_SIEGE)
        & (jnp.max(score, axis=-1) > 0)
    )
    near = jnp.take_along_axis(near_y * width + near_x, aim[:, None], axis=-1)[:, 0]
    return jnp.where(shoots, near, ABSENT)


def _target_cell(state: State, player: Array | int) -> Array:
    enemy = abstraction.enemies(state, player)
    unit_type = state.unit_type.astype(jnp.int32)
    cells = state.cell.astype(jnp.int32)

    def oldest(of_type: int) -> tuple[Array, Array]:
        chosen = enemy & (unit_type == of_type)
        return jnp.any(chosen), cells[jnp.argmin(jnp.where(chosen, state.birth, LAST))]

    has_base, base = oldest(TYPE_BASE)
    has_barracks, barracks = oldest(TYPE_BARRACKS)
    return jnp.where(has_base, base, jnp.where(has_barracks, barracks, ABSENT))


def _approach(actions: AbstractActions, units: Units, state: State, game: GameConfig, player: Array | int, shot: Array) -> AbstractActions:
    bucket = game.bucket
    width, height = bucket.width, bucket.height
    struck = _struck(game.unit_types[TYPE_SIEGE].attack_pattern)
    target = _target_cell(state, player)
    x = target % width - jnp.asarray(tuple(dx for dx, _ in struck), jnp.int32)
    y = target // width - jnp.asarray(tuple(dy for _, dy in struck), jnp.int32)
    on_board = (target != ABSENT) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    cell = jnp.where(on_board, y * width + x, 0)
    standing = on_board & pathfinding.free_cells(state, game)[cell]
    distance = jnp.abs(units.cell[:, None] % width - x) + jnp.abs(
        units.cell[:, None] // width - y
    )
    choice = jnp.argmin(
        jnp.where(standing, distance * len(struck) + jnp.arange(len(struck)), LAST),
        axis=-1,
    )
    sieges = units.present & (units.unit_type == TYPE_SIEGE)
    movers = sieges & (shot == ABSENT) & jnp.any(standing)
    actions = abstraction.forget(actions, units, sieges & ~movers)
    return abstraction.put(
        actions, units, movers, False, abstraction.MOVE, cell=cell[choice]
    )


def _decided(actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Array]:
    units = abstraction.own_units(state, game, player)
    resources = state.player_resources[player]
    enemy = rush.nearest_enemy(units, state, game, player)
    actions = _train(actions, units, game, resources)
    escort = rush.available_melee(units, game) & (units.unit_type == TYPE_LIGHT)
    actions = rush.attack_nearest(actions, units, escort, False, enemy)
    shot = _shots(units, state, game, player)
    actions = _approach(actions, units, state, game, player, shot)
    actions, free = rush.build_base_and_barracks(actions, units, state, game, player)
    return defense.harvest(actions, units, state, game, player, free), shot


def _fired(commands: Commands, shot: Array, player: Array | int) -> Commands:
    fires = (jnp.arange(PLAYER_COUNT) == jnp.asarray(player))[:, None] & (
        shot != ABSENT
    )[None, :]
    return dataclasses.replace(
        commands,
        kind=jnp.where(fires, KIND_ATTACK, commands.kind),
        direction=jnp.where(fires, ABSENT, commands.direction),
        none_duration=jnp.where(fires, 0, commands.none_duration),
        target_cell=jnp.where(fires, shot[None, :], commands.target_cell),
        produced_type=jnp.where(fires, ABSENT, commands.produced_type),
    )


def _init(game: GameConfig) -> AbstractActions:
    abstraction.require_table(game, _NAME, UnitTypeTableVersion.BARRICADE_SIEGE)
    return abstraction.empty_actions(game)


def _act(key: Array, actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Commands]:
    del key
    abstraction.require_table(game, _NAME, UnitTypeTableVersion.BARRICADE_SIEGE)
    decided, shot = _decided(actions, state, game, player)
    actions, commands = abstraction.translate(
        decided, state, game, player, kinds=_KINDS
    )
    return actions, _fired(commands, shot, player)


siegePush: Final[Bot[AbstractActions]] = Bot(name=_NAME, init=_init, act=_act)
