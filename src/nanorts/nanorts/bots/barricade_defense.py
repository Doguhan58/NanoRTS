from __future__ import annotations

import functools
from typing import Final, NamedTuple

import jax.numpy as jnp
from jax import Array

from nanorts.nanorts.bots import abstraction, defense, pathfinding, rush
from nanorts.nanorts.bots.abstraction import AbstractActions, Units
from nanorts.nanorts.bots.bot import Bot
from nanorts.nanorts.model import (
    ABSENT,
    DIRECTION_OFFSETS,
    TYPE_BARRACKS,
    TYPE_BARRICADE,
    TYPE_BASE,
    TYPE_LIGHT,
    TYPE_WORKER,
    BucketSpec,
    Commands,
    GameConfig,
    State,
    UnitTypeTableVersion,
)

_NAME: Final[str] = "barricadeDefense"

_HARVESTERS: Final[int] = 2

_WALLERS: Final[int] = 1

_WORKERS: Final[int] = _HARVESTERS + _WALLERS


class _Wall(NamedTuple):
    cell: Array
    open: Array
    wallers: Array
    corridor: Array


@functools.cache
def _sealing_ring(radius: int) -> tuple[tuple[int, int], ...]:
    disc = frozenset(
        (dx, dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    )
    edge = frozenset(
        (dx, dy)
        for dx, dy in disc
        if any(
            (dx + step_x, dy + step_y) not in disc
            for step_x, step_y in DIRECTION_OFFSETS
        )
    )
    inner = disc - edge
    gate = (radius, 0)
    sealing = [
        (dx, dy)
        for dx, dy in edge
        if (dx, dy) != gate
        and any(
            (dx + step_x, dy + step_y) in inner for step_x, step_y in DIRECTION_OFFSETS
        )
    ]
    return tuple(
        sorted(
            sealing,
            key=lambda offset: (
                -offset[0] - offset[1],
                abs(offset[0] - offset[1]),
                offset[1],
                offset[0],
            ),
        )
    )


def _corridor(radius: int) -> tuple[tuple[int, int], ...]:
    return tuple((dx, 0) for dx in range(1, radius + 1))


def _count(units: Units, unit_type: int) -> Array:
    return jnp.sum(units.present & (units.unit_type == unit_type), dtype=jnp.int32)


def _facing(base_cell: Array, width: int, height: int) -> tuple[Array, Array]:
    step_x = jnp.where(2 * (base_cell % width) + 1 > width, -1, 1)
    step_y = jnp.where(2 * (base_cell // width) + 1 > height, -1, 1)
    return step_x, step_y


def _kept_away(state: State, game: GameConfig, player: Array | int) -> Array:
    bucket = game.bucket
    occupant = state.entity_at.reshape(bucket.cell_count)
    slot = jnp.clip(occupant, 0, bucket.entity_capacity - 1)
    unit_type = jnp.clip(
        state.unit_type[slot].astype(jnp.int32), 0, bucket.unit_type_capacity - 1
    )
    owner = state.owner[slot].astype(jnp.int32)
    enemy = (owner != ABSENT) & (owner != jnp.asarray(player))
    return (occupant != ABSENT) & (
        (enemy & game.unit_not_next_to_enemy[TYPE_BARRICADE][unit_type])
        | game.unit_is_resource[unit_type]
    )


def _toward_centre(base_cell: Array, step_x: Array, step_y: Array, has_base: Array, offsets: tuple[tuple[int, int], ...], width: int, height: int) -> tuple[Array, Array, Array]:
    x = base_cell % width + step_x * jnp.asarray(
        tuple(dx for dx, _ in offsets), jnp.int32
    )
    y = base_cell // width + step_y * jnp.asarray(
        tuple(dy for _, dy in offsets), jnp.int32
    )
    on_board = has_base & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    return x, y, on_board


def _corridor_cells(base_cell: Array, step_x: Array, step_y: Array, has_base: Array, radius: int, bucket: BucketSpec) -> Array:
    width, height = bucket.width, bucket.height
    x, y, on_board = _toward_centre(
        base_cell, step_x, step_y, has_base, _corridor(radius), width, height
    )
    return jnp.any(
        on_board[:, None]
        & (
            (y * width + x)[:, None]
            == jnp.arange(bucket.cell_count, dtype=jnp.int32)[None, :]
        ),
        axis=0,
    )


def _wall(actions: AbstractActions, units: Units, state: State, game: GameConfig, player: Array | int) -> _Wall:
    bucket = game.bucket
    width, height = bucket.width, bucket.height
    radius = game.unit_types[TYPE_BARRICADE].build_radius
    bases = units.present & (units.unit_type == TYPE_BASE)
    base = rush.first_in_unit_order(bases, units)
    base_cell = jnp.sum(jnp.where(base, units.cell, 0))
    step_x, step_y = _facing(base_cell, width, height)
    has_base = jnp.any(bases)
    x, y, on_board = _toward_centre(
        base_cell, step_x, step_y, has_base, _sealing_ring(radius), width, height
    )
    cell = jnp.where(on_board, y * width + x, 0)
    corridor = _corridor_cells(base_cell, step_x, step_y, has_base, radius, bucket)
    kept_away = _kept_away(state, game, player)
    neighbour_x = x[:, None] + jnp.asarray(
        tuple(dx for dx, _ in DIRECTION_OFFSETS), jnp.int32
    )
    neighbour_y = y[:, None] + jnp.asarray(
        tuple(dy for _, dy in DIRECTION_OFFSETS), jnp.int32
    )
    neighbour_on_board = (
        (neighbour_x >= 0)
        & (neighbour_x < width)
        & (neighbour_y >= 0)
        & (neighbour_y < height)
    )
    next_to = jnp.any(
        neighbour_on_board
        & kept_away[
            jnp.where(neighbour_on_board, neighbour_y * width + neighbour_x, 0)
        ],
        axis=-1,
    )
    placeable = on_board & ~next_to
    occupied = state.entity_at.reshape(bucket.cell_count)[cell] != ABSENT
    building = abstraction.is_entry(actions, units, abstraction.BUILD) & (
        actions.unit_type == TYPE_BARRICADE
    )
    targets = (
        building[:, None]
        & (actions.cell[:, None] == cell[None, :])
        & (placeable & ~occupied)[None, :]
    )
    return _Wall(
        cell=jnp.where(on_board, cell, ABSENT),
        open=placeable
        & pathfinding.free_cells(state, game)[cell]
        & ~jnp.any(targets, axis=0),
        wallers=jnp.any(targets, axis=1),
        corridor=corridor,
    )


def _build_walls(actions: AbstractActions, units: Units, game: GameConfig, resources: Array, wall: _Wall, candidates: Array) -> tuple[AbstractActions, Array]:
    open_cells = wall.open & (resources >= game.unit_cost[TYPE_BARRICADE])
    walling = wall.wallers & candidates
    for _ in range(_WALLERS):
        choice = jnp.argmax(open_cells)
        waller = (
            rush.first_in_unit_order(candidates & ~walling, units)
            & jnp.any(open_cells)
            & (jnp.sum(walling, dtype=jnp.int32) < _WALLERS)
        )
        actions = abstraction.put(
            actions,
            units,
            waller,
            False,
            abstraction.BUILD,
            cell=wall.cell[choice],
            unit_type=TYPE_BARRICADE,
        )
        open_cells = open_cells & ~(
            jnp.any(waller) & (jnp.arange(open_cells.shape[0]) == choice)
        )
        walling = walling | waller
    return actions, walling


def _train(actions: AbstractActions, units: Units, game: GameConfig, resources: Array) -> AbstractActions:
    bases = (
        units.present
        & (units.unit_type == TYPE_BASE)
        & units.available
        & (_count(units, TYPE_WORKER) < _WORKERS)
        & (resources >= game.unit_cost[TYPE_WORKER])
    )
    actions = abstraction.put(
        actions, units, bases, False, abstraction.TRAIN, unit_type=TYPE_WORKER
    )
    barracks = (
        units.present
        & (units.unit_type == TYPE_BARRACKS)
        & units.available
        & (resources >= game.unit_cost[TYPE_LIGHT])
    )
    return abstraction.put(
        actions, units, barracks, False, abstraction.TRAIN, unit_type=TYPE_LIGHT
    )


def _workers(actions: AbstractActions, units: Units, state: State, game: GameConfig, player: Array | int, wall: _Wall, enemy: rush.Closest, barracks_due: Array, budget: Array) -> AbstractActions:
    workers = units.present & game.unit_can_harvest[units.unit_type]
    resources = state.player_resources[player]
    actions, base_builder, reserved = rush.build_base(
        actions, units, state, game, player, workers
    )
    used = jnp.where(jnp.any(base_builder), game.unit_cost[TYPE_BASE], 0)
    builds_barracks = barracks_due & (resources >= game.unit_cost[TYPE_BARRACKS] + used)
    barracks_builder = (
        rush.first_in_unit_order(workers & ~base_builder, units) & builds_barracks
    )
    actions, _ = abstraction.build_if_not_already_building(
        actions,
        units,
        state,
        game,
        barracks_builder,
        TYPE_BARRACKS,
        reserved | wall.corridor,
    )
    free = workers & ~base_builder & ~barracks_builder
    harvesters = jnp.zeros_like(free)
    for _ in range(_HARVESTERS):
        harvesters = harvesters | rush.first_in_unit_order(free & ~harvesters, units)
    actions = defense.harvest(actions, units, state, game, player, harvesters)
    actions, walling = _build_walls(
        actions, units, game, budget, wall, free & ~harvesters
    )
    return defense.defend(actions, units, game, free & ~harvesters & ~walling, enemy)


def _decided(actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> AbstractActions:
    units = abstraction.own_units(state, game, player)
    resources = state.player_resources[player]
    enemy = rush.nearest_enemy(units, state, game, player)
    wall = _wall(actions, units, state, game, player)
    barracks_due = (_count(units, TYPE_BARRACKS) == 0) & (
        _count(units, TYPE_WORKER) >= _HARVESTERS
    )
    budget = resources - jnp.where(barracks_due, game.unit_cost[TYPE_BARRACKS], 0)
    actions = _train(actions, units, game, budget)
    actions = defense.defend(
        actions, units, game, rush.available_melee(units, game), enemy
    )
    return _workers(
        actions, units, state, game, player, wall, enemy, barracks_due, budget
    )


def _init(game: GameConfig) -> AbstractActions:
    abstraction.require_table(game, _NAME, UnitTypeTableVersion.BARRICADE_SIEGE)
    return abstraction.empty_actions(game)


def _act(key: Array, actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Commands]:
    del key
    abstraction.require_table(game, _NAME, UnitTypeTableVersion.BARRICADE_SIEGE)
    decided = _decided(actions, state, game, player)
    return abstraction.translate(decided, state, game, player, kinds=rush.KINDS)


barricadeDefense: Final[Bot[AbstractActions]] = Bot(name=_NAME, init=_init, act=_act)
