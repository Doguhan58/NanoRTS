from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Final

import jax
import jax.numpy as jnp
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic.bots import abstraction, defense, rush, whole_act
from nanorts.nanorts_classic.bots.abstraction import AbstractActions
from nanorts.nanorts_classic.model import (
    ABSENT,
    BucketSpec,
    Commands,
    GameConfig,
    State,
)

WORKER_RUSH: Final[int] = 0
BARRACKS_RUSH: Final[int] = 1
WORKER_DEFENSE: Final[int] = 2
BARRACKS_DEFENSE: Final[int] = 3

_TARGET: Final[str] = "nanorts_classic_abstraction_act"

_GROUPS_TARGET: Final[str] = "nanorts_classic_abstraction_act_groups"

_BYTES_PER_CELL: Final[int] = 3

_CELL_PADDING: Final[int] = 32

_LANE_BYTES: Final[int] = 96

_BYTES_PER_SLOT: Final[int] = 33

_BYTES_PER_ENTITY: Final[int] = 12

_MAX_SIDE: Final[int] = 255

_MAX_CELLS: Final[int] = 2**15 - 1

_ORDER_SCRATCH: Final[jax.ShapeDtypeStruct] = jax.ShapeDtypeStruct((2,), jnp.int32)

_FLOOD_CELLS: Final[int] = 1024

_WORKSPACE_CAPACITY: Final[int] = 512

_WORKSPACE_SHARED: Final[int] = 48 * 1024

_WORKSPACE_ALIGNMENT: Final[int] = 16

_WORD_BYTES: Final[int] = 4

_Act = Callable[
    [AbstractActions, State, GameConfig, Array | int], tuple[AbstractActions, Commands]
]

_BotAct = Callable[
    [Array, AbstractActions, State, GameConfig, Array | int],
    tuple[AbstractActions, Commands],
]


def act(strategy: int, actions: AbstractActions, state: State, game: GameConfig, player: Array | int, *, trained: int = ABSENT) -> tuple[AbstractActions, Commands]:
    kernel, program = _stages(strategy, trained)
    if not _fits(game.bucket):
        return program(actions, state, game, player)
    return kernels.dispatch(
        actions, state, game, player, kernel=kernel, program=program
    )


@functools.cache
def bot_act(strategy: int, trained: int = ABSENT) -> _BotAct:
    def bot(key: Array, actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Commands]:
        del key
        return act(strategy, actions, state, game, player, trained=trained)

    return whole_act.grouped(
        bot,
        whole_act.Grouping(
            target=_GROUPS_TARGET,
            attributes={"strategy": strategy, "trained": trained},
            serves=_serves,
            operands=whole_act.no_operands,
        ),
    )


def _serves(keys: Array, game: GameConfig) -> bool:
    return kernels.selected() and _fits(game.bucket)


def _fits(bucket: BucketSpec) -> bool:
    return (
        bucket.width <= _MAX_SIDE
        and bucket.height <= _MAX_SIDE
        and bucket.cell_count <= _MAX_CELLS
        and whole_act.fits(
            bucket,
            bytes_per_cell=_BYTES_PER_CELL,
            lane_bytes=_CELL_PADDING + _LANE_BYTES,
            bytes_per_slot=_BYTES_PER_SLOT,
            bytes_per_entity=_BYTES_PER_ENTITY,
            max_threads=whole_act.BIG_MAX_THREADS,
        )
    )


@functools.cache
def _stages(strategy: int, trained: int) -> tuple[_Act, _Act]:
    def kernel(actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Commands]:
        carry, commands, _ = whole_act.call(
            _TARGET,
            actions,
            state,
            game,
            player,
            attributes={"strategy": strategy, "trained": trained},
            results=[_ORDER_SCRATCH, *_workspace(game.bucket)],
        )
        return carry, commands

    def program(actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> tuple[AbstractActions, Commands]:
        decided = _decided(strategy, trained, actions, state, game, player)
        return abstraction.translate(decided, state, game, player, kinds=rush.KINDS)

    return kernel, program


def _workspace(bucket: BucketSpec) -> list[jax.ShapeDtypeStruct]:
    capacity = bucket.per_player_capacity
    arrays = capacity * _BYTES_PER_SLOT + bucket.entity_capacity * _BYTES_PER_ENTITY
    shared = bucket.cell_count * _BYTES_PER_CELL + _CELL_PADDING + _LANE_BYTES + arrays
    if (
        bucket.cell_count <= _FLOOD_CELLS
        or capacity > _WORKSPACE_CAPACITY
        or shared <= _WORKSPACE_SHARED
        or whole_act.instance_threads(bucket, whole_act.BIG_MAX_THREADS)
        != whole_act.BIG_MAX_THREADS
    ):
        return []
    aligned = -(-arrays // _WORKSPACE_ALIGNMENT) * _WORKSPACE_ALIGNMENT
    return [jax.ShapeDtypeStruct((aligned // _WORD_BYTES,), jnp.int32)]


def _decided(strategy: int, trained: int, actions: AbstractActions, state: State, game: GameConfig, player: Array | int) -> AbstractActions:
    if strategy == WORKER_RUSH:
        return rush.worker_rush(actions, state, game, player)
    if strategy == BARRACKS_RUSH:
        return rush.barracks_rush(actions, state, game, player, trained)
    if strategy == WORKER_DEFENSE:
        return defense.worker_defense(actions, state, game, player)
    if strategy == BARRACKS_DEFENSE:
        return defense.barracks_defense(actions, state, game, player, trained)
    raise ValueError(f"no abstraction family strategy is numbered {strategy}")
