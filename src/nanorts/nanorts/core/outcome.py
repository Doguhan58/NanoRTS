from __future__ import annotations

import dataclasses
import functools
import operator

import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts.nanorts.model import (
    ABSENT,
    PLAYER_COUNT,
    GameConfig,
    State,
    host_arrays,
    table_rules,
)


def decide(state: State, game: GameConfig) -> State:
    surviving = _players_with_active_units(state, game)
    survivor_count = jnp.sum(surviving.astype(jnp.int32))
    first_survivor = jnp.argmax(surviving).astype(jnp.int32)
    return dataclasses.replace(
        state,
        game_over=survivor_count <= 1,
        winner=jnp.where(survivor_count == 1, first_survivor, ABSENT).astype(jnp.int32),
    )


def _players_with_active_units(state: State, game: GameConfig) -> Array:
    bucket = game.bucket
    owned_active = state.active[bucket.neutral_capacity :]
    if table_rules(game.unit_types).survival:
        owned_active = owned_active & _keeps_player_alive(
            state.unit_type[bucket.neutral_capacity :], game
        )
    return owned_active.reshape(PLAYER_COUNT, bucket.per_player_capacity).any(axis=1)


def _keeps_player_alive(unit_type: Array, game: GameConfig) -> Array:
    keeps_alive = host_arrays(game.unit_types)["unit_keeps_player_alive"]
    return functools.reduce(
        operator.and_,
        [unit_type != int(other) for other in np.flatnonzero(~keeps_alive)],
    )


def truncates(state: State, game: GameConfig) -> Array:
    return ~state.game_over & (state.time >= game.max_cycles)


def sparse_reward(state: State, game: GameConfig) -> Array:
    players = jnp.arange(PLAYER_COUNT, dtype=jnp.int32)
    ended = state.game_over | truncates(state, game)
    return jnp.where(
        ended, jnp.where(players == state.winner, 1.0, -1.0), 0.0
    ).astype(jnp.float32)
