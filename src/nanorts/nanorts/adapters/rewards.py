from __future__ import annotations

from typing import Final

import jax.numpy as jnp
from jax import Array

from nanorts.nanorts.model import (
    PLAYER_COUNT,
    TYPE_BARRACKS,
    TYPE_BASE,
    TYPE_HEAVY,
    TYPE_LIGHT,
    TYPE_RANGED,
    TYPE_WORKER,
    StepResult,
)

REWARD_COMPONENTS: Final[tuple[str, ...]] = (
    "win_loss",
    "resource_gather",
    "produce_worker",
    "produce_building",
    "attack",
    "produce_combat_unit",
)


def encode_components(step_result: StepResult) -> Array:
    state, events = step_result.next_state, step_result.events
    players = jnp.arange(PLAYER_COUNT, dtype=jnp.int32)

    win_loss = jnp.where(
        state.game_over, jnp.where(state.winner == players, 1.0, -1.0), 0.0
    )
    gather = events.admitted_harvest + events.admitted_return
    produce_worker = events.admitted_produce[:, TYPE_WORKER]
    produce_building = (
        events.admitted_produce[:, TYPE_BASE]
        + events.admitted_produce[:, TYPE_BARRACKS]
    )
    produce_combat = (
        events.admitted_produce[:, TYPE_LIGHT]
        + events.admitted_produce[:, TYPE_HEAVY]
        + events.admitted_produce[:, TYPE_RANGED]
    )
    attacked = events.admitted_attack_by_target_owner
    opponent = (players + 1) % PLAYER_COUNT
    attack = attacked[players, opponent + 1] - attacked[players, players + 1]

    return jnp.stack(
        [win_loss, gather, produce_worker, produce_building, attack, produce_combat],
        axis=-1,
    ).astype(jnp.float32)
