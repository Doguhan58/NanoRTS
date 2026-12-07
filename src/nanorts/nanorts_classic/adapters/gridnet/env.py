from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic import core
from nanorts.nanorts_classic.adapters.gridnet.actions import decode_actions
from nanorts.nanorts_classic.adapters.gridnet.layout import GridNetLayout
from nanorts.nanorts_classic.adapters.gridnet.observation import (
    GridNetObservation,
    cell_codes,
    observe,
    plane_indices,
    planes,
)
from nanorts.nanorts_classic.adapters.lifecycle import (
    EnvironmentState,
    advance,
    advance_next_step,
    episode_root,
    initial,
    needs_reset,
    spawn_overflowed,
    zeroed_where,
)
from nanorts.nanorts_classic.adapters.rewards import encode_rewards
from nanorts.nanorts_classic.model import (
    BoardView,
    Commands,
    GameConfig,
    State,
    StepResult,
    Telemetry,
    board_view,
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class GridNetStep:
    environment_state: EnvironmentState

    observation: GridNetObservation

    reward_components: Array

    reward_dones: Array

    terminated: Array

    truncated: Array

    done: Array

    winner: Array

    telemetry: Telemetry

    spawn_overflowed: Array

    final_observation: Array | None

    final_valid: Array


def reset(environment_root: Array, game: GameConfig, *, layout: GridNetLayout) -> tuple[EnvironmentState, GridNetObservation]:
    environment_state = initial(environment_root, game)
    return environment_state, observe(environment_state.core_state, game, layout=layout)


def step(environment_state: EnvironmentState, actions: Array, game: GameConfig, *, layout: GridNetLayout) -> GridNetStep:
    state = environment_state.core_state
    commands = decode_actions(actions, state, game, layout=layout)
    result = core.step(episode_root(environment_state), state, commands, game)
    return _respond(environment_state, result, game, layout)


def step_against(environment_state: EnvironmentState, actions: Array, commands: Commands, game: GameConfig, *, layout: GridNetLayout) -> GridNetStep:
    state = environment_state.core_state
    decoded = decode_actions(
        jnp.stack([actions, jnp.zeros_like(actions)]), state, game, layout=layout
    )
    merged = jax.tree.map(
        lambda learner, given: jnp.stack([learner[0], given[1]]), decoded, commands
    )
    result = core.step(episode_root(environment_state), state, merged, game)
    return _respond(environment_state, result, game, layout)


def _respond(environment_state: EnvironmentState, result: StepResult, game: GameConfig, layout: GridNetLayout) -> GridNetStep:
    reward_components, reward_dones = encode_rewards(result, game)
    ending = functools.partial(_ending, game=game, layout=layout)
    return kernels.dispatch(
        environment_state,
        result,
        reward_components,
        reward_dones,
        kernel=functools.partial(ending, in_place=True),
        program=functools.partial(ending, in_place=False),
    )


def _ending(environment_state: EnvironmentState, result: StepResult, reward_components: Array, reward_dones: Array, *, game: GameConfig, layout: GridNetLayout, in_place: bool) -> GridNetStep:
    if layout.autoreset == "next_step":
        return _next_step_ending(
            environment_state,
            result,
            reward_components,
            reward_dones,
            game,
            layout,
            in_place,
        )
    done = result.terminated | result.truncated
    codes = (
        cell_codes(result.next_state, game)
        if layout.final_observation and layout.planes_form == "indices"
        else None
    )
    ordered = _reset_order(
        result.next_state, codes, reward_dones, game, layout, in_place
    )
    carry = advance(environment_state, result, game, ordered=ordered)
    return GridNetStep(
        environment_state=carry,
        observation=observe(carry.core_state, game, layout=layout),
        reward_components=reward_components,
        reward_dones=reward_dones,
        terminated=result.terminated,
        truncated=result.truncated,
        done=done,
        winner=result.next_state.winner,
        telemetry=result.next_state.telemetry,
        spawn_overflowed=spawn_overflowed(result.next_state),
        final_observation=_final_observation(result.next_state, codes, game, layout),
        final_valid=done,
    )


def _next_step_ending(environment_state: EnvironmentState, result: StepResult, reward_components: Array, reward_dones: Array, game: GameConfig, layout: GridNetLayout, in_place: bool) -> GridNetStep:
    resets = needs_reset(environment_state, game)
    ordered = _reset_order(
        result.next_state, None, reward_dones, game, layout, in_place
    )
    carry = advance_next_step(environment_state, result, game, ordered=ordered)
    reward_components, reward_dones, terminated, truncated = zeroed_where(
        resets, (reward_components, reward_dones, result.terminated, result.truncated)
    )
    done = terminated | truncated
    return GridNetStep(
        environment_state=carry,
        observation=observe(carry.core_state, game, layout=layout),
        reward_components=reward_components,
        reward_dones=reward_dones,
        terminated=terminated,
        truncated=truncated,
        done=done,
        winner=carry.core_state.winner,
        telemetry=carry.core_state.telemetry,
        spawn_overflowed=spawn_overflowed(carry.core_state),
        final_observation=None,
        final_valid=done,
    )


def _reset_order(ending: State, codes: Array | None, reward_dones: Array, game: GameConfig, layout: GridNetLayout, in_place: bool) -> list[Array] | None:
    if not in_place:
        return None
    if not layout.final_observation:
        return [reward_dones]
    if codes is None:
        return [*_final_plane_fields(board_view(ending, game)), reward_dones]
    return [codes, reward_dones]


def _final_plane_fields(board: BoardView) -> list[Array]:
    return [
        board.owner,
        board.unit_type,
        board.hit_points,
        board.carried_resources,
        board.pending_kind,
    ]


def _final_observation(ending: State, codes: Array | None, game: GameConfig, layout: GridNetLayout) -> Array | None:
    if not layout.final_observation:
        return None
    if codes is None:
        return planes(ending, game, layout=layout)
    return plane_indices(codes, game, layout=layout)
