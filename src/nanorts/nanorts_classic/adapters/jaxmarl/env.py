from __future__ import annotations

import dataclasses
import functools
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic import core, rendering
from nanorts.nanorts_classic.adapters.jaxmarl.actions import decode_actions
from nanorts.nanorts_classic.adapters.jaxmarl.layout import JaxMARLLayout, drawing_table
from nanorts.nanorts_classic.adapters.jaxmarl.observation import Observations, observe
from nanorts.nanorts_classic.adapters.lifecycle import (
    EnvironmentState,
    ResetRows,
    advance,
    advance_next_step,
    advanced_with,
    episode_root,
    episode_start,
    initial,
    needs_reset,
    reset_rows,
    select,
    spawn_overflowed,
    tail_reset_row,
    zeroed_where,
)
from nanorts.nanorts_classic.adapters.rewards import encode_components
from nanorts.nanorts_classic.core import reservations
from nanorts.nanorts_classic.model import (
    PLAYER_COUNT,
    BoardView,
    BucketSpec,
    Commands,
    GameConfig,
    State,
    StepEvents,
    StepResult,
    Telemetry,
    board_view,
)
from nanorts.nanorts_classic.observations import SymbolicLayout

_ACTIONS_TARGET: Final[str] = "nanorts_classic_jaxmarl_step"

_GROUPS_TARGET: Final[str] = "nanorts_classic_jaxmarl_step_groups"

_NO_SEAT: Final[int] = -1

DRAWN_SEAT: Final[int] = PLAYER_COUNT


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class JaxMARLStep:
    environment_state: EnvironmentState
    observations: Observations

    reward: Array

    reward_components: Array | None

    terminated: Array

    truncated: Array

    done: Array

    winner: Array

    telemetry: Telemetry

    spawn_overflowed: Array

    final_observations: Observations | None

    final_valid: Array


@dataclasses.dataclass(frozen=True)
class GroupTail:
    target: str

    operands: list[Array]

    results: list[jax.ShapeDtypeStruct]

    aliases: dict[int, int]

    attributes: dict[str, int]

    carries: int

    seated: bool

    def spec(self) -> tuple[list[Array], list[jax.ShapeDtypeStruct], dict[int, int], dict[str, int]]:
        return self.operands, self.results, self.aliases, self.attributes


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TailStep:
    next_state: State

    events: StepEvents

    episode_index: Array

    seat: Array | None

    carry: list[Array]

    terminated: Array

    truncated: Array

    done: Array

    winner: Array

    spawn_overflow: Array

    spawn_overflowed: Array

    reward: Array


def reset(environment_root: Array, game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> tuple[EnvironmentState, Observations]:
    drawing_table("jaxmarl.reset", layout, game.bucket, assets)
    environment_state = initial(environment_root, game)
    return environment_state, observe(
        environment_state.core_state, game, layout=layout, assets=assets
    )


def step(environment_state: EnvironmentState, actions: dict[str, Array], game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> JaxMARLStep:
    drawing_table("jaxmarl.step", layout, game.bucket, assets)
    result = transition(environment_state, actions, game, layout=layout)
    return respond(environment_state, result, game, layout=layout, assets=assets)


def step_against(environment_state: EnvironmentState, player: Array | int, actions: Array, commands: Commands, game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> JaxMARLStep:
    key, state, merged = request_against(
        environment_state, player, actions, commands, game, layout=layout, assets=assets
    )
    result = core.step(key, state, merged, game)
    return respond(environment_state, result, game, layout=layout, assets=assets)


def request_against(environment_state: EnvironmentState, player: Array | int, actions: Array, commands: Commands, game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> tuple[Array, State, Commands]:
    drawing_table("jaxmarl.step_against", layout, game.bucket, assets)
    state = environment_state.core_state
    decoded = decode_actions(
        dict.fromkeys(layout.agents, actions), state, game, layout=layout
    )
    seated = (jnp.arange(PLAYER_COUNT) == player)[:, None]
    merged = jax.tree.map(
        lambda mine, theirs: jnp.where(seated, mine, theirs), decoded, commands
    )
    return episode_root(environment_state), state, merged


def respond(environment_state: EnvironmentState, result: StepResult, game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> JaxMARLStep:
    ending = functools.partial(_ending, game=game, layout=layout, assets=assets)
    return kernels.dispatch(
        environment_state,
        result,
        kernel=functools.partial(ending, in_place=True),
        program=functools.partial(ending, in_place=False),
    )


def reset_request(environment_states: EnvironmentState, results: StepResult, game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> tuple[ResetRows, Observations | None] | None:
    done, ordered, observed = jax.vmap(
        functools.partial(_ending_order, game=game, layout=layout, assets=assets)
    )(environment_states, results)
    request = reset_rows(environment_states, results, game, done, ordered)
    return None if request is None else (request, observed)


def responded_with(environment_state: EnvironmentState, result: StepResult, written: list[Array], observed: Observations | None, *, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> JaxMARLStep:
    if layout.autoreset == "next_step":
        return _next_step_ending(
            environment_state, result, game, layout, assets, written=written
        )
    done = result.terminated | result.truncated
    carry = advanced_with(done, environment_state, result, game, written)
    return _same_step_ending(carry, result, done, observed, game, layout, assets)


def tail_request(environment_states: EnvironmentState, game: GameConfig, *, layout: JaxMARLLayout, seat: tuple[int, Array] | None = None, carry: tuple[list[Array], list[Array]] | None = None) -> GroupTail | None:
    max_cycles = game.max_cycles
    if (
        layout.autoreset != "same_step"
        or layout.final_observation
        or isinstance(max_cycles, jax.core.Tracer)
    ):
        return None
    boundary, leaves = carry if carry is not None else ([], [])
    first = jax.tree.map(lambda leaf: leaf[0], environment_states)
    with jax.ensure_compile_time_eval():
        packed = tail_reset_row(episode_start(first, game), boundary)
    if packed is None:
        return None
    root = environment_states.environment_root
    if jnp.issubdtype(root.dtype, jax.dtypes.prng_key):
        root = jax.random.key_data(root)
    lanes = environment_states.episode_index.shape[0]
    mode, seats = (_NO_SEAT, None) if seat is None else seat
    if mode == DRAWN_SEAT and not reservations.kernel_draws_valid(
        environment_states.environment_root
    ):
        return None
    seated = seats is not None
    flag = jax.ShapeDtypeStruct((lanes,), jnp.bool_)
    return GroupTail(
        target=_GROUPS_TARGET,
        operands=[
            jnp.asarray(packed)[None],
            environment_states.episode_index,
            root,
            *([seats] if seated else []),
            *leaves,
        ],
        results=[
            jax.ShapeDtypeStruct((lanes,), jnp.uint32),
            *([jax.ShapeDtypeStruct((lanes,), jnp.int32)] if seated else []),
            *(jax.ShapeDtypeStruct(leaf.shape, leaf.dtype) for leaf in leaves),
            flag,
            flag,
            flag,
            jax.ShapeDtypeStruct((lanes,), jnp.int32),
            jax.ShapeDtypeStruct((lanes, PLAYER_COUNT), jnp.int32),
            flag,
            jax.ShapeDtypeStruct(
                (lanes,) if seated else (lanes, PLAYER_COUNT), jnp.float32
            ),
        ],
        aliases={
            1: 0,
            **{3 + seated + index: 1 + seated + index for index in range(len(leaves))},
        },
        attributes={
            "carries": len(leaves),
            "seat": mode,
            "max_cycles": int(max_cycles),
        },
        carries=len(leaves),
        seated=seated,
    )


def tail_steps(stepped: tuple[State, StepEvents, list[Array]], tail: GroupTail) -> TailStep:
    next_state, events, outputs = stepped
    episode_index, *rest = outputs
    seat = rest.pop(0) if tail.seated else None
    terminated, truncated, done, winner, spawn_overflow, overflowed, reward = rest[
        tail.carries :
    ]
    return TailStep(
        next_state=next_state,
        events=events,
        episode_index=episode_index,
        seat=seat,
        carry=rest[: tail.carries],
        terminated=terminated,
        truncated=truncated,
        done=done,
        winner=winner,
        spawn_overflow=spawn_overflow,
        spawn_overflowed=overflowed,
        reward=reward,
    )


def tail_ending(environment_state: EnvironmentState, step: TailStep, game: GameConfig, *, layout: JaxMARLLayout, assets: rendering.RenderAssets | None = None) -> JaxMARLStep:
    carry = EnvironmentState(
        core_state=step.next_state,
        environment_root=environment_state.environment_root,
        episode_index=step.episode_index,
    )
    ending = dataclasses.replace(
        step.next_state, game_over=step.terminated, winner=step.winner
    )
    result = StepResult(
        next_state=ending,
        terminated=step.terminated,
        truncated=step.truncated,
        reward=step.reward,
        events=step.events,
    )
    return JaxMARLStep(
        environment_state=carry,
        observations=observe(carry.core_state, game, layout=layout, assets=assets),
        reward=step.reward,
        reward_components=published_components(result, layout=layout),
        terminated=step.terminated,
        truncated=step.truncated,
        done=step.done,
        winner=step.winner,
        telemetry=Telemetry(spawn_overflow=step.spawn_overflow),
        spawn_overflowed=step.spawn_overflowed,
        final_observations=None,
        final_valid=step.done,
    )


def _ending_order(environment_state: EnvironmentState, result: StepResult, *, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None) -> tuple[Array, list[Array], Observations | None]:
    if layout.autoreset == "next_step":
        return needs_reset(environment_state, game), [], None
    ordered, observed = _reset_order(result.next_state, game, layout, assets, True)
    return result.terminated | result.truncated, ordered or [], observed


def _ending(environment_state: EnvironmentState, result: StepResult, *, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None, in_place: bool) -> JaxMARLStep:
    if layout.autoreset == "next_step":
        return _next_step_ending(environment_state, result, game, layout, assets)
    done = result.terminated | result.truncated
    ordered, observed = _reset_order(result.next_state, game, layout, assets, in_place)
    carry = advance(environment_state, result, game, ordered=ordered)
    return _same_step_ending(carry, result, done, observed, game, layout, assets)


def _same_step_ending(carry: EnvironmentState, result: StepResult, done: Array, observed: Observations | None, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None) -> JaxMARLStep:
    observations, final = _published_observations(
        carry, result, done, observed, game, layout, assets
    )
    return JaxMARLStep(
        environment_state=carry,
        observations=observations,
        reward=result.reward,
        reward_components=published_components(result, layout=layout),
        terminated=result.terminated,
        truncated=result.truncated,
        done=done,
        winner=result.next_state.winner,
        telemetry=result.next_state.telemetry,
        spawn_overflowed=spawn_overflowed(result.next_state),
        final_observations=final,
        final_valid=done,
    )


def _next_step_ending(environment_state: EnvironmentState, result: StepResult, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None, written: list[Array] | None = None) -> JaxMARLStep:
    resets = needs_reset(environment_state, game)
    carry = (
        advance_next_step(environment_state, result, game)
        if written is None
        else advanced_with(resets, environment_state, result, game, written)
    )
    reward, reward_components, terminated, truncated = zeroed_where(
        resets,
        (
            result.reward,
            published_components(result, layout=layout),
            result.terminated,
            result.truncated,
        ),
    )
    done = terminated | truncated
    return JaxMARLStep(
        environment_state=carry,
        observations=observe(carry.core_state, game, layout=layout, assets=assets),
        reward=reward,
        reward_components=reward_components,
        terminated=terminated,
        truncated=truncated,
        done=done,
        winner=carry.core_state.winner,
        telemetry=carry.core_state.telemetry,
        spawn_overflowed=spawn_overflowed(carry.core_state),
        final_observations=None,
        final_valid=done,
    )


def _reset_order(ending: State, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None, in_place: bool) -> tuple[list[Array] | None, Observations | None]:
    if not (in_place and layout.final_observation):
        return None, None
    if not _publishes_byte_feature_maps(layout):
        return _final_encode_fields(board_view(ending, game), layout), None
    final = observe(ending, game, layout=layout, assets=assets)
    return [observation.feature_maps for observation in final.values()], final


def _final_encode_fields(board: BoardView, layout: JaxMARLLayout) -> list[Array]:
    values = [
        board.owner,
        board.unit_type,
        board.hit_points,
        board.carried_resources,
        board.pending_kind,
    ]
    if layout.surface == "symbolic" and not layout.partial_observability:
        return values
    return [board.present, *values]


def _publishes_byte_feature_maps(layout: JaxMARLLayout) -> bool:
    return (
        isinstance(layout.observation, SymbolicLayout)
        and layout.observation.feature_maps_dtype.itemsize == 1
    )


def _published_observations(carry: EnvironmentState, result: StepResult, done: Array, observed: Observations | None, game: GameConfig, layout: JaxMARLLayout, assets: rendering.RenderAssets | None) -> tuple[Observations, Observations | None]:
    if not layout.final_observation:
        return observe(carry.core_state, game, layout=layout, assets=assets), None
    final = (
        observe(result.next_state, game, layout=layout, assets=assets)
        if observed is None
        else observed
    )
    fresh = observe(episode_start(carry, game), game, layout=layout, assets=assets)
    return select(done, fresh, final), final


def published_components(result: StepResult, *, layout: JaxMARLLayout) -> Array | None:
    return encode_components(result) if layout.reward_components else None


def transition(environment_state: EnvironmentState, actions: dict[str, Array], game: GameConfig, *, layout: JaxMARLLayout) -> StepResult:
    key, state, commands = request(environment_state, actions, game, layout=layout)
    if not _all_uint8(actions, layout):
        return core.step(key, state, commands, game)
    command_operands = (*(actions[agent] for agent in layout.agents), _attack_steps(game.bucket))
    return core.step_through(_ACTIONS_TARGET, command_operands, key, state, commands, game)


def _attack_steps(bucket: BucketSpec) -> Array:
    offset = np.arange(np.iinfo(np.uint8).max + 1, dtype=np.int32)
    side, radius = bucket.attack_window_side, bucket.max_attack_range
    return jnp.asarray(np.stack([offset % side - radius, offset // side - radius], axis=-1))


def _all_uint8(actions: dict[str, Array], layout: JaxMARLLayout) -> bool:
    return all(
        getattr(actions[agent], "dtype", None) == jnp.uint8 for agent in layout.agents
    )


def request(environment_state: EnvironmentState, actions: dict[str, Array], game: GameConfig, *, layout: JaxMARLLayout) -> tuple[Array, State, Commands]:
    state = environment_state.core_state
    commands = decode_actions(actions, state, game, layout=layout)
    return episode_root(environment_state), state, commands
