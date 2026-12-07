from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike
from jaxmarl.environments import spaces
from jaxmarl.environments.multi_agent_env import MultiAgentEnv

from nanorts.nanorts_classic import core
from nanorts.nanorts_classic.adapters import (
    EnvironmentState,
    episode_root,
    factors,
    jaxmarl,
)
from nanorts.nanorts_classic.adapters.jaxmarl.actions import legality_actions
from nanorts.nanorts_classic.adapters.jaxmarl.env import (
    DRAWN_SEAT,
    GroupTail,
    TailStep,
    reset_request,
    responded_with,
    tail_ending,
    tail_request,
    tail_steps,
)
from nanorts.nanorts_classic.adapters.lifecycle import (
    ResetRows,
    carry_request,
    carry_with,
    needs_reset,
    reset_carry_where,
    tail_carry,
    with_carry_rows,
)
from nanorts.nanorts_classic.bots import whole_act
from nanorts.nanorts_classic.bots.bot import Bot, turn_key
from nanorts.nanorts_classic.model import (
    PLAYER_COUNT,
    BucketSpec,
    Commands,
    GameConfig,
    Legality,
    ModelError,
    State,
    StepResult,
    Telemetry,
    UnitTypeTableVersion,
)

LEARNER: Final[str] = "learner"

SEAT_RULES: Final[tuple[str, ...]] = ("player_0", "player_1", "drawn")

_SEAT_STREAM: Final[int] = 2**32 - 2

_LEGALITY_READERS: dict[Callable[..., Any], Callable[[Array, GameConfig], bool]] = {}


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SeatState[Carry]:
    environment_state: EnvironmentState

    carry: Carry

    seat: Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SeatStep[Carry]:
    seat_state: SeatState[Carry]

    observation: jaxmarl.Observation

    reward: Array

    reward_components: Array | None

    terminated: Array

    truncated: Array

    done: Array

    winner: Array

    telemetry: Telemetry

    spawn_overflowed: Array

    final_observation: jaxmarl.Observation | None

    final_valid: Array


def reset_seat[Carry](environment_root: Array, game: GameConfig, *, bot: Bot[Carry], layout: jaxmarl.JaxMARLLayout, assets: Any = None, seat: str | int | Array = "player_0") -> tuple[SeatState[Carry], jaxmarl.Observation]:
    environment_state, observations = jaxmarl.reset(
        environment_root, game, layout=layout, assets=assets
    )
    learner = _episode_seat(seat, episode_root(environment_state))
    seat_state = SeatState(
        environment_state=environment_state, carry=bot.init(game), seat=learner
    )
    return seat_state, _learners(observations, seat, learner)


def step_seat[Carry](seat_state: SeatState[Carry], actions: Array, game: GameConfig, *, bot: Bot[Carry], layout: jaxmarl.JaxMARLLayout, assets: Any = None, seat: str | int | Array = "player_0") -> SeatStep[Carry]:
    request, carry = _seat_request(
        seat_state, actions, game, bot=bot, layout=layout, assets=assets, seat=seat
    )
    return _seat_response(
        seat_state,
        carry,
        core.step(*request, game),
        game,
        bot=bot,
        layout=layout,
        assets=assets,
        seat=seat,
    )


def _seat_request[Carry](seat_state: SeatState[Carry], actions: Array, game: GameConfig, *, bot: Bot[Carry], layout: jaxmarl.JaxMARLLayout, assets: Any, seat: str | int | Array) -> tuple[tuple[Array, State, Commands], Carry]:
    carry, commands = seat_commands(seat_state, game, bot=bot, seat=seat)
    return _acted_request(
        seat_state,
        actions,
        carry,
        commands,
        game,
        layout=layout,
        assets=assets,
        seat=seat,
    )


def _acted_request[Carry](seat_state: SeatState[Carry], actions: Array, carry: Carry, commands: Commands, game: GameConfig, *, layout: jaxmarl.JaxMARLLayout, assets: Any, seat: str | int | Array) -> tuple[tuple[Array, State, Commands], Carry]:
    request = jaxmarl.request_against(
        seat_state.environment_state,
        _current(seat, seat_state.seat),
        actions,
        commands,
        game,
        layout=layout,
        assets=assets,
    )
    return request, carry


def _seat_response[Carry](seat_state: SeatState[Carry], carry: Carry, stepped: StepResult, game: GameConfig, *, bot: Bot[Carry], layout: jaxmarl.JaxMARLLayout, assets: Any, seat: str | int | Array) -> SeatStep[Carry]:
    return _seat_step(
        seat_state,
        jaxmarl.respond(
            seat_state.environment_state, stepped, game, layout=layout, assets=assets
        ),
        lambda restarts: reset_carry_where(restarts, bot.init, game, carry),
        game,
        layout=layout,
        seat=seat,
    )


def _seat_response_with[Carry](seat_state: SeatState[Carry], carry: Carry, stepped: StepResult, written: list[Array], observed: Any, game: GameConfig, *, bot: Bot[Carry], layout: jaxmarl.JaxMARLLayout, assets: Any, seat: str | int | Array, core_rows: int) -> SeatStep[Carry]:
    return _seat_step(
        seat_state,
        responded_with(
            seat_state.environment_state,
            stepped,
            written[:core_rows],
            observed,
            game=game,
            layout=layout,
            assets=assets,
        ),
        lambda restarts: carry_with(
            restarts, bot.init, game, carry, written[core_rows:]
        ),
        game,
        layout=layout,
        seat=seat,
    )


def _seat_reset_request[Carry](seat_states: SeatState[Carry], carry: Carry, stepped: StepResult, game: GameConfig, *, bot: Bot[Carry], layout: jaxmarl.JaxMARLLayout, assets: Any) -> tuple[ResetRows, Any] | None:
    carry_rows = carry_request(bot.init, game, carry)
    if carry_rows is None:
        return None
    requested = reset_request(
        seat_states.environment_state, stepped, game, layout=layout, assets=assets
    )
    if requested is None:
        return None
    request, observed = requested
    joined = with_carry_rows(request, carry_rows)
    return None if joined is None else (joined, (observed, len(request.rows)))


def _seat_step[Carry](seat_state: SeatState[Carry], result: jaxmarl.JaxMARLStep, reset_carry: Callable[[Array], Carry], game: GameConfig, *, layout: jaxmarl.JaxMARLLayout, seat: str | int | Array) -> SeatStep[Carry]:
    learner = _current(seat, seat_state.seat)
    restarts = (
        needs_reset(seat_state.environment_state, game)
        if layout.autoreset == "next_step"
        else result.done
    )
    following = jnp.where(
        restarts,
        _episode_seat(seat, episode_root(result.environment_state)),
        seat_state.seat,
    )
    return SeatStep(
        seat_state=SeatState(
            environment_state=result.environment_state,
            carry=reset_carry(restarts),
            seat=following,
        ),
        observation=_learners(result.observations, seat, following),
        reward=result.reward[learner],
        reward_components=(
            None
            if result.reward_components is None
            else result.reward_components[learner]
        ),
        terminated=result.terminated,
        truncated=result.truncated,
        done=result.done,
        winner=result.winner,
        telemetry=result.telemetry,
        spawn_overflowed=result.spawn_overflowed,
        final_observation=(
            None
            if result.final_observations is None
            else _learners(result.final_observations, seat, seat_state.seat)
        ),
        final_valid=result.final_valid,
    )


def _tail_seat_step[Carry](seat_state: SeatState[Carry], result: jaxmarl.JaxMARLStep, step: TailStep, carry: Carry, *, seat: str | int | Array) -> SeatStep[Carry]:
    learner = _current(seat, seat_state.seat)
    return SeatStep(
        seat_state=SeatState(
            environment_state=result.environment_state,
            carry=carry,
            seat=step.seat,
        ),
        observation=_learners(result.observations, seat, step.seat),
        reward=step.reward,
        reward_components=(
            None
            if result.reward_components is None
            else result.reward_components[learner]
        ),
        terminated=result.terminated,
        truncated=result.truncated,
        done=result.done,
        winner=result.winner,
        telemetry=result.telemetry,
        spawn_overflowed=result.spawn_overflowed,
        final_observation=None,
        final_valid=result.final_valid,
    )


def seat_commands[Carry](seat_state: SeatState[Carry], game: GameConfig, *, bot: Bot[Carry], seat: str | int | Array = "player_0") -> tuple[Carry, Commands]:
    environment_state = seat_state.environment_state
    learner = _current(seat, seat_state.seat)
    state = environment_state.core_state
    key = turn_key(episode_root(environment_state), state.time)
    return bot.act(key, seat_state.carry, state, game, 1 - learner)


def _acting[Carry](seat_states: SeatState[Carry], game: GameConfig, *, bot: Bot[Carry], seat: str | int | Array) -> whole_act.Acting | None:
    grouping = whole_act.grouping_of(bot.act)
    if grouping is None:
        return None
    state = seat_states.environment_state.core_state
    keys = jax.vmap(
        lambda environment_state: turn_key(
            episode_root(environment_state), environment_state.core_state.time
        )
    )(seat_states.environment_state)
    if not grouping.serves(keys, game):
        return None
    return whole_act.Acting(
        act=bot.act,
        grouping=grouping,
        keys=keys,
        carry=seat_states.carry,
        state=state,
        game=game,
        player=1 - _current(seat, seat_states.seat),
    )


def observe_seat(seat_state: SeatState[Any], game: GameConfig, *, layout: jaxmarl.JaxMARLLayout, assets: Any = None, seat: str | int | Array = "player_0") -> jaxmarl.Observation:
    observations = jaxmarl.observe(
        seat_state.environment_state.core_state, game, layout=layout, assets=assets
    )
    return _learners(observations, seat, seat_state.seat)


def legal_seat_actions(seat_state: SeatState[Any], game: GameConfig, *, layout: jaxmarl.JaxMARLLayout, seat: str | int | Array = "player_0") -> Array:
    masks = jaxmarl.legal_actions(
        seat_state.environment_state.core_state, game, layout=layout
    )
    return _learners(masks, seat, seat_state.seat)


def _legality_seat_actions(seat_state: SeatState[Any], legality: Legality, *, layout: jaxmarl.JaxMARLLayout, seat: str | int | Array) -> Array:
    return _learners(legality_actions(legality, layout=layout), seat, seat_state.seat)


def reads_legality[Act: Callable[..., Any]](act: Act, served: Callable[[Array, GameConfig], bool]) -> Act:
    _LEGALITY_READERS[act] = served
    return act


def _reads_words(bot: Bot[Any], keys: Array, game: GameConfig) -> bool:
    served = _LEGALITY_READERS.get(bot.act)
    return served is not None and not (
        served(keys, game) and _mask_form_fits(game.bucket)
    )


def _mask_form_fits(bucket: BucketSpec) -> bool:
    try:
        factors.refuse_mask_form("whole_act.legality_operand", "packed", bucket)
    except ModelError:
        return False
    return True


def seat_slot_cells(seat_state: SeatState[Any], game: GameConfig, *, layout: jaxmarl.JaxMARLLayout, seat: str | int | Array = "player_0") -> Array:
    cells = jaxmarl.slot_cells(
        seat_state.environment_state.core_state, game, layout=layout
    )
    return _learners(cells, seat, seat_state.seat)


class SeatEnv(MultiAgentEnv):
    def __init__(self, bot: Bot[Any], *, scenario: GameConfig, utt: UnitTypeTableVersion | None = None, seat: str = "player_0", surface: str = "symbolic", partial_observability: bool = False, final_observation: bool = True, autoreset: str = "same_step", feature_dtype: DTypeLike | None = None, reward_components: bool = False) -> None:
        if seat not in SEAT_RULES:
            raise ModelError(
                f"SeatEnv refuses seat={seat!r}: the accepted rules are "
                f"{list(SEAT_RULES)}; a per-lane seat goes through the pure "
                "functions"
            )
        two_agent = jaxmarl.make(
            "NanoRTS-Classic",
            scenario=scenario,
            utt=utt,
            surface=surface,
            partial_observability=partial_observability,
            final_observation=final_observation,
            autoreset=autoreset,
            feature_dtype=feature_dtype,
            reward_components=reward_components,
        )
        bot.init(two_agent.game)
        super().__init__(num_agents=1)
        self.bot = bot
        self.seat = seat
        self.final_observation = final_observation
        self.agents = [LEARNER]
        self.game = two_agent.game
        self.assets = two_agent.assets
        self.layout = two_agent.layout
        self.observation_spaces: dict[str, spaces.Dict] = {
            LEARNER: two_agent.observation_space(jaxmarl.AGENTS[0])
        }
        self.action_spaces: dict[str, spaces.Box] = {
            LEARNER: two_agent.action_space(jaxmarl.AGENTS[0])
        }

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, key: Array) -> tuple[dict[str, Any], SeatState[Any]]:
        seat_state, observation = reset_seat(
            key,
            self.game,
            bot=self.bot,
            layout=self.layout,
            assets=self.assets,
            seat=self.seat,
        )
        return {LEARNER: observation}, seat_state

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(self, key: Array, state: SeatState[Any], actions: dict[str, Array], reset_state: SeatState[Any] | None = None) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
        del key
        if reset_state is not None:
            raise ModelError(
                "SeatEnv.step refuses a reset_state: this environment's "
                "auto-reset is the shared lifecycle's own core.reset at the next "
                "episode's root, with the bot's initial carry and the seat rule's "
                "next seat"
            )
        return self._outputs(
            step_seat(
                state,
                actions[LEARNER],
                self.game,
                bot=self.bot,
                layout=self.layout,
                assets=self.assets,
                seat=self.seat,
            )
        )

    def step_request(self, state: SeatState[Any], actions: dict[str, Array]) -> tuple[tuple[Array, State, Commands], Any]:
        return _seat_request(
            state,
            actions[LEARNER],
            self.game,
            bot=self.bot,
            layout=self.layout,
            assets=self.assets,
            seat=self.seat,
        )

    def _acting(self, states: SeatState[Any]) -> whole_act.Acting | None:
        return _acting(states, self.game, bot=self.bot, seat=self.seat)

    def _step_request_acted(self, state: SeatState[Any], actions: dict[str, Array], carry: Any, commands: Commands) -> tuple[tuple[Array, State, Commands], Any]:
        return _acted_request(
            state,
            actions[LEARNER],
            carry,
            commands,
            self.game,
            layout=self.layout,
            assets=self.assets,
            seat=self.seat,
        )

    def step_response(self, state: SeatState[Any], carry: Any, stepped: StepResult) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
        return self._outputs(
            _seat_response(
                state,
                carry,
                stepped,
                self.game,
                bot=self.bot,
                layout=self.layout,
                assets=self.assets,
                seat=self.seat,
            )
        )

    def _reset_request(self, states: SeatState[Any], carry: Any, stepped: StepResult) -> tuple[ResetRows, Any] | None:
        return _seat_reset_request(
            states,
            carry,
            stepped,
            self.game,
            bot=self.bot,
            layout=self.layout,
            assets=self.assets,
        )

    def _step_response_with(self, states: SeatState[Any], carry: Any, stepped: StepResult, written: list[Array], kept: Any) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
        observed, core_rows = kept

        def response(state: SeatState[Any], kept: Any, result: StepResult, rows: list[Array], seen: Any) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
            return self._outputs(
                _seat_response_with(
                    state,
                    kept,
                    result,
                    rows,
                    seen,
                    self.game,
                    bot=self.bot,
                    layout=self.layout,
                    assets=self.assets,
                    seat=self.seat,
                    core_rows=core_rows,
                )
            )

        return jax.vmap(response)(states, carry, stepped, written, observed)

    def _tail_request(self, states: SeatState[Any], carry: Any) -> GroupTail | None:
        carried = tail_carry(self.bot.init, self.game, carry)
        if carried is None:
            return None
        boundary, leaves, _ = carried
        player = _static_player(self.seat)
        return tail_request(
            states.environment_state,
            self.game,
            layout=self.layout,
            seat=(DRAWN_SEAT if player is None else player, states.seat),
            carry=(boundary, leaves),
        )

    def _tail_response(self, states: SeatState[Any], carry: Any, stepped: tuple[State, Any, list[Array]], tail: GroupTail) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
        _, _, tree = tail_carry(self.bot.init, self.game, carry)

        def response(state: SeatState[Any], step: TailStep) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
            result = tail_ending(
                state.environment_state,
                step,
                self.game,
                layout=self.layout,
                assets=self.assets,
            )
            return self._outputs(
                _tail_seat_step(
                    state,
                    result,
                    step,
                    jax.tree.unflatten(tree, step.carry),
                    seat=self.seat,
                )
            )

        return jax.vmap(response)(states, tail_steps(stepped, tail))

    def _outputs(self, result: SeatStep[Any]) -> tuple[dict[str, Any], SeatState[Any], dict[str, Array], dict[str, Array], dict[str, Any],]:
        infos: dict[str, Any] = {
            "terminated": result.terminated,
            "truncated": result.truncated,
            "winner": result.winner,
            "telemetry": result.telemetry,
            "spawn_overflowed": result.spawn_overflowed,
            "final_observation": {LEARNER: result.final_observation},
            "final_valid": result.final_valid,
        }
        if not self.final_observation:
            del infos["final_observation"]
        if result.reward_components is not None:
            infos["reward_components"] = {LEARNER: result.reward_components}
        return (
            {LEARNER: result.observation},
            result.seat_state,
            {LEARNER: result.reward.astype(jnp.float32)},
            {LEARNER: result.done, jaxmarl.ALL_AGENTS: result.done},
            infos,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: SeatState[Any]) -> dict[str, Any]:
        return {
            LEARNER: observe_seat(
                state,
                self.game,
                layout=self.layout,
                assets=self.assets,
                seat=self.seat,
            )
        }

    @functools.partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: SeatState[Any]) -> dict[str, Array]:
        return {
            LEARNER: legal_seat_actions(
                state, self.game, layout=self.layout, seat=self.seat
            )
        }

    def _legality_request(self, states: SeatState[Any]) -> State | None:
        environment_state = states.environment_state
        if self.layout.mask_form == "packed" or _reads_words(
            self.bot, environment_state.environment_root, self.game
        ):
            return None
        return environment_state.core_state

    def _masks_from(self, states: SeatState[Any], legality: Legality) -> dict[str, Array]:
        return {
            LEARNER: jax.vmap(
                functools.partial(
                    _legality_seat_actions, layout=self.layout, seat=self.seat
                )
            )(states, legality)
        }

    @functools.partial(jax.jit, static_argnums=(0,))
    def get_slot_cells(self, state: SeatState[Any]) -> dict[str, Array]:
        return {
            LEARNER: seat_slot_cells(
                state, self.game, layout=self.layout, seat=self.seat
            )
        }

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        return self.action_spaces[agent]

    @property
    def agent_classes(self) -> dict[str, list[str]]:
        return {LEARNER: [LEARNER]}


def _static_player(seat: str | int | Array) -> int | None:
    if isinstance(seat, str):
        if seat not in SEAT_RULES:
            raise ModelError(
                f"the seat functions refuse seat={seat!r}: a seat is one of "
                f"{list(SEAT_RULES)} or a Player index"
            )
        return jaxmarl.AGENTS.index(seat) if seat in jaxmarl.AGENTS else None
    if isinstance(seat, int):
        if seat not in range(PLAYER_COUNT):
            raise ModelError(
                f"the seat functions refuse seat={seat}: a Player index is 0 or 1"
            )
        return seat
    return None


def _episode_seat(seat: str | int | Array, root: Array) -> Array:
    player = _static_player(seat)
    if player is not None:
        return jnp.asarray(player, jnp.int32)
    if isinstance(seat, str):
        return jax.random.randint(
            jax.random.fold_in(root, _SEAT_STREAM), (), 0, PLAYER_COUNT, jnp.int32
        )
    return jnp.asarray(seat, jnp.int32)


def _current(seat: str | int | Array, carried: Array) -> Array | int:
    player = _static_player(seat)
    return carried if player is None else player


def _learners[Leaf](per_agent: dict[str, Leaf], seat: str | int | Array, learner: Array) -> Leaf:
    player = _static_player(seat)
    if player is not None:
        return per_agent[jaxmarl.AGENTS[player]]
    first, second = (per_agent[agent] for agent in jaxmarl.AGENTS)
    return jax.tree.map(
        lambda zero, one: jnp.where(learner == 0, zero, one), first, second
    )
