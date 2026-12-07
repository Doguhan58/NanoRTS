import functools
from collections.abc import Callable, Sequence
from typing import Any

import jax
from jax import Array

from nanorts import kernels
from nanorts.nanorts.core import (
    admission,
    completion,
    cycle,
    legality,
    outcome,
    pending,
    reservations,
    window,
)
from nanorts.nanorts.model import (
    Commands,
    ConflictStrategy,
    GameConfig,
    Legality,
    ModelError,
    State,
    StepEvents,
    StepResult,
)

__all__ = ["legal_commands", "reset", "step", "step_groups", "steps_together"]


def reset(key: Array, game: GameConfig) -> State:
    del key
    return outcome.decide(game.initial_state, game)


def legal_commands(state: State, game: GameConfig, *, stored: str = "rows") -> Legality:
    if stored not in legality.KERNEL_PATHS:
        raise ModelError(
            f"core.legal_commands refuses stored={stored!r}: the grid is stored "
            f"as one of {list(legality.KERNEL_PATHS)}"
        )
    if not legality.kernels_serve(game):
        return legality.derive(state, game)
    return kernels.dispatch(
        state, game, kernel=legality.KERNEL_PATHS[stored], program=legality.derive
    )


_OnDevice = Callable[[Array, State, Commands, GameConfig], StepResult]


def step(key: Array, state: State, commands: Commands, game: GameConfig) -> StepResult:
    if kernels.selected() and not _any_traced(key, state, commands, game):
        return _jitted_step(key, state, commands, game)
    return _traced_step(key, state, commands, game, cycle.on_device)


def step_through(target: str, command_operands: tuple[Array, ...], key: Array, state: State, commands: Commands, game: GameConfig) -> StepResult:
    if kernels.selected() and not _any_traced(command_operands, key, state, commands, game):
        return _jitted_step_through(target, command_operands, key, state, commands, game)
    return _traced_step(
        key,
        state,
        commands,
        game,
        functools.partial(_on_device_through, target, command_operands),
    )


def _traced_step(key: Array, state: State, commands: Commands, game: GameConfig, on_device: _OnDevice) -> StepResult:
    if not (kernels.selected() and _kernel_can_step(key, game)):
        return window.step(_t1_step, key, state, commands, game)
    if kernels.skips_programs():
        reservations.require_packable_conflict_counts(game.bucket.entity_capacity)
        return on_device(key, state, commands, game)
    result = _t1_step(key, state, commands, game)
    return kernels.dispatch(
        key,
        state,
        commands,
        game,
        result,
        kernel=functools.partial(_kernel_step, on_device),
        program=_precomputed_t1_result,
    )


def steps_together(games: Sequence[GameConfig]) -> bool:
    return (
        kernels.selected()
        and len(games) > 1
        and len({game.bucket for game in games}) == 1
        and len({cycle.extension_cells(game) for game in games}) == 1
        and cycle.fits(games[0].bucket)
    )


def step_groups(requests: Sequence[tuple[Array, State, Commands, GameConfig]]) -> list[StepResult]:
    if not steps_together([game for *_, game in requests]) or not all(
        _kernel_can_step(key, game) for key, _, _, game in requests
    ):
        return [
            jax.vmap(step, in_axes=(0, 0, 0, None))(key, state, commands, game)
            for key, state, commands, game in requests
        ]
    if kernels.skips_programs() and _any_traced(requests):
        for *_, game in requests:
            reservations.require_packable_conflict_counts(game.bucket.entity_capacity)
        return cycle.on_device_groups(requests)
    results = [
        jax.vmap(_t1_step, in_axes=(0, 0, 0, None))(key, state, commands, game)
        for key, state, commands, game in requests
    ]
    return kernels.dispatch(
        list(requests),
        results,
        kernel=_kernel_step_groups,
        program=_precomputed_t1_results,
    )


def step_groups_through(target: str, requests: Sequence[tuple[Array, State, Commands, GameConfig]], tails: Sequence[tuple[list[Array], list[jax.ShapeDtypeStruct], dict[int, int], dict[str, int]]]) -> list[tuple[State, StepEvents, list[Array]]] | None:
    if not steps_together([game for *_, game in requests]) or not all(
        _kernel_can_step(key, game) for key, _, _, game in requests
    ):
        return None
    return cycle.on_device_groups_through(target, requests, tails)


def _kernel_can_step(key: Array, game: GameConfig) -> bool:
    if not cycle.serves(game):
        return False
    draws_randomly = game.bucket.conflict_strategy == ConflictStrategy.CANCEL_RANDOM
    return not draws_randomly or reservations.kernel_draws_valid(key)


def _t1_step(key: Array, state: State, commands: Commands, game: GameConfig) -> StepResult:
    admitted, events, pending_ranking = admission.admit(key, state, commands, game)
    advanced, completed = pending.select(admitted)
    acted, events = completion.apply(advanced, completed, events, pending_ranking, game)
    acted = outcome.decide(acted, game)
    return StepResult(
        next_state=acted,
        terminated=acted.game_over,
        truncated=outcome.truncates(acted, game),
        reward=outcome.sparse_reward(acted, game),
        events=events,
    )


def _precomputed_t1_result(key: Array, state: State, commands: Commands, game: GameConfig, result: StepResult) -> StepResult:
    return result


def _kernel_step(on_device: _OnDevice, key: Array, state: State, commands: Commands, game: GameConfig, result: StepResult) -> StepResult:
    return on_device(key, state, commands, game)


def _on_device_through(target: str, command_operands: tuple[Array, ...], key: Array, state: State, commands: Commands, game: GameConfig) -> StepResult:
    return cycle.on_device_through(target, command_operands, key, state, game)


def _precomputed_t1_results(requests: list[tuple[Array, State, Commands, GameConfig]], results: list[StepResult]) -> list[StepResult]:
    return results


def _kernel_step_groups(requests: list[tuple[Array, State, Commands, GameConfig]], results: list[StepResult]) -> list[StepResult]:
    return cycle.on_device_groups(requests)


def _any_traced(*arguments: Any) -> bool:
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(arguments))


_jitted_step = jax.jit(step)

_jitted_step_through = jax.jit(step_through, static_argnums=0)
