from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic import core
from nanorts.nanorts_classic.core import outcome
from nanorts.nanorts_classic.model import (
    FIELD,
    PER_SLOT,
    GameConfig,
    LeafField,
    ModelError,
    State,
    StepResult,
    model_fields,
)

_AUTORESETS: Final[tuple[str, ...]] = ("same_step", "next_step")


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class EnvironmentState:
    core_state: State

    environment_root: Array

    episode_index: Array


def episode_root(environment_state: EnvironmentState) -> Array:
    return jax.random.fold_in(
        environment_state.environment_root, environment_state.episode_index
    )


def episode_start(environment_state: EnvironmentState, game: GameConfig) -> State:
    return core.reset(episode_root(environment_state), game)


def initial(environment_root: Array, game: GameConfig) -> EnvironmentState:
    carry = EnvironmentState(
        core_state=game.initial_state,
        environment_root=jnp.asarray(environment_root),
        episode_index=jnp.asarray(0, jnp.uint32),
    )
    return dataclasses.replace(carry, core_state=episode_start(carry, game))


def advance(environment_state: EnvironmentState, result: StepResult, game: GameConfig, *, ordered: Any = None) -> EnvironmentState:
    return _reset_where(
        result.terminated | result.truncated, environment_state, result, game, ordered
    )


def needs_reset(environment_state: EnvironmentState, game: GameConfig) -> Array:
    state = environment_state.core_state
    return state.game_over | outcome.truncates(state, game)


def advance_next_step(environment_state: EnvironmentState, result: StepResult, game: GameConfig, *, ordered: Any = None) -> EnvironmentState:
    return _reset_where(
        needs_reset(environment_state, game), environment_state, result, game, ordered
    )


def zeroed_where[Tree](taken: Array, tree: Tree) -> Tree:
    return select(taken, jax.tree.map(jnp.zeros_like, tree), tree)


def advanced_with(resets: Array, environment_state: EnvironmentState, result: StepResult, game: GameConfig, written: list[Array]) -> EnvironmentState:
    following = _following(resets, environment_state, result)
    return dataclasses.replace(
        following,
        core_state=_with_rows(
            resets, episode_start(following, game), result.next_state, written
        ),
    )


def _reset_where(resets: Array, environment_state: EnvironmentState, result: StepResult, game: GameConfig, ordered: Any) -> EnvironmentState:
    following = _following(resets, environment_state, result)
    return dataclasses.replace(
        following,
        core_state=kernels.dispatch(
            resets,
            episode_start(following, game),
            result.next_state,
            ordered,
            kernel=_reset_in_place,
            program=_reset_by_select,
        ),
    )


def _following(resets: Array, environment_state: EnvironmentState, result: StepResult) -> EnvironmentState:
    episode_index = jnp.where(
        resets,
        environment_state.episode_index + jnp.asarray(1, jnp.uint32),
        environment_state.episode_index,
    ).astype(jnp.uint32)
    return EnvironmentState(
        core_state=result.next_state,
        environment_root=environment_state.environment_root,
        episode_index=episode_index,
    )


def spawn_overflowed(ending: State) -> Array:
    return jnp.any(ending.telemetry.spawn_overflow > 0)


def select[Tree](taken: Array, at_boundary: Tree, otherwise: Tree) -> Tree:
    return jax.tree.map(
        lambda boundary, plain: jnp.where(taken, boundary, plain),
        at_boundary,
        otherwise,
    )


def reset_carry_where[Carry](restarts: Array, init: Callable[[GameConfig], Carry], game: GameConfig, carry: Carry) -> Carry:
    with jax.ensure_compile_time_eval():
        constant = init(game)
    return kernels.dispatch(
        restarts,
        constant,
        init(game),
        carry,
        kernel=_carry_in_place,
        program=_carry_by_select,
    )


_RESET_TARGET = "nanorts_classic_reset_where_done"

_PACKED_RESET_TARGET = "nanorts_classic_reset_packed_where_done"

_PACKED_GROUPS_RESET_TARGET = "nanorts_classic_reset_packed_groups_where_done"

_PACKED_ROW_ALIGNMENT = 16

_MAX_RESET_LEAVES = 32

_ROWS = tuple(
    field.name
    for field in model_fields(State)
    if isinstance(field, LeafField) and field.spec.shape in (PER_SLOT, FIELD)
)


def _reset_by_select(done: Array, reset: State, ending: State, ordered: Any) -> State:
    del ordered
    return select(done, reset, ending)


def _reset_in_place(done: Array, reset: State, ending: State, ordered: Any) -> State:
    rows = [getattr(ending, name) for name in _ROWS]
    target, reset_rows = _reset_operands([getattr(reset, name) for name in _ROWS])
    written = kernels.call(
        target,
        [done, *reset_rows, *rows, *jax.tree.leaves(ordered)],
        [jax.ShapeDtypeStruct(row.shape, row.dtype) for row in rows],
        aliases={1 + len(reset_rows) + index: index for index in range(len(_ROWS))},
        attributes={"leaves": len(_ROWS)},
    )
    return _with_rows(done, reset, ending, written)


def _with_rows(done: Array, reset: State, ending: State, written: list[Array]) -> State:
    leaves: dict[str, Any] = {
        field.name: select(
            done, getattr(reset, field.name), getattr(ending, field.name)
        )
        for field in dataclasses.fields(State)
        if field.name not in _ROWS
    }
    leaves.update(zip(_ROWS, written, strict=True))
    return dataclasses.replace(ending, **leaves)


def _carry_by_select[Carry](restarts: Array, constant: Carry, initial: Carry, carry: Carry) -> Carry:
    del constant
    return select(restarts, initial, carry)


def _carry_in_place[Carry](restarts: Array, constant: Carry, initial: Carry, carry: Carry) -> Carry:
    del initial
    boundary, tree = jax.tree.flatten(constant)
    plain = tree.flatten_up_to(carry)
    positions = _byte_positions(boundary, plain)
    if not positions or len(positions) > _MAX_RESET_LEAVES:
        return select(restarts, constant, carry)
    target, reset_rows = _reset_operands([boundary[position] for position in positions])
    rows = [plain[position] for position in positions]
    written = kernels.call(
        target,
        [restarts, *reset_rows, *rows],
        [jax.ShapeDtypeStruct(row.shape, row.dtype) for row in rows],
        aliases={1 + len(reset_rows) + index: index for index in range(len(rows))},
        attributes={"leaves": len(rows)},
    )
    return _carry_with_rows(restarts, boundary, tree, plain, positions, written)


def carry_with[Carry](restarts: Array, init: Callable[[GameConfig], Carry], game: GameConfig, carry: Carry, written: list[Array]) -> Carry:
    with jax.ensure_compile_time_eval():
        constant = init(game)
    boundary, tree = jax.tree.flatten(constant)
    plain = tree.flatten_up_to(carry)
    return _carry_with_rows(
        restarts, boundary, tree, plain, _byte_positions(boundary, plain), written
    )


def carry_request[Carry](init: Callable[[GameConfig], Carry], game: GameConfig, carry: Carry) -> tuple[list[Array], list[Array]] | None:
    with jax.ensure_compile_time_eval():
        constant = init(game)
    boundary, tree = jax.tree.flatten(constant)
    plain = tree.flatten_up_to(carry)
    positions = _byte_positions(
        boundary, [jax.ShapeDtypeStruct(leaf.shape[1:], leaf.dtype) for leaf in plain]
    )
    if len(positions) > _MAX_RESET_LEAVES or _traced(
        [boundary[position] for position in positions]
    ):
        return None
    return (
        [boundary[position] for position in positions],
        [plain[position] for position in positions],
    )


def _byte_positions(boundary: list[Any], plain: list[Any]) -> list[int]:
    return [
        position
        for position, (reset, leaf) in enumerate(zip(boundary, plain, strict=True))
        if _is_byte_row(reset, leaf)
    ]


def _carry_with_rows(restarts: Array, boundary: list[Any], tree: Any, plain: list[Any], positions: list[int], written: list[Array]) -> Any:
    in_place = dict(zip(positions, written, strict=True))
    return jax.tree.unflatten(
        tree,
        [
            in_place[position]
            if position in in_place
            else select(restarts, reset, leaf)
            for position, (reset, leaf) in enumerate(zip(boundary, plain, strict=True))
        ],
    )


def _is_byte_row(reset: Array, leaf: Array) -> bool:
    return (
        jnp.ndim(leaf) > 0
        and jnp.shape(reset) == jnp.shape(leaf)
        and getattr(reset, "dtype", None) == leaf.dtype
        and (
            leaf.dtype == jnp.bool_
            or jnp.issubdtype(leaf.dtype, jnp.integer)
            and jnp.iinfo(leaf.dtype).bits >= 8
        )
    )


def _reset_operands(rows: list[Array]) -> tuple[str, list[Array]]:
    if _traced(rows):
        return _RESET_TARGET, rows
    packed = np.concatenate([_aligned_bytes(row) for row in rows])
    return _PACKED_RESET_TARGET, [jnp.asarray(packed)]


def _traced(rows: list[Array]) -> bool:
    return any(isinstance(row, jax.core.Tracer) for row in rows)


@dataclasses.dataclass(frozen=True)
class ResetRows:
    done: Array

    boundary: list[Array]

    rows: list[Array]

    ordered: list[Array]


def reset_rows(environment_states: EnvironmentState, results: StepResult, game: GameConfig, done: Array, ordered: list[Array]) -> ResetRows | None:
    first = jax.tree.map(lambda leaf: leaf[0], environment_states)
    start = episode_start(first, game)
    boundary = [getattr(start, name) for name in _ROWS]
    if _traced(boundary):
        return None
    return ResetRows(
        done=done,
        boundary=boundary,
        rows=[getattr(results.next_state, name) for name in _ROWS],
        ordered=ordered,
    )


def with_carry_rows(request: ResetRows, carry_rows: tuple[list[Array], list[Array]]) -> ResetRows | None:
    boundary, rows = carry_rows
    if len(request.rows) + len(rows) > _MAX_RESET_LEAVES:
        return None
    return dataclasses.replace(
        request, boundary=[*request.boundary, *boundary], rows=[*request.rows, *rows]
    )


def reset_groups(requests: list[ResetRows]) -> list[list[Array]]:
    operands: list[Array] = []
    results: list[jax.ShapeDtypeStruct] = []
    aliases: dict[int, int] = {}
    attributes: dict[str, int | str] = {
        "build_id": kernels.build_id(),
        "groups": len(requests),
    }
    spans = []
    for group, request in enumerate(requests):
        _, (packed,) = _reset_operands(request.boundary)
        operands.extend([request.done, packed[None]])
        aliases.update(
            {
                len(operands) + index: len(results) + index
                for index in range(len(request.rows))
            }
        )
        operands.extend(request.rows)
        spans.append(slice(len(results), len(results) + len(request.rows)))
        results.extend(
            jax.ShapeDtypeStruct(row.shape, row.dtype) for row in request.rows
        )
        attributes[f"leaves_{group}"] = len(request.rows)
    for request in requests:
        operands.extend(jax.tree.leaves(request.ordered))
    written = jax.ffi.ffi_call(
        _PACKED_GROUPS_RESET_TARGET,
        results,
        input_output_aliases=aliases,
        vmap_method="sequential",
    )(*operands, **attributes)
    return [list(written[span]) for span in spans]


_TAIL_SCALARS = (
    "time",
    "player_resources",
    "next_birth",
    "next_pending_order",
    "alternating_conflict_count",
    "game_over",
    "winner",
)

_MAX_TAIL_CARRIES = 17


def tail_carry[Carry](init: Callable[[GameConfig], Carry], game: GameConfig, carry: Carry) -> tuple[list[Array], list[Array], Any] | None:
    with jax.ensure_compile_time_eval():
        constant = init(game)
    boundary, tree = jax.tree.flatten(constant)
    plain = tree.flatten_up_to(carry)
    if len(boundary) > _MAX_TAIL_CARRIES or _traced(boundary):
        return None
    for reset, leaf in zip(boundary, plain, strict=True):
        if jnp.shape(reset) != leaf.shape[1:] or jnp.asarray(reset).dtype != leaf.dtype:
            return None
    return boundary, plain, tree


def tail_reset_row(reset: State, boundary: list[Array]) -> np.ndarray | None:
    rows = [getattr(reset, name) for name in _ROWS]
    scalars = [getattr(reset, name) for name in _TAIL_SCALARS]
    scalars.append(reset.telemetry.spawn_overflow)
    if _traced([*rows, *boundary, *scalars]):
        return None
    block = np.concatenate(
        [np.asarray(leaf).astype(np.int32).reshape(-1) for leaf in scalars]
    )
    return np.concatenate(
        [
            *(_aligned_bytes(row) for row in rows),
            *(_aligned_bytes(np.asarray(leaf)) for leaf in boundary),
            _aligned_bytes(block),
        ]
    )


def _aligned_bytes(row: Array) -> np.ndarray:
    data = np.asarray(row).reshape(-1).view(np.uint8)
    return np.pad(data, (0, -data.size % _PACKED_ROW_ALIGNMENT))


def refuse_autoreset(where: str, autoreset: str, final_observation: bool) -> None:
    if autoreset not in _AUTORESETS:
        raise ModelError(
            f"{where} refuses autoreset={autoreset!r}: the accepted modes are "
            f"{list(_AUTORESETS)}, because the mode selects the compiled programs"
        )
    if autoreset == "next_step" and final_observation:
        raise ModelError(
            f"{where} refuses autoreset='next_step' beside final_observation=True: "
            "a next-step auto-reset publishes the ending State's observation at the "
            "step that ends the episode and resets on the following step, so pass "
            "final_observation=False"
        )


def refuse_decided(where: str, game: GameConfig) -> None:
    if bool(core.reset(jax.random.key(0), game).game_over):
        raise ModelError(
            f"{where} refuses a configuration whose initial State is already "
            "decided: a public environment steps only a playable State"
        )
