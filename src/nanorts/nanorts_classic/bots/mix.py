from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic import core
from nanorts.nanorts_classic.adapters import lifecycle
from nanorts.nanorts_classic.bots import whole_act
from nanorts.nanorts_classic.bots.seat import SeatEnv
from nanorts.nanorts_classic.core import legality
from nanorts.nanorts_classic.model import Commands, ModelError


@dataclasses.dataclass(frozen=True)
class Group:
    environment: Any
    lanes: int


class GroupMix:
    def __init__(self, groups: Sequence[Group]) -> None:
        self.groups = tuple(groups)
        if not self.groups:
            raise ModelError("GroupMix refuses an empty group list")
        for index, group in enumerate(self.groups):
            if not isinstance(group.lanes, int) or group.lanes < 1:
                raise ModelError(
                    f"GroupMix refuses group {index}: lanes={group.lanes!r} is "
                    "not a positive int"
                )
        _refuse_unlike_action_spaces(self.groups)
        _refuse_unlike_autoreset_modes(self.groups)

    @property
    def lanes(self) -> int:
        return sum(group.lanes for group in self.groups)

    @property
    def rows(self) -> int:
        return sum(_rows_of(group) for group in self.groups)

    def slices(self) -> tuple[slice, ...]:
        return tuple(_bounds(self._row_counts()))

    @functools.partial(jax.jit, static_argnums=(0,))
    def reset(self, roots: Array) -> tuple[Any, tuple[Any, ...]]:
        observations, states = zip(
            *(
                _reset_group(group, lane_roots)
                for group, lane_roots in zip(
                    self.groups, _split(roots, self._lane_counts()), strict=True
                )
            ),
            strict=True,
        )
        return _joined_rows(observations), tuple(states)

    @functools.partial(jax.jit, static_argnums=(0,))
    def step(self, key: Array, states: tuple[Any, ...], actions: Array) -> tuple[Any, tuple[Any, ...], Array, Array, dict[str, Any]]:
        observations, next_states, rewards, dones, infos = zip(
            *_stepped_groups(
                self.groups, key, states, _split(actions, self._row_counts())
            ),
            strict=True,
        )
        return (
            _joined_rows(observations),
            tuple(next_states),
            _joined_rows(rewards),
            _joined_rows(dones),
            _joined_rows(infos),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, states: tuple[Any, ...]) -> Array:
        masks = _masks_together(self.groups, states)
        return _joined_rows(
            [
                masks[index] if index in masks else _mask_group(group, state)
                for index, (group, state) in enumerate(
                    zip(self.groups, states, strict=True)
                )
            ]
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def get_slot_cells(self, states: tuple[Any, ...]) -> Array:
        return _joined_rows(
            [
                _slot_cells_group(group, state)
                for group, state in zip(self.groups, states, strict=True)
            ]
        )

    def _lane_counts(self) -> list[int]:
        return [group.lanes for group in self.groups]

    def _row_counts(self) -> list[int]:
        return [_rows_of(group) for group in self.groups]


def _reset_group(group: Group, roots: Array) -> tuple[Any, Any]:
    observation, state = jax.vmap(group.environment.reset)(roots)
    return _agent_major(observation, group), state


def _stepped_groups(groups: tuple[Group, ...], key: Array, states: tuple[Any, ...], rows: list[Array]) -> list[tuple[Any, Any, Array, Array, dict[str, Any]]]:
    stepped: dict[int, tuple[Any, Any, Array, Array, dict[str, Any]]] = {}
    for members in _shared_launches(groups):
        stepped.update(
            zip(
                members,
                _step_in_one_launch(
                    [groups[index] for index in members],
                    [states[index] for index in members],
                    [rows[index] for index in members],
                ),
                strict=True,
            )
        )
    return [
        stepped[index]
        if index in stepped
        else _step_group(group, key, state, group_rows)
        for index, (group, state, group_rows) in enumerate(
            zip(groups, states, rows, strict=True)
        )
    ]


def _shared_launches(groups: tuple[Group, ...]) -> list[list[int]]:
    by_bucket: dict[Any, list[int]] = {}
    for index, group in enumerate(groups):
        if _splits_step(group):
            by_bucket.setdefault(group.environment.game.bucket, []).append(index)
    return [
        members
        for members in by_bucket.values()
        if core.steps_together([groups[index].environment.game for index in members])
    ]


def _splits_step(group: Group) -> bool:
    environment = group.environment
    return callable(getattr(environment, "step_request", None)) and callable(
        getattr(environment, "step_response", None)
    )


def _step_in_one_launch(groups: list[Group], states: list[Any], rows: list[Array]) -> list[tuple[Any, Any, Array, Array, dict[str, Any]]]:
    acted = _acted_together(groups, states)
    requests = [
        _step_request(group, state, _actions(group, group_rows), acted.get(index))
        for index, (group, state, group_rows) in enumerate(
            zip(groups, states, rows, strict=True)
        )
    ]
    if all(
        callable(getattr(group.environment, "_tail_request", None)) for group in groups
    ):
        return kernels.dispatch(
            states,
            requests,
            kernel=functools.partial(_stepped_with_tails, groups),
            program=functools.partial(_stepped_apart, groups),
        )
    return _stepped_apart(groups, states, requests)


def _stepped_with_tails(groups: list[Group], states: list[Any], requests: list[tuple[tuple[Array, Any, Commands], Any]]) -> list[tuple[Any, Any, Array, Array, dict[str, Any]]]:
    tails = [
        group.environment._tail_request(state, carry)
        for group, state, (_, carry) in zip(groups, states, requests, strict=True)
    ]
    if any(tail is None for tail in tails) or len({tail.target for tail in tails}) != 1:
        return _stepped_apart(groups, states, requests)
    stepped = core.step_groups_through(
        tails[0].target,
        [
            (*request, group.environment.game)
            for group, (request, _) in zip(groups, requests, strict=True)
        ],
        [tail.spec() for tail in tails],
    )
    if stepped is None:
        return _stepped_apart(groups, states, requests)
    return [
        _agent_rows(
            group, group.environment._tail_response(state, carry, outputs, tail)
        )
        for group, state, (_, carry), outputs, tail in zip(
            groups, states, requests, stepped, tails, strict=True
        )
    ]


def _stepped_apart(groups: list[Group], states: list[Any], requests: list[tuple[tuple[Array, Any, Commands], Any]]) -> list[tuple[Any, Any, Array, Array, dict[str, Any]]]:
    results = core.step_groups(
        [
            (*request, group.environment.game)
            for group, (request, _) in zip(groups, requests, strict=True)
        ]
    )
    carries = [carry for _, carry in requests]
    responses = _responses_together(groups, states, carries, results)
    return [
        responses[index]
        if index in responses
        else _agent_rows(
            group, jax.vmap(group.environment.step_response)(state, carry, result)
        )
        for index, (group, state, carry, result) in enumerate(
            zip(groups, states, carries, results, strict=True)
        )
    ]


def _responses_together(groups: list[Group], states: list[Any], carries: list[Any], results: list[Any]) -> dict[int, tuple[Any, Any, Array, Array, dict[str, Any]]]:
    members = [
        index
        for index, group in enumerate(groups)
        if callable(getattr(group.environment, "_reset_request", None))
    ]
    if len(members) < 2:
        return {}
    environments = [groups[index].environment for index in members]
    responded = kernels.dispatch(
        [states[index] for index in members],
        [carries[index] for index in members],
        [results[index] for index in members],
        kernel=functools.partial(_responded_in_groups, environments),
        program=functools.partial(_responded_apart, environments),
    )
    return {
        index: _agent_rows(groups[index], response)
        for index, response in zip(members, responded, strict=True)
    }


def _responded_apart(environments: list[Any], states: list[Any], carries: list[Any], results: list[Any]) -> list[Any]:
    return [
        jax.vmap(environment.step_response)(state, carry, result)
        for environment, state, carry, result in zip(
            environments, states, carries, results, strict=True
        )
    ]


def _responded_in_groups(environments: list[Any], states: list[Any], carries: list[Any], results: list[Any]) -> list[Any]:
    requests = [
        environment._reset_request(state, carry, result)
        for environment, state, carry, result in zip(
            environments, states, carries, results, strict=True
        )
    ]
    joined = [index for index, request in enumerate(requests) if request is not None]
    if len(joined) < 2:
        return _responded_apart(environments, states, carries, results)
    written = dict(
        zip(
            joined,
            lifecycle.reset_groups([requests[index][0] for index in joined]),
            strict=True,
        )
    )
    return [
        environment._step_response_with(
            state, carry, result, written[index], requests[index][1]
        )
        if index in written
        else jax.vmap(environment.step_response)(state, carry, result)
        for index, (environment, state, carry, result) in enumerate(
            zip(environments, states, carries, results, strict=True)
        )
    ]


def _acted_together(groups: list[Group], states: list[Any]) -> dict[int, tuple[Any, Commands]]:
    actings = {
        index: acting
        for index, (group, state) in enumerate(zip(groups, states, strict=True))
        if isinstance(group.environment, SeatEnv)
        and (acting := group.environment._acting(state)) is not None
    }
    targets = [acting.grouping.target for acting in actings.values()]
    shared = [
        index
        for index, acting in actings.items()
        if targets.count(acting.grouping.target) > 1
    ]
    if not shared:
        return {}
    acted = whole_act.act_together([actings[index] for index in shared])
    return dict(zip(shared, acted, strict=True))


def _step_request(group: Group, state: Any, actions: dict[str, Array], acted: tuple[Any, Commands] | None) -> tuple[tuple[Array, Any, Commands], Any]:
    if acted is None:
        return jax.vmap(group.environment.step_request)(state, actions)
    return jax.vmap(group.environment._step_request_acted)(state, actions, *acted)


def _step_group(group: Group, key: Array, state: Any, rows: Array) -> tuple[Any, Any, Array, Array, dict[str, Any]]:
    return _agent_rows(
        group,
        jax.vmap(group.environment.step, in_axes=(None, 0, 0))(
            key, state, _actions(group, rows)
        ),
    )


def _actions(group: Group, rows: Array) -> dict[str, Array]:
    agents = group.environment.agents
    return dict(zip(agents, jnp.split(rows, len(agents)), strict=True))


def _agent_rows(group: Group, stepped: tuple[Any, Any, Any, Any, dict[str, Any]]) -> tuple[Any, Any, Array, Array, dict[str, Any]]:
    agents = group.environment.agents
    observation, following, rewards, dones, infos = stepped
    return (
        _agent_major(observation, group),
        following,
        _agent_major(rewards, group),
        _agent_major({agent: dones[agent] for agent in agents}, group),
        _info_rows(infos, group),
    )


def _mask_group(group: Group, state: Any) -> Array:
    return _agent_major(jax.vmap(group.environment.get_avail_actions)(state), group)


def _masks_together(groups: tuple[Group, ...], states: tuple[Any, ...]) -> dict[int, Array]:
    requests: dict[int, Any] = {}
    for index, (group, state) in enumerate(zip(groups, states, strict=True)):
        request = getattr(group.environment, "_legality_request", None)
        core_state = request(state) if callable(request) else None
        if core_state is not None:
            requests[index] = core_state
    by_bucket: dict[Any, list[int]] = {}
    for index in requests:
        by_bucket.setdefault(groups[index].environment.game.bucket, []).append(index)
    masks: dict[int, Array] = {}
    for members in by_bucket.values():
        games = [groups[index].environment.game for index in members]
        if not legality.words_together(games):
            continue
        grids = legality.legal_words_groups(
            [
                (requests[index], game)
                for index, game in zip(members, games, strict=True)
            ]
        )
        for index, grid in zip(members, grids, strict=True):
            masks[index] = _agent_major(
                groups[index].environment._masks_from(states[index], grid),
                groups[index],
            )
    return masks


def _slot_cells_group(group: Group, state: Any) -> Array:
    return _agent_major(jax.vmap(group.environment.get_slot_cells)(state), group)


def _rows_of(group: Group) -> int:
    return group.lanes * len(group.environment.agents)


def _bounds(sizes: list[int]) -> list[slice]:
    stops = [sum(sizes[: index + 1]) for index in range(len(sizes))]
    return [slice(stop - size, stop) for stop, size in zip(stops, sizes, strict=True)]


def _split(batch: Any, sizes: list[int]) -> list[Any]:
    return [_window(batch, bound) for bound in _bounds(sizes)]


def _window(batch: Any, bound: slice) -> Any:
    return jax.tree.map(lambda leaf: leaf[bound], batch)


def _joined_rows(parts: Sequence[Any]) -> Any:
    _refuse_unlike_rows(parts)
    return _concatenated(list(parts))


def _concatenated(parts: list[Any]) -> Any:
    return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), *parts)


def _agent_major(per_agent: dict[str, Any], group: Group) -> Any:
    return _concatenated([per_agent[agent] for agent in group.environment.agents])


def _info_rows(infos: dict[str, Any], group: Group) -> dict[str, Any]:
    agents = group.environment.agents
    return {
        name: (
            _agent_major(value, group)
            if isinstance(value, dict) and list(value) == list(agents)
            else _concatenated([value] * len(agents))
        )
        for name, value in infos.items()
    }


def _signature(tree: Any) -> tuple[Any, ...]:
    leaves, structure = jax.tree.flatten(tree)
    return (
        structure,
        tuple((leaf.shape[1:], leaf.dtype) for leaf in leaves),
    )


def _refuse_unlike_action_spaces(groups: tuple[Group, ...]) -> None:
    signatures = [_action_signature(group) for group in groups]
    for index, signature in enumerate(signatures[1:], start=1):
        if signature != signatures[0]:
            raise ModelError(
                f"GroupMix refuses group {index}: its action space's shape and "
                f"dtype {signature} are not group 0's {signatures[0]} - the "
                "groups' environments must publish equal action spaces"
            )


def _action_signature(group: Group) -> tuple[tuple[int, ...], Any]:
    environment = group.environment
    space = environment.action_space(environment.agents[0])
    return tuple(space.shape), jnp.dtype(space.dtype)


def _refuse_unlike_autoreset_modes(groups: tuple[Group, ...]) -> None:
    modes = [_autoreset_mode(group) for group in groups]
    for index, mode in enumerate(modes[1:], start=1):
        if mode != modes[0]:
            raise ModelError(
                f"GroupMix refuses group {index}: its auto-reset mode {mode!r} "
                f"is not group 0's {modes[0]!r} - the groups' rows must follow "
                "one step contract"
            )


def _autoreset_mode(group: Group) -> str:
    return getattr(getattr(group.environment, "layout", None), "autoreset", "same_step")


def _refuse_unlike_rows(parts: Sequence[Any]) -> None:
    signatures = [_signature(part) for part in parts]
    for index, signature in enumerate(signatures[1:], start=1):
        if signature != signatures[0]:
            raise ModelError(
                f"GroupMix refuses group {index}: its rows are not group 0's - "
                "the groups' environments must publish equal observation and "
                "action spaces and equal infos, so equal final_observation and "
                "reward_components flags"
            )
