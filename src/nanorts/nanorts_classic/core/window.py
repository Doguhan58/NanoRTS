from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from nanorts.nanorts_classic.core import board, completion, kinds, residue
from nanorts.nanorts_classic.model import (
    KIND_ABSENT,
    PER_SLOT,
    PLAYER_COUNT,
    BucketSpec,
    Commands,
    GameConfig,
    LeafField,
    State,
    StepEvents,
    StepResult,
    empty,
    model_fields,
)

Step = Callable[[Array, State, Commands, GameConfig], StepResult]

RowsBelow = Callable[[int, State, GameConfig], Array]

_RUNGS: Final[tuple[int, ...]] = (32, 64, 128, 256)

_CAPACITY_IN_NARROWEST_ROW_RUNGS: Final = 5


def _per_slot_fields(owner: type[Any]) -> tuple[str, ...]:
    return tuple(
        field.name
        for field in model_fields(owner)
        if isinstance(field, LeafField) and field.spec.shape is PER_SLOT
    )


_STATE_SLOT_FIELDS: Final = _per_slot_fields(State)

_EVENT_SLOT_FIELDS: Final = _per_slot_fields(StepEvents)

_SLOT_VALUED_EVENTS: Final = frozenset(
    {
        "hit_target_slot",
        "death_slot",
        "harvest_target_slot",
        "return_target_slot",
        "spawn_slot",
    }
)


def step(full_step: Step, key: Array, state: State, commands: Commands, game: GameConfig) -> StepResult:
    rungs = _ladder(game.bucket)
    if len(rungs) == 1:
        return full_step(key, state, commands, game)
    index = _rung_index(_required_extent(state, commands, game), rungs)
    branches = [
        *(functools.partial(_on_rung, full_step, rung) for rung in rungs[:-1]),
        full_step,
    ]
    return residue.batch_switch(index, branches, key, state, commands, game)


def narrows_rows(bucket: BucketSpec) -> bool:
    return _RUNGS[0] * _CAPACITY_IN_NARROWEST_ROW_RUNGS <= bucket.per_player_capacity


def on_live_slots(rows_below: RowsBelow, state: State, game: GameConfig) -> Array:
    capacity = game.bucket.per_player_capacity
    rungs = _ladder(game.bucket)
    extents = _live_extents(_owned(state.active, game.bucket))
    index = _rung_index(jnp.max(extents), rungs)
    branches = [
        *(functools.partial(_rows_on_rung, rows_below, rung) for rung in rungs[:-1]),
        functools.partial(rows_below, capacity),
    ]
    return residue.batch_switch(index, branches, state, game)


def _ladder(bucket: BucketSpec) -> tuple[int, ...]:
    capacity = bucket.per_player_capacity
    return (*(rung for rung in _RUNGS if 10 * rung < 7 * capacity), capacity)


def _rung_index(extent: Array, rungs: tuple[int, ...]) -> Array:
    narrower = np.asarray(rungs[:-1], np.int32)
    return jnp.sum((extent > narrower).astype(jnp.int32))


def _owned(field: Array, bucket: BucketSpec) -> Array:
    return field[bucket.neutral_capacity :].reshape(
        PLAYER_COUNT, bucket.per_player_capacity
    )


def _live_extents(active: Array) -> Array:
    ends = jnp.arange(1, active.shape[1] + 1, dtype=jnp.int32)
    return jnp.max(jnp.where(active, ends, 0), axis=1)


def _required_extent(state: State, commands: Commands, game: GameConfig) -> Array:
    bucket = game.bucket
    capacity = bucket.per_player_capacity
    active = _owned(state.active, bucket)
    issued = active & (commands.kind != KIND_ABSENT)
    top = _live_extents(active)
    spawning = _creates_unit(_owned(state.pending_kind, bucket)) | (
        issued & _creates_unit(commands.kind)
    )
    neutral_spawning = _creates_unit(state.pending_kind[: bucket.neutral_capacity])
    live_and_spawns = (
        jnp.sum(active.astype(jnp.int32), axis=1)
        + jnp.sum(spawning.astype(jnp.int32), axis=1)
        + jnp.sum(neutral_spawning.astype(jnp.int32))
    )
    rank = jnp.max(
        jnp.where(issued, jnp.minimum(commands.request_order, capacity) + 1, 0), axis=1
    )
    return jnp.max(jnp.maximum(jnp.maximum(top, live_and_spawns), rank))


def _creates_unit(kind: Array) -> Array:
    codes = [
        action_kind.code for action_kind in kinds.KINDS if action_kind.creates_unit
    ]
    if not codes:
        return jnp.zeros_like(kind, dtype=jnp.bool_)
    return functools.reduce(operator.or_, [kind == code for code in codes])


def _on_rung(full_step: Step, rung: int, key: Array, state: State, commands: Commands, game: GameConfig) -> StepResult:
    bucket = game.bucket
    window = _window(bucket, rung)
    keeps_full_board = completion.reads_occupants_from_cells(window)
    rung_game = dataclasses.replace(
        game,
        bucket=window
        if keeps_full_board
        else dataclasses.replace(bucket, per_player_capacity=rung),
    )
    result = full_step(
        key,
        _narrowed_state(state, bucket, window, keeps_full_board),
        jax.tree.map(lambda leaf: leaf[:, :rung], commands),
        rung_game,
    )
    return dataclasses.replace(
        result,
        next_state=_widened_state(
            result.next_state, state, bucket, window, keeps_full_board
        ),
        events=_widened_events(result.events, bucket, window),
    )


def _rows_on_rung(rows_below: RowsBelow, rung: int, state: State, game: GameConfig) -> Array:
    rows = rows_below(rung, state, game)
    past_window = game.bucket.per_player_capacity - rung
    return jnp.pad(rows, [(0, 0), (0, past_window), *[(0, 0)] * (rows.ndim - 2)])


def _window(bucket: BucketSpec, rung: int) -> board.WindowBucket:
    fields = {
        field.name: getattr(bucket, field.name)
        for field in dataclasses.fields(BucketSpec)
    }
    return board.WindowBucket(
        **(fields | {"per_player_capacity": rung}),
        full_per_player_capacity=bucket.per_player_capacity,
    )


def _narrowed_state(state: State, bucket: BucketSpec, window: board.WindowBucket, keeps_full_board: bool) -> State:
    rung = window.per_player_capacity
    player_1 = bucket.player_slot_start(1)
    narrowed: dict[str, Any] = {}
    for name in _STATE_SLOT_FIELDS:
        leaf = getattr(state, name)
        narrowed[name] = jnp.concatenate(
            [leaf[: bucket.neutral_capacity + rung], leaf[player_1 : player_1 + rung]]
        )
    if not keeps_full_board:
        narrowed["entity_at"] = board.slot_of_occupant(state.entity_at, window)
    return dataclasses.replace(state, **narrowed)


def _widened_state(narrow: State, full: State, bucket: BucketSpec, window: board.WindowBucket, keeps_full_board: bool) -> State:
    widened: dict[str, Any] = {
        name: _widened(getattr(narrow, name), getattr(full, name), bucket, window)
        for name in _STATE_SLOT_FIELDS
    }
    if not keeps_full_board:
        widened["entity_at"] = board.occupant_of_slot(narrow.entity_at, window)
    return dataclasses.replace(narrow, **widened)


def _widened_events(narrow: StepEvents, bucket: BucketSpec, window: board.WindowBucket) -> StepEvents:
    canonical = empty(StepEvents, bucket)
    widened: dict[str, Any] = {}
    for name in _EVENT_SLOT_FIELDS:
        value = getattr(narrow, name)
        if name in _SLOT_VALUED_EVENTS:
            value = board.occupant_of_slot(value, window)
        widened[name] = _widened(value, getattr(canonical, name), bucket, window)
    return dataclasses.replace(narrow, **widened)


def _widened(narrow: Array, full: Array, bucket: BucketSpec, window: board.WindowBucket) -> Array:
    split = window.player_slot_start(1)
    widened = lax.dynamic_update_slice_in_dim(full, narrow[:split], 0, axis=0)
    return lax.dynamic_update_slice_in_dim(
        widened, narrow[split:], bucket.player_slot_start(1), axis=0
    )
