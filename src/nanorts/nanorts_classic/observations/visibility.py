from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from nanorts import kernels
from nanorts.nanorts_classic.model import (
    ABSENT,
    FIELD,
    PER_SLOT,
    PLAYER_COUNT,
    BoardView,
    BucketSpec,
    GameConfig,
    LeafField,
    State,
    UnitType,
    board_view,
    empty,
    host_arrays,
    leaf,
    model_fields,
)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Visibility:
    visible_cells: Array = leaf(FIELD, jnp.bool_, fill=False)


def visibility(game: GameConfig, state: State, *, observer: int) -> Visibility:
    if game.bucket.cell_count > _KERNEL_CELLS:
        block = _block(game.bucket, observer)
        return Visibility(visible_cells=_cells_by_size(game, state, block))
    return Visibility(visible_cells=_dispatch(game, state, observer, _stages))


def visible_cells(game: GameConfig, state: State, *, observer: int) -> Array:
    if not _stamps_words(game.bucket):
        return visibility(game, state, observer=observer).visible_cells
    return _dispatch(game, state, observer, _word_cell_stages)


def _slot_is_seen(game: GameConfig, state: State, observer: int) -> Array:
    if not _stamps_words(game.bucket):
        seen = visibility(game, state, observer=observer).visible_cells
        return _seen_at_slots(game.bucket, state, seen)
    return _dispatch(game, state, observer, _word_slot_stages)


_Stage = Callable[[GameConfig, State], Array]


def _dispatch(game: GameConfig, state: State, observer: int, stages: Callable[[int, int], tuple[_Stage, _Stage]]) -> Array:
    block = _block(game.bucket, observer)
    kernel, program = stages(block.start, block.stop)
    return kernels.dispatch(game, state, kernel=kernel, program=program)


@functools.cache
def _stages(first: int, stop: int) -> tuple[_Stage, _Stage]:
    block = slice(first, stop)

    def kernel(game: GameConfig, state: State) -> Array:
        return _cells_by_stamp(game, state, block)

    def program(game: GameConfig, state: State) -> Array:
        return _cells_by_size(game, state, block)

    return kernel, program


_CELLS_PER_WORD = 32

_MIN_WORD_CELLS = 64 * 64


def _stamps_words(bucket: BucketSpec) -> bool:
    cells = bucket.cell_count
    return _MIN_WORD_CELLS <= cells <= _KERNEL_CELLS and cells % _CELLS_PER_WORD == 0


@functools.cache
def _word_cell_stages(first: int, stop: int) -> tuple[_Stage, _Stage]:
    block = slice(first, stop)

    def kernel(game: GameConfig, state: State) -> Array:
        words = _words_by_stamp(game, state, block)
        bits = words[:, None] >> jnp.arange(_CELLS_PER_WORD, dtype=jnp.uint32)
        return ((bits & 1) != 0).reshape(game.bucket.height, game.bucket.width)

    def program(game: GameConfig, state: State) -> Array:
        return _cells_by_size(game, state, block)

    return kernel, program


@functools.cache
def _word_slot_stages(first: int, stop: int) -> tuple[_Stage, _Stage]:
    block = slice(first, stop)

    def kernel(game: GameConfig, state: State) -> Array:
        words = _words_by_stamp(game, state, block)
        cell = jnp.clip(state.cell, 0, game.bucket.cell_count - 1)
        bit = (cell % _CELLS_PER_WORD).astype(jnp.uint32)
        return ((words[cell // _CELLS_PER_WORD] >> bit) & 1) != 0

    def program(game: GameConfig, state: State) -> Array:
        return _seen_at_slots(game.bucket, state, _cells_by_size(game, state, block))

    return kernel, program


def _seen_at_slots(bucket: BucketSpec, state: State, seen: Array) -> Array:
    return seen.reshape(-1)[jnp.clip(state.cell, 0, bucket.cell_count - 1)]


_ROWS_CELL_SLOTS = 1 << 15


def _cells_by_size(game: GameConfig, state: State, block: slice) -> Array:
    bucket = game.bucket
    if bucket.cell_count * bucket.per_player_capacity >= _ROWS_CELL_SLOTS:
        return _cells_by_rows(game, state, block)
    return _cells_by_test(game, state, block)


def _cells_by_test(game: GameConfig, state: State, block: slice) -> Array:
    bucket = game.bucket
    active = state.active[block]
    cell = jnp.where(active, state.cell[block], 0)
    unit_type = jnp.where(active, state.unit_type[block], 0)
    radius = game.unit_sight_radius[unit_type]
    dx = (
        jnp.arange(bucket.width, dtype=jnp.int32)[None, :, None]
        - (cell % bucket.width)[None, None, :]
    )
    dy = (
        jnp.arange(bucket.height, dtype=jnp.int32)[:, None, None]
        - (cell // bucket.width)[None, None, :]
    )
    inside = (dx * dx + dy * dy) <= (radius * radius)[None, None, :]
    return jnp.any(inside & active[None, None, :], axis=2)


def _cells_by_rows(game: GameConfig, state: State, block: slice) -> Array:
    bucket = game.bucket
    row_offsets, half_widths = _sight_rows(game.unit_types, bucket.width + bucket.height)
    active = state.active[block]
    cell = jnp.where(active, state.cell[block], 0)
    unit_type = jnp.where(active, state.unit_type[block], 0)
    half_width = jnp.asarray(half_widths)[unit_type]
    x = (cell % bucket.width)[:, None]
    row = (cell // bucket.width)[:, None] + row_offsets[None, :]
    spanned = active[:, None] & (half_width >= 0) & (row >= 0) & (row < bucket.height)
    stride = bucket.width + 1
    padded_cells = bucket.height * stride
    first = row * stride + jnp.maximum(x - half_width, 0)
    last = row * stride + jnp.minimum(x + half_width, bucket.width - 1)
    edges = (
        jnp.zeros(padded_cells, jnp.int32)
        .at[jnp.where(spanned, first, padded_cells).reshape(-1)]
        .add(1, mode="drop")
        .at[jnp.where(spanned, last + 1, padded_cells).reshape(-1)]
        .add(-1, mode="drop")
    )
    coverage = jnp.cumsum(edges.reshape(bucket.height, stride), axis=1)
    return coverage[:, : bucket.width] > 0


@functools.cache
def _sight_rows(table: tuple[UnitType, ...], bound: int) -> tuple[np.ndarray, np.ndarray]:
    radius = [min(abs(r), bound) for r in host_arrays(table)["unit_sight_radius"].tolist()]
    reach = max(radius)
    offsets = range(-reach, reach + 1)
    half_widths = [
        [math.isqrt(r * r - dy * dy) if dy * dy <= r * r else -1 for dy in offsets]
        for r in radius
    ]
    tables = np.asarray(offsets, np.int32), np.asarray(half_widths, np.int32)
    for array in tables:
        array.flags.writeable = False
    return tables


_VISIBILITY_TARGET = "nanorts_classic_visible_cells"

_WORDS_TARGET = "nanorts_classic_visible_words"

_KERNEL_CELLS = 48 * 1024


def _cells_by_stamp(game: GameConfig, state: State, block: slice) -> Array:
    bucket = game.bucket
    return _stamp(
        game,
        state,
        block,
        _VISIBILITY_TARGET,
        jax.ShapeDtypeStruct((bucket.height, bucket.width), jnp.bool_),
    )


def _words_by_stamp(game: GameConfig, state: State, block: slice) -> Array:
    bucket = game.bucket
    return _stamp(
        game,
        state,
        block,
        _WORDS_TARGET,
        jax.ShapeDtypeStruct((bucket.cell_count // _CELLS_PER_WORD,), jnp.uint32),
    )


def _stamp(game: GameConfig, state: State, block: slice, target: str, result: jax.ShapeDtypeStruct) -> Array:
    bucket = game.bucket
    (stamped,) = kernels.call(
        target,
        [
            state.birth,
            state.unit_type,
            state.cell,
            jnp.asarray(game.unit_sight_radius, jnp.int32),
        ],
        [result],
        attributes={
            "first": block.start,
            "count": block.stop - block.start,
            "width": bucket.width,
            "height": bucket.height,
        },
    )
    return stamped


def project(game: GameConfig, state: State, *, observer: int) -> State:
    cell_is_seen = _slot_is_seen(game, state, observer)
    kept = state.active & ((state.owner == observer) | cell_is_seen)
    canonical = empty(State, game.bucket)
    cleared: dict[str, Any] = {}
    for field in model_fields(State):
        if isinstance(field, LeafField) and field.spec.shape is PER_SLOT:
            cleared[field.name] = jnp.where(
                kept, getattr(state, field.name), getattr(canonical, field.name)
            )
    board = board_view(state, game)
    survived = board.present & kept[board.slot]
    return dataclasses.replace(
        state,
        entity_at=jnp.where(survived, state.entity_at, ABSENT),
        **cleared,
    )


def visible_board(game: GameConfig, state: State, *, observer: int) -> BoardView:
    board = board_view(state, game)
    seen = visible_cells(game, state, observer=observer)
    shown = board.present & ((board.owner == observer) | seen)
    concealed = empty(BoardView, game.bucket)
    return jax.tree.map(
        lambda fact, fill: jnp.where(shown, fact, fill), board, concealed
    )


def observer_index(observer: object) -> int:
    if (
        not isinstance(observer, int)
        or isinstance(observer, bool)
        or observer not in range(PLAYER_COUNT)
    ):
        raise ValueError(
            f"observer is {observer!r}, expected one of {list(range(PLAYER_COUNT))}"
        )
    return observer


def _block(bucket: BucketSpec, observer: int) -> slice:
    slots = bucket.player_slots(observer_index(observer))
    return slice(slots.start, slots.stop)
