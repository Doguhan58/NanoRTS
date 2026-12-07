from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.custom_batching import custom_vmap

from nanorts import kernels
from nanorts.nanorts_classic.model import (
    ABSENT,
    DIRECTION_DOWN,
    DIRECTION_LEFT,
    DIRECTION_OFFSETS,
    DIRECTION_RIGHT,
    DIRECTION_UP,
    KIND_MOVE,
    KIND_PRODUCE,
    BucketSpec,
    GameConfig,
    ModelError,
    State,
)

_KEY_LIMIT: Final[int] = int(jnp.iinfo(jnp.int32).max) - 2
_LINK_BITS: Final[int] = 0xFFFF
_END: Final[int] = _LINK_BITS
_FIRST_STEP_SHIFT: Final[int] = _LINK_BITS.bit_length()
_FIRST_STEP_MASK: Final[int] = len(DIRECTION_OFFSETS) - 1
_SEEN: Final[int] = (_FIRST_STEP_MASK + 1) << _FIRST_STEP_SHIFT
_STEP_X: Final[tuple[int, ...]] = tuple(dx for dx, _ in DIRECTION_OFFSETS)
_STEP_Y: Final[tuple[int, ...]] = tuple(dy for _, dy in DIRECTION_OFFSETS)


class Path(NamedTuple):
    found: Array
    step: Array
    distance: Array
    pops: Array


class _Query(NamedTuple):
    free: Array
    start: Array
    target_x: Array
    target_y: Array
    squared_range: Array


class _Progress(NamedTuple):
    current: Array
    following: Array
    level: Array
    goal: Array
    goal_level: Array
    searching: Array
    pops: Array


class _Search(NamedTuple):
    nodes: Array
    progress: _Progress


def free_cells(state: State, game: GameConfig) -> Array:
    bucket = game.bucket
    cells = bucket.cell_count
    occupied = state.entity_at.reshape(cells) != ABSENT
    kind = state.pending_kind.astype(jnp.int32)
    claims = state.active & ((kind == KIND_MOVE) | (kind == KIND_PRODUCE))
    claimed = _neighbour(
        state.cell.astype(jnp.int32), state.pending_direction.astype(jnp.int32), bucket
    )
    claimed_cells = (
        jnp.zeros(cells, jnp.bool_)
        .at[jnp.where(claims, claimed, cells)]
        .set(True, mode="drop")
    )
    return ~(game.terrain.reshape(cells) | occupied | claimed_cells)


def search(free: Array, start: Array, target: Array, range_: Array, bucket: BucketSpec) -> Path:
    _check_key_width(bucket)
    if not fits_kernel(bucket):
        return _search_by_program(free, start, target, range_, bucket)
    kernel, program = _stages(bucket)
    return kernels.dispatch(free, start, target, range_, kernel=kernel, program=program)


def fits_kernel(bucket: BucketSpec) -> bool:
    return (
        bucket.width <= _MAX_SIDE
        and bucket.height <= _MAX_SIDE
        and _scratch_bytes(bucket.cell_count) <= _SHARED_BYTES
    )


_Stage = Callable[[Array, Array, Array, Array], Path]


@functools.cache
def _stages(bucket: BucketSpec) -> tuple[_Stage, _Stage]:
    def kernel(free: Array, start: Array, target: Array, range_: Array) -> Path:
        return _search_by_kernel(free, start, target, range_, bucket)

    def program(free: Array, start: Array, target: Array, range_: Array) -> Path:
        return _search_by_program(free, start, target, range_, bucket)

    return kernel, program


_SEARCH_TARGET = "nanorts_classic_astar_search"

_SHARED_BYTES = 48 * 1024

_ALIGNMENT = 16

_MAX_SIDE = 255


def _scratch_bytes(cells: int) -> int:
    return -(-2 * cells // _ALIGNMENT) * _ALIGNMENT + cells


def _search_by_kernel(free: Array, start: Array, target: Array, range_: Array, bucket: BucketSpec) -> Path:
    (answer,) = kernels.call(
        _SEARCH_TARGET,
        [
            jnp.asarray(free, jnp.bool_),
            jnp.asarray(start, jnp.int32),
            jnp.asarray(target, jnp.int32),
            jnp.asarray(range_, jnp.int32),
        ],
        [jax.ShapeDtypeStruct((4,), jnp.int32)],
        attributes={"width": bucket.width, "height": bucket.height},
    )
    return Path(
        found=answer[0] != 0, step=answer[1], distance=answer[2], pops=answer[3]
    )


def _search_by_program(free: Array, start: Array, target: Array, range_: Array, bucket: BucketSpec) -> Path:
    return lax.platform_dependent(
        jnp.asarray(free, jnp.bool_),
        jnp.asarray(start, jnp.int32),
        jnp.asarray(target, jnp.int32),
        jnp.asarray(range_, jnp.int32),
        cpu=_search_by_lanes(bucket),
        cuda=_search_by_lanes(bucket),
        default=functools.partial(_search_by_masked_writes, bucket=bucket),
    )


def _search_by_masked_writes(free: Array, start: Array, target: Array, range_: Array, bucket: BucketSpec) -> Path:
    query = _query(free, start, target, range_, bucket)
    ended = lax.while_loop(
        lambda searched: _still_searching(searched.progress, bucket),
        lambda searched: _pop(searched, query, bucket),
        _begin(query, bucket),
    )
    return _answer(ended, query, bucket, _named_step)


def _query(free: Array, start: Array, target: Array, range_: Array, bucket: BucketSpec) -> _Query:
    return _Query(
        free=free,
        start=start,
        target_x=target % bucket.width,
        target_y=target // bucket.width,
        squared_range=range_**2,
    )


@functools.cache
def _search_by_lanes(bucket: BucketSpec) -> _Stage:
    @custom_vmap
    def search_one(free: Array, start: Array, target: Array, range_: Array) -> Path:
        path = _search_lanes(
            free[None], start[None], target[None], range_[None], bucket
        )
        return jax.tree.map(lambda leaf: leaf[0], path)

    @search_one.def_vmap
    def search_batch(axis_size: int, in_batched: list[bool], *operands: Array) -> tuple[Path, Path]:
        path = _search_lane_batch(bucket)(*_broadcast(axis_size, in_batched, operands))
        return path, jax.tree.map(lambda _: True, path)

    return search_one


@functools.cache
def _search_lane_batch(bucket: BucketSpec) -> _Stage:
    @custom_vmap
    def search_lanes(free: Array, start: Array, target: Array, range_: Array) -> Path:
        return _search_lanes(free, start, target, range_, bucket)

    @search_lanes.def_vmap
    def search_flattened(axis_size: int, in_batched: list[bool], *operands: Array) -> tuple[Path, Path]:
        free, start, target, range_ = _broadcast(axis_size, in_batched, operands)
        path = search_lanes(
            free.reshape(start.size, bucket.cell_count),
            start.reshape(-1),
            target.reshape(-1),
            range_.reshape(-1),
        )
        path = jax.tree.map(lambda leaf: leaf.reshape(start.shape), path)
        return path, jax.tree.map(lambda _: True, path)

    return search_lanes


def _broadcast(axis_size: int, in_batched: list[bool], operands: tuple[Array, ...]) -> list[Array]:
    return [
        operand if batched else jnp.broadcast_to(operand, (axis_size, *operand.shape))
        for operand, batched in zip(operands, in_batched, strict=True)
    ]


def _search_lanes(free: Array, start: Array, target: Array, range_: Array, bucket: BucketSpec) -> Path:
    query = _query(free, start, target, range_, bucket)
    ended = lax.while_loop(
        lambda searched: jnp.any(_still_searching(searched.progress, bucket)),
        lambda searched: _pop_lanes(_pop_lanes(searched, query, bucket), query, bucket),
        _begin_lanes(query, bucket),
    )
    return _answer(ended, query, bucket, _named_steps)


def _check_key_width(bucket: BucketSpec) -> None:
    longest_f = bucket.cell_count + bucket.height + bucket.width
    if (longest_f + 1) * (bucket.cell_count + 1) >= _KEY_LIMIT:
        raise ModelError(
            f"a {bucket.height}x{bucket.width} board has more cells than an "
            "A* open-list key can order"
        )


def _neighbour(cell: Array, direction: Array, bucket: BucketSpec) -> Array:
    flat_steps = tuple(dy * bucket.width + dx for dx, dy in DIRECTION_OFFSETS)
    known = jnp.clip(direction, 0, len(DIRECTION_OFFSETS) - 1)
    return cell + jnp.asarray(flat_steps, jnp.int32)[known]


def _first_steps(width: int) -> tuple[int, ...]:
    read_back = (
        (width, DIRECTION_DOWN),
        (-1, DIRECTION_LEFT),
        (-width, DIRECTION_UP),
        (1, DIRECTION_RIGHT),
    )
    return tuple(
        next(step for offset, step in read_back if offset == dy * width + dx)
        for dx, dy in DIRECTION_OFFSETS
    )


def _distance_to_target(x: Array, y: Array, query: _Query) -> Array:
    return jnp.abs(x - query.target_x) + jnp.abs(y - query.target_y)


def _cell_distance_to_target(cell: Array, query: _Query, width: int) -> Array:
    return _distance_to_target(cell % width, cell // width, query)


def _first_step(node: Array) -> Array:
    return (node >> _FIRST_STEP_SHIFT) & _FIRST_STEP_MASK


def _still_searching(progress: _Progress, bucket: BucketSpec) -> Array:
    return progress.searching & (progress.pops < bucket.cell_count)


def _begin(query: _Query, bucket: BucketSpec) -> _Search:
    cells = bucket.cell_count
    on_board = (query.start >= 0) & (query.start < cells)
    return _Search(
        nodes=jnp.where(
            jnp.arange(cells, dtype=jnp.int32) == query.start, _END | _SEEN, _END
        ),
        progress=_Progress(
            current=jnp.where(on_board, query.start, _END),
            following=jnp.int32(_END),
            level=jnp.int32(0),
            goal=jnp.int32(ABSENT),
            goal_level=jnp.int32(0),
            searching=on_board,
            pops=jnp.int32(0),
        ),
    )


def _advance(progress: _Progress) -> _Progress:
    advances = progress.current == _END
    return progress._replace(
        current=jnp.where(advances, progress.following, progress.current),
        following=jnp.where(advances, _END, progress.following),
        level=progress.level + advances.astype(jnp.int32),
    )


def _pop(searched: _Search, query: _Query, bucket: BucketSpec) -> _Search:
    width, height = bucket.width, bucket.height
    advanced = _advance(searched.progress)
    exhausted = advanced.current == _END
    cell = jnp.where(exhausted, 0, advanced.current)
    node = searched.nodes[cell]
    x = cell % width
    y = cell // width
    dx = x - query.target_x
    dy = y - query.target_y
    reached = ~exhausted & (dx * dx + dy * dy <= query.squared_range)
    expands = ~exhausted & ~reached
    directions = jnp.arange(len(DIRECTION_OFFSETS), dtype=jnp.int32)
    neighbour_x = x + jnp.asarray(_STEP_X, jnp.int32)
    neighbour_y = y + jnp.asarray(_STEP_Y, jnp.int32)
    on_board = (
        (neighbour_x >= 0)
        & (neighbour_x < width)
        & (neighbour_y >= 0)
        & (neighbour_y < height)
    )
    neighbour = jnp.where(on_board, neighbour_y * width + neighbour_x, 0)
    enters = (
        expands
        & on_board
        & query.free[neighbour]
        & ((searched.nodes[neighbour] & _SEEN) == 0)
    )
    popped_distance = _distance_to_target(x, y, query)
    farther = _distance_to_target(neighbour_x, neighbour_y, query) > popped_distance
    first_step = jnp.where(cell == query.start, directions, _first_step(node))
    current_head, following_head = node & _LINK_BITS, advanced.following
    positions = jnp.arange(bucket.cell_count, dtype=jnp.int32)
    nodes = searched.nodes
    for k in range(len(DIRECTION_OFFSETS)):
        written = (
            jnp.where(farther[k], following_head, current_head)
            | (first_step[k] << _FIRST_STEP_SHIFT)
            | _SEEN
        )
        nodes = jnp.where(enters[k] & (positions == neighbour[k]), written, nodes)
        current_head = jnp.where(enters[k] & ~farther[k], neighbour[k], current_head)
        following_head = jnp.where(enters[k] & farther[k], neighbour[k], following_head)
    return _Search(
        nodes=nodes,
        progress=_Progress(
            current=jnp.where(expands, current_head, advanced.current),
            following=jnp.where(expands, following_head, advanced.following),
            level=advanced.level,
            goal=jnp.where(reached, cell, searched.progress.goal),
            goal_level=jnp.where(reached, advanced.level, searched.progress.goal_level),
            searching=expands,
            pops=searched.progress.pops + (~exhausted).astype(jnp.int32),
        ),
    )


def _answer(ended: _Search, query: _Query, bucket: BucketSpec, named_step: Callable[[Array, Array, int], Array]) -> Path:
    width = bucket.width
    progress = ended.progress
    found = progress.goal != ABSENT
    goal = jnp.clip(progress.goal, 0, bucket.cell_count - 1)
    step = jnp.where(goal == query.start, ABSENT, named_step(ended.nodes, goal, width))
    distance = (
        _cell_distance_to_target(query.start, query, width)
        + 2 * progress.goal_level
        - _cell_distance_to_target(goal, query, width)
    )
    return Path(
        found=found,
        step=jnp.where(found, step, ABSENT).astype(jnp.int32),
        distance=jnp.where(found, distance, ABSENT).astype(jnp.int32),
        pops=progress.pops,
    )


def _named_step(nodes: Array, goal: Array, width: int) -> Array:
    return jnp.asarray(_first_steps(width), jnp.int32)[_first_step(nodes[goal])]


def _begin_lanes(query: _Query, bucket: BucketSpec) -> _Search:
    cells = bucket.cell_count
    on_board = (query.start >= 0) & (query.start < cells)
    return _Search(
        nodes=jnp.where(
            jnp.arange(cells, dtype=jnp.int32) == query.start[:, None],
            _END | _SEEN,
            _END,
        ),
        progress=_Progress(
            current=jnp.where(on_board, query.start, _END),
            following=jnp.full_like(query.start, _END),
            level=jnp.zeros_like(query.start),
            goal=jnp.full_like(query.start, ABSENT),
            goal_level=jnp.zeros_like(query.start),
            searching=on_board,
            pops=jnp.zeros_like(query.start),
        ),
    )


def _pop_lanes(searched: _Search, query: _Query, bucket: BucketSpec) -> _Search:
    width, height = bucket.width, bucket.height
    lanes = jnp.arange(query.start.shape[0], dtype=jnp.int32)
    going = _still_searching(searched.progress, bucket)
    advanced = _advance(searched.progress)
    exhausted = advanced.current == _END
    cell = jnp.where(exhausted, 0, advanced.current)
    node = searched.nodes[lanes, cell]
    x = cell % width
    y = cell // width
    dx = x - query.target_x
    dy = y - query.target_y
    reached = ~exhausted & (dx * dx + dy * dy <= query.squared_range)
    expands = ~exhausted & ~reached
    directions = jnp.arange(len(DIRECTION_OFFSETS), dtype=jnp.int32)
    neighbour_x = jnp.stack([x + step for step in _STEP_X], axis=1)
    neighbour_y = jnp.stack([y + step for step in _STEP_Y], axis=1)
    on_board = (
        (neighbour_x >= 0)
        & (neighbour_x < width)
        & (neighbour_y >= 0)
        & (neighbour_y < height)
    )
    neighbour = jnp.where(on_board, neighbour_y * width + neighbour_x, 0)
    enters = (
        (going & expands)[:, None]
        & on_board
        & query.free[lanes[:, None], neighbour]
        & ((searched.nodes[lanes[:, None], neighbour] & _SEEN) == 0)
    )
    popped_distance = _distance_to_target(x, y, query)
    towards = query._replace(
        target_x=query.target_x[:, None], target_y=query.target_y[:, None]
    )
    farther = (
        _distance_to_target(neighbour_x, neighbour_y, towards)
        > popped_distance[:, None]
    )
    first_step = jnp.where(
        (cell == query.start)[:, None], directions, _first_step(node)[:, None]
    )
    current_head, following_head = node & _LINK_BITS, advanced.following
    written = []
    for k in range(len(DIRECTION_OFFSETS)):
        written.append(
            jnp.where(farther[:, k], following_head, current_head)
            | (first_step[:, k] << _FIRST_STEP_SHIFT)
            | _SEEN
        )
        current_head = jnp.where(
            enters[:, k] & ~farther[:, k], neighbour[:, k], current_head
        )
        following_head = jnp.where(
            enters[:, k] & farther[:, k], neighbour[:, k], following_head
        )
    popped = _Progress(
        current=jnp.where(expands, current_head, advanced.current),
        following=jnp.where(expands, following_head, advanced.following),
        level=advanced.level,
        goal=jnp.where(reached, cell, searched.progress.goal),
        goal_level=jnp.where(reached, advanced.level, searched.progress.goal_level),
        searching=expands,
        pops=searched.progress.pops + (~exhausted).astype(jnp.int32),
    )
    return _Search(
        nodes=searched.nodes.at[
            lanes[:, None], jnp.where(enters, neighbour, bucket.cell_count + directions)
        ].set(jnp.stack(written, axis=1), mode="drop", unique_indices=True),
        progress=jax.tree.map(
            lambda new, old: jnp.where(going, new, old), popped, searched.progress
        ),
    )


def _named_steps(nodes: Array, goal: Array, width: int) -> Array:
    first_step = _first_step(nodes[jnp.arange(goal.shape[0], dtype=jnp.int32), goal])
    return jnp.select(
        [first_step == direction for direction in range(len(DIRECTION_OFFSETS))],
        _first_steps(width),
    )
