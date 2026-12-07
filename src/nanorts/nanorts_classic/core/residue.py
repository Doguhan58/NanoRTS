from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.custom_batching import custom_vmap
from jax.extend.core import Jaxpr
from jax.tree_util import PyTreeDef

_UNKEYED: Final = jnp.iinfo(jnp.int32).max


def visit_in_order[Carry](count: Array, visit: Callable[[Array, Carry], Carry], start: Carry) -> Carry:
    def unfinished(carry: tuple[Array, Carry]) -> Array:
        position, _ = carry
        return position < count

    def advance(carry: tuple[Array, Carry]) -> tuple[Array, Carry]:
        position, carried = carry
        return position + 1, visit(position, carried)

    _, finished = lax.while_loop(
        unfinished, advance, (jnp.asarray(0, jnp.int32), start)
    )
    return finished


def masked_set(field: Array, index: Array, when: Array, value: Array | int) -> Array:
    positions = jnp.arange(field.shape[0], dtype=jnp.int32)
    return jnp.where(when & (positions == index), value, field)


def ascending_positions(keys: Array) -> Array:
    _, positions = lax.sort(
        (keys, jnp.arange(keys.shape[0], dtype=jnp.int32)), num_keys=2, is_stable=False
    )
    return positions


def ascending_positions_packed(keys: Array) -> Array:
    key_bits = 31 - _position_bits(keys.shape[0])
    unkeyed_offset = (1 << key_bits) - 1
    keyed = keys != _UNKEYED
    lowest = jnp.min(jnp.where(keyed, keys, _UNKEYED))
    offsets = jnp.where(keyed, keys - lowest, unkeyed_offset)
    too_wide = (lowest < 0) | jnp.any(keyed & (offsets >= unkeyed_offset))

    def packed_by_offset(offsets: Array, keys: Array) -> Array:
        return ascending_positions_of_narrow_keys(offsets, key_bits)

    def sorted_by_key(offsets: Array, keys: Array) -> Array:
        return ascending_positions(keys)

    return batch_switch(
        too_wide.astype(jnp.int32), [packed_by_offset, sorted_by_key], offsets, keys
    )


def ascending_positions_of_narrow_keys(keys: Array, key_bits: int) -> Array:
    count = keys.shape[0]
    position_bits = _position_bits(count)
    if key_bits + position_bits > 31:
        raise ValueError(
            f"{key_bits}-bit keys and {position_bits}-bit positions exceed the "
            f"31 bits of one packed int32 sort operand"
        )
    packed = (keys << position_bits) | jnp.arange(count, dtype=jnp.int32)
    return lax.sort(packed, is_stable=False) & ((1 << position_bits) - 1)


def batch_switch(index: Array, branches: Sequence[Callable[..., Any]], *operands: Any) -> Any:
    traced = [
        jax.make_jaxpr(branch, return_shape=True)(*operands) for branch in branches
    ]
    hoisted = {
        id(constant): constant for program, _ in traced for constant in program.consts
    }
    slot_of = {key: slot for slot, key in enumerate(hoisted)}
    replaying = [
        functools.partial(
            _replayed,
            program,
            jax.tree.structure(result_shapes),
            tuple(slot_of[id(constant)] for constant in program.consts),
        )
        for program, result_shapes in traced
    ]
    return _switch(index, replaying, tuple(hoisted.values()), *operands)


def _replayed(program: Jaxpr, result_tree: PyTreeDef, slots: tuple[int, ...], hoisted: tuple[Any, ...], *operands: Any) -> Any:
    return jax.tree.unflatten(
        result_tree,
        jax.core.eval_jaxpr(
            program, [hoisted[slot] for slot in slots], *jax.tree.leaves(operands)
        ),
    )


def _switch(index: Array, branches: Sequence[Callable[..., Any]], *operands: Any) -> Any:
    @custom_vmap
    def switch(index: Array, *operands: Any) -> Any:
        return lax.switch(index, branches, *operands)

    @switch.def_vmap
    def switch_on_highest_index(axis_size: int, in_batched: list[Any], index: Array, *operands: Any) -> tuple[Any, Any]:
        index_batched, *operands_batched = in_batched
        axes = tuple(
            jax.tree.map(lambda batched: 0 if batched else None, operands_batched)
        )
        lifted = [
            jax.vmap(branch, in_axes=axes, axis_size=axis_size) for branch in branches
        ]
        highest = jnp.max(index) if index_batched else index
        result = batch_switch(highest, lifted, *operands)
        return result, jax.tree.map(lambda _: True, result)

    return switch(index, *operands)


def batch_maximum(value: Array, exact_for_lanes: range | None = None) -> Array:
    return _batch_maximum_over(1, exact_for_lanes, value)


def _batch_maximum_over(lanes: int, exact_for_lanes: range | None, value: Array) -> Array:
    @custom_vmap
    def maximum(value: Array) -> Array:
        if exact_for_lanes is None or lanes in exact_for_lanes:
            return value
        return jnp.full_like(value, _highest(value.dtype))

    @maximum.def_vmap
    def maximum_over_lanes(axis_size: int, in_batched: list[bool], value: Array) -> tuple[Array, bool]:
        highest = jnp.max(value, axis=0)
        return _batch_maximum_over(lanes * axis_size, exact_for_lanes, highest), False

    return maximum(value)


def _highest(dtype: jnp.dtype) -> bool | int:
    if jnp.issubdtype(dtype, jnp.bool_):
        return True
    return int(jnp.iinfo(dtype).max)


def _position_bits(count: int) -> int:
    return max(1, (count - 1).bit_length())
