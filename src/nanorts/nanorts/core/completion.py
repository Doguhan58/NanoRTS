from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Iterable
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax import Array, lax

from nanorts.nanorts.core import board, kinds, pending, residue, units
from nanorts.nanorts.core.effect import (
    CompletionRecord,
    Effect,
    Increment,
    Removal,
    Write,
)
from nanorts.nanorts.model import (
    ABSENT,
    KIND_NONE,
    PLAYER_COUNT,
    BucketSpec,
    GameConfig,
    State,
    StepEvents,
    stored,
)

_RECORD_FIELDS_WRITTEN_FOR_EVERY_RECORD = frozenset(
    {"valid", "actor_birth", "actor_owner", "actor_unit_type"}
)

_CELLS_PER_SLOT_TO_READ_OCCUPANTS_FROM_CELLS: Final = 32


def apply(state: State, completed: Array, events: StepEvents, pending_ranking: Array, game: GameConfig) -> tuple[State, StepEvents]:
    retained_actors = _retained_actors(state)
    acting = completed & (state.pending_kind != KIND_NONE)
    member_order, member_count = _batch_order(state, acting, pending_ranking, game)
    state = pending.clear(state, completed, game)
    from_cells = reads_occupants_from_cells(game.bucket)

    def take_turn(position: Array, carry: tuple[State, StepEvents]) -> tuple[State, StepEvents]:
        return _take_turn(
            carry, completed, retained_actors, member_order[position], game, from_cells
        )

    if not from_cells:
        return residue.visit_in_order(member_count, take_turn, (state, events))
    without_entity_at = dataclasses.replace(
        state, entity_at=jnp.full((1, 1), ABSENT, state.entity_at.dtype)
    )
    acted, events = residue.visit_in_order(
        member_count, take_turn, (without_entity_at, events)
    )
    acted = dataclasses.replace(acted, entity_at=_entity_at_from_cells(acted, game))
    return acted, events


def reads_occupants_from_cells(bucket: BucketSpec) -> bool:
    return (
        bucket.cell_count
        >= _CELLS_PER_SLOT_TO_READ_OCCUPANTS_FROM_CELLS * bucket.entity_capacity
    )


def _entity_at_from_cells(state: State, game: GameConfig) -> Array:
    bucket = game.bucket
    cells = bucket.cell_count
    slots = jnp.arange(bucket.entity_capacity, dtype=jnp.int32)
    dtype = state.entity_at.dtype
    return (
        jnp.full((cells,), ABSENT, dtype)
        .at[jnp.where(state.active, state.cell, cells + slots)]
        .set(
            board.occupant_of_slot(slots, bucket).astype(dtype),
            mode="drop",
            unique_indices=True,
        )
        .reshape(bucket.height, bucket.width)
    )


def _batch_order(state: State, acting: Array, pending_ranking: Array, game: GameConfig) -> tuple[Array, Array]:
    def sorted_by_pending_order(state: State, acting: Array, pending_ranking: Array) -> tuple[Array, Array]:
        return pending.batch_order(state, acting, game)

    def compacted_from_ranking(state: State, acting: Array, pending_ranking: Array) -> tuple[Array, Array]:
        return _acting_in_ranking_order(acting, pending_ranking, game)

    return lax.platform_dependent(
        state,
        acting,
        pending_ranking,
        cpu=compacted_from_ranking,
        default=sorted_by_pending_order,
    )


def _acting_in_ranking_order(acting: Array, pending_ranking: Array, game: GameConfig) -> tuple[Array, Array]:
    owned_ranking = pending_ranking[game.bucket.neutral_capacity :]
    acting_in_rank = acting[owned_ranking].astype(jnp.int32)
    owned_count = owned_ranking.shape[0]
    member_position = jnp.where(
        acting_in_rank != 0,
        jnp.cumsum(acting_in_rank) - 1,
        owned_count + jnp.arange(owned_count, dtype=jnp.int32),
    )
    member_order = (
        jnp.zeros_like(owned_ranking)
        .at[member_position]
        .set(owned_ranking, mode="drop", unique_indices=True)
    )
    return member_order, jnp.sum(acting_in_rank)


def _retained_actors(state: State) -> kinds.RetainedActor:
    return kinds.RetainedActor(
        kind=state.pending_kind,
        direction=state.pending_direction,
        target_cell=state.pending_target_cell,
        produced_type=state.pending_produced_type,
        birth=state.birth,
        owner=state.owner,
        unit_type=state.unit_type,
        cell=state.cell,
        carried=state.carried_resources,
    )


def _take_turn(carry: tuple[State, StepEvents], completed: Array, retained_actors: kinds.RetainedActor, slot: Array, game: GameConfig, from_cells: bool) -> tuple[State, StepEvents]:
    state, events = carry
    member = _member_at(state, completed, retained_actors, slot, game, from_cells)
    effects = [kind.complete(member) for kind in kinds.KINDS]
    removal = _the_one_removal(effects)
    removed_slots = _removed_slots(effects)
    writes = [write for effect in effects for write in effect.writes]
    if from_cells:
        writes = [write for write in writes if write.field != "entity_at"]
    elif removed_slots is None:
        writes.append(
            Write("entity_at", state.cell[removal.slot], removal.when, ABSENT)
        )
    acted = _apply_writes(state, writes)
    events = _record(
        events,
        member,
        [
            *(record for effect in effects for record in effect.records),
            _death_record(state, removal),
        ],
    )
    removed = removal.when & (member.all_slots == removal.slot)
    if removed_slots is not None:
        removed = removed | removed_slots
        if not from_cells:
            acted = dataclasses.replace(
                acted, entity_at=_without_removed(acted.entity_at, removed, game.bucket)
            )
    return units.remove(acted, removed, game), events


def _member_at(state: State, completed: Array, retained_actors: kinds.RetainedActor, slot: Array, game: GameConfig, from_cells: bool) -> kinds.Member:
    retained: kinds.RetainedActor = jax.tree.map(
        lambda leaf: leaf[slot].astype(jnp.int32), retained_actors
    )
    occupants = (
        board.occupants_by_cell(state)
        if from_cells
        else board.occupants_on_board(state, game)
    )
    return kinds.Member(
        state=state,
        game=game,
        slot=slot,
        all_slots=jnp.arange(game.bucket.entity_capacity, dtype=jnp.int32),
        in_batch=completed[slot],
        retained=retained,
        actor_type=jnp.clip(retained.unit_type, 0, game.bucket.unit_type_capacity - 1),
        player=jnp.clip(retained.owner, 0, PLAYER_COUNT - 1),
        alive=state.active[slot] & (state.birth[slot] == retained.birth),
        destination=board.reserved_position(retained.cell, retained.direction, game),
        neighbour=board.neighbour(
            state, retained.cell, retained.direction, game, occupants
        ),
        occupants=occupants,
    )


def _the_one_removal(effects: list[Effect]) -> Removal:
    removals = [effect.removal for effect in effects if effect.removal is not None]
    whens = [removal.when for removal in removals]
    removes = functools.reduce(operator.or_, whens) if whens else jnp.asarray(False)
    removed_slot = jnp.asarray(0, jnp.int32)
    for removal in removals:
        removed_slot = jnp.where(removal.when, removal.slot, removed_slot)
    return Removal(when=removes, slot=removed_slot)


def _removed_slots(effects: list[Effect]) -> Array | None:
    masks = [
        effect.removed_slots for effect in effects if effect.removed_slots is not None
    ]
    return functools.reduce(operator.or_, masks) if masks else None


def _without_removed(entity_at: Array, removed: Array, bucket: BucketSpec) -> Array:
    slot = jnp.clip(
        board.slot_of_occupant(entity_at, bucket), 0, bucket.entity_capacity - 1
    )
    return jnp.where((entity_at != ABSENT) & removed[slot], ABSENT, entity_at)


def _death_record(state: State, removal: Removal) -> CompletionRecord:
    return CompletionRecord(
        "death",
        removal.when,
        {
            "slot": removal.slot,
            "birth": state.birth[removal.slot],
            "owner": state.owner[removal.slot],
            "unit_type": state.unit_type[removal.slot],
        },
    )


def _apply_writes(state: State, writes: Iterable[Write | Increment]) -> State:
    fields: dict[str, Array] = {}
    for write in _merge_writes_to_one_entry(writes):
        field = fields.get(write.field)
        if field is None:
            field = _flat_field(state, write.field)
        fields[write.field] = _written(field, write)
    return _store_fields(state, fields)


def _flat_field(state: State, path: str) -> Array:
    field = _read(state, path)
    if field.ndim <= 1:
        return field
    if path != "entity_at":
        raise ValueError(f"no Effect writes {path} by index")
    return field.reshape(-1)


def _written(field: Array, write: Write | Increment) -> Array:
    if isinstance(write, Increment):
        return _incremented(field, write)
    if write.at is None:
        return jnp.where(write.when, write.value, field)
    return residue.masked_set(field, write.at, write.when, write.value)


def _incremented(field: Array, increment: Increment) -> Array:
    hit = increment.when
    if increment.at is not None:
        hit = (jnp.arange(field.shape[0], dtype=jnp.int32) == increment.at) & hit
    return field + hit.astype(field.dtype)


def _store_fields(state: State, fields: dict[str, Array]) -> State:
    for path, field in fields.items():
        shape = _read(state, path).shape
        state = _replaced(
            state, path, field.reshape(shape) if field.shape != shape else field
        )
    return state


def _merge_writes_to_one_entry(writes: Iterable[Write | Increment]) -> list[Write | Increment]:
    merged: list[Write | Increment] = []
    for write in writes:
        earlier_position = _same_entry_write(merged, write)
        if earlier_position is None:
            merged.append(write)
            continue
        earlier = merged[earlier_position]
        assert isinstance(earlier, Write) and isinstance(write, Write)
        merged[earlier_position] = earlier._replace(
            when=earlier.when | write.when,
            value=jnp.where(write.when, write.value, earlier.value),
        )
    return merged


def _same_entry_write(merged: list[Write | Increment], write: Write | Increment) -> int | None:
    if not isinstance(write, Write):
        return None
    for position, earlier in enumerate(merged):
        if (
            isinstance(earlier, Write)
            and earlier.field == write.field
            and earlier.at is write.at
        ):
            return position
    return None


def _read(tree: Any, path: str) -> Array:
    return functools.reduce(getattr, path.split("."), tree)


def _replaced(tree: Any, path: str, value: Array) -> Any:
    name, _, rest = path.partition(".")
    if rest:
        value = _replaced(getattr(tree, name), rest, value)
    return stored(tree, **{name: value})


def _record(events: StepEvents, member: kinds.Member, records: Iterable[CompletionRecord]) -> StepEvents:
    updates: dict[str, Array] = {}
    for record in records:
        for name, value in _record_fields(record, member.retained).items():
            field = updates.get(name, getattr(events, name))
            updates[name] = residue.masked_set(field, member.slot, record.when, value)
    return dataclasses.replace(events, **updates)


def _record_fields(record: CompletionRecord, retained: kinds.RetainedActor) -> dict[str, Array]:
    if _RECORD_FIELDS_WRITTEN_FOR_EVERY_RECORD & record.facts.keys():
        raise ValueError(
            "the batch writes "
            f"{sorted(_RECORD_FIELDS_WRITTEN_FOR_EVERY_RECORD)} of every record"
        )
    facts = {
        "valid": record.when,
        "actor_birth": retained.birth,
        "actor_owner": retained.owner,
        "actor_unit_type": retained.unit_type,
        **record.facts,
    }
    return {f"{record.name}_{suffix}": value for suffix, value in facts.items()}
