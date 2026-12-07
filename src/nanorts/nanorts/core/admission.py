from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Callable, Sequence
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from nanorts.nanorts.core import board, kinds, pending, reservations, residue
from nanorts.nanorts.model import (
    ABSENT,
    KIND_ABSENT,
    KIND_ATTACK,
    KIND_HARVEST,
    KIND_NONE,
    KIND_PRODUCE,
    KIND_RETURN,
    PLAYER_COUNT,
    BucketSpec,
    Commands,
    ConflictStrategy,
    GameConfig,
    State,
    StepEvents,
    empty,
    stored,
    table_rules,
)

_BULK_PASS_COST_IN_TRIPS: Final = 2

_RESOLVE_GATE_LANES: Final = range(8, 65)


class OrderedRequests(NamedTuple):
    player: Array
    local_slot: Array
    slot: Array
    issued_count: Array
    issued: Array


class _Command(NamedTuple):
    kind: Array
    direction: Array
    none_duration: Array
    target_cell: Array
    produced_type: Array


class _CheckedRequest(NamedTuple):
    command: _Command
    issued: Array
    requested_duration: Array
    kind: Array
    none_duration: Array


def admit(key: Array, state: State, commands: Commands, game: GameConfig) -> tuple[State, StepEvents, Array]:
    requests = _ordered_requests(state, commands, game)
    pending_ranking, owned_orders = pending.ranking(
        state, requests.slot, requests.issued
    )
    inverse_ranking = _inverse_permutation(pending_ranking)
    operands = (
        key,
        state,
        commands,
        requests,
        pending_ranking,
        inverse_ranking,
        owned_orders,
        game,
    )
    if not _lanes_draw_independently(key, game):
        admitted, events = _admit_in_order(*operands)
        return admitted, events, pending_ranking
    admitted, events = lax.platform_dependent(
        *operands, cpu=_admit_claimless_in_bulk_where_it_pays, default=_admit_in_order
    )
    return admitted, events, pending_ranking


def _lanes_draw_independently(key: Array, game: GameConfig) -> bool:
    return (
        game.bucket.conflict_strategy != ConflictStrategy.CANCEL_RANDOM
        or reservations.kernel_draws_valid(key)
    )


def _admit_in_order(key: Array, state: State, commands: Commands, requests: OrderedRequests, pending_ranking: Array, inverse_ranking: Array, owned_orders: Array, game: GameConfig) -> tuple[State, StepEvents]:
    del owned_orders
    boards = kinds.Boards.of(state, game)

    def admit_request(position: Array, carry: tuple[State, StepEvents]) -> tuple[State, StepEvents]:
        request_address = (
            requests.player[position],
            requests.local_slot[position],
            requests.slot[position],
        )
        return _admit_one(
            key,
            carry,
            request_address,
            pending_ranking,
            inverse_ranking,
            commands,
            game,
            boards,
        )

    return residue.visit_in_order(
        requests.issued_count,
        admit_request,
        (state, empty(StepEvents, game.bucket)),
    )


def _admit_claimless_in_bulk_where_it_pays(key: Array, state: State, commands: Commands, requests: OrderedRequests, pending_ranking: Array, inverse_ranking: Array, owned_orders: Array, game: GameConfig) -> tuple[State, StepEvents]:
    return lax.cond(
        _bulk_pass_pays(state, commands, requests, game),
        _admit_claimless_in_bulk,
        _admit_in_order,
        key,
        state,
        commands,
        requests,
        pending_ranking,
        inverse_ranking,
        owned_orders,
        game,
    )


def _bulk_pass_pays(state: State, commands: Commands, requests: OrderedRequests, game: GameConfig) -> Array:
    owned = slice(game.bucket.neutral_capacity, None)
    kind = commands.kind.reshape(state.active[owned].shape)
    issued = state.active[owned] & (kind != KIND_ABSENT)
    claimless = (
        issued
        & _is_one_of(kind, kinds.CLAIMLESS_KINDS)
        & _holds_no_claim(state.pending_kind[owned])
    )
    ordered_count = jnp.sum((issued & ~claimless).astype(jnp.int32))
    saved_trips = residue.batch_maximum(requests.issued_count) - residue.batch_maximum(
        ordered_count
    )
    return saved_trips >= _BULK_PASS_COST_IN_TRIPS


def _admit_claimless_in_bulk(key: Array, state: State, commands: Commands, requests: OrderedRequests, pending_ranking: Array, inverse_ranking: Array, owned_orders: Array, game: GameConfig) -> tuple[State, StepEvents]:
    neutral = game.bucket.neutral_capacity
    boards = kinds.Boards.of(state, game)
    checked = _checked_requests_by_owned_slot(state, commands, game, boards)
    in_bulk = (
        checked.issued
        & _is_one_of(checked.kind, kinds.CLAIMLESS_KINDS)
        & _holds_no_claim(state.pending_kind[neutral:])
    )
    owned_in_order = requests.slot - neutral
    rest = requests.issued & ~in_bulk[owned_in_order]
    rest_owned = _compacted(rest, owned_in_order)
    rest_count = jnp.sum(rest.astype(jnp.int32))

    def admit_rest(position: Array, state: State) -> State:
        owned = rest_owned[position]
        return _admit_checked(
            key,
            state,
            neutral + owned,
            jax.tree.map(lambda by_slot: by_slot[owned], checked),
            position < rest_count,
            owned_orders[owned],
            pending_ranking,
            inverse_ranking,
            game,
        )

    admitted = residue.visit_in_order(
        rest_count,
        admit_rest,
        _assign_in_bulk(state, in_bulk, checked, owned_orders, game),
    )
    appends = checked.issued & (state.pending_order[neutral:] == ABSENT)
    appended = jnp.sum(appends.astype(jnp.int32))
    admitted = stored(admitted, next_pending_order=state.next_pending_order + appended)
    return admitted, _admitted_in_bulk(state, game, checked)


def _checked_requests_by_owned_slot(state: State, commands: Commands, game: GameConfig, boards: kinds.Boards) -> _CheckedRequest:
    bucket = game.bucket
    owned_count = PLAYER_COUNT * bucket.per_player_capacity
    slots = bucket.neutral_capacity + jnp.arange(owned_count, dtype=jnp.int32)
    command = _Command(
        kind=commands.kind.reshape(owned_count),
        direction=commands.direction.reshape(owned_count),
        none_duration=commands.none_duration.reshape(owned_count),
        target_cell=commands.target_cell.reshape(owned_count),
        produced_type=commands.produced_type.reshape(owned_count),
    )
    return jax.vmap(_checked_request, in_axes=(None, None, 0, 0, None))(
        state, game, slots, command, boards
    )


def _holds_no_claim(held_kind: Array) -> Array:
    return (held_kind == KIND_ABSENT) | _is_one_of(held_kind, kinds.CLAIMLESS_KINDS)


def _compacted(keep: Array, values: Array) -> Array:
    count = keep.shape[0]
    kept = keep.astype(jnp.int32)
    position = jnp.where(
        keep,
        jnp.cumsum(kept) - 1,
        count + jnp.arange(count, dtype=jnp.int32),
    )
    return (
        jnp.zeros_like(values)
        .at[position]
        .set(values, mode="drop", unique_indices=True)
    )


def _assign_in_bulk(state: State, in_bulk: Array, checked: _CheckedRequest, owned_orders: Array, game: GameConfig) -> State:
    neutral = game.bucket.neutral_capacity
    duration = jnp.where(
        checked.kind == KIND_NONE, checked.none_duration, checked.requested_duration
    )

    def assigned(field: str, value: Array) -> Array:
        current = getattr(state, field)
        return jnp.concatenate(
            [current[:neutral], jnp.where(in_bulk, value, current[neutral:])]
        )

    return stored(
        state,
        **_pending_fields(
            state,
            assigned,
            checked.command,
            checked.kind,
            checked.none_duration,
            duration,
            owned_orders,
        ),
    )


def _admit_checked(key: Array, state: State, slot: Array, checked: _CheckedRequest, real_trip: Array, order: Array, pending_ranking: Array, inverse_ranking: Array, game: GameConfig) -> State:
    state, kind, none_duration, duration = _resolved(
        key, state, slot, checked, real_trip, pending_ranking, inverse_ranking, game
    )

    def assigned(field: str, value: Array) -> Array:
        return residue.masked_set(getattr(state, field), slot, checked.issued, value)

    return stored(
        state,
        **_pending_fields(
            state, assigned, checked.command, kind, none_duration, duration, order
        ),
    )


def _admitted_in_bulk(state: State, game: GameConfig, checked: _CheckedRequest) -> StepEvents:
    bucket = game.bucket
    types = bucket.unit_type_capacity
    blocks = (PLAYER_COUNT, bucket.per_player_capacity)
    events = empty(StepEvents, bucket)

    def admitted(action_kind: int) -> Array:
        return checked.issued & (checked.kind == action_kind)

    def per_player(by_slot: Array) -> Array:
        by_player = by_slot.reshape(*blocks, *by_slot.shape[1:])
        return jnp.sum(by_player.astype(jnp.int32), axis=1)

    def one_hot(value: Array, count: int) -> Array:
        return value[:, None] == jnp.arange(count, dtype=jnp.int32)

    produced_type = jnp.clip(checked.command.produced_type, 0, types - 1)
    target_owner = _attacked_owner(
        state,
        game,
        slice(bucket.neutral_capacity, None),
        _player_of_owned_position(bucket),
        checked.command.target_cell,
    )
    return dataclasses.replace(
        events,
        admitted_harvest=events.admitted_harvest + per_player(admitted(KIND_HARVEST)),
        admitted_return=events.admitted_return + per_player(admitted(KIND_RETURN)),
        admitted_produce=events.admitted_produce
        + per_player(admitted(KIND_PRODUCE)[:, None] & one_hot(produced_type, types)),
        admitted_attack_by_target_owner=events.admitted_attack_by_target_owner
        + per_player(
            admitted(KIND_ATTACK)[:, None] & one_hot(target_owner + 1, PLAYER_COUNT + 1)
        ),
    )


def _inverse_permutation(ranking: Array) -> Array:
    return (
        jnp.zeros_like(ranking)
        .at[ranking]
        .set(jnp.arange(ranking.shape[0], dtype=ranking.dtype), unique_indices=True)
    )


def _ordered_requests(state: State, commands: Commands, game: GameConfig) -> OrderedRequests:
    bucket = game.bucket
    capacity = bucket.per_player_capacity
    owned = slice(bucket.neutral_capacity, None)
    owned_positions = jnp.arange(PLAYER_COUNT * capacity, dtype=jnp.int32)
    active = state.active[owned]
    issued = active & (commands.kind.reshape(owned_positions.shape) != KIND_ABSENT)
    unit_order = jnp.where(active, state.birth[owned], jnp.iinfo(jnp.int32).max)
    request_key = _issued_player_rank_key(
        issued, commands.request_order.reshape(owned_positions.shape), bucket
    )
    admission_order = _admission_order(request_key, unit_order, owned_positions, bucket)
    issued_count = jnp.sum(issued.astype(jnp.int32))
    return OrderedRequests(
        player=admission_order // capacity,
        local_slot=admission_order % capacity,
        slot=bucket.neutral_capacity + admission_order,
        issued_count=issued_count,
        issued=issued[admission_order],
    )


def _admission_order(request_key: Array, unit_order: Array, owned_positions: Array, bucket: BucketSpec) -> Array:
    def sorted_by_three_keys(request_key: Array, unit_order: Array, owned_positions: Array) -> Array:
        _, _, admission_order = lax.sort(
            (request_key, unit_order, owned_positions), num_keys=3, is_stable=False
        )
        return admission_order

    def packed_by_unit_order_then_request_key(request_key: Array, unit_order: Array, owned_positions: Array) -> Array:
        by_unit_order = residue.ascending_positions_packed(unit_order)
        return by_unit_order[
            residue.ascending_positions_of_narrow_keys(
                request_key[by_unit_order], _request_key_bits(bucket)
            )
        ]

    return lax.platform_dependent(
        request_key,
        unit_order,
        owned_positions,
        cpu=packed_by_unit_order_then_request_key,
        default=sorted_by_three_keys,
    )


def _issued_player_rank_key(issued: Array, request_order: Array, bucket: BucketSpec) -> Array:
    rank_bits = _rank_bits(bucket)
    rank = jnp.clip(
        jnp.where(request_order == ABSENT, 0, request_order), 0, (1 << rank_bits) - 1
    )
    not_issued = (~issued).astype(jnp.int32)
    return (
        (not_issued << (_request_key_bits(bucket) - 1))
        | (_player_of_owned_position(bucket) << rank_bits)
        | rank
    )


def _request_key_bits(bucket: BucketSpec) -> int:
    return _rank_bits(bucket) + 2


def _rank_bits(bucket: BucketSpec) -> int:
    return max(1, (bucket.per_player_capacity - 1).bit_length())


def _player_of_owned_position(bucket: BucketSpec) -> np.ndarray:
    capacity = bucket.per_player_capacity
    return np.arange(PLAYER_COUNT * capacity, dtype=np.int32) // capacity


def _admit_one(key: Array, carry: tuple[State, StepEvents], request_address: tuple[Array, Array, Array], pending_ranking: Array, inverse_ranking: Array, commands: Commands, game: GameConfig, boards: kinds.Boards) -> tuple[State, StepEvents]:
    state, events = carry
    player, local_slot, slot = request_address
    checked = _checked_request(
        state, game, slot, _command_at(commands, player, local_slot), boards
    )
    events = _count_admitted(
        events,
        state,
        game,
        player,
        slot,
        checked.kind,
        checked.command.produced_type,
        checked.command.target_cell,
        checked.issued,
    )
    state, kind, none_duration, duration = _resolved(
        key,
        state,
        slot,
        checked,
        checked.issued,
        pending_ranking,
        inverse_ranking,
        game,
    )
    admitted = _assign_pending_action(
        state, slot, checked.issued, checked.command, kind, none_duration, duration
    )
    return admitted, events


def _resolved(key: Array, state: State, slot: Array, checked: _CheckedRequest, real_trip: Array, pending_ranking: Array, inverse_ranking: Array, game: GameConfig) -> tuple[State, Array, Array, Array]:
    state, kind, none_duration = _resolve_conflicts(
        key,
        state,
        game,
        pending_ranking,
        inverse_ranking,
        real_trip,
        reservations.RequestedAction(
            slot=slot,
            kind=checked.kind,
            none_duration=checked.none_duration,
            duration=checked.requested_duration,
            reservation=_requested_reservation(
                state, game, slot, checked.kind, checked.command, checked.issued
            ),
        ),
    )
    duration = jnp.where(kind == KIND_NONE, none_duration, checked.requested_duration)
    return state, kind, none_duration, duration


def _checked_request(state: State, game: GameConfig, slot: Array, command: _Command, boards: kinds.Boards) -> _CheckedRequest:
    issued = state.active[slot] & (command.kind != KIND_ABSENT)
    requested_duration = _action_duration(
        game,
        state.unit_type[slot],
        command.kind,
        command.none_duration,
        command.produced_type,
    )
    kind, none_duration = _none_if_illegal(
        state, game, slot, command, requested_duration, boards
    )
    kind, none_duration = _none_if_blocked(
        state, game, slot, command.direction, kind, none_duration, requested_duration
    )
    return _CheckedRequest(command, issued, requested_duration, kind, none_duration)


def _command_at(commands: Commands, player: Array, local_slot: Array) -> _Command:
    return _Command(
        kind=commands.kind[player, local_slot],
        direction=commands.direction[player, local_slot],
        none_duration=commands.none_duration[player, local_slot],
        target_cell=commands.target_cell[player, local_slot],
        produced_type=commands.produced_type[player, local_slot],
    )


def _none_if_illegal(state: State, game: GameConfig, slot: Array, command: _Command, requested_duration: Array, boards: kinds.Boards) -> tuple[Array, Array]:
    legal = _can_execute_action(
        state,
        game,
        slot,
        command.kind,
        command.direction,
        command.target_cell,
        command.produced_type,
        boards,
    )
    return (
        jnp.where(legal, command.kind, KIND_NONE),
        jnp.where(legal, command.none_duration, requested_duration),
    )


def _none_if_blocked(state: State, game: GameConfig, slot: Array, direction: Array, kind: Array, none_duration: Array, requested_duration: Array) -> tuple[Array, Array]:
    claims_position = _claims_position(kind)
    reserved = board.reserved_position(state.cell[slot], direction, game)
    blocked = claims_position & board.position_is_blocked(state, game, reserved)
    return (
        jnp.where(blocked, KIND_NONE, kind),
        jnp.where(blocked, requested_duration, none_duration),
    )


def _resolve_conflicts(key: Array, state: State, game: GameConfig, pending_ranking: Array, inverse_ranking: Array, real_trip: Array, request: reservations.RequestedAction) -> tuple[State, Array, Array]:
    def resolved_against(existing: reservations.Reservation) -> tuple[State, Array, Array]:
        return reservations.resolve(
            key,
            state,
            game,
            pending_ranking,
            inverse_ranking,
            request,
            existing,
            _pending_durations(state, game),
        )

    def every_request() -> tuple[State, Array, Array]:
        return resolved_against(_pending_reservations(state, game))

    def only_where_a_holder_conflicts() -> tuple[State, Array, Array]:
        existing = _pending_reservations(state, game)
        conflicts = real_trip & reservations.conflicting_holders(
            state, existing, request.reservation
        )
        return lax.cond(
            residue.batch_maximum(jnp.any(conflicts), _RESOLVE_GATE_LANES),
            lambda: resolved_against(existing),
            lambda: (state, request.kind, request.none_duration),
        )

    return lax.platform_dependent(
        cpu=only_where_a_holder_conflicts, default=every_request
    )


def _requested_reservation(state: State, game: GameConfig, slot: Array, kind: Array, command: _Command, issued: Array) -> reservations.Reservation:
    return _reservation(
        game,
        state.cell[slot],
        state.owner[slot],
        kind,
        command.direction,
        command.produced_type,
        issued,
    )


def _pending_reservations(state: State, game: GameConfig) -> reservations.Reservation:
    return _reservation(
        game,
        state.cell,
        state.owner,
        state.pending_kind,
        state.pending_direction,
        state.pending_produced_type,
        state.pending_kind != KIND_ABSENT,
    )


def _pending_durations(state: State, game: GameConfig) -> Array:
    return _action_duration(
        game,
        state.unit_type,
        state.pending_kind,
        state.pending_none_duration,
        state.pending_produced_type,
    )


def _assign_pending_action(state: State, slot: Array, issued: Array, command: _Command, kind: Array, none_duration: Array, duration: Array) -> State:
    held_order = state.pending_order[slot]
    appends = issued & (held_order == ABSENT)
    order = jnp.where(held_order == ABSENT, state.next_pending_order, held_order)

    def assigned(field: str, value: Array) -> Array:
        return residue.masked_set(getattr(state, field), slot, issued, value)

    return stored(
        state,
        **_pending_fields(
            state, assigned, command, kind, none_duration, duration, order
        ),
        next_pending_order=state.next_pending_order + appends.astype(jnp.int32),
    )


def _pending_fields(state: State, assigned: Callable[[str, Array], Array], command: _Command, kind: Array, none_duration: Array, duration: Array, order: Array) -> dict[str, Array]:
    def assigned_if_kept(parameter: str, value: Array, empty: int) -> Array:
        return assigned(
            f"pending_{parameter}",
            jnp.where(_keeps(parameter, kind), value, empty),
        )

    return {
        "pending_kind": assigned("pending_kind", kind),
        "pending_direction": assigned_if_kept("direction", command.direction, ABSENT),
        "pending_none_duration": assigned_if_kept("none_duration", none_duration, 0),
        "pending_target_cell": assigned_if_kept(
            "target_cell", command.target_cell, ABSENT
        ),
        "pending_produced_type": assigned_if_kept(
            "produced_type", command.produced_type, ABSENT
        ),
        "pending_issued_at": assigned("pending_issued_at", state.time),
        "pending_completes_at": assigned("pending_completes_at", state.time + duration),
        "pending_order": assigned("pending_order", order),
    }


def _count_admitted(events: StepEvents, state: State, game: GameConfig, player: Array, slot: Array, kind: Array, produced_type: Array, target_cell: Array, issued: Array) -> StepEvents:
    bucket = game.bucket
    types = bucket.unit_type_capacity

    def admitted(action_kind: int) -> Array:
        return (issued & (kind == action_kind)).astype(jnp.int32)

    target_owner = _attacked_owner(state, game, slot, player, target_cell)
    player_mask = jnp.arange(PLAYER_COUNT, dtype=jnp.int32) == player
    produced_type_mask = jnp.arange(types, dtype=jnp.int32) == jnp.clip(
        produced_type, 0, types - 1
    )
    target_owner_mask = (
        jnp.arange(PLAYER_COUNT + 1, dtype=jnp.int32) == target_owner + 1
    )
    return dataclasses.replace(
        events,
        admitted_harvest=events.admitted_harvest + player_mask * admitted(KIND_HARVEST),
        admitted_return=events.admitted_return + player_mask * admitted(KIND_RETURN),
        admitted_produce=events.admitted_produce
        + (player_mask[:, None] & produced_type_mask[None, :]) * admitted(KIND_PRODUCE),
        admitted_attack_by_target_owner=events.admitted_attack_by_target_owner
        + (player_mask[:, None] & target_owner_mask[None, :]) * admitted(KIND_ATTACK),
    )


def _attacked_owner(state: State, game: GameConfig, slot: Array | slice, player: Array | np.ndarray, target_cell: Array) -> Array:
    target_owner = _owner_at(state, game.bucket, target_cell)
    if not table_rules(game.unit_types).splash:
        return target_owner
    splashes = game.unit_splashes[
        jnp.clip(state.unit_type[slot], 0, game.bucket.unit_type_capacity - 1)
    ]
    return jnp.where(splashes, PLAYER_COUNT - 1 - player, target_owner)


def _owner_at(state: State, bucket: BucketSpec, cell: Array) -> Array:
    occupant = board.occupant_slots(state, bucket)[
        jnp.clip(cell, 0, bucket.cell_count - 1)
    ]
    return jnp.where(
        occupant == ABSENT,
        ABSENT,
        state.owner[jnp.clip(occupant, 0, bucket.entity_capacity - 1)],
    )


def _action_duration(game: GameConfig, actor_type: Array, kind: Array, none_duration: Array, produced_type: Array) -> Array:
    actor = jnp.clip(actor_type, 0, game.bucket.unit_type_capacity - 1)
    duration = jnp.zeros_like(kind)
    for action_kind in kinds.KINDS:
        duration = jnp.where(
            kind == action_kind.code,
            action_kind.duration(game, actor, none_duration, produced_type),
            duration,
        )
    return duration


def _can_execute_action(state: State, game: GameConfig, slot: Array, kind: Array, direction: Array, target_cell: Array, produced_type: Array, boards: kinds.Boards) -> Array:
    request = kinds.Request.of(
        state, game, slot, direction, target_cell, produced_type, boards
    )
    legal = jnp.zeros_like(kind, dtype=jnp.bool_)
    for action_kind in kinds.KINDS:
        legal = jnp.where(
            kind == action_kind.code, action_kind.is_valid(request), legal
        )
    return legal


def _reservation(game: GameConfig, cell: Array, owner: Array, kind: Array, direction: Array, produced_type: Array, has_action: Array) -> reservations.Reservation:
    cost = jnp.asarray(0, jnp.int32)
    for action_kind in kinds.KINDS:
        if action_kind.cost is not None:
            cost = jnp.where(
                has_action & (kind == action_kind.code),
                action_kind.cost(game, produced_type),
                cost,
            )
    return reservations.Reservation(
        claims_position=has_action & _claims_position(kind),
        position=board.reserved_position(cell, direction, game),
        cost=cost,
        player=jnp.clip(owner, 0, PLAYER_COUNT - 1),
    )


def _claims_position(kind: Array) -> Array:
    return _is_one_of(kind, [k for k in kinds.KINDS if k.claims_position])


def _keeps(parameter: str, kind: Array) -> Array:
    return _is_one_of(kind, [k for k in kinds.KINDS if parameter in k.payload])


def _is_one_of(kind: Array, candidates: Sequence[kinds.ActionKind]) -> Array:
    if not candidates:
        return jnp.zeros_like(kind, dtype=jnp.bool_)
    return functools.reduce(operator.or_, [kind == k.code for k in candidates])
