from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from nanorts.nanorts.core import board, splash
from nanorts.nanorts.core.effect import CompletionRecord, Effect, Removal, Write
from nanorts.nanorts.core.kinds.action_kind import (
    ActionKind,
    LegalityGrid,
    Member,
    Request,
    owner_as_target,
)
from nanorts.nanorts.model import (
    ABSENT,
    KIND_ATTACK,
    OWNER_NEUTRAL,
    GameConfig,
    State,
    attack_offsets,
    board_view,
    table_rules,
    window_targets,
)


def _duration(game: GameConfig, actor_type: Array, none_duration: Array, produced_type: Array) -> Array:
    return game.unit_attack_time[actor_type]


def _can_attack(game: GameConfig, actor_type: Array, owner: Array, target_owner: Array, in_range: Array) -> Array:
    return (
        game.unit_can_attack[actor_type]
        & (target_owner >= 0)
        & (target_owner != owner)
        & in_range
    )


def _is_valid(request: Request) -> Array:
    state, game = request.state, request.game
    width, cells = game.bucket.width, game.bucket.cell_count
    target_cell = request.target_cell
    on_board = (target_cell >= 0) & (target_cell < cells)
    target_slot = board.occupant_slots(state, game.bucket)[
        jnp.where(on_board, target_cell, 0)
    ]
    holds_unit = on_board & (target_slot != ABSENT)
    target = jnp.where(holds_unit, target_slot, 0)
    owner_by_slot = (
        state.owner
        if request.boards.owner_as_target is None
        else request.boards.owner_as_target
    )
    target_owner = jnp.where(
        holds_unit,
        owner_by_slot[target],
        jnp.asarray(OWNER_NEUTRAL, jnp.int32),
    )
    attack_range = game.unit_attack_range[request.actor_type]
    dx = target_cell % width - request.cell % width
    dy = target_cell // width - request.cell // width
    in_reach = (
        _aimed(game, request.actor_type, dx, dy)
        if table_rules(game.unit_types).aims
        else dx * dx + dy * dy <= attack_range * attack_range
    )
    valid = _can_attack(game, request.actor_type, request.owner, target_owner, in_reach)
    targets = request.boards.splash_targets
    if targets is None:
        return valid
    return jnp.where(
        game.unit_splashes[request.actor_type],
        game.unit_can_attack[request.actor_type]
        & on_board
        & in_reach
        & splash.holds_target(targets, game, request.owner, request.cell, target_cell),
        valid,
    )


def _aimed(game: GameConfig, actor_type: Array, dx: Array, dy: Array) -> Array:
    bucket = game.bucket
    radius = bucket.max_attack_range
    in_window = (jnp.abs(dx) <= radius) & (jnp.abs(dy) <= radius)
    column = jnp.clip(
        (dy + radius) * bucket.attack_window_side + dx + radius,
        0,
        bucket.attack_offset_capacity - 1,
    )
    return in_window & game.unit_attack_pattern[actor_type, column]


def _legality(grid: LegalityGrid) -> tuple[Array, dict[str, Array]]:
    state, game = grid.state, grid.game
    attack_range = game.unit_attack_range[grid.actor_type]
    offsets = attack_offsets(game.bucket)
    squared_distance = jnp.asarray(offsets[:, 0] ** 2 + offsets[:, 1] ** 2)
    owner_table_index = window_targets(grid.cell, game) + 1
    attack_offset = grid.active[..., None] & _can_attack(
        game,
        grid.actor_type[..., None],
        grid.owner[..., None].astype(jnp.int8),
        _owner_table_with_off_board_first(state, game)[owner_table_index],
        game.unit_attack_pattern[grid.actor_type]
        if table_rules(game.unit_types).aims
        else squared_distance[None, None, :]
        <= (attack_range * attack_range)[..., None],
    )
    targets = grid.boards.splash_targets
    if targets is not None:
        attack_offset = jnp.where(
            game.unit_splashes[grid.actor_type][..., None],
            grid.active[..., None]
            & game.unit_can_attack[grid.actor_type][..., None]
            & game.unit_attack_pattern[grid.actor_type]
            & splash.aims_on_target(targets, game, grid.owner, grid.cell),
            attack_offset,
        )
    return jnp.any(attack_offset, axis=-1), {"attack_offset": attack_offset}


def _owner_table_with_off_board_first(state: State, game: GameConfig) -> Array:
    view = board_view(state, game)
    owner = view.owner
    if table_rules(game.unit_types).owner_attack:
        owner = owner_as_target(owner, view.unit_type, game)
    owner_by_cell = owner.reshape(game.bucket.cell_count)
    return jnp.concatenate([jnp.full((1,), OWNER_NEUTRAL, jnp.int8), owner_by_cell])


def _complete(member: Member) -> Effect:
    state, game = member.state, member.game
    cells = game.bucket.cell_count
    occupant = member.occupants()[jnp.clip(member.retained.target_cell, 0, cells - 1)]
    hit = member.performs(KIND_ATTACK) & (occupant != ABSENT)
    victim = jnp.where(hit, occupant, 0)
    damage = _damage(member, victim)
    hit_points_left = state.hit_points[victim] - damage
    if table_rules(game.unit_types).splash:
        return _splashed(member, hit, victim, damage, hit_points_left)
    return Effect(
        writes=(Write("hit_points", victim, hit, hit_points_left),),
        removal=Removal(hit & (hit_points_left <= 0), victim),
        records=(_hit_record(state, hit, victim, damage),),
    )


def _splashed(member: Member, hit: Array, victim: Array, damage: Array, hit_points_left: Array) -> Effect:
    state, game = member.state, member.game
    splashes = game.unit_splashes[member.actor_type]
    splash_damage = splash.damage(game, member.actor_type, state.unit_type)
    struck = member.performs(KIND_ATTACK) & jnp.where(
        splashes,
        splash.area(state, game, member.retained.cell, member.retained.target_cell)
        & (splash_damage > 0),
        hit & (member.all_slots == victim),
    )
    left_by_slot = state.hit_points - jnp.where(splashes, splash_damage, damage)
    recorded = hit & (~splashes | (damage > 0))
    return Effect(
        writes=(Write("hit_points", None, struck, left_by_slot),),
        removal=Removal(recorded & (hit_points_left <= 0), victim),
        records=(_hit_record(state, recorded, victim, damage),),
        removed_slots=struck & (left_by_slot <= 0),
    )


def _hit_record(state: State, when: Array, victim: Array, damage: Array) -> CompletionRecord:
    return CompletionRecord(
        "hit",
        when,
        {
            "target_slot": victim,
            "target_birth": state.birth[victim],
            "damage": damage,
        },
    )


def _damage(member: Member, victim: Array) -> Array:
    game = member.game
    if not table_rules(game.unit_types).typed_damage:
        return game.unit_attack_damage[member.actor_type]
    victim_type = jnp.clip(
        member.state.unit_type[victim], 0, game.bucket.unit_type_capacity - 1
    )
    return game.unit_damage_against[member.actor_type, victim_type]


KIND = ActionKind(
    code=KIND_ATTACK,
    duration=_duration,
    is_valid=_is_valid,
    claims_position=False,
    cost=None,
    payload=frozenset({"target_cell"}),
    legality=_legality,
    complete=_complete,
    creates_unit=False,
)
