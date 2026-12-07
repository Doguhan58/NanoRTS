#pragma once

#include "../../cuda/units.cuh"
#include "action_kind.cuh"

namespace nanorts::core {

__device__ inline int32_t attack_duration(const Content& content, int actor_type) {
    return content.timing(actor_type, kUnitAttackTime);
}

__device__ inline bool can_attack(const UnitTable& table, const Actor& actor, int8_t target_owner, bool in_range) {
    return table.flag(actor.unit_type, kCanAttack) && target_owner >= 0 && target_owner != actor.owner && in_range;
}

template <typename Slot>
__device__ bool attack_is_valid(const UnitTable& table, const Board<Slot>& board, const Actor& actor, int32_t cell, int32_t target_cell) {
    const int32_t cells = board.width * board.height;
    const bool on_board = target_cell >= 0 && target_cell < cells;
    const int32_t target_slot = static_cast<int32_t>(board.entity_at[on_board ? target_cell : 0]);
    const bool holds_unit = on_board && target_slot != kAbsent;
    const int8_t target_owner = holds_unit ? board.owner[gather_index(target_slot, board.entity_capacity)] : kOwnerNeutral;
    const int32_t attack_range = table.at(actor.unit_type, kAttackRange);
    const int32_t dx = wrapping_sub(floor_mod(target_cell, board.width), floor_mod(cell, board.width));
    const int32_t dy = wrapping_sub(floor_div(target_cell, board.width), floor_div(cell, board.width));
    const int32_t squared_distance = wrapping_add(wrapping_mul(dx, dx), wrapping_mul(dy, dy));
    return can_attack(table, actor, target_owner, squared_distance <= wrapping_mul(attack_range, attack_range));
}

template <typename Slot>
__device__ bool attack_is_valid(const UnitTable& table, const Board<Slot>& board, const Actor& actor, int32_t cell, int32_t target_cell, const Extension& rules) {
    const int32_t cells = board.width * board.height;
    const bool on_board = target_cell >= 0 && target_cell < cells;
    const int32_t dx = wrapping_sub(floor_mod(target_cell, board.width), floor_mod(cell, board.width));
    const int32_t dy = wrapping_sub(floor_div(target_cell, board.width), floor_div(cell, board.width));
    const bool aimed = rules.aims_at(actor.unit_type, dx, dy);

    if (rules.is(actor.unit_type, kSplashes)) {
        return table.flag(actor.unit_type, kCanAttack) && on_board && aimed;
    }

    const int32_t target_slot = static_cast<int32_t>(board.entity_at[on_board ? target_cell : 0]);
    const bool holds_unit = on_board && target_slot != kAbsent;
    const int32_t slot = gather_index(target_slot, board.entity_capacity);
    const int8_t owner = holds_unit ? board.owner[slot] : kOwnerNeutral;
    const bool own_attackable = owner >= 0 && rules.is_type(board.unit_type[slot], kAttackableByOwner);
    return can_attack(table, actor, static_cast<int8_t>(own_attackable ? owner + kPlayers : owner), aimed);
}

__device__ inline uint32_t splash_ask(const UnitTable& table, const Extension& rules, int actor_type, int32_t player, int32_t cell, int32_t target_cell, int32_t width, int32_t cells) {
    const int32_t x = floor_mod(cell, width);
    const int32_t y = floor_div(cell, width);
    const int32_t near_x = floor_mod(target_cell, width);
    const int32_t near_y = floor_div(target_cell, width);
    const bool aimed = rules.is(actor_type, kSplashes) && table.flag(actor_type, kCanAttack) && target_cell >= 0 && target_cell < cells && rules.aims_at(actor_type, wrapping_sub(near_x, x), wrapping_sub(near_y, y));
    return ask_word(aimed, false, player, padded_centre(near_x + (near_x > x) - (near_x < x), near_y + (near_y > y) - (near_y < y), width));
}

template <typename Slot, typename Cell>
__device__ int32_t attack_damage(const Member<Slot, Cell>& member, int32_t, const NoExtension&) {
    return member.content.timing(member.actor_type, kUnitAttackDamage);
}

template <typename Slot, typename Cell>
__device__ int32_t attack_damage(const Member<Slot, Cell>& member, int32_t victim_slot, const Extension& rules) {
    return rules.damage(member.actor_type, clip(member.state.unit_type[victim_slot], 0, member.size.types - 1));
}

template <typename Slot, typename Cell>
__device__ void splash_complete(const Member<Slot, Cell>& member, Row& row, const Extension& rules) {
    const LaneState<Slot, Cell>& state = member.state;
    const Extents& size = member.size;
    const int lane = threadIdx.x % 32;
    const int32_t x = floor_mod(member.retained.cell, size.width);
    const int32_t y = floor_div(member.retained.cell, size.width);
    const int32_t near_x = floor_mod(member.retained.target_cell, size.width);
    const int32_t near_y = floor_div(member.retained.target_cell, size.width);
    const int32_t step_x = (near_x > x) - (near_x < x);
    const int32_t step_y = (near_y > y) - (near_y < y);
    const int32_t near = (1 - step_y) * 3 + 1 - step_x;
    const int32_t index = lane == 0 ? near : lane == near ? 0 : lane;
    const int32_t area_x = near_x + step_x + index % 3 - 1;
    const int32_t area_y = near_y + step_y + index / 3 - 1;

    if (lane >= 9 || area_x < 0 || area_x >= size.width || area_y < 0 || area_y >= size.height) {
        return;
    }

    const int32_t cell = area_y * size.width + area_x;
    const int32_t occupant = static_cast<int32_t>(state.entity_at[cell]);
    const int32_t victim = gather_index(occupant, size.entities);
    const int32_t damage = rules.damage(member.actor_type, clip(state.unit_type[victim], 0, size.types - 1));

    if (occupant == kAbsent || damage <= 0) {
        return;
    }

    const int32_t hit_points_left = wrapping_sub(static_cast<int32_t>(state.hit_points[victim]), damage);
    state.hit_points[victim] = static_cast<int16_t>(hit_points_left);

    if (lane == 0) {
        member.record(row, kHitRecord);
        row.target_slot = occupant;
        row.target_birth = state.birth[victim];
        row.amount = damage;
    }

    if (hit_points_left > 0) {
        return;
    }

    if (lane == 0) {
        member.record(row, kDeathRecord);
        row.death_slot = occupant;
        row.death_birth = state.birth[victim];
        row.death_owner = state.owner[victim];
        row.death_unit_type = state.unit_type[victim];
    }

    state.entity_at[cell] = static_cast<Slot>(kAbsent);
    state.remove(victim);
}

template <typename Slot, typename Cell, typename Rules>
__device__ Removal attack_complete(const Member<Slot, Cell>& member, Row& row, const Rules& rules) {
    if constexpr (kExtended<Rules>) {
        if (rules.is(member.actor_type, kSplashes)) {
            splash_complete(member, row, rules);
            return Removal{false, 0};
        }
    }

    const LaneState<Slot, Cell>& state = member.state;
    const Extents& size = member.size;
    const int32_t occupant = static_cast<int32_t>(state.entity_at[clip(member.retained.target_cell, 0, size.cells - 1)]);
    const bool hit = member.performs(kKindAttack) && occupant != kAbsent;
    const int32_t victim = hit ? occupant : 0;
    const int32_t damage = attack_damage(member, gather_index(victim, size.entities), rules);
    const int32_t victim_slot = gather_index(victim, size.entities);
    const int32_t hit_points_left = wrapping_sub(static_cast<int32_t>(state.hit_points[victim_slot]), damage);
    const int32_t target_birth = state.birth[victim_slot];
    member.write(state.hit_points, victim, size.entities, hit, hit_points_left);

    if (hit) {
        member.record(row, kHitRecord);
        row.target_slot = victim;
        row.target_birth = target_birth;
        row.amount = damage;
    }

    return Removal{hit && hit_points_left <= 0, victim};
}

}
