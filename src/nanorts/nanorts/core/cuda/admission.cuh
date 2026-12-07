#pragma once

#include <cstdint>

#include "../kinds/cuda/action_kind.cuh"
#include "../kinds/cuda/attack.cuh"
#include "../kinds/cuda/harvest.cuh"
#include "../kinds/cuda/move.cuh"
#include "../kinds/cuda/none.cuh"
#include "../kinds/cuda/produce.cuh"
#include "../kinds/cuda/return_.cuh"
#include "ranking.cuh"
#include "reservations.cuh"
#include "state.cuh"

namespace nanorts::core {

struct Command {
    int32_t kind;
    int32_t direction;
    int32_t none_duration;
    int32_t target_cell;
    int32_t produced_type;
};

struct Admitted {
    int32_t* harvest;
    int32_t* return_;
    int32_t* produce;
    int32_t* attack_by_target_owner;
};

constexpr int kTargetOwners = 3;

constexpr int32_t kParkedRequestWords = 6;

__host__ __device__ constexpr int32_t admitted_words(int32_t types) {
    return kPlayers * (2 + kTargetOwners + types);
}

__device__ inline Admitted admitted_in(int32_t* tallies) {
    return Admitted{tallies, tallies + kPlayers, tallies + kPlayers * (2 + kTargetOwners), tallies + 2 * kPlayers};
}

struct CommandTable {
    const int32_t* kind;
    const int32_t* direction;
    const int32_t* none_duration;
    const int32_t* target_cell;
    const int32_t* produced_type;
    const int32_t* request_order;

    template <typename Slot, typename Cell>
    __device__ int32_t listed_kind(const LaneState<Slot, Cell>&, const Extents&, int32_t local, bool live) const {
        return live ? kind[local] : kKindAbsent;
    }

    __device__ int32_t requested(int32_t local, bool issues) const {
        return issues ? request_order[local] : kAbsent;
    }

    template <typename Slot, typename Cell>
    __device__ Command at(const LaneState<Slot, Cell>&, const Extents&, int32_t local) const {
        return Command{kind[local], direction[local], none_duration[local], target_cell[local], produced_type[local]};
    }
};

__device__ inline uint64_t request_key(const Extents& size, int32_t local, int32_t requested, int32_t birth) {
    const int rank_bits = max(1, 32 - __clz(size.capacity - 1));
    const int32_t rank = clip(requested == kAbsent ? 0 : requested, 0, (1 << rank_bits) - 1);
    const int32_t player = local >= size.capacity;
    return ranked_entry((player << rank_bits) | rank, birth, local);
}

__device__ inline bool claims_position(int32_t kind) {
    return kind == kKindMove || kind == kKindProduce;
}

__device__ inline Reservation reservation(const Content& content, int32_t width, int32_t cell, int32_t owner, int32_t kind, int32_t direction, int32_t produced_type, bool has_action) {
    return Reservation{
        has_action && claims_position(kind),
        reserved_position(cell, direction, width),
        has_action && kind == kKindProduce ? produce_cost(content, produced_type) : 0,
        clip(owner, 0, kPlayers - 1),
    };
}

__device__ inline int32_t action_duration(const Content& content, int32_t unit_type, int32_t kind, int32_t requested_none_duration, int32_t produced_type) {
    const int actor_type = clip(unit_type, 0, content.table.types - 1);

    switch (kind) {
        case kKindNone:
            return none_duration(requested_none_duration);
        case kKindMove:
            return move_duration(content, actor_type);
        case kKindHarvest:
            return harvest_duration(content, actor_type);
        case kKindReturn:
            return return_duration(content, actor_type);
        case kKindProduce:
            return produce_duration(content, produced_type);
        case kKindAttack:
            return attack_duration(content, actor_type);
        default:
            return 0;
    }
}

template <typename Slot>
__device__ bool can_execute_action(const Content& content, const Board<Slot>& board, const Actor& actor, int32_t balance, int32_t cell, const Command& command) {
    const Neighbour adjacent = directed_neighbour(board, cell, command.direction);

    switch (command.kind) {
        case kKindNone:
            return none_is_valid();
        case kKindMove:
            return move_is_valid(content.table, actor, adjacent);
        case kKindHarvest:
            return harvest_is_valid(content.table, actor, adjacent);
        case kKindReturn:
            return return_is_valid(content.table, actor, adjacent);
        case kKindProduce:
            return produce_type_is_valid(content.table, actor, balance, command.produced_type) && adjacent.free;
        case kKindAttack:
            return attack_is_valid(content.table, board, actor, cell, command.target_cell);
        default:
            return false;
    }
}

template <typename Slot>
__device__ bool can_execute_action(const Content& content, const Board<Slot>& board, const Actor& actor, int32_t balance, int32_t cell, const Command& command, const NoExtension&, bool) {
    return can_execute_action(content, board, actor, balance, cell, command);
}

template <typename Slot>
__device__ bool can_execute_action(const Content& content, const Board<Slot>& board, const Actor& actor, int32_t balance, int32_t cell, const Command& command, const Extension& rules, bool verdict) {
    if (command.kind == kKindAttack) {
        return attack_is_valid(content.table, board, actor, cell, command.target_cell, rules) && verdict;
    }

    return can_execute_action(content, board, actor, balance, cell, command) && verdict;
}

template <typename Slot, typename Cell>
__device__ uint32_t warp_ask(const LaneState<Slot, Cell>& state, const Extents& size, const Content& content, const Extension& rules, int32_t slot, const Command& command) {
    const int32_t unit_type = clip(state.unit_type[slot], 0, size.types - 1);
    const int32_t cell = static_cast<int32_t>(state.cell[slot]);
    const int32_t player = clip(state.owner[slot], 0, kPlayers - 1);

    if (command.kind == kKindProduce) {
        return placement_ask(content.table, rules, unit_type, player, cell, size.width, command.direction, command.produced_type);
    }

    return command.kind == kKindAttack ? splash_ask(content.table, rules, unit_type, player, cell, command.target_cell, size.width, size.cells) : 0u;
}

template <typename Slot, typename Cell>
__device__ bool checked_by_warp(const LaneState<Slot, Cell>& state, const Extents& size, const Extension& rules, uint32_t ask) {
    bool verdict = true;

#pragma unroll 1
    for (unsigned asking = __ballot_sync(kWarp, ask != 0); asking != 0; asking &= asking - 1) {
        const int from = __ffs(asking) - 1;
        const uint32_t asked = __shfl_sync(kWarp, ask, from);
        const bool placement = (asked & kAsksPlacement) != 0;
        const int32_t centre = static_cast<int32_t>(asked >> kAskCentreShift);
        const int32_t player = static_cast<int32_t>((asked >> kAskPlayerShift) & 1u);
        const int32_t votes = stencil_votes(state, size, rules, placement ? kAreaCells : 0, placement ? rules.disc_cells : kAreaCells, centre % (size.width + 2) - 1, centre / (size.width + 2) - 1, player, placement ? kZoneAnchor : 0, placement ? kKeptAwayFrom : kSplashTarget);
        const bool holds = placement ? votes == kOwnVote : (votes & kEnemyVote) != 0;

        if (static_cast<int>(threadIdx.x % 32) == from) {
            verdict = holds;
        }
    }

    return verdict;
}

template <typename Slot, typename Cell>
__device__ bool position_is_blocked(const LaneState<Slot, Cell>& state, const Extents& size, int32_t position) {
    const int32_t cell = gather_index(position, size.cells);
    return state.terrain[cell] != 0 || static_cast<int32_t>(state.entity_at[cell]) != kAbsent;
}

template <typename Slot, typename Cell>
__device__ void count_admitted(const LaneState<Slot, Cell>& state, const Extents& size, const Admitted& admitted, int32_t player, int32_t kind, const Command& command) {
    if (kind == kKindHarvest) {
        atomicAdd(&admitted.harvest[player], 1);
    } else if (kind == kKindReturn) {
        atomicAdd(&admitted.return_[player], 1);
    } else if (kind == kKindProduce) {
        atomicAdd(&admitted.produce[player * size.types + clip(command.produced_type, 0, size.types - 1)], 1);
    } else if (kind == kKindAttack) {
        const int32_t occupant = static_cast<int32_t>(state.entity_at[clip(command.target_cell, 0, size.cells - 1)]);
        const int32_t target_owner = occupant == kAbsent ? kAbsent : static_cast<int32_t>(state.owner[clip(occupant, 0, size.entities - 1)]);
        const int32_t target_owner_index = target_owner + 1;

        if (target_owner_index >= 0 && target_owner_index < kTargetOwners) {
            atomicAdd(&admitted.attack_by_target_owner[player * kTargetOwners + target_owner_index], 1);
        }
    }
}

template <typename Slot, typename Cell>
__device__ void count_admitted(const LaneState<Slot, Cell>& state, const Extents& size, const Admitted& admitted, int32_t player, int32_t kind, const Command& command, const NoExtension&, int32_t) {
    count_admitted(state, size, admitted, player, kind, command);
}

template <typename Slot, typename Cell>
__device__ void count_admitted(const LaneState<Slot, Cell>& state, const Extents& size, const Admitted& admitted, int32_t player, int32_t kind, const Command& command, const Extension& rules, int32_t slot) {
    if (kind == kKindAttack && rules.is(clip(state.unit_type[slot], 0, size.types - 1), kSplashes)) {
        atomicAdd(&admitted.attack_by_target_owner[player * kTargetOwners + (kPlayers - 1 - player) + 1], 1);
        return;
    }

    count_admitted(state, size, admitted, player, kind, command);
}

template <typename Slot, typename Cell>
__device__ PendingClaim pending_claim(const LaneState<Slot, Cell>& state, const Extents& size, const Content& content, int32_t slot) {
    const int32_t held_kind = state.pending_kind[slot];
    return PendingClaim{
        reservation(content, size.width, static_cast<int32_t>(state.cell[slot]), state.owner[slot], held_kind, state.pending_direction[slot], state.pending_produced_type[slot], held_kind != kKindAbsent),
        action_duration(content, state.unit_type[slot], held_kind, state.pending_none_duration[slot], state.pending_produced_type[slot]),
    };
}

template <typename Slot, typename Cell>
__device__ void assign_pending_action(const LaneState<Slot, Cell>& state, int32_t slot, const Command& command, const Resolved& resolved, int32_t time, int32_t requested_duration, int32_t order) {
    const int32_t kind = resolved.kind;
    const int32_t duration = kind == kKindNone ? resolved.none_duration : requested_duration;
    const bool keeps_direction = kind == kKindMove || kind == kKindHarvest || kind == kKindReturn || kind == kKindProduce;
    state.pending_kind[slot] = static_cast<int8_t>(kind);
    state.pending_direction[slot] = static_cast<int8_t>(keeps_direction ? command.direction : kAbsent);
    state.pending_none_duration[slot] = kind == kKindNone ? resolved.none_duration : 0;
    state.pending_target_cell[slot] = static_cast<Cell>(kind == kKindAttack ? command.target_cell : kAbsent);
    state.pending_produced_type[slot] = static_cast<int8_t>(kind == kKindProduce ? command.produced_type : kAbsent);
    state.pending_issued_at[slot] = time;
    state.pending_completes_at[slot] = wrapping_add(time, duration);
    state.pending_order[slot] = order;
}

template <typename Slot, typename Cell, typename Rules>
__device__ RequestedAction checked_request(const LaneState<Slot, Cell>& state, const Extents& size, const Content& content, int32_t slot, const Command& command, const Rules& rules, bool verdict) {
    const int32_t unit_type = state.unit_type[slot];
    const int32_t cell = static_cast<int32_t>(state.cell[slot]);
    const int32_t owner = state.owner[slot];
    const Actor actor{clip(unit_type, 0, size.types - 1), state.owner[slot], state.carried_resources[slot]};
    const int32_t balance = state.player_resources[clip(owner, 0, kPlayers - 1)];

    const int32_t requested_duration = action_duration(content, unit_type, command.kind, command.none_duration, command.produced_type);
    const bool legal = can_execute_action(content, state.board(size), actor, balance, cell, command, rules, verdict);
    int32_t kind = legal ? command.kind : kKindNone;
    int32_t none_duration = legal ? command.none_duration : requested_duration;
    const int32_t reserved = reserved_position(cell, command.direction, size.width);

    if (claims_position(kind) && position_is_blocked(state, size, reserved)) {
        kind = kKindNone;
        none_duration = requested_duration;
    }

    return RequestedAction{
        kind, none_duration, requested_duration, reservation(content, size.width, cell, owner, kind, command.direction, command.produced_type, true), state.birth[slot],
    };
}

struct Admissions {
    unsigned appending;
    unsigned ordered;
};

template <typename Slot, typename Cell, typename Rules>
__device__ Admissions admit_claimless(const LaneState<Slot, Cell>& state, const Extents& size, const Content& content, const Admitted& admitted, int32_t time, int32_t next_order, Slot* appended, int32_t* parked, bool issues, int32_t slot, const Command& command, const Rules& rules) {
    RequestedAction request{};
    bool appends = false;

    bool verdict = true;

    if constexpr (kExtended<Rules>) {
        verdict = checked_by_warp(state, size, rules, issues ? warp_ask(state, size, content, rules, slot, command) : 0u);
    }

    if (issues) {
        request = checked_request(state, size, content, slot, command, rules, verdict);
        count_admitted(state, size, admitted, (slot - size.neutral) / size.capacity, request.kind, command, rules, slot);
        appends = state.pending_order[slot] == kAbsent;
    }

    const unsigned appending = __ballot_sync(kWarp, appends);
    const int32_t appended_before = __popc(appending & lanes_below());
    const bool ordered = issues && (!appends || may_conflict(request.reservation));

    if (appends) {
        appended[appended_before] = static_cast<Slot>(slot);
    }

    if (ordered) {
        int32_t* row = parked + (threadIdx.x % 32) * kParkedRequestWords;
        row[0] = request.kind | (request.reservation.player << 8);
        row[1] = request.none_duration;
        row[2] = request.duration;
        row[3] = request.reservation.position;
        row[4] = request.reservation.cost;
        row[5] = request.birth;
    }

    if (issues && !ordered) {
        assign_pending_action(state, slot, command, Resolved{request.kind, request.none_duration, 0}, time, request.duration, wrapping_add(next_order, appended_before));
    }

    return Admissions{appending, __ballot_sync(kWarp, ordered)};
}

template <typename Slot, typename Cell>
__device__ void admit_one(const LaneState<Slot, Cell>& state, const Extents& size, const Content& content, const Slot* entries, int32_t count, Strategy strategy, draws::Key root, int32_t time, int32_t next_order, int32_t& alternating_count, const int32_t* parked, int32_t slot, const Command& command) {
    const int32_t kind = parked[0] & 0xff;
    const RequestedAction request{kind, parked[1], parked[2], Reservation{claims_position(kind), parked[3], parked[4], parked[0] >> 8}, parked[5]};
    const Resolved resolved = resolve(state, size, entries, count, strategy, root, time, alternating_count, request, [&](int32_t entry) { return pending_claim(state, size, content, entry); });

    const int32_t held_order = state.pending_order[slot];
    const int32_t order = held_order == kAbsent ? next_order : held_order;

    if (threadIdx.x % 32 == 0) {
        assign_pending_action(state, slot, command, resolved, time, request.duration, order);
    }

    __syncwarp();
}

}
