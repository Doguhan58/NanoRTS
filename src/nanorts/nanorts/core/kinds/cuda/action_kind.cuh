#pragma once

#include <cstdint>
#include <type_traits>

#include "../../cuda/board.cuh"
#include "../../cuda/events.cuh"
#include "../../cuda/state.cuh"
#include "../../cuda/units.cuh"

namespace nanorts::core {

struct NoExtension {};

enum ExtensionFlag : int32_t {
    kKeepsPlayerAlive = 1 << 0,
    kAttackableByOwner = 1 << 1,
    kSplashes = 1 << 2,
    kSplashTarget = 1 << 3,
    kPlaced = 1 << 4,
    kZoneAnchor = 1 << 5,
    kKeptAwayFrom = 1 << 6,
};

__host__ __device__ constexpr int32_t extension_flags_at(int32_t types) {
    return 1 + types * types;
}

__host__ __device__ constexpr int32_t extension_patterns_at(int32_t types) {
    return extension_flags_at(types) + types;
}

__host__ __device__ constexpr int32_t extension_offsets_at(int32_t types) {
    return extension_patterns_at(types) + 2 * types;
}

constexpr int32_t kAreaCells = 9;

constexpr int32_t kCountsEnemy = 1 << 16;

struct Extension {
    const int32_t* row;
    int32_t types;
    int32_t disc_cells;

    __device__ int32_t damage(int attacker, int victim) const {
        return row[1 + attacker * types + victim];
    }

    __device__ bool is(int type, int32_t flag) const {
        return (row[extension_flags_at(types) + type] & flag) != 0;
    }

    __device__ bool is_type(int32_t type, int32_t flag) const {
        return type >= 0 && type < types && is(type, flag);
    }

    __device__ bool aims_at(int type, int32_t dx, int32_t dy) const {
        const int32_t radius = row[0];

        if (dx < -radius || dx > radius || dy < -radius || dy > radius) {
            return false;
        }

        const int32_t column = (dy + radius) * (2 * radius + 1) + dx + radius;
        return (static_cast<uint32_t>(row[extension_patterns_at(types) + 2 * type + column / 32]) >> (column % 32)) & 1u;
    }

    __device__ int32_t offset(int32_t index) const {
        return row[extension_offsets_at(types) + index];
    }
};

constexpr uint32_t kAsks = 1u;

constexpr uint32_t kAsksPlacement = 2u;

constexpr int kAskPlayerShift = 2;

constexpr int kAskCentreShift = 3;

__device__ inline int32_t padded_centre(int32_t x, int32_t y, int32_t width) {
    return (y + 1) * (width + 2) + x + 1;
}

__device__ inline uint32_t ask_word(bool asks, bool placement, int32_t player, int32_t centre) {
    return asks ? static_cast<uint32_t>(centre) << kAskCentreShift | static_cast<uint32_t>(player) << kAskPlayerShift | (placement ? kAsksPlacement : 0u) | kAsks : 0u;
}

constexpr int32_t kOwnVote = 1;

constexpr int32_t kEnemyVote = 2;

template <typename Slot, typename Cell>
__device__ int32_t stencil_votes(const LaneState<Slot, Cell>& state, const Extents& size, const Extension& rules, int32_t first, int32_t count, int32_t x, int32_t y, int32_t player, int32_t own_flag, int32_t enemy_flag) {
    const int lane = threadIdx.x % 32;
    int32_t votes = 0;

#pragma unroll 1
    for (int32_t base = 0; base < count; base += 32) {
        const int32_t index = base + lane;
        bool own = false;
        bool enemy = false;

        if (index < count) {
            const int32_t offset = rules.offset(first + index);
            const int32_t near_x = x + static_cast<int8_t>(offset & 0xff);
            const int32_t near_y = y + static_cast<int8_t>((offset >> 8) & 0xff);

            if (near_x >= 0 && near_x < size.width && near_y >= 0 && near_y < size.height) {
                const int32_t occupant = static_cast<int32_t>(state.entity_at[near_y * size.width + near_x]);
                const int32_t slot = gather_index(occupant, size.entities);
                const int32_t unit_owner = occupant == kAbsent ? kAbsent : state.owner[slot];
                const int32_t unit_type = state.unit_type[slot];
                own = unit_owner == player && rules.is_type(unit_type, own_flag);
                enemy = unit_owner == kPlayers - 1 - player && (offset & kCountsEnemy) != 0 && rules.is_type(unit_type, enemy_flag);
            }
        }

        votes |= (__any_sync(kWarp, own) ? kOwnVote : 0) | (__any_sync(kWarp, enemy) ? kEnemyVote : 0);
    }

    return votes;
}

template <typename Rules>
inline constexpr bool kExtended = std::is_same_v<Rules, Extension>;

enum Column : int {
    kCanMove,
    kCanHarvest,
    kIsResource,
    kIsStockpile,
    kCanAttack,
    kAttackRange,
    kCost,
    kProduces,
};

struct UnitTable {
    const int32_t* rows;
    int types;

    __device__ int32_t at(int type, int column) const {
        return rows[type * (kProduces + types) + column];
    }

    __device__ bool flag(int type, int column) const {
        return at(type, column) != 0;
    }

    __device__ bool produces(int producer, int produced) const {
        return flag(producer, kProduces + produced);
    }
};

struct Actor {
    int unit_type;
    int8_t owner;
    int32_t carried;
};

enum Timing : int {
    kUnitMoveTime,
    kUnitHarvestTime,
    kUnitAttackTime,
    kUnitProduceTime,
    kUnitHitPoints,
    kUnitAttackDamage,
    kUnitHarvestAmount,
    kTimings,
};

struct Content {
    UnitTable table;
    const int32_t* timings;

    __device__ int32_t timing(int type, int column) const {
        return timings[type * kTimings + column];
    }

    __device__ int known_type(int32_t produced_type) const {
        return clip(produced_type, 0, table.types - 1);
    }
};

struct RetainedActor {
    int32_t kind;
    int32_t direction;
    int32_t target_cell;
    int32_t produced_type;
    int32_t birth;
    int32_t owner;
    int32_t unit_type;
    int32_t cell;
    int32_t carried;
};

struct Removal {
    bool when;
    int32_t slot;
};

template <typename Slot, typename Cell>
struct Member {
    const LaneState<Slot, Cell>& state;
    const Extents& size;
    const Content& content;
    int32_t slot;
    RetainedActor retained;
    int actor_type;
    int player;
    bool alive;
    int32_t destination;
    Neighbour neighbour;
    bool leader;

    __device__ bool performs(int32_t code) const {
        return retained.kind == code;
    }

    template <typename T, typename V>
    __device__ void write(T* leaf, int32_t index, int32_t extent, bool when, V value) const {
        __syncwarp();

        if (leader && when && is_in_range(index, extent)) {
            leaf[index] = static_cast<T>(value);
        }
    }

    __device__ void increment(int32_t* counter, int32_t index, int32_t extent, bool when) const {
        __syncwarp();

        if (leader && when && is_in_range(index, extent)) {
            counter[index] = wrapping_add(counter[index], 1);
        }
    }

    __device__ void record(Row& row, int flag) const {
        row.flags |= flag;
        row.actor_birth = retained.birth;
        row.actor_owner = retained.owner;
        row.actor_unit_type = retained.unit_type;
    }
};

}
