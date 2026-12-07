#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../kinds/cuda/action_kind.cuh"
#include "../kinds/cuda/attack.cuh"
#include "../kinds/cuda/harvest.cuh"
#include "../kinds/cuda/move.cuh"
#include "../kinds/cuda/none.cuh"
#include "../kinds/cuda/produce.cuh"
#include "../kinds/cuda/return_.cuh"
#include "board.cuh"
#include "nanorts_ffi.cuh"

namespace {

namespace ffi = xla::ffi;
using namespace nanorts::classic::core;

constexpr int kWarpsPerBlock = 8;
constexpr int kBlocksPerSm = 6;
constexpr int kWarpsPerPlayer = kWarpsPerBlock / kPlayers;
static_assert(kWarpsPerBlock % kPlayers == 0);
constexpr int kKinds = 6;
constexpr unsigned kAllLanes = 0xffffffffu;

constexpr int kMoveColumn = kKinds;
constexpr int kHarvestColumn = kMoveColumn + kDirections;
constexpr int kReturnColumn = kHarvestColumn + kDirections;
constexpr int kProduceDirectionColumn = kReturnColumn + kDirections;
constexpr int kProduceTypeColumn = kProduceDirectionColumn + kDirections;

constexpr int kWordBits = 32;
constexpr int kWords = 3;

struct TypeFacts {
    uint32_t flags;
    int32_t range_squared;
    uint32_t produces;
    int32_t cost;
};

constexpr uint32_t kFactMove = 1u << kCanMove;
constexpr uint32_t kFactHarvest = 1u << kCanHarvest;
constexpr uint32_t kFactResource = 1u << kIsResource;
constexpr uint32_t kFactStockpile = 1u << kIsStockpile;
constexpr uint32_t kFactAttack = 1u << kCanAttack;
constexpr uint32_t kFactFlags = (1u << kAttackRange) - 1u;

constexpr int kLeanRadius = 3;
constexpr int kLeanMargin = kLeanRadius + 1;
constexpr unsigned kDirectionBits = (1u << kDirections) - 1u;

constexpr int disc_entries(int radius) {
    int entries = 0;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            entries += dx * dx + dy * dy <= radius * radius;
        }
    }

    return entries;
}

static_assert((2 * kLeanRadius + 1) * (2 * kLeanRadius + 1) <= 2 * kWordBits);
static_assert(disc_entries(kLeanRadius) <= kWordBits);

constexpr int64_t kSharedBytes = 48 * 1024;
constexpr int kListUnroll = 4;
constexpr int32_t kListedWindow = static_cast<int32_t>((kSharedBytes - 4 * kWarpsPerBlock - kWordBits * static_cast<int64_t>(sizeof(TypeFacts))) / 3 / (kWarpsPerBlock * 32) * (kWarpsPerBlock * 32));
static_assert(kListedWindow <= INT16_MAX);
static_assert(kSharedBytes / 3 + kLeanMargin <= INT16_MAX);

template <typename T>
struct Lanes {
    const T* data;
    int64_t stride;

    __device__ const T* at(int64_t lane) const {
        return data + lane * stride;
    }
};

struct Inputs {
    Lanes<int32_t> birth;
    Lanes<int8_t> unit_type;
    Lanes<int8_t> owner;
    Lanes<int32_t> carried;
    Lanes<void> cell;
    Lanes<void> entity_at;
    Lanes<int32_t> resources;
    Lanes<uint8_t> terrain;
    Lanes<int32_t> table;
};

struct Extents {
    int32_t width;
    int32_t height;
    int32_t cells;
    int32_t entities;
    int32_t neutral;
    int32_t owned;
    int32_t types;
    int32_t offsets;
    int32_t side;
    int32_t radius;
    int32_t columns;
};

template <>
__device__ const void* Lanes<void>::at(int64_t lane) const {
    return static_cast<const char*>(data) + lane * stride;
}

constexpr int kByteBits = 8;

struct Disc {
    uint32_t lanes[kWordBits];
    int8_t window_x[2 * kWordBits];
    int8_t window_y[2 * kWordBits];
};

struct OwnedUnit {
    Actor actor;
    int32_t cell;
};

struct alignas(8) LeanUnit {
    int16_t x;
    int16_t y;
    int8_t unit_type;
    int8_t owner;
    int8_t carried_sign;
};

static_assert(sizeof(LeanUnit) == sizeof(int32_t) + sizeof(int32_t));

struct LeanActor {
    int32_t x;
    int32_t y;
    int unit_type;
    int8_t owner;
    int32_t carried_sign;
};

struct LeanLane {
    int32_t step_x;
    int32_t step_y;
    int32_t disc_x;
    int32_t disc_y;
    int32_t disc_distance;
    uint32_t low_entry;
    uint32_t high_entry;
    int32_t cost;
};

__host__ __device__ int32_t facts_for(bool lean, const Extents& size) {
    return lean ? size.types : 0;
}

struct Listing {
    int32_t* warp_count;
    TypeFacts* facts;
    int16_t* listed;
    int8_t* actor_type;

    __host__ __device__ static int32_t window(const Extents& size) {
        return size.owned < kListedWindow ? size.owned : kListedWindow;
    }

    static unsigned windows(const Extents& size) {
        return size.owned > kListedWindow ? static_cast<unsigned>((size.owned + kListedWindow - 1) / kListedWindow) : 1u;
    }

    static int64_t bytes(const Extents& size, int32_t facts) {
        return 4 * kWarpsPerBlock + int64_t{facts} * static_cast<int64_t>(sizeof(TypeFacts)) + int64_t{window(size)} * (2 + 1);
    }

    __device__ static Listing at(char* base, int32_t window, int32_t facts) {
        int32_t* warp_count = reinterpret_cast<int32_t*>(base);
        TypeFacts* type_facts = reinterpret_cast<TypeFacts*>(warp_count + kWarpsPerBlock);
        int16_t* listed = reinterpret_cast<int16_t*>(type_facts + facts);
        return Listing{warp_count, type_facts, listed, reinterpret_cast<int8_t*>(listed + window)};
    }
};

template <typename Slot, bool kLean>
struct Staged {
    int32_t* warp_count;
    TypeFacts* facts;
    LeanUnit* unit;
    int32_t* listed_carried;
    int32_t* listed_cell;
    Slot* entity_at;
    int16_t* listed;
    int8_t* actor_type;
    int8_t* unit_type;
    int8_t* owner;
    uint8_t* terrain;

    static int64_t bytes(const Extents& size) {
        return 4 * kWarpsPerBlock + int64_t{facts_for(kLean, size)} * static_cast<int64_t>(sizeof(TypeFacts)) + int64_t{size.owned} * (4 + 4 + 2 + 1) + int64_t{size.cells} * (sizeof(Slot) + 1) + int64_t{size.entities} * 2;
    }

    __device__ static Staged at(char* base, const Extents& size) {
        Staged staged;
        staged.warp_count = reinterpret_cast<int32_t*>(base);
        staged.facts = reinterpret_cast<TypeFacts*>(staged.warp_count + kWarpsPerBlock);
        staged.unit = reinterpret_cast<LeanUnit*>(staged.facts + facts_for(kLean, size));
        staged.listed_carried = reinterpret_cast<int32_t*>(staged.unit);
        staged.listed_cell = staged.listed_carried + size.owned;
        staged.entity_at = reinterpret_cast<Slot*>(staged.listed_cell + size.owned);
        staged.listed = reinterpret_cast<int16_t*>(staged.entity_at + size.cells);
        staged.actor_type = reinterpret_cast<int8_t*>(staged.listed + size.owned);
        staged.unit_type = staged.actor_type + size.owned;
        staged.owner = staged.unit_type + size.entities;
        staged.terrain = reinterpret_cast<uint8_t*>(staged.owner + size.entities);
        return staged;
    }

    __device__ Listing listing() const {
        return Listing{warp_count, facts, listed, actor_type};
    }
};

template <typename Slot>
__device__ int8_t owner_at(const Board<Slot>& board, int32_t cell) {
    const int32_t occupant = static_cast<int32_t>(board.entity_at[cell]);
    return occupant == kAbsent ? kOwnerNeutral : board.owner[clip(occupant, 0, board.entity_capacity - 1)];
}

template <typename Cell>
__device__ OwnedUnit listed_unit_at(const Inputs& inputs, int64_t environment, const Extents& size, int32_t local, int8_t actor_type) {
    const int32_t slot = size.neutral + local;
    return OwnedUnit{
        Actor{actor_type, inputs.owner.at(environment)[slot], inputs.carried.at(environment)[slot]},
        static_cast<int32_t>(static_cast<const Cell*>(inputs.cell.at(environment))[slot]),
    };
}

struct Rows {
    using Element = uint8_t;
    static constexpr bool kLiveExtent = true;
    static constexpr bool kListsAvailable = false;
    static constexpr bool kLeanOnly = false;
    static constexpr uint32_t kIdle = 0;
    uint8_t* row;
    int32_t columns;

    __device__ static int32_t row_bytes(const Extents& size) {
        return size.columns;
    }

    __device__ Rows(uint8_t* out, int64_t slot, const Extents& size) : row(out + slot * size.columns), columns(size.columns) {}

    __device__ void put(int first, bool in_row, bool bit, int lane) {
        if (in_row) {
            row[first + lane] = bit;
        }
    }

    __device__ void store(int) {}

    __device__ void put_row(uint64_t head, uint64_t window, int attack_column, int lane) {
        const uint64_t low = head | window << attack_column;
        const uint64_t high = window >> (2 * kWordBits - attack_column);
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int column = part * kWordBits + lane;

            if (column < columns) {
                row[column] = static_cast<uint8_t>(((part < 2 ? low : high) >> (column % (2 * kWordBits))) & 1u);
            }
        }
    }
};

struct Words {
    using Element = uint32_t;
    static constexpr bool kLiveExtent = false;
    static constexpr bool kListsAvailable = false;
    static constexpr bool kLeanOnly = false;
    static constexpr uint32_t kIdle = 0;
    uint32_t* words;
    uint32_t word = 0;

    __device__ static int32_t row_bytes(const Extents&) {
        return kWords * static_cast<int32_t>(sizeof(uint32_t));
    }

    __device__ Words(uint32_t* out, int64_t slot, const Extents&) : words(out + slot * kWords) {}

    __device__ void put(int first, bool in_row, bool bit, int lane) {
        const uint32_t ballot = __ballot_sync(kAllLanes, in_row && bit);
        const int shift = first - kWordBits * lane;
        word |= shift >= 0 ? __funnelshift_lc(0u, ballot, static_cast<unsigned>(shift)) : __funnelshift_rc(ballot, 0u, static_cast<unsigned>(-shift));
    }

    __device__ void store(int lane) {
        if (lane < kWords) {
            words[lane] = word;
        }
    }

    __device__ void put_row(uint64_t head, uint64_t window, int attack_column, int lane) {
        const uint64_t low = head | window << attack_column;
        const uint64_t high = window >> (2 * kWordBits - attack_column);

        if (lane < kWords) {
            words[lane] = static_cast<uint32_t>(lane < 2 ? low >> (kWordBits * lane) : high);
        }
    }
};

struct Mask {
    using Element = uint32_t;
    static constexpr bool kLiveExtent = false;
    static constexpr bool kListsAvailable = true;
    static constexpr bool kLeanOnly = true;
    static constexpr uint32_t kIdle = 1u << kKindNone;
    uint32_t* words;

    __device__ static int32_t row_bytes(const Extents&) {
        return kWords * static_cast<int32_t>(sizeof(uint32_t));
    }

    __device__ Mask(uint32_t* out, int64_t slot, const Extents&) : words(out + slot * kWords) {}

    __device__ void put_row(uint64_t head, uint64_t window, int, int lane) {
        const uint64_t source = lane == 0 ? head : window;

        if (lane < kWords) {
            words[lane] = static_cast<uint32_t>(lane == 2 ? source >> kWordBits : source);
        }
    }
};

static_assert(Mask::kIdle <= 0xffu);

template <typename RowForm>
__device__ bool put_produce_types(const UnitTable& table, const Actor& actor, int32_t balance, const Extents& size, bool has_free_direction, RowForm& form, int lane) {
    bool any_type = false;

    for (int base = 0; base < size.types; base += 32) {
        const int type = base + lane;
        const bool valid = type < size.types && produce_type_is_valid(table, actor, balance, type);
        form.put(kProduceTypeColumn + base, type < size.types, valid && has_free_direction, lane);
        any_type |= __any_sync(kAllLanes, valid);
    }

    return any_type;
}

template <typename RowForm, typename Slot>
__device__ bool put_attack_offsets(const Board<Slot>& board, const UnitTable& table, const OwnedUnit& unit, const Extents& size, RowForm& form, int lane) {
    const Actor& actor = unit.actor;
    const int32_t actor_x = floor_mod(unit.cell, size.width);
    const int32_t actor_y = floor_div(unit.cell, size.width);
    const int32_t attack_range = table.at(actor.unit_type, kAttackRange);
    const int attack_column = kProduceTypeColumn + size.types;
    bool any_attack = false;

    for (int base = 0; base < size.offsets; base += 32) {
        const int offset = base + lane;
        bool attack = false;

        if (offset < size.offsets) {
            const int32_t dx = offset % size.side - size.radius;
            const int32_t dy = offset / size.side - size.radius;
            const int32_t target_x = actor_x + dx;
            const int32_t target_y = actor_y + dy;
            const bool on_board = target_x >= 0 && target_x < size.width && target_y >= 0 && target_y < size.height;
            const int8_t target_owner = on_board ? owner_at(board, target_y * size.width + target_x) : kOwnerNeutral;
            attack = can_attack(table, actor, target_owner, dx * dx + dy * dy <= attack_range * attack_range);
        }

        form.put(attack_column + base, offset < size.offsets, attack, lane);
        any_attack |= __any_sync(kAllLanes, attack);
    }

    return any_attack;
}

template <typename RowForm, typename Slot>
__device__ void write_row(const Board<Slot>& board, const UnitTable& table, const OwnedUnit& unit, int32_t balance, const Extents& size, RowForm form, int lane) {
    const Actor& actor = unit.actor;

    const bool is_direction_lane = lane < kDirections;
    const Neighbour adjacent = neighbour(board, unit.cell, lane % kDirections);
    const unsigned move_directions = __ballot_sync(kAllLanes, is_direction_lane && move_is_valid(table, actor, adjacent));
    const unsigned harvest_directions = __ballot_sync(kAllLanes, is_direction_lane && harvest_is_valid(table, actor, adjacent));
    const unsigned return_directions = __ballot_sync(kAllLanes, is_direction_lane && return_is_valid(table, actor, adjacent));
    const unsigned free_directions = __ballot_sync(kAllLanes, is_direction_lane && adjacent.free);

    const bool any_type = put_produce_types(table, actor, balance, size, free_directions != 0, form, lane);

    const bool any_attack = put_attack_offsets(board, table, unit, size, form, lane);

    bool bit = false;

    if (lane < kMoveColumn) {
        const bool kind_bits[kKinds] = {none_is_valid(), move_directions != 0, harvest_directions != 0, return_directions != 0, any_type && free_directions != 0, any_attack};
        bit = kind_bits[lane];
    } else if (lane < kHarvestColumn) {
        bit = (move_directions >> (lane - kMoveColumn)) & 1u;
    } else if (lane < kReturnColumn) {
        bit = (harvest_directions >> (lane - kHarvestColumn)) & 1u;
    } else if (lane < kProduceDirectionColumn) {
        bit = (return_directions >> (lane - kReturnColumn)) & 1u;
    } else if (lane < kProduceTypeColumn) {
        bit = ((free_directions >> (lane - kProduceDirectionColumn)) & 1u) && any_type;
    }

    form.put(0, lane < kProduceTypeColumn, bit, lane);
    form.store(lane);
}

struct TableRow {
    int32_t low;
    int32_t high;
};

__device__ TableRow table_row(const UnitTable& table, int type, int lane) {
    const int columns = kProduces + table.types;
    const int32_t* row = table.rows + min(type, table.types - 1) * columns;
    return TableRow{lane < columns ? row[lane] : 0, lane + kWordBits < columns ? row[lane + kWordBits] : 0};
}

__device__ void stage_facts(TypeFacts* facts, const UnitTable& table, TableRow row, int lane) {
    for (int type = threadIdx.x / 32; type < table.types; type += kWarpsPerBlock) {
        if (type >= kWarpsPerBlock) {
            row = table_row(table, type, lane);
        }

        const unsigned low = __ballot_sync(kAllLanes, row.low != 0);
        const unsigned high = __ballot_sync(kAllLanes, row.high != 0);
        const int32_t attack_range = __shfl_sync(kAllLanes, row.low, kAttackRange);
        const int32_t cost = __shfl_sync(kAllLanes, row.low, kCost);

        if (lane == 0) {
            facts[type] = TypeFacts{low & kFactFlags, wrapping_mul(attack_range, attack_range), low >> kProduces | high << (kWordBits - kProduces), cost};
        }
    }
}

__device__ uint32_t entry_bit(int entry) {
    return entry > 0 ? 1u << (entry - 1) : 0u;
}

__device__ LeanLane lean_lane(const Disc& disc, const TypeFacts* facts, int32_t types, int lane) {
    const int direction = lane % kDirections;
    const uint32_t packed = disc.lanes[lane];
    const int32_t disc_x = static_cast<int8_t>(packed);
    const int32_t disc_y = static_cast<int8_t>(packed >> kByteBits);
    return LeanLane{direction_dx(direction), direction_dy(direction), disc_x, disc_y, disc_x * disc_x + disc_y * disc_y, entry_bit(static_cast<uint8_t>(packed >> 2 * kByteBits)), entry_bit(static_cast<uint8_t>(packed >> 3 * kByteBits)), facts[lane < types ? lane : 0].cost};
}

__device__ LeanActor locate(int32_t cell, int unit_type, int8_t owner, int32_t carried, const Extents& size) {
    return LeanActor{floor_mod(cell, size.width), clip(floor_div(cell, size.width), -kLeanMargin, size.height + kLeanMargin - 1), unit_type, owner, carried > 0 ? 1 : carried < 0 ? -1 : 0};
}

__device__ LeanUnit narrowed(const LeanActor& actor) {
    return LeanUnit{static_cast<int16_t>(actor.x), static_cast<int16_t>(actor.y), static_cast<int8_t>(actor.unit_type), actor.owner, static_cast<int8_t>(actor.carried_sign)};
}

__device__ LeanActor widened(const LeanUnit& unit) {
    return LeanActor{unit.x, unit.y, unit.unit_type, unit.owner, unit.carried_sign};
}

__device__ unsigned kind_bit(bool valid, int32_t kind) {
    return valid ? 1u << kind : 0u;
}

__device__ bool on_board(int32_t x, int32_t y, const Extents& size) {
    return x >= 0 && x < size.width && y >= 0 && y < size.height;
}

template <typename Slot>
__device__ int32_t occupant_at(const Board<Slot>& board, int32_t x, int32_t y, const Extents& size) {
    const bool inside = on_board(x, y, size);
    const int32_t occupant = static_cast<int32_t>(board.entity_at[inside ? y * size.width + x : 0]);
    return inside ? occupant : kAbsent;
}

template <typename Slot>
__device__ uint64_t disc_window(const Board<Slot>& board, const LeanActor& actor, int32_t range_squared, const Extents& size, const LeanLane& lane_constants) {
    const int32_t occupant = occupant_at(board, actor.x + lane_constants.disc_x, actor.y + lane_constants.disc_y, size);
    const int8_t occupant_owner = board.owner[clip(occupant, 0, board.entity_capacity - 1)];
    const int8_t target_owner = occupant == kAbsent ? kOwnerNeutral : occupant_owner;
    const unsigned enemies = __ballot_sync(kAllLanes, target_owner >= 0 && target_owner != actor.owner && lane_constants.disc_distance <= range_squared);
    const unsigned low = __ballot_sync(kAllLanes, (enemies & lane_constants.low_entry) != 0);
    const unsigned high = __ballot_sync(kAllLanes, (enemies & lane_constants.high_entry) != 0);
    return uint64_t{low} | uint64_t{high} << kWordBits;
}

template <typename Slot>
__device__ uint64_t full_window(const Board<Slot>& board, const LeanActor& actor, int32_t range_squared, const Extents& size, const Disc& disc, int lane) {
    uint64_t window = 0;

    for (int base = 0; base < size.offsets; base += kWordBits) {
        const int offset = base + lane;
        bool attack = false;

        if (offset < size.offsets) {
            const int32_t dx = disc.window_x[offset];
            const int32_t dy = disc.window_y[offset];
            const int32_t target_x = actor.x + dx;
            const int32_t target_y = actor.y + dy;
            const int8_t target_owner = on_board(target_x, target_y, size) ? owner_at(board, target_y * size.width + target_x) : kOwnerNeutral;
            attack = target_owner >= 0 && target_owner != actor.owner && dx * dx + dy * dy <= range_squared;
        }

        window |= uint64_t{__ballot_sync(kAllLanes, attack)} << base;
    }

    return window;
}

template <typename RowForm, typename Slot>
__device__ void write_lean_row(const Board<Slot>& board, const TypeFacts* facts, const LeanActor& actor, int32_t balance, const Extents& size, const Disc& disc, const LeanLane& lane_constants, RowForm form, int lane) {
    const TypeFacts own = facts[actor.unit_type];
    const int32_t neighbour_x = actor.x + lane_constants.step_x;
    const int32_t neighbour_y = actor.y + lane_constants.step_y;
    const bool inside = on_board(neighbour_x, neighbour_y, size);
    const int32_t neighbour_cell = inside ? neighbour_y * size.width + neighbour_x : 0;
    const int32_t occupant = static_cast<int32_t>(board.entity_at[neighbour_cell]);
    const bool occupied = inside && occupant != kAbsent;
    const bool free = inside && occupant == kAbsent && board.terrain[neighbour_cell] == 0;
    const int32_t slot = occupied ? gather_index(occupant, board.entity_capacity) : 0;
    const uint32_t neighbour_flags = occupied ? facts[clip(board.unit_type[slot], 0, board.types - 1)].flags : 0u;
    const bool harvests = (own.flags & kFactHarvest) != 0;
    const bool moves = (own.flags & kFactMove) != 0 && free;
    const bool harvest = harvests && actor.carried_sign == 0 && (neighbour_flags & kFactResource) != 0;
    const bool returns = harvests && actor.carried_sign > 0 && (neighbour_flags & kFactStockpile) != 0 && board.owner[slot] == actor.owner;
    const unsigned direction_kinds = (moves ? 1u : 0u) | (harvest ? 2u : 0u) | (returns ? 4u : 0u) | (free ? 8u : 0u);
    const unsigned adjacent = __ballot_sync(kAllLanes, (direction_kinds >> (lane / kDirections) & 1u) != 0);
    const unsigned produced_types = __ballot_sync(kAllLanes, ((own.produces >> lane) & 1u) != 0 && balance >= lane_constants.cost);
    uint64_t window = 0;

    if ((own.flags & kFactAttack) != 0) {
        window = own.range_squared <= size.radius * size.radius ? disc_window(board, actor, own.range_squared, size, lane_constants) : full_window(board, actor, own.range_squared, size, disc, lane);
    }

    const unsigned free_directions = adjacent >> (3 * kDirections);
    const unsigned kinds = kind_bit(none_is_valid(), kKindNone) | kind_bit((adjacent & kDirectionBits) != 0, kKindMove) | kind_bit((adjacent >> kDirections & kDirectionBits) != 0, kKindHarvest) | kind_bit((adjacent >> (2 * kDirections) & kDirectionBits) != 0, kKindReturn) | kind_bit(produced_types != 0 && free_directions != 0, kKindProduce) | kind_bit(window != 0, kKindAttack);
    const unsigned head_columns = kinds | (adjacent & ~(produced_types != 0 ? 0u : kDirectionBits << (3 * kDirections))) << kMoveColumn;
    const uint64_t head = uint64_t{head_columns} | uint64_t{free_directions != 0 ? produced_types : 0u} << kProduceTypeColumn;
    form.put_row(head, window, kProduceTypeColumn + size.types, lane);
}

template <uint32_t kIdle>
__device__ uint4 idle_span(uint32_t offset) {
    if constexpr (kIdle == 0) {
        return make_uint4(0u, 0u, 0u, 0u);
    } else {
        const uint32_t phase = offset % (kWords * sizeof(uint32_t));
        return make_uint4(phase == 0 ? kIdle : 0u, phase == 8 ? kIdle : 0u, phase == 4 ? kIdle : 0u, phase == 0 ? kIdle : 0u);
    }
}

template <uint32_t kIdle>
__device__ void clear_inactive(char* begin, int32_t slots, int32_t row_bytes, const int8_t* actor_type) {
    const uint32_t start = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(begin) & 15u);
    char* const aligned = begin - start;
    const uint32_t row = static_cast<uint32_t>(row_bytes);
    const uint32_t end = slots > 0 ? start + static_cast<uint32_t>(slots) * row : 0u;

    for (uint32_t span = 16 * threadIdx.x; span < end; span += 16 * blockDim.x) {
        const uint32_t low = span < start ? start : span;
        const uint32_t high = span + 16 < end ? span + 16 : end;
        const int32_t first = static_cast<int32_t>((low - start) / row);
        const int32_t last = static_cast<int32_t>((high - 1 - start) / row);
        bool holds_active_slot = false;

        for (int32_t local = first; local <= last; ++local) {
            holds_active_slot |= actor_type[local] >= 0;
        }

        if (!holds_active_slot && low == span && high == span + 16) {
            *reinterpret_cast<uint4*>(aligned + span) = idle_span<kIdle>(span - start);
            continue;
        }

        for (int32_t local = first; local <= last; ++local) {
            if (actor_type[local] >= 0) {
                continue;
            }

            const uint32_t from = start + static_cast<uint32_t>(local) * row;
            const uint32_t to = from + row;

            for (uint32_t byte = from < low ? low : from; byte < (to < high ? to : high); ++byte) {
                aligned[byte] = static_cast<char>(byte == from ? kIdle : 0u);
            }
        }
    }
}

struct Chunk {
    int32_t begin;
    int32_t end;
};

template <bool kByPlayer>
__device__ Chunk warp_chunk(int32_t count, int32_t boundary) {
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int warps = kByPlayer ? kWarpsPerPlayer : kWarpsPerBlock;
    const int32_t first = kByPlayer && warp >= kWarpsPerPlayer ? boundary : 0;
    const int32_t last = kByPlayer && warp < kWarpsPerPlayer ? boundary : count;
    const int32_t length = (last - first + warps * 32 - 1) / (warps * 32) * 32;
    const int32_t begin = min(first + warp % warps * length, last);
    return Chunk{begin, min(begin + length, last)};
}

template <bool kByPlayer, bool kListsAvailable>
__device__ void stage_actor_types(const Listing& listing, const int32_t* birth, const int8_t* pending_kind, const int8_t* unit_type, int32_t count, int32_t boundary, int32_t types, int lane) {
    const Chunk chunk = warp_chunk<kByPlayer>(count, boundary);
    int32_t listed_count = 0;

    for (int32_t base = chunk.begin; base < chunk.end; base += 32 * kListUnroll) {
        int32_t births[kListUnroll];
        int8_t pending_kinds[kListUnroll];
        int8_t unit_types[kListUnroll];

#pragma unroll
        for (int k = 0; k < kListUnroll; ++k) {
            const int32_t local = base + 32 * k + lane;
            births[k] = local < chunk.end ? birth[local] : kAbsent;
            pending_kinds[k] = kListsAvailable && local < chunk.end ? pending_kind[local] : static_cast<int8_t>(kKindAbsent);
            unit_types[k] = local < chunk.end ? unit_type[local] : int8_t{0};
        }

#pragma unroll
        for (int k = 0; k < kListUnroll; ++k) {
            const int32_t local = base + 32 * k + lane;
            const bool listed = births[k] != kAbsent && pending_kinds[k] == kKindAbsent;

            if (local < chunk.end) {
                listing.actor_type[local] = static_cast<int8_t>(listed ? clip(unit_types[k], 0, types - 1) : -1);
            }

            listed_count += __popc(__ballot_sync(kAllLanes, listed));
        }
    }

    if (lane == 0) {
        listing.warp_count[threadIdx.x / 32] = listed_count;
    }
}

template <bool kByPlayer, typename Gather>
__device__ int32_t compact_active_slots(const Listing& listing, int32_t count, int32_t boundary, int lane, Gather gather) {
    const int warp = static_cast<int>(threadIdx.x / 32);
    int32_t offset = 0;
    int32_t listed_count = 0;

#pragma unroll
    for (int other = 0; other < kWarpsPerBlock; ++other) {
        const int32_t other_count = listing.warp_count[other];
        offset += other < warp ? other_count : 0;
        listed_count += other_count;
    }

    const Chunk chunk = warp_chunk<kByPlayer>(count, boundary);

    for (int32_t base = chunk.begin; base < chunk.end; base += 32) {
        const int32_t local = base + lane;
        const bool active = local < chunk.end && listing.actor_type[local] >= 0;
        const unsigned active_lanes = __ballot_sync(kAllLanes, active);

        if (active) {
            const int32_t entry = offset + __popc(active_lanes & ((1u << lane) - 1u));
            listing.listed[entry] = static_cast<int16_t>(local);
            gather(entry, local);
        }

        offset += __popc(active_lanes);
    }

    return listed_count;
}

__device__ int2 live_extents(const Listing& listing, int32_t listed_count, int32_t per_player) {
    int32_t first_player = 0;

#pragma unroll
    for (int warp = 0; warp < kWarpsPerPlayer; ++warp) {
        first_player += listing.warp_count[warp];
    }

    return make_int2(first_player > 0 ? listing.listed[first_player - 1] + 1 : 0, listed_count > first_player ? listing.listed[listed_count - 1] + 1 - per_player : 0);
}

__device__ void write_extents(int32_t* extent, int64_t environment, int2 live) {
    if (threadIdx.x == 0) {
        extent[2 * environment] = live.x;
        extent[2 * environment + 1] = live.y;
    }
}

__device__ void clear_below_extents(char* rows, int32_t* extent, int64_t environment, const Listing& listing, int32_t listed_count, int32_t per_player, int32_t row_bytes) {
    const int2 live = live_extents(listing, listed_count, per_player);
    write_extents(extent, environment, live);
    clear_inactive<Rows::kIdle>(rows, live.x, row_bytes, listing.actor_type);
    clear_inactive<Rows::kIdle>(rows + int64_t{per_player} * row_bytes, live.y, row_bytes, listing.actor_type + per_player);
}

template <typename Slot, bool kLean>
__device__ void stage_lane(const Staged<Slot, kLean>& staged, const Board<Slot>& board, const Extents& size) {
    for (int32_t cell = threadIdx.x; cell < size.cells; cell += blockDim.x) {
        staged.entity_at[cell] = board.entity_at[cell];
        staged.terrain[cell] = board.terrain[cell];
    }

    for (int32_t slot = threadIdx.x; slot < size.entities; slot += blockDim.x) {
        staged.unit_type[slot] = board.unit_type[slot];
        staged.owner[slot] = board.owner[slot];
    }
}

template <typename RowForm, typename Slot, typename Cell, bool kStaged, bool kLean>
__device__ __forceinline__ void legality_lane(const Inputs& inputs, typename RowForm::Element* output, int32_t* extent, const Extents& size, const Disc& disc, const Lanes<int8_t>& pending, int64_t environment) {
    extern __shared__ __align__(16) char shared[];
    const Board<Slot> board{size.width, size.height, size.entities, size.types, static_cast<const Slot*>(inputs.entity_at.at(environment)), inputs.terrain.at(environment), inputs.unit_type.at(environment), inputs.owner.at(environment)};
    const UnitTable table{inputs.table.at(environment), size.types};
    const int32_t* resources = inputs.resources.at(environment);
    const int32_t* birth = inputs.birth.at(environment) + size.neutral;
    const int8_t* pending_kind = RowForm::kListsAvailable ? pending.at(environment) + size.neutral : nullptr;
    const int32_t row_bytes = RowForm::row_bytes(size);
    char* rows = reinterpret_cast<char*>(output) + environment * size.owned * row_bytes;
    const int32_t per_player = size.owned / kPlayers;
    const int lane = threadIdx.x % 32;

    if constexpr (kStaged) {
        const Staged<Slot, kLean> staged = Staged<Slot, kLean>::at(shared, size);
        const Listing listing = staged.listing();
        const TableRow row = kLean ? table_row(table, threadIdx.x / 32, lane) : TableRow{};
        stage_lane(staged, board, size);

        if constexpr (kLean) {
            stage_facts(staged.facts, table, row, lane);
        }

        stage_actor_types<RowForm::kLiveExtent, RowForm::kListsAvailable>(listing, birth, pending_kind, board.unit_type + size.neutral, size.owned, per_player, size.types, lane);
        __syncthreads();
        const int32_t* carried = inputs.carried.at(environment) + size.neutral;
        const Cell* cell = static_cast<const Cell*>(inputs.cell.at(environment)) + size.neutral;
        const int32_t listed_count = compact_active_slots<RowForm::kLiveExtent>(listing, size.owned, per_player, lane, [&](int32_t entry, int32_t local) {
            if constexpr (kLean) {
                staged.unit[entry] = narrowed(locate(static_cast<int32_t>(cell[local]), staged.actor_type[local], staged.owner[size.neutral + local], carried[local], size));
            } else {
                staged.listed_carried[entry] = carried[local];
                staged.listed_cell[entry] = static_cast<int32_t>(cell[local]);
            }
        });

        if constexpr (!RowForm::kLiveExtent) {
            clear_inactive<RowForm::kIdle>(rows, size.owned, row_bytes, staged.actor_type);
        }

        __syncthreads();
        const Board<Slot> shared_board{size.width, size.height, size.entities, size.types, staged.entity_at, staged.terrain, staged.unit_type, staged.owner};

        if constexpr (kLean) {
            const LeanLane lane_constants = lean_lane(disc, staged.facts, size.types, lane);
            const int2 balances = make_int2(resources[0], resources[1]);

            for (int32_t entry = threadIdx.x / 32; entry < listed_count; entry += kWarpsPerBlock) {
                const int32_t local = staged.listed[entry];
                const LeanActor actor = widened(staged.unit[entry]);
                write_lean_row(shared_board, staged.facts, actor, clip(actor.owner, 0, 1) == 0 ? balances.x : balances.y, size, disc, lane_constants, RowForm(output, environment * size.owned + local, size), lane);
            }
        } else {
            for (int32_t entry = threadIdx.x / 32; entry < listed_count; entry += kWarpsPerBlock) {
                const int32_t local = staged.listed[entry];
                const OwnedUnit unit{Actor{staged.actor_type[local], staged.owner[size.neutral + local], staged.listed_carried[entry]}, staged.listed_cell[entry]};
                write_row(shared_board, table, unit, resources[clip(unit.actor.owner, 0, 1)], size, RowForm(output, environment * size.owned + local, size), lane);
            }
        }

        if constexpr (RowForm::kLiveExtent) {
            clear_below_extents(rows, extent, environment, listing, listed_count, per_player, row_bytes);
        }
    } else {
        const int32_t window = Listing::window(size);
        const int32_t first = static_cast<int32_t>(blockIdx.y) * window;
        const int32_t count = min(window, size.owned - first);
        const int32_t boundary = clip(per_player - first, 0, count);
        const Listing listing = Listing::at(shared, window, facts_for(kLean, size));
        stage_actor_types<RowForm::kLiveExtent, RowForm::kListsAvailable>(listing, birth + first, RowForm::kListsAvailable ? pending_kind + first : nullptr, board.unit_type + size.neutral + first, count, boundary, size.types, lane);

        if constexpr (kLean) {
            stage_facts(listing.facts, table, table_row(table, threadIdx.x / 32, lane), lane);
        }

        __syncthreads();
        const int32_t listed_count = compact_active_slots<RowForm::kLiveExtent>(listing, count, boundary, lane, [](int32_t, int32_t) {});

        if constexpr (!RowForm::kLiveExtent) {
            clear_inactive<RowForm::kIdle>(rows + int64_t{first} * row_bytes, count, row_bytes, listing.actor_type);
        }

        __syncthreads();

        if constexpr (kLean) {
            const LeanLane lane_constants = lean_lane(disc, listing.facts, size.types, lane);

            for (int32_t entry = threadIdx.x / 32; entry < listed_count; entry += kWarpsPerBlock) {
                const int32_t local = first + listing.listed[entry];
                const OwnedUnit unit = listed_unit_at<Cell>(inputs, environment, size, local, listing.actor_type[local - first]);
                const LeanActor actor = locate(unit.cell, unit.actor.unit_type, unit.actor.owner, unit.actor.carried, size);
                write_lean_row(board, listing.facts, actor, resources[clip(actor.owner, 0, 1)], size, disc, lane_constants, RowForm(output, environment * size.owned + local, size), lane);
            }
        } else {
            for (int32_t entry = threadIdx.x / 32; entry < listed_count; entry += kWarpsPerBlock) {
                const int32_t local = first + listing.listed[entry];
                const OwnedUnit unit = listed_unit_at<Cell>(inputs, environment, size, local, listing.actor_type[local - first]);
                write_row(board, table, unit, resources[clip(unit.actor.owner, 0, 1)], size, RowForm(output, environment * size.owned + local, size), lane);
            }
        }

        if constexpr (RowForm::kLiveExtent) {
            if (count == size.owned) {
                clear_below_extents(rows, extent, environment, listing, listed_count, per_player, row_bytes);
            } else {
                if (blockIdx.y == 0) {
                    write_extents(extent, environment, make_int2(per_player, per_player));
                }

                clear_inactive<RowForm::kIdle>(rows + int64_t{first} * row_bytes, count, row_bytes, listing.actor_type);
            }
        }
    }
}

template <typename RowForm, typename Slot, typename Cell, bool kStaged, bool kLean>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, kBlocksPerSm) legality(Inputs inputs, typename RowForm::Element* output, int32_t* extent, Extents size, const __grid_constant__ Disc disc, Lanes<int8_t> pending) {
    legality_lane<RowForm, Slot, Cell, kStaged, kLean>(inputs, output, extent, size, disc, pending, blockIdx.x);
}

constexpr int kGroupsPerLaunch = 16;

struct WordGroups {
    Inputs inputs[kGroupsPerLaunch];
    Words::Element* output[kGroupsPerLaunch];
    uint32_t first_block[kGroupsPerLaunch];
};

template <typename Slot, typename Cell, bool kStaged, bool kLean>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, kBlocksPerSm) legality_words_groups(const __grid_constant__ WordGroups groups, Extents size, const __grid_constant__ Disc disc) {
    int32_t group = 0;

#pragma unroll
    for (int32_t later = 1; later < kGroupsPerLaunch; ++later) {
        group += blockIdx.x >= groups.first_block[later];
    }

    legality_lane<Words, Slot, Cell, kStaged, kLean>(groups.inputs[group], groups.output[group], nullptr, size, disc, Lanes<int8_t>{nullptr, 0}, blockIdx.x - groups.first_block[group]);
}

constexpr int kLaneBlocksPerSm = 4;

struct Ring {
    uint32_t entries[2 * kWordBits];
};

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, kLaneBlocksPerSm) mask_lanes(Inputs inputs, uint32_t* output, Extents size, const __grid_constant__ Ring ring, Lanes<int8_t> pending, int32_t warp_bytes, int64_t lanes) {
    extern __shared__ __align__(16) char shared[];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int64_t environment = int64_t{blockIdx.x} * kWarpsPerBlock + warp;

    if (environment >= lanes) {
        return;
    }

    TypeFacts* facts = reinterpret_cast<TypeFacts*>(shared + warp * warp_bytes);
    int16_t* listed = reinterpret_cast<int16_t*>(facts + size.types);
    const UnitTable table{inputs.table.at(environment), size.types};
    const Slot* entity_at = static_cast<const Slot*>(inputs.entity_at.at(environment));
    const uint8_t* terrain = inputs.terrain.at(environment);
    const int8_t* unit_type = inputs.unit_type.at(environment);
    const int8_t* owner = inputs.owner.at(environment);
    const int32_t* carried = inputs.carried.at(environment);
    const Cell* cell = static_cast<const Cell*>(inputs.cell.at(environment));
    const int32_t* resources = inputs.resources.at(environment);
    const int32_t* birth = inputs.birth.at(environment) + size.neutral;
    const int8_t* pending_kind = pending.at(environment) + size.neutral;
    uint32_t* words = output + environment * size.owned * kWords;
    int32_t own_cost = 0;

    if (lane < size.types) {
        const int32_t* row = table.rows + lane * (kProduces + size.types);
        const uint32_t flags = (row[kCanMove] != 0 ? kFactMove : 0u) | (row[kCanHarvest] != 0 ? kFactHarvest : 0u) | (row[kIsResource] != 0 ? kFactResource : 0u) | (row[kIsStockpile] != 0 ? kFactStockpile : 0u) | (row[kCanAttack] != 0 ? kFactAttack : 0u);
        const int32_t attack_range = row[kAttackRange];
        uint32_t produces = 0;

        for (int type = 0; type < size.types; ++type) {
            produces |= (row[kProduces + type] != 0 ? 1u : 0u) << type;
        }

        own_cost = row[kCost];
        facts[lane] = TypeFacts{flags, wrapping_mul(attack_range, attack_range), produces, own_cost};
    }

    __syncwarp();
    const unsigned affordable_first = __ballot_sync(kAllLanes, lane < size.types && resources[0] >= own_cost);
    const unsigned affordable_second = __ballot_sync(kAllLanes, lane < size.types && resources[1] >= own_cost);
    int32_t listed_count = 0;

    for (int32_t base = 0; base < size.owned; base += 32) {
        const int32_t local = base + lane;
        const bool inside = local < size.owned;
        const int32_t born = inside ? birth[local] : kAbsent;
        const int8_t held = inside ? pending_kind[local] : int8_t{0};
        const bool is_listed = born != kAbsent && held == kKindAbsent;
        const unsigned listed_lanes = __ballot_sync(kAllLanes, is_listed);

        if (is_listed) {
            listed[listed_count + __popc(listed_lanes & ((1u << lane) - 1u))] = static_cast<int16_t>(local);
        }

        uint2* const idle = reinterpret_cast<uint2*>(words + kWords * base);
        const int32_t pairs = min(32, size.owned - base) * kWords / 2;

        for (int32_t pair = lane; pair < pairs; pair += 32) {
            const int32_t phase = pair % kWords;
            idle[pair] = make_uint2(phase == 0 ? Mask::kIdle : 0u, phase == 1 ? Mask::kIdle : 0u);
        }

        listed_count += __popc(listed_lanes);
    }

    __syncwarp();

    for (int32_t entry = lane; entry < listed_count; entry += 32) {
        const int32_t local = listed[entry];
        const int32_t slot = size.neutral + local;
        const LeanActor actor = locate(static_cast<int32_t>(cell[slot]), clip(unit_type[slot], 0, size.types - 1), owner[slot], carried[slot], size);
        const TypeFacts own = facts[actor.unit_type];
        const unsigned produced_types = own.produces & (clip(actor.owner, 0, 1) == 0 ? affordable_first : affordable_second);
        const bool harvests = (own.flags & kFactHarvest) != 0;
        const bool attacks = (own.flags & kFactAttack) != 0;
        const bool reaches = attacks && own.range_squared >= 1 && size.radius >= 1;
        unsigned adjacent = 0;
        uint32_t window_low = 0;
        uint32_t window_high = 0;

#pragma unroll
        for (int direction = 0; direction < kDirections; ++direction) {
            const int32_t neighbour_x = actor.x + direction_dx(direction);
            const int32_t neighbour_y = actor.y + direction_dy(direction);
            const bool on = on_board(neighbour_x, neighbour_y, size);
            const int32_t neighbour_cell = on ? neighbour_y * size.width + neighbour_x : 0;
            const int32_t occupant = static_cast<int32_t>(entity_at[neighbour_cell]);
            const bool occupied = on && occupant != kAbsent;
            const bool free = on && occupant == kAbsent && terrain[neighbour_cell] == 0;
            const int32_t neighbour_slot = occupied ? gather_index(occupant, size.entities) : 0;
            const uint32_t neighbour_flags = occupied ? facts[clip(unit_type[neighbour_slot], 0, size.types - 1)].flags : 0u;
            const bool moves = (own.flags & kFactMove) != 0 && free;
            const bool harvest = harvests && actor.carried_sign == 0 && (neighbour_flags & kFactResource) != 0;
            const int8_t neighbour_owner = owner[neighbour_slot];
            const bool returns = harvests && actor.carried_sign > 0 && (neighbour_flags & kFactStockpile) != 0 && neighbour_owner == actor.owner;

            if (reaches && occupied) {
                const int8_t target_owner = occupant < kAbsent ? owner[0] : neighbour_owner;

                if (target_owner >= 0 && target_owner != actor.owner) {
                    const uint32_t offset = static_cast<uint32_t>((direction_dy(direction) + size.radius) * size.side + direction_dx(direction) + size.radius);
                    window_low |= offset < kWordBits ? 1u << offset : 0u;
                    window_high |= offset < kWordBits ? 0u : 1u << (offset - kWordBits);
                }
            }

            adjacent |= ((moves ? 1u : 0u) | (harvest ? 1u << kDirections : 0u) | (returns ? 1u << (2 * kDirections) : 0u) | (free ? 1u << (3 * kDirections) : 0u)) << direction;
        }

        if (attacks && own.range_squared >= 0) {
            const bool on = on_board(actor.x, actor.y, size);
            const int32_t occupant = on ? static_cast<int32_t>(entity_at[actor.y * size.width + actor.x]) : kAbsent;
            const int8_t occupant_owner = owner[clip(occupant, 0, size.entities - 1)];

            if (occupant != kAbsent && occupant_owner >= 0 && occupant_owner != actor.owner) {
                const uint32_t offset = static_cast<uint32_t>(size.radius * size.side + size.radius);
                window_low |= offset < kWordBits ? 1u << offset : 0u;
                window_high |= offset < kWordBits ? 0u : 1u << (offset - kWordBits);
            }

            for (int entry_index = size.radius >= 1 ? 1 + kDirections : 1; entry_index < size.offsets; ++entry_index) {
                const uint32_t packed = ring.entries[entry_index];

                if (static_cast<int32_t>((packed >> 2 * kByteBits) & 0xffu) > own.range_squared) {
                    break;
                }

                const int32_t target_x = actor.x + static_cast<int8_t>(packed);
                const int32_t target_y = actor.y + static_cast<int8_t>(packed >> kByteBits);
                const bool inside = on_board(target_x, target_y, size);
                const int32_t target = inside ? static_cast<int32_t>(entity_at[target_y * size.width + target_x]) : kAbsent;
                const int8_t target_owner = owner[clip(target, 0, size.entities - 1)];

                if (target != kAbsent && target_owner >= 0 && target_owner != actor.owner) {
                    const uint32_t offset = packed >> 3 * kByteBits;
                    window_low |= offset < kWordBits ? 1u << offset : 0u;
                    window_high |= offset < kWordBits ? 0u : 1u << (offset - kWordBits);
                }
            }
        }

        const unsigned free_directions = adjacent >> (3 * kDirections);
        const unsigned kinds = kind_bit(none_is_valid(), kKindNone) | kind_bit((adjacent & kDirectionBits) != 0, kKindMove) | kind_bit((adjacent >> kDirections & kDirectionBits) != 0, kKindHarvest) | kind_bit((adjacent >> (2 * kDirections) & kDirectionBits) != 0, kKindReturn) | kind_bit(produced_types != 0 && free_directions != 0, kKindProduce) | kind_bit((window_low | window_high) != 0, kKindAttack);
        const unsigned head_columns = kinds | (adjacent & ~(produced_types != 0 ? 0u : kDirectionBits << (3 * kDirections))) << kMoveColumn;
        words[kWords * local] = head_columns | (free_directions != 0 ? produced_types : 0u) << kProduceTypeColumn;
        words[kWords * local + 1] = window_low;
        words[kWords * local + 2] = window_high;
    }
}

ffi::ErrorOr<int64_t> stride(std::string_view target, const ffi::AnyBuffer& buffer, int64_t lanes, int64_t row_elements) {
    const int64_t extent = nanorts::lanes(buffer);

    if (extent == 0 || (extent != 1 && extent != lanes)) {
        return ffi::Error::InvalidArgument(std::string(target) + ": an operand holds one row for every lane or one shared row");
    }

    const int64_t row_bytes = static_cast<int64_t>(buffer.size_bytes()) / extent;

    if (row_bytes != row_elements * static_cast<int64_t>(ffi::ByteWidth(buffer.element_type()))) {
        return ffi::Error::InvalidArgument(std::string(target) + ": an operand has another row");
    }

    return extent == 1 ? int64_t{0} : row_bytes;
}

template <typename T>
Lanes<T> lanes_of(const ffi::AnyBuffer& buffer, int64_t stride_bytes) {
    return Lanes<T>{static_cast<const T*>(buffer.untyped_data()), stride_bytes / static_cast<int64_t>(sizeof(T))};
}

template <>
Lanes<void> lanes_of<void>(const ffi::AnyBuffer& buffer, int64_t stride_bytes) {
    return Lanes<void>{buffer.untyped_data(), stride_bytes};
}

template <typename RowForm, typename Slot, typename Cell, bool kLean>
void launch_rows(cudaStream_t stream, int64_t lanes, const Inputs& inputs, Lanes<int8_t> pending, typename RowForm::Element* output, int32_t* extent, const Extents& size, const Disc& disc) {
    const unsigned blocks = static_cast<unsigned>(lanes);
    const int64_t staged = Staged<Slot, kLean>::bytes(size);

    if (staged <= kSharedBytes) {
        const size_t bytes = static_cast<size_t>(staged);
        legality<RowForm, Slot, Cell, true, kLean><<<blocks, kWarpsPerBlock * 32, bytes, stream>>>(inputs, output, extent, size, disc, pending);
    } else {
        const size_t bytes = static_cast<size_t>(Listing::bytes(size, facts_for(kLean, size)));
        legality<RowForm, Slot, Cell, false, kLean><<<dim3(blocks, Listing::windows(size)), kWarpsPerBlock * 32, bytes, stream>>>(inputs, output, extent, size, disc, pending);
    }
}

bool lean(const Extents& size) {
    return size.types <= kWordBits && size.radius <= kLeanRadius;
}

Disc disc_of(const Extents& size) {
    Disc disc{};
    int8_t x[kWordBits] = {};
    int8_t y[kWordBits] = {};
    uint8_t low[kWordBits] = {};
    uint8_t high[kWordBits] = {};
    int entries = 0;

    for (int offset = 0; offset < size.offsets; ++offset) {
        const int dx = offset % size.side - size.radius;
        const int dy = offset / size.side - size.radius;
        disc.window_x[offset] = static_cast<int8_t>(dx);
        disc.window_y[offset] = static_cast<int8_t>(dy);

        if (dx * dx + dy * dy <= size.radius * size.radius) {
            x[entries] = static_cast<int8_t>(dx);
            y[entries] = static_cast<int8_t>(dy);
            ++entries;
            (offset < kWordBits ? low[offset] : high[offset - kWordBits]) = static_cast<uint8_t>(entries);
        }
    }

    for (int lane = 0; lane < kWordBits; ++lane) {
        disc.lanes[lane] = static_cast<uint8_t>(x[lane]) | static_cast<uint32_t>(static_cast<uint8_t>(y[lane])) << kByteBits | static_cast<uint32_t>(low[lane]) << 2 * kByteBits | static_cast<uint32_t>(high[lane]) << 3 * kByteBits;
    }

    return disc;
}

Ring ring_of(const Extents& size) {
    Ring ring{};
    int placed = 0;

    for (int distance = 0; distance <= 2 * size.radius * size.radius; ++distance) {
        for (int offset = 0; offset < size.offsets; ++offset) {
            const int dx = offset % size.side - size.radius;
            const int dy = offset / size.side - size.radius;

            if (dx * dx + dy * dy == distance) {
                ring.entries[placed++] = static_cast<uint8_t>(static_cast<int8_t>(dx)) | static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(dy))) << kByteBits | static_cast<uint32_t>(distance) << 2 * kByteBits | static_cast<uint32_t>(offset) << 3 * kByteBits;
            }
        }
    }

    return ring;
}

int64_t wave_of(const void* kernel, size_t bytes) {
    int device = 0;
    int processors = 0;
    int blocks = 0;

    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kWarpsPerBlock * 32, bytes) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }

    return int64_t{blocks} * processors;
}

template <typename Slot, typename Cell>
void launch_mask(cudaStream_t stream, int64_t lanes, const Inputs& inputs, Lanes<int8_t> pending, uint32_t* output, const Extents& size) {
    const int64_t staged = Staged<Slot, true>::bytes(size);
    const int32_t warp_bytes = size.types * static_cast<int32_t>(sizeof(TypeFacts)) + (size.owned * static_cast<int32_t>(sizeof(int16_t)) + 15) / 16 * 16;
    const int64_t block_bytes = int64_t{kWarpsPerBlock} * warp_bytes;

    if (staged <= kSharedBytes && block_bytes <= kSharedBytes) {
        const int64_t wave = wave_of(nanorts::kernel(legality<Mask, Slot, Cell, true, true>), static_cast<size_t>(staged));

        if (wave > 0 && lanes > wave) {
            const unsigned blocks = static_cast<unsigned>((lanes + kWarpsPerBlock - 1) / kWarpsPerBlock);
            mask_lanes<Slot, Cell><<<blocks, kWarpsPerBlock * 32, static_cast<size_t>(block_bytes), stream>>>(inputs, output, size, ring_of(size), pending, warp_bytes, lanes);
            return;
        }
    }

    launch_rows<Mask, Slot, Cell, true>(stream, lanes, inputs, pending, output, nullptr, size, disc_of(size));
}

template <typename RowForm, typename Slot, typename Cell>
void launch(cudaStream_t stream, int64_t lanes, const Inputs& inputs, Lanes<int8_t> pending, typename RowForm::Element* output, int32_t* extent, const Extents& size) {
    if constexpr (RowForm::kLeanOnly) {
        launch_mask<Slot, Cell>(stream, lanes, inputs, pending, output, size);
    } else if (lean(size)) {
        launch_rows<RowForm, Slot, Cell, true>(stream, lanes, inputs, pending, output, extent, size, disc_of(size));
    } else {
        launch_rows<RowForm, Slot, Cell, false>(stream, lanes, inputs, pending, output, extent, size, Disc{});
    }
}

bool index_type(ffi::DataType type) {
    return type == ffi::DataType::S16 || type == ffi::DataType::S32;
}

struct Operands {
    ffi::AnyBuffer birth;
    ffi::AnyBuffer unit_type;
    ffi::AnyBuffer owner;
    ffi::AnyBuffer carried;
    ffi::AnyBuffer cell;
    ffi::AnyBuffer entity_at;
    ffi::AnyBuffer resources;
    ffi::AnyBuffer terrain;
    ffi::AnyBuffer table;
};

template <typename RowForm>
struct Bound {
    int64_t lanes;
    Extents size;
    Inputs inputs;
    Lanes<int8_t> pending;
    typename RowForm::Element* output;
    bool narrow_slot;
    bool narrow_cell;
};

template <typename RowForm>
ffi::ErrorOr<Bound<RowForm>> bind_lanes(std::string_view target, const Operands& buffers, ffi::AnyBuffer& result, int64_t offsets, const ffi::AnyBuffer* pending_kind) {
    using ffi::DataType;

    if (buffers.birth.element_type() != DataType::S32 || buffers.unit_type.element_type() != DataType::S8 || buffers.owner.element_type() != DataType::S8 || buffers.carried.element_type() != DataType::S32 || !index_type(buffers.cell.element_type()) || !index_type(buffers.entity_at.element_type()) || buffers.resources.element_type() != DataType::S32 || buffers.terrain.element_type() != DataType::PRED || buffers.table.element_type() != DataType::S32) {
        return ffi::Error::InvalidArgument(std::string(target) + ": a buffer has another dtype");
    }

    if (pending_kind != nullptr && (pending_kind->element_type() != DataType::S8 || pending_kind->dimensions().size() != 2)) {
        return ffi::Error::InvalidArgument(std::string(target) + ": `pending_kind` is `int8[lanes, E]`");
    }

    auto grid = result.dimensions();
    auto board = buffers.entity_at.dimensions();
    auto slots = buffers.birth.dimensions();
    auto types = buffers.table.dimensions();

    if (grid.size() != 4 || grid[1] != 2 || board.size() != 3 || slots.size() != 2 || types.size() != 3) {
        return ffi::Error::InvalidArgument(std::string(target) +
                                           ": the result is `[lanes, 2, C, _]`, `entity_at` `[lanes, H, W]`, `birth` "
                                           "`[lanes, E]` and the table `[1, T, 7 + T]`");
    }

    const int64_t lanes = grid[0];
    Extents size{};
    size.height = static_cast<int32_t>(board[1]);
    size.width = static_cast<int32_t>(board[2]);
    size.cells = size.height * size.width;
    size.entities = static_cast<int32_t>(slots[1]);
    size.owned = static_cast<int32_t>(grid[1] * grid[2]);
    size.neutral = size.entities - size.owned;
    size.types = static_cast<int32_t>(types[1]);
    size.offsets = static_cast<int32_t>(offsets);
    size.columns = kProduceTypeColumn + size.types + size.offsets;
    size.side = 1;

    while ((size.side + 2) * (size.side + 2) <= size.offsets) {
        size.side += 2;
    }

    size.radius = (size.side - 1) / 2;

    if (size.neutral < 0 || size.types <= 0 || types[2] != kProduces + types[1] || size.offsets <= 0 || size.side * size.side != size.offsets || size.cells <= 0) {
        return ffi::Error::InvalidArgument(std::string(target) + ": the extents disagree");
    }

    if (lanes == 0) {
        return Bound<RowForm>{0, size, Inputs{}, Lanes<int8_t>{nullptr, 0}, nullptr, false, false};
    }

    struct Operand {
        const ffi::AnyBuffer& buffer;
        int64_t elements;
    };

    const Operand operands[] = {
        {buffers.birth, size.entities},
        {buffers.unit_type, size.entities},
        {buffers.owner, size.entities},
        {buffers.carried, size.entities},
        {buffers.cell, size.entities},
        {buffers.entity_at, size.cells},
        {buffers.resources, 2},
        {buffers.terrain, size.cells},
        {buffers.table, int64_t{size.types} * (kProduces + size.types)},
    };

    int64_t strides[9];

    for (int k = 0; k < 9; ++k) {
        auto bytes = stride(target, operands[k].buffer, lanes, operands[k].elements);

        if (bytes.has_error()) {
            return bytes.error();
        }

        strides[k] = *bytes;
    }

    Lanes<int8_t> pending{nullptr, 0};

    if (pending_kind != nullptr) {
        auto bytes = stride(target, *pending_kind, lanes, size.entities);

        if (bytes.has_error()) {
            return bytes.error();
        }

        pending = lanes_of<int8_t>(*pending_kind, *bytes);
    }

    const Inputs inputs{
        lanes_of<int32_t>(buffers.birth, strides[0]), lanes_of<int8_t>(buffers.unit_type, strides[1]), lanes_of<int8_t>(buffers.owner, strides[2]), lanes_of<int32_t>(buffers.carried, strides[3]), lanes_of<void>(buffers.cell, strides[4]), lanes_of<void>(buffers.entity_at, strides[5]), lanes_of<int32_t>(buffers.resources, strides[6]), lanes_of<uint8_t>(buffers.terrain, strides[7]), lanes_of<int32_t>(buffers.table, strides[8]),
    };

    auto* output = static_cast<typename RowForm::Element*>(result.untyped_data());
    return Bound<RowForm>{lanes, size, inputs, pending, output, buffers.entity_at.element_type() == DataType::S16, buffers.cell.element_type() == DataType::S16};
}

template <typename RowForm>
ffi::Error run(std::string_view target, std::string_view build_id, cudaStream_t stream, const Operands& buffers, ffi::AnyBuffer& result, int32_t* extent, int64_t offsets, const ffi::AnyBuffer* pending_kind = nullptr) {
    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    auto bound = bind_lanes<RowForm>(target, buffers, result, offsets, pending_kind);

    if (bound.has_error()) {
        return bound.error();
    }

    const Bound<RowForm>& lanes = *bound;

    if (lanes.lanes == 0) {
        return ffi::Error::Success();
    }

    if (lanes.narrow_slot && lanes.narrow_cell) {
        launch<RowForm, int16_t, int16_t>(stream, lanes.lanes, lanes.inputs, lanes.pending, lanes.output, extent, lanes.size);
    } else if (lanes.narrow_slot) {
        launch<RowForm, int16_t, int32_t>(stream, lanes.lanes, lanes.inputs, lanes.pending, lanes.output, extent, lanes.size);
    } else if (lanes.narrow_cell) {
        launch<RowForm, int32_t, int16_t>(stream, lanes.lanes, lanes.inputs, lanes.pending, lanes.output, extent, lanes.size);
    } else {
        launch<RowForm, int32_t, int32_t>(stream, lanes.lanes, lanes.inputs, lanes.pending, lanes.output, extent, lanes.size);
    }

    return nanorts::launched();
}

template <typename Slot, typename Cell, bool kLean>
void launch_word_groups(cudaStream_t stream, const WordGroups& table, int64_t blocks, const Extents& size, const Disc& disc) {
    const int64_t staged = Staged<Slot, kLean>::bytes(size);

    if (staged <= kSharedBytes) {
        legality_words_groups<Slot, Cell, true, kLean><<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, static_cast<size_t>(staged), stream>>>(table, size, disc);
    } else {
        const size_t bytes = static_cast<size_t>(Listing::bytes(size, facts_for(kLean, size)));
        legality_words_groups<Slot, Cell, false, kLean><<<dim3(static_cast<unsigned>(blocks), Listing::windows(size)), kWarpsPerBlock * 32, bytes, stream>>>(table, size, disc);
    }
}

template <typename Slot, typename Cell>
void launch_word_groups(cudaStream_t stream, const WordGroups& table, int64_t blocks, const Extents& size) {
    if (lean(size)) {
        launch_word_groups<Slot, Cell, true>(stream, table, blocks, size, disc_of(size));
    } else {
        launch_word_groups<Slot, Cell, false>(stream, table, blocks, size, Disc{});
    }
}

bool same_extents(const Extents& a, const Extents& b) {
    return a.width == b.width && a.height == b.height && a.cells == b.cells && a.entities == b.entities && a.neutral == b.neutral && a.owned == b.owned && a.types == b.types && a.offsets == b.offsets && a.side == b.side && a.radius == b.radius && a.columns == b.columns;
}

ffi::Error Legality(cudaStream_t stream, ffi::AnyBuffer birth, ffi::AnyBuffer unit_type, ffi::AnyBuffer owner, ffi::AnyBuffer carried, ffi::AnyBuffer cell, ffi::AnyBuffer entity_at, ffi::AnyBuffer resources, ffi::AnyBuffer terrain, ffi::AnyBuffer table, ffi::Result<ffi::AnyBuffer> rows, ffi::Result<ffi::AnyBuffer> extent, std::string_view build_id) {
    constexpr std::string_view kTarget = "nanorts_classic_legality";
    auto grid = rows->dimensions();
    auto types = table.dimensions();

    auto extent_shape = extent->dimensions();

    if (rows->element_type() != ffi::DataType::PRED || grid.size() != 4 || types.size() != 3) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + ": `rows` is `bool[lanes, 2, C, 22 + T + O]` and the table `[1, T, 7 + T]`");
    }

    if (extent->element_type() != ffi::DataType::S32 || extent_shape.size() != 2 || extent_shape[0] != grid[0] || extent_shape[1] != 2) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + ": `extent` is `int32[lanes, 2]`");
    }

    return run<Rows>(kTarget, build_id, stream, Operands{birth, unit_type, owner, carried, cell, entity_at, resources, terrain, table}, *rows, static_cast<int32_t*>(extent->untyped_data()), grid[3] - kProduceTypeColumn - types[1]);
}

ffi::Error LegalityWords(cudaStream_t stream, ffi::AnyBuffer birth, ffi::AnyBuffer unit_type, ffi::AnyBuffer owner, ffi::AnyBuffer carried, ffi::AnyBuffer cell, ffi::AnyBuffer entity_at, ffi::AnyBuffer resources, ffi::AnyBuffer terrain, ffi::AnyBuffer table, ffi::Result<ffi::AnyBuffer> words, std::string_view build_id, int64_t offsets) {
    constexpr std::string_view kTarget = "nanorts_classic_legality_words";
    auto grid = words->dimensions();
    auto types = table.dimensions();

    if (words->element_type() != ffi::DataType::U32 || grid.size() != 4 || grid[3] != kWords || types.size() != 3) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + ": `words` is `uint32[lanes, 2, C, 3]` and the table `[1, T, 7 + T]`");
    }

    if (kProduceTypeColumn + types[1] + offsets > kWords * kWordBits) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + ": the row is wider than three words");
    }

    return run<Words>(kTarget, build_id, stream, Operands{birth, unit_type, owner, carried, cell, entity_at, resources, terrain, table}, *words, nullptr, offsets);
}

constexpr int64_t kGroupOperands = 9;

ffi::Error LegalityWordsGroups(cudaStream_t stream, ffi::RemainingArgs operands, ffi::RemainingRets results, std::string_view build_id, int64_t offsets) {
    constexpr std::string_view kTarget = "nanorts_classic_legality_words_groups";

    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    const int64_t groups = static_cast<int64_t>(results.size());

    if (groups == 0 || static_cast<int64_t>(operands.size()) != groups * kGroupOperands) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + " takes 9 operands and returns one `words` result per group");
    }

    std::vector<Bound<Words>> bound;
    bound.reserve(static_cast<size_t>(groups));

    for (int64_t group = 0; group < groups; ++group) {
        std::vector<ffi::AnyBuffer> buffers;
        buffers.reserve(kGroupOperands);

        for (int64_t k = 0; k < kGroupOperands; ++k) {
            auto operand = operands.get<ffi::AnyBuffer>(group * kGroupOperands + k);

            if (!operand.has_value()) {
                return operand.error();
            }

            buffers.push_back(*operand);
        }

        auto words = results.get<ffi::AnyBuffer>(group);

        if (!words.has_value()) {
            return words.error();
        }

        ffi::AnyBuffer result = **words;
        auto grid = result.dimensions();
        auto types = buffers[8].dimensions();

        if (result.element_type() != ffi::DataType::U32 || grid.size() != 4 || grid[3] != kWords || types.size() != 3) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": `words` is `uint32[lanes, 2, C, 3]` and the table `[1, T, 7 + T]`");
        }

        if (kProduceTypeColumn + types[1] + offsets > kWords * kWordBits) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": the row is wider than three words");
        }

        auto lanes = bind_lanes<Words>(kTarget, Operands{buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], buffers[6], buffers[7], buffers[8]}, result, offsets, nullptr);

        if (lanes.has_error()) {
            return lanes.error();
        }

        if (!bound.empty() && (!same_extents(lanes->size, bound[0].size) || lanes->narrow_slot != bound[0].narrow_slot || lanes->narrow_cell != bound[0].narrow_cell)) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": the groups' Buckets disagree");
        }

        bound.push_back(*lanes);
    }

    const Extents& size = bound[0].size;

    for (int64_t chunk = 0; chunk < groups; chunk += kGroupsPerLaunch) {
        const int64_t chunk_groups = std::min<int64_t>(kGroupsPerLaunch, groups - chunk);
        WordGroups table{};
        int64_t blocks = 0;

        for (int32_t slot = 0; slot < kGroupsPerLaunch; ++slot) {
            table.first_block[slot] = UINT32_MAX;
        }

        for (int32_t slot = 0; slot < chunk_groups; ++slot) {
            const Bound<Words>& lanes = bound[static_cast<size_t>(chunk + slot)];
            table.inputs[slot] = lanes.inputs;
            table.output[slot] = lanes.output;
            table.first_block[slot] = static_cast<uint32_t>(blocks);
            blocks += lanes.lanes;
        }

        if (blocks == 0) {
            continue;
        }

        if (blocks > INT32_MAX) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": one launch indexes at most 2^31 - 1 lanes");
        }

        if (bound[0].narrow_slot && bound[0].narrow_cell) {
            launch_word_groups<int16_t, int16_t>(stream, table, blocks, size);
        } else if (bound[0].narrow_slot) {
            launch_word_groups<int16_t, int32_t>(stream, table, blocks, size);
        } else if (bound[0].narrow_cell) {
            launch_word_groups<int32_t, int16_t>(stream, table, blocks, size);
        } else {
            launch_word_groups<int32_t, int32_t>(stream, table, blocks, size);
        }
    }

    return nanorts::launched();
}

ffi::Error LegalityMask(cudaStream_t stream, ffi::AnyBuffer birth, ffi::AnyBuffer unit_type, ffi::AnyBuffer owner, ffi::AnyBuffer carried, ffi::AnyBuffer cell, ffi::AnyBuffer entity_at, ffi::AnyBuffer resources, ffi::AnyBuffer terrain, ffi::AnyBuffer table, ffi::AnyBuffer pending_kind, ffi::Result<ffi::AnyBuffer> words, std::string_view build_id, int64_t offsets) {
    constexpr std::string_view kTarget = "nanorts_classic_legality_mask";
    auto grid = words->dimensions();
    auto types = table.dimensions();

    if (words->element_type() != ffi::DataType::U32 || grid.size() != 4 || grid[3] != kWords || types.size() != 3) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + ": `words` is `uint32[lanes, 2, C, 3]` and the table `[1, T, 7 + T]`");
    }

    if (kProduceTypeColumn + types[1] > kWordBits || offsets > 2 * kWordBits) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + ": word 0 holds the 22 + T head columns and words 1 and 2 the attack window");
    }

    return run<Mask>(kTarget, build_id, stream, Operands{birth, unit_type, owner, carried, cell, entity_at, resources, terrain, table}, *words, nullptr, offsets, &pending_kind);
}

template <typename RowForm, bool kLean>
std::vector<const void*> instances() {
    return {nanorts::kernel(legality<RowForm, int16_t, int16_t, true, kLean>), nanorts::kernel(legality<RowForm, int16_t, int16_t, false, kLean>), nanorts::kernel(legality<RowForm, int16_t, int32_t, true, kLean>), nanorts::kernel(legality<RowForm, int16_t, int32_t, false, kLean>), nanorts::kernel(legality<RowForm, int32_t, int16_t, true, kLean>), nanorts::kernel(legality<RowForm, int32_t, int16_t, false, kLean>), nanorts::kernel(legality<RowForm, int32_t, int32_t, true, kLean>), nanorts::kernel(legality<RowForm, int32_t, int32_t, false, kLean>)};
}

template <typename RowForm>
std::vector<const void*> legality_kernels() {
    std::vector<const void*> kernels = instances<RowForm, false>();
    const std::vector<const void*> lean_kernels = instances<RowForm, true>();
    kernels.insert(kernels.end(), lean_kernels.begin(), lean_kernels.end());
    return kernels;
}

template <bool kLean>
std::vector<const void*> group_instances() {
    return {nanorts::kernel(legality_words_groups<int16_t, int16_t, true, kLean>), nanorts::kernel(legality_words_groups<int16_t, int16_t, false, kLean>), nanorts::kernel(legality_words_groups<int16_t, int32_t, true, kLean>), nanorts::kernel(legality_words_groups<int16_t, int32_t, false, kLean>), nanorts::kernel(legality_words_groups<int32_t, int16_t, true, kLean>), nanorts::kernel(legality_words_groups<int32_t, int16_t, false, kLean>), nanorts::kernel(legality_words_groups<int32_t, int32_t, true, kLean>), nanorts::kernel(legality_words_groups<int32_t, int32_t, false, kLean>)};
}

std::vector<const void*> words_group_kernels() {
    std::vector<const void*> kernels = group_instances<false>();
    const std::vector<const void*> lean_kernels = group_instances<true>();
    kernels.insert(kernels.end(), lean_kernels.begin(), lean_kernels.end());
    return kernels;
}

std::vector<const void*> mask_kernels() {
    std::vector<const void*> kernels = instances<Mask, true>();
    kernels.insert(kernels.end(), {nanorts::kernel(mask_lanes<int16_t, int16_t>), nanorts::kernel(mask_lanes<int16_t, int32_t>), nanorts::kernel(mask_lanes<int32_t, int16_t>), nanorts::kernel(mask_lanes<int32_t, int32_t>)});
    return kernels;
}

const nanorts::Kernels nanorts_classic_legality_kernels("nanorts_classic_legality", legality_kernels<Rows>());
const nanorts::Kernels nanorts_classic_legality_words_kernels("nanorts_classic_legality_words", legality_kernels<Words>());
const nanorts::Kernels nanorts_classic_legality_mask_kernels("nanorts_classic_legality_mask", mask_kernels());
const nanorts::Kernels nanorts_classic_legality_words_groups_kernels("nanorts_classic_legality_words_groups", words_group_kernels());

}

NANORTS_HANDLER(nanorts_classic_legality, Legality,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Ret<ffi::AnyBuffer>()
                    .Ret<ffi::AnyBuffer>()
                    .Attr<std::string_view>("build_id"));

NANORTS_HANDLER(nanorts_classic_legality_words, LegalityWords,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Ret<ffi::AnyBuffer>()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("offsets"));

NANORTS_HANDLER(nanorts_classic_legality_mask, LegalityMask,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Ret<ffi::AnyBuffer>()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("offsets"));

NANORTS_HANDLER(nanorts_classic_legality_words_groups, LegalityWordsGroups,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("offsets"));
