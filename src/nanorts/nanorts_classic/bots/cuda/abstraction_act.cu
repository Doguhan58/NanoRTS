#include <cstdint>

#include "astar.cuh"
#include "nanorts_ffi.cuh"
#include "whole_act.cuh"

namespace {

namespace ffi = xla::ffi;
namespace astar = nanorts::classic::astar;
using nanorts::classic::whole_act::Extents;
using nanorts::classic::whole_act::Lanes;
using nanorts::classic::whole_act::StateRows;

constexpr int64_t kBytesPerCell = astar::kCompactBytesPerCell;
constexpr int64_t kCellPadding = 2 * astar::kAlignment;
constexpr int64_t kLaneBytes = 96;
constexpr int64_t kBytesPerSlot = 33;
constexpr int64_t kBytesPerEntity = 12;

constexpr int32_t kAbsent = -1;
constexpr int32_t kLast = 2147483647;
constexpr int kDirections = 4;
constexpr int32_t kFillerDuration = 10;

constexpr int64_t kWorkerRush = 0;
constexpr int64_t kBarracksRush = 1;
constexpr int64_t kWorkerDefense = 2;
constexpr int64_t kBarracksDefense = 3;

constexpr int32_t kNoAction = -1;
constexpr int32_t kAttack = 1;
constexpr int32_t kHarvest = 2;
constexpr int32_t kTrain = 3;
constexpr int32_t kBuild = 4;
constexpr int32_t kTrainDirection = 6;

constexpr int32_t kKindAbsent = -1;
constexpr int32_t kKindNone = 0;
constexpr int32_t kKindMove = 1;
constexpr int32_t kKindHarvest = 2;
constexpr int32_t kKindReturn = 3;
constexpr int32_t kKindProduce = 4;
constexpr int32_t kKindAttack = 5;

constexpr int32_t kTypeBase = 1;
constexpr int32_t kTypeBarracks = 2;
constexpr int32_t kTypeWorker = 3;

constexpr int kCanHarvest = 0;
constexpr int kIsResource = 1;
constexpr int kIsStockpile = 2;
constexpr int kCanAttack = 3;
constexpr int kAttackRange = 4;
constexpr int kCost = 5;
constexpr int kTableColumns = 6;

constexpr int kCommandKind = 0;
constexpr int kCommandDirection = 1;
constexpr int kCommandNoneDuration = 2;
constexpr int kCommandTargetCell = 3;
constexpr int kCommandProducedType = 4;
constexpr int kCommandRequestOrder = 5;

constexpr int kEntryKind = 0;
constexpr int kEntryUnitBirth = 1;
constexpr int kEntryOrder = 2;
constexpr int kEntryTarget = 3;
constexpr int kEntryTargetBirth = 4;
constexpr int kEntryBase = 5;
constexpr int kEntryBaseBirth = 6;
constexpr int kEntryCell = 7;
constexpr int kEntryUnitType = 8;
constexpr int kEntryRows = 9;

constexpr int32_t kFellBack = 0;
constexpr int32_t kBlocked = 1;
constexpr int32_t kMoved = 2;

constexpr uint8_t kOpen = astar::kFree;
constexpr uint8_t kTaken = 16;
constexpr uint8_t kEmpty = 32;
constexpr int kRememberShift = 4;
constexpr uint8_t kExhausted = astar::kSeenBit << kRememberShift;
constexpr int32_t kAnsweredRange = 3;

static_assert((kExhausted & (astar::kStepBits | astar::kSeenBit | kOpen | kTaken | kEmpty)) == 0, "the exhausted mark shares a cell flag");

constexpr unsigned long long kNoUnit = ~0ull;

constexpr int kWordBits = 32;
constexpr int kKeyWarps = 8;
constexpr int32_t kOrderKeys = 1024;
constexpr int64_t kScratchColumns = 2;
constexpr int64_t kKeyColumn = 0;
constexpr int64_t kOrderColumn = 1;
constexpr unsigned kEveryLane = 0xffffffffu;
constexpr int32_t kFloodBudget = 1024;
constexpr int32_t kWholeSearch = kLast;
constexpr int kFloodBoards = 3;
constexpr int kTriggered = 0;
constexpr int kHit = 1;
constexpr int kGrew = 3;
constexpr int kParked = 8;
constexpr int kSignals = 20;
constexpr int64_t kWorkspaceWaves = 16;

static_assert(kFloodBudget > 0, "a paused search has popped its start");
static_assert(kParked * sizeof(uint32_t) + sizeof(astar::Search) <= kSignals * sizeof(uint32_t), "the parked search outgrew the signal words");

__host__ __device__ constexpr bool trains_at_barracks(int64_t code) {
    return code == kBarracksRush || code == kBarracksDefense;
}

constexpr int64_t shared_bytes(int64_t cells, int64_t capacity, int64_t entities) {
    return kBytesPerCell * cells + kCellPadding + kLaneBytes + kBytesPerSlot * capacity + kBytesPerEntity * entities;
}

constexpr int64_t workspace_shared_bytes(int64_t cells) {
    return kBytesPerCell * cells + kCellPadding + kLaneBytes;
}

__host__ __device__ constexpr int64_t workspace_bytes(int64_t capacity, int64_t entities) {
    return astar::aligned(kBytesPerSlot * capacity + kBytesPerEntity * entities);
}

constexpr int16_t kEnemyRole = 1;
constexpr int16_t kResourceRole = 2;
constexpr int16_t kStockpileRole = 4;

constexpr uint8_t kExecutes = 1;
constexpr uint8_t kStanding = 2;
constexpr uint8_t kFiller = 4;
constexpr uint8_t kEligible = 8;

template <typename Slot, typename Cell>
struct Inputs {
    StateRows<Slot, Cell> state;
    Lanes<int32_t> table;
    Lanes<int32_t> player;
    Lanes<int32_t> entries[kEntryRows];
    Lanes<bool> trained;
    Lanes<int32_t> next_order;
};

struct Outputs {
    int32_t* entries[kEntryRows];
    bool* trained;
    int32_t* next_order;
    int32_t* commands;
};

struct Strategy {
    int32_t code;
    int32_t trained;
};

struct Facts {
    unsigned long long first_worker = kNoUnit;
    unsigned long long second_worker = kNoUnit;
    unsigned long long last_base = 0ull;
    int32_t any_base = 0;
    int32_t any_barracks = 0;
    int32_t workers_held = 0;
    int32_t base_cell = kAbsent;
    uint32_t reserved[nanorts::classic::whole_act::kPlayers] = {0u, 0u};
    int32_t builds = 0;
    int32_t desired = 0;
    int32_t visit = kLast;
    int32_t site = kAbsent;
    int32_t queued = 0;
    int32_t kept_count = 0;
    int32_t standing = 0;
    int32_t candidate_count = 0;
    int32_t last_present = 0;
    int32_t last_standing = 0;
    int32_t position = 0;
    int32_t exhausted = 0;
};

static_assert(sizeof(Facts) <= kLaneBytes, "the lane's facts outgrew their bytes");

struct Slots {
    int32_t* birth;
    int32_t* order;
    int32_t* goal;
    int32_t* radius;
    int32_t* claim;
    int32_t* cost;
    int16_t* start;
    int16_t* queue;
    int16_t* rank;
    uint8_t* marks;
    uint8_t* selector;
    int8_t* direction;

    __device__ static Slots carve(char* base, int capacity) {
        Slots slots;
        int32_t* words = reinterpret_cast<int32_t*>(base);
        slots.birth = words;
        slots.order = words + capacity;
        slots.goal = words + 2 * capacity;
        slots.radius = words + 3 * capacity;
        slots.claim = words + 4 * capacity;
        slots.cost = words + 5 * capacity;
        int16_t* halves = reinterpret_cast<int16_t*>(words + 6 * capacity);
        slots.start = halves;
        slots.queue = halves + capacity;
        slots.rank = halves + 2 * capacity;
        uint8_t* bytes = reinterpret_cast<uint8_t*>(halves + 3 * capacity);
        slots.marks = bytes;
        slots.selector = bytes + capacity;
        slots.direction = reinterpret_cast<int8_t*>(bytes + 2 * capacity);
        return slots;
    }
};

struct Candidates {
    int32_t* birth;
    int16_t* x;
    int16_t* y;
    int16_t* slot;
    int16_t* roles;

    __device__ static Candidates carve(char* base, int entities) {
        Candidates candidates;
        candidates.birth = reinterpret_cast<int32_t*>(base);
        int16_t* halves = reinterpret_cast<int16_t*>(candidates.birth + entities);
        candidates.x = halves;
        candidates.y = halves + entities;
        candidates.slot = halves + 2 * entities;
        candidates.roles = halves + 3 * entities;
        return candidates;
    }
};

static_assert(4 + 4 * 2 == kBytesPerEntity, "the per-entity arrays and their bytes disagree");
static_assert(nanorts::classic::whole_act::kSharedOptInLimit / kBytesPerEntity <= INT16_MAX, "a staged slot outgrew int16");

struct Unit {
    int32_t birth;
    int32_t cell;
    int32_t type;
    int32_t carried;
    int32_t rank;
    bool present;
    bool available;
};

struct Entry {
    int32_t kind;
    int32_t unit_birth;
    int32_t order;
    int32_t target;
    int32_t target_birth;
    int32_t base;
    int32_t base_birth;
    int32_t cell;
    int32_t unit_type;
    bool trained;
};

struct Fields {
    int32_t target = kAbsent;
    int32_t target_birth = kAbsent;
    int32_t base = kAbsent;
    int32_t base_birth = kAbsent;
    int32_t cell = kAbsent;
    int32_t unit_type = kAbsent;
};

struct Closest {
    int32_t slot = kAbsent;
    int32_t birth = kAbsent;
    int32_t distance = kLast;
    bool found = false;
};

struct Desire {
    int32_t kind = kKindAbsent;
    int32_t direction = kAbsent;
    int32_t target_cell = kAbsent;
    int32_t produced_type = kAbsent;
    int32_t claimed = kAbsent;
    int32_t cost = 0;
    int32_t none_duration = 0;
};

__device__ unsigned long long earliest(int32_t birth, int32_t slot) {
    return static_cast<unsigned long long>(static_cast<uint32_t>(birth)) << 32 | static_cast<uint32_t>(slot);
}

__device__ unsigned long long latest(int32_t birth, int32_t slot) {
    return static_cast<unsigned long long>(static_cast<uint32_t>(birth)) << 32 | (0xffffffffu - static_cast<uint32_t>(slot));
}

__device__ int32_t clip(int32_t value, int32_t low, int32_t high) {
    return value < low ? low : value > high ? high : value;
}

__device__ int32_t gathered(int32_t index, int32_t size) {
    return clip(index < 0 ? index + size : index, 0, size - 1);
}

__device__ int32_t step_x(int32_t direction) {
    const int32_t known = clip(direction, 0, kDirections - 1);
    return known == 1 ? 1 : known == 3 ? -1 : 0;
}

__device__ int32_t step_y(int32_t direction) {
    const int32_t known = clip(direction, 0, kDirections - 1);
    return known == 0 ? -1 : known == 2 ? 1 : 0;
}

__device__ int32_t wrapped_add(int32_t left, int32_t right) {
    return static_cast<int32_t>(static_cast<uint32_t>(left) + static_cast<uint32_t>(right));
}

__device__ int32_t neighbour(int32_t cell, int32_t direction, int32_t width) {
    return wrapped_add(cell, step_y(direction) * width + step_x(direction));
}

__device__ int32_t manhattan(int32_t cell, int32_t other, int32_t width) {
    return abs(astar::floor_mod(cell, width) - astar::floor_mod(other, width)) + abs(astar::floor_div(cell, width) - astar::floor_div(other, width));
}

__device__ int32_t squared_distance(int32_t cell, int32_t other, int32_t width) {
    const int32_t dx = astar::floor_mod(cell, width) - astar::floor_mod(other, width);
    const int32_t dy = astar::floor_div(cell, width) - astar::floor_div(other, width);
    return dx * dx + dy * dy;
}

__device__ int32_t adjacent_direction(int32_t origin, int32_t goal, int32_t width) {
    if (goal == kAbsent) {
        return kAbsent;
    }

    const int32_t dx = astar::floor_mod(goal, width) - astar::floor_mod(origin, width);
    const int32_t dy = astar::floor_div(goal, width) - astar::floor_div(origin, width);

    for (int32_t direction = 0; direction < kDirections; ++direction) {
        if (dx == step_x(direction) && dy == step_y(direction)) {
            return direction;
        }
    }

    return kAbsent;
}

template <typename Slot, typename Cell>
struct Lane {
    const int32_t* birth;
    const int8_t* unit_type;
    const int8_t* owner;
    const Cell* cell;
    const int32_t* carried;
    const int8_t* pending_kind;
    const int8_t* pending_direction;
    const int8_t* pending_produced_type;
    const Slot* entity_at;
    const int32_t* resources;
    const bool* terrain;
    const int32_t* table;
    int32_t player;
    Extents size;

    __device__ Lane(const Inputs<Slot, Cell>& in, int64_t lane, const Extents& extents) : birth(in.state.birth.at(lane)), unit_type(in.state.unit_type.at(lane)), owner(in.state.owner.at(lane)), cell(in.state.cell.at(lane)), carried(in.state.carried.at(lane)), pending_kind(in.state.pending_kind.at(lane)), pending_direction(in.state.pending_direction.at(lane)), pending_produced_type(in.state.pending_produced_type.at(lane)), entity_at(in.state.entity_at.at(lane)), resources(in.state.resources.at(lane)), terrain(in.state.terrain.at(lane)), table(in.table.at(lane)), player(in.player.at(lane)[0]), size(extents) {}

    __device__ bool active(int32_t slot) const {
        return birth[slot] != kAbsent;
    }

    __device__ int32_t type_of(int32_t slot) const {
        return clip(unit_type[slot], 0, size.types - 1);
    }

    __device__ int32_t at(int32_t type, int column) const {
        return table[type * kTableColumns + column];
    }

    __device__ int32_t cost(int32_t type) const {
        return at(type, kCost);
    }

    __device__ int32_t cell_at(int32_t slot) const {
        return static_cast<int32_t>(cell[slot]);
    }

    __device__ bool enemy(int32_t slot) const {
        const int32_t holder = owner[slot];
        return holder != kAbsent && holder != player;
    }

    __device__ bool exists(int32_t slot, int32_t born) const {
        return slot != kAbsent && birth[clip(slot, 0, size.entities - 1)] == born;
    }

    __device__ int32_t cell_of(int32_t slot) const {
        return slot != kAbsent ? cell_at(clip(slot, 0, size.entities - 1)) : kAbsent;
    }

    __device__ int32_t balance(int32_t who) const {
        return resources[gathered(who, nanorts::classic::whole_act::kPlayers)];
    }
};

__device__ void consider(Closest& best, bool candidate, int32_t slot, int32_t born, int32_t distance) {
    if (candidate && (!best.found || distance < best.distance || (distance == best.distance && (born < best.birth || (born == best.birth && slot < best.slot))))) {
        best = Closest{slot, born, distance, true};
    }
}

__device__ void closest_units(const Candidates& candidates, int32_t count, int32_t width, const Unit& unit, bool worker, Closest& enemy, Closest& resource, Closest& stockpile) {
    if (!unit.present) {
        return;
    }

    const int32_t x0 = astar::floor_mod(unit.cell, width);
    const int32_t y0 = astar::floor_div(unit.cell, width);
    const int32_t wanted = worker ? kEnemyRole | kResourceRole | kStockpileRole : kEnemyRole;

    for (int32_t index = 0; index < count; ++index) {
        const int32_t roles = candidates.roles[index] & wanted;

        if (roles == 0) {
            continue;
        }

        const int32_t slot = candidates.slot[index];
        const int32_t born = candidates.birth[index];
        const int32_t distance = abs(x0 - candidates.x[index]) + abs(y0 - candidates.y[index]);
        consider(enemy, (roles & kEnemyRole) != 0, slot, born, distance);
        consider(resource, (roles & kResourceRole) != 0, slot, born, distance);
        consider(stockpile, (roles & kStockpileRole) != 0, slot, born, distance);
    }
}

__device__ void put(Entry& entry, const Unit& unit, bool chosen, bool last, int32_t kind, const Fields& fields, uint32_t next_order, int32_t capacity) {
    if (!chosen) {
        return;
    }

    const bool known = entry.kind != kNoAction && entry.unit_birth == unit.birth;

    if (!known) {
        entry.order = static_cast<int32_t>(next_order + static_cast<uint32_t>(last ? capacity : unit.rank));
    }

    entry.kind = kind;
    entry.unit_birth = unit.birth;
    entry.target = fields.target;
    entry.target_birth = fields.target_birth;
    entry.base = fields.base;
    entry.base_birth = fields.base_birth;
    entry.cell = fields.cell;
    entry.unit_type = fields.unit_type;
    entry.trained = false;
}

template <typename Slot, typename Cell>
__device__ int32_t building_site(const Lane<Slot, Cell>& lane, const uint8_t* flags, Facts* facts, int32_t reserved) {
    const Extents& size = lane.size;
    const int32_t longest = size.height > size.width ? size.height : size.width;
    __syncthreads();

    if (threadIdx.x == 0) {
        facts->visit = kLast;
        facts->site = kAbsent;
    }

    __syncthreads();
    const int32_t x0 = astar::floor_mod(facts->desired, size.width);
    const int32_t y0 = astar::floor_div(facts->desired, size.width);
    const auto visit = [&](int32_t cell) {
        const int32_t dx = cell % size.width - x0;
        const int32_t dy = cell / size.width - y0;
        const int32_t ring = abs(dx) > abs(dy) ? abs(dx) : abs(dy);

        if (ring == 0) {
            return kLast;
        }

        const int32_t side = dy == -ring ? 0 : dx == ring ? 1 : dy == ring ? 2 : 3;
        const int32_t along = (side == 0 || side == 2 ? dx : dy) + ring;
        return (ring * 4 + side) * (2 * longest + 1) + along;
    };

    const auto open = [&](int32_t cell, int32_t value) { return (flags[cell] & kEmpty) != 0 && cell != reserved && value != kLast; };

    for (int32_t cell = threadIdx.x; cell < size.cells; cell += blockDim.x) {
        const int32_t value = visit(cell);

        if (open(cell, value)) {
            atomicMin(&facts->visit, value);
        }
    }

    __syncthreads();

    for (int32_t cell = threadIdx.x; cell < size.cells; cell += blockDim.x) {
        const int32_t value = visit(cell);

        if (open(cell, value) && value == facts->visit) {
            facts->site = cell;
        }
    }

    __syncthreads();
    return facts->visit == kLast ? kAbsent : facts->site;
}

template <typename Slot, typename Cell>
__device__ int32_t build(const Lane<Slot, Cell>& lane, const uint8_t* flags, Facts* facts, Entry& entry, const Unit& unit, bool builder, int32_t type, int32_t reserved, uint32_t next_order) {
    const bool building = entry.kind == kBuild && entry.unit_birth == unit.birth && entry.unit_type == type;
    const bool builds = builder && !building;
    __syncthreads();

    if (threadIdx.x == 0) {
        facts->builds = 0;
    }

    __syncthreads();

    if (builds) {
        facts->builds = 1;
        facts->desired = unit.cell;
    }

    __syncthreads();
    const bool any = facts->builds != 0;
    const int32_t site = any ? building_site(lane, flags, facts, reserved) : kAbsent;
    Fields fields;
    fields.cell = site;
    fields.unit_type = type;
    put(entry, unit, builds, false, kBuild, fields, next_order, lane.size.capacity);
    return any && site != kAbsent ? site : reserved;
}

__device__ bool rush_harvest(Entry& entry, const Unit& unit, bool harvester, const Closest& resource, const Closest& stockpile, uint32_t next_order, int32_t capacity) {
    const bool carrying = unit.carried > 0;
    const bool harvesting = entry.kind == kHarvest && entry.unit_birth == unit.birth;
    const bool same_base = entry.base == stockpile.slot && entry.base_birth == stockpile.birth;
    const bool same_target = entry.target == resource.slot && entry.target_birth == resource.birth;
    const bool occupied = carrying ? stockpile.found : stockpile.found && resource.found;
    const bool unchanged = harvesting && same_base && (carrying || same_target);
    Fields fields;
    fields.target = carrying ? kAbsent : resource.slot;
    fields.target_birth = carrying ? kAbsent : resource.birth;
    fields.base = stockpile.slot;
    fields.base_birth = stockpile.birth;
    put(entry, unit, harvester && occupied && !unchanged, false, kHarvest, fields, next_order, capacity);
    return harvester && !occupied;
}

__device__ void defense_harvest(Entry& entry, const Unit& unit, bool harvester, const Closest& resource, const Closest& stockpile, uint32_t next_order, int32_t capacity) {
    const bool unchanged = entry.kind == kHarvest && entry.unit_birth == unit.birth && entry.target == resource.slot && entry.target_birth == resource.birth && entry.base == stockpile.slot && entry.base_birth == stockpile.birth;
    Fields fields;
    fields.target = resource.slot;
    fields.target_birth = resource.birth;
    fields.base = stockpile.slot;
    fields.base_birth = stockpile.birth;
    put(entry, unit, harvester && resource.found && stockpile.found && !unchanged, false, kHarvest, fields, next_order, capacity);
}

__device__ Fields attacking(const Closest& enemy) {
    Fields fields;
    fields.target = enemy.slot;
    fields.target_birth = enemy.birth;
    return fields;
}

template <typename Slot, typename Cell>
__device__ void defend(const Lane<Slot, Cell>& lane, const Facts* facts, Entry& entry, const Unit& unit, bool defender, const Closest& enemy, uint32_t next_order) {
    const int32_t reach = lane.size.height / 2;
    const int32_t base_distance = facts->any_base != 0 ? manhattan(unit.cell, facts->base_cell, lane.size.width) : 0;
    const bool engages = enemy.found && (enemy.distance < reach || base_distance < reach);
    Fields fields;
    fields.target = engages ? enemy.slot : kAbsent;
    fields.target_birth = engages ? enemy.birth : kAbsent;
    put(entry, unit, defender, false, kAttack, fields, next_order, lane.size.capacity);
}

template <typename Slot, typename Cell>
__device__ void decide(const Lane<Slot, Cell>& lane, const uint8_t* flags, Facts* facts, const Strategy& strategy, Entry& entry, const Unit& unit, const Closest& enemy, const Closest& resource, const Closest& stockpile, uint32_t next_order) {
    const int32_t capacity = lane.size.capacity;
    const uint32_t step = static_cast<uint32_t>(capacity) + 1u;
    uint32_t next = next_order;
    const int32_t resources = lane.balance(lane.player);
    const bool worker = unit.present && lane.at(unit.type, kCanHarvest) != 0;
    const bool melee = unit.present && lane.at(unit.type, kCanAttack) != 0 && lane.at(unit.type, kCanHarvest) == 0 && unit.available;
    const unsigned long long key = earliest(unit.birth, threadIdx.x);
    const bool has_worker = facts->first_worker != kNoUnit;
    const bool builds_base = facts->any_base == 0 && resources >= lane.cost(kTypeBase);
    const bool base_builder = worker && key == facts->first_worker && builds_base;
    const unsigned long long after_base = builds_base && has_worker ? facts->second_worker : facts->first_worker;
    const bool rush = strategy.code == kWorkerRush || strategy.code == kBarracksRush;
    const bool barracks = trains_at_barracks(strategy.code);

    if (barracks) {
        Fields worker_type;
        worker_type.unit_type = kTypeWorker;
        put(entry, unit, unit.present && unit.type == kTypeBase && unit.available && facts->workers_held < 1 && resources >= lane.cost(kTypeWorker), false, kTrain, worker_type, next, capacity);
        next += step;
        Fields trained_type;
        trained_type.unit_type = strategy.trained;
        put(entry, unit, unit.present && unit.type == kTypeBarracks && unit.available && resources >= lane.cost(strategy.trained), false, kTrain, trained_type, next, capacity);
        next += step;
    } else {
        Fields worker_type;
        worker_type.unit_type = kTypeWorker;
        put(entry, unit, unit.present && unit.type == kTypeBase && unit.available && resources >= lane.cost(kTypeWorker), false, kTrain, worker_type, next, capacity);
        next += step;
    }

    if (rush) {
        put(entry, unit, melee && enemy.found, false, kAttack, attacking(enemy), next, capacity);
    } else {
        defend(lane, facts, entry, unit, melee, enemy, next);
    }

    next += step;
    const int32_t reserved = build(lane, flags, facts, entry, unit, base_builder, kTypeBase, kAbsent, next);
    next += step;

    if (!barracks) {
        const bool harvester = worker && !base_builder && key == after_base;

        if (rush) {
            const bool idle = rush_harvest(entry, unit, harvester, resource, stockpile, next, capacity);
            next += step;
            const bool free = (worker && !base_builder && !harvester) || idle;
            put(entry, unit, free && enemy.found, idle, kAttack, attacking(enemy), next, capacity);
        } else {
            defense_harvest(entry, unit, harvester, resource, stockpile, next, capacity);
            next += step;
            defend(lane, facts, entry, unit, worker && !base_builder && !harvester, enemy, next);
        }

        return;
    }

    const int32_t used = builds_base && has_worker ? lane.cost(kTypeBase) : 0;
    const bool builds_barracks = facts->any_barracks == 0 && resources >= wrapped_add(lane.cost(kTypeBarracks), used);
    const bool barracks_builder = worker && !base_builder && key == after_base && builds_barracks;
    build(lane, flags, facts, entry, unit, barracks_builder, kTypeBarracks, reserved, next);
    next += step;
    const bool free = worker && !base_builder && !barracks_builder;

    if (rush) {
        const bool idle = rush_harvest(entry, unit, free, resource, stockpile, next, capacity);
        next += step;
        put(entry, unit, idle && enemy.found, false, kAttack, attacking(enemy), next, capacity);
    } else {
        defense_harvest(entry, unit, free, resource, stockpile, next, capacity);
    }
}

struct Usage {
    uint32_t reserved;
    int32_t balance;
    bool other_within;
};

template <typename Slot, typename Cell>
__device__ Desire production(const Lane<Slot, Cell>& lane, const uint8_t* flags, const Usage& usage, int32_t cell, int32_t direction, int32_t produced_type) {
    const Extents& size = lane.size;
    const int32_t claimed = direction != kAbsent ? neighbour(cell, direction, size.width) : kAbsent;
    const int32_t cost = lane.cost(clip(produced_type, 0, size.types - 1));
    const int32_t reserved = static_cast<int32_t>(usage.reserved);
    const bool allowed = direction != kAbsent && (flags[clip(claimed, 0, size.cells - 1)] & kTaken) == 0 && (reserved == 0 || wrapped_add(cost, reserved) <= usage.balance) && usage.other_within;
    Desire desire;

    if (allowed) {
        desire.kind = kKindProduce;
        desire.direction = direction;
        desire.produced_type = produced_type;
        desire.claimed = claimed;
        desire.cost = cost;
    }

    return desire;
}

template <typename Slot, typename Cell>
__device__ int32_t training_direction(const Lane<Slot, Cell>& lane, const uint8_t* flags, const Candidates& candidates, int32_t count, int32_t cell, int32_t trained) {
    const Extents& size = lane.size;
    const int32_t x0 = astar::floor_mod(cell, size.width);
    const int32_t y0 = astar::floor_div(cell, size.width);
    const int32_t wanted = lane.at(clip(trained, 0, size.types - 1), kCanHarvest) != 0 ? kResourceRole : kEnemyRole;
    int32_t closest[kDirections] = {kLast, kLast, kLast, kLast};
    bool any_near = false;

    for (int32_t index = 0; index < count; ++index) {
        if ((candidates.roles[index] & wanted) == 0) {
            continue;
        }

        any_near = true;
        const int32_t ex = candidates.x[index];
        const int32_t ey = candidates.y[index];

        for (int32_t direction = 0; direction < kDirections; ++direction) {
            const int32_t distance = abs(x0 + step_x(direction) - ex) + abs(y0 + step_y(direction) - ey);

            if (distance < closest[direction]) {
                closest[direction] = distance;
            }
        }
    }

    int32_t best = 0;
    int32_t best_score = 0;
    bool any_open = false;

    for (int32_t direction = 0; direction < kDirections; ++direction) {
        const int32_t x = x0 + step_x(direction);
        const int32_t y = y0 + step_y(direction);
        const bool open = x >= 0 && x < size.width && y >= 0 && y < size.height && (flags[y * size.width + x] & kOpen) != 0;
        const int32_t score = open ? (any_near ? -closest[direction] : 0) : -kLast;

        if (direction == 0 || score > best_score) {
            best = direction;
            best_score = score;
        }

        any_open |= open;
    }

    return any_open ? best : kAbsent;
}

struct Row {
    int32_t goal;
    int32_t radius;
    Desire fallback;
};

template <typename Slot, typename Cell>
__device__ Row plan(const Lane<Slot, Cell>& lane, const uint8_t* flags, const Candidates& candidates, int32_t count, const Usage& usage, const Entry& entry, const Unit& unit) {
    const Extents& size = lane.size;
    const bool carrying = unit.carried > 0;
    const int32_t target_cell = lane.cell_of(entry.target);
    const int32_t range = lane.at(unit.type, kAttackRange);
    const bool in_range = squared_distance(unit.cell, target_cell, size.width) <= range * range;
    const int32_t harvest_goal = carrying ? lane.cell_of(entry.base) : target_cell;
    int32_t goal = kAbsent;
    int32_t radius = 0;
    Desire fallback;

    if (entry.kind == kAttack) {
        goal = target_cell;
        radius = range;

        if (in_range && target_cell != kAbsent) {
            fallback.kind = kKindAttack;
            fallback.target_cell = target_cell;
        }
    } else if (entry.kind == kHarvest) {
        goal = harvest_goal;
        radius = 1;
        const int32_t direction = adjacent_direction(unit.cell, harvest_goal, size.width);

        if (direction != kAbsent) {
            fallback.kind = carrying ? kKindReturn : kKindHarvest;
            fallback.direction = direction;
        }
    } else if (entry.kind == kTrain) {
        fallback = production(lane, flags, usage, unit.cell, training_direction(lane, flags, candidates, count, unit.cell, entry.unit_type), entry.unit_type);
    } else if (entry.kind == kBuild) {
        goal = entry.cell;
        radius = 1;
        fallback = production(lane, flags, usage, unit.cell, adjacent_direction(unit.cell, entry.cell, size.width), entry.unit_type);
    }

    const bool searches = goal != kAbsent && !(entry.kind == kAttack && in_range);
    return Row{searches ? goal : unit.cell, searches ? radius : 0, fallback};
}

struct Shared {
    astar::CompactScratch scratch;
    uint8_t* flags;
    Facts* facts;
    Candidates candidates;
    Slots slots;

    template <bool InWorkspace>
    __device__ static Shared carve(uint64_t* shared, const Extents& size, char* workspace) {
        Shared carved;
        carved.scratch = astar::CompactScratch::carve(shared, size.cells);
        carved.flags = carved.scratch.state;
        char* const after_cells = reinterpret_cast<char*>(shared) + astar::aligned(astar::compact_bytes(size.cells));
        char* const arrays = InWorkspace ? workspace : after_cells + kLaneBytes;
        carved.facts = reinterpret_cast<Facts*>(after_cells);
        carved.candidates = Candidates::carve(arrays, size.entities);
        carved.slots = Slots::carve(arrays + kBytesPerEntity * size.entities, size.capacity);
        return carved;
    }
};

template <typename Slot, typename Cell>
__device__ void mark_pending_claims(const Lane<Slot, Cell>& lane, const Shared& shared) {
    const Extents& size = lane.size;

    if (threadIdx.x == 0) {
        *shared.facts = Facts{};
    }

    for (int32_t cell = threadIdx.x; cell < size.cells; cell += blockDim.x) {
        shared.scratch.link[cell] = 0;
    }

    __syncthreads();

    for (int32_t slot = threadIdx.x; slot < size.entities; slot += blockDim.x) {
        if (!lane.active(slot)) {
            continue;
        }

        const int32_t kind = lane.pending_kind[slot];

        if (kind == kKindMove || kind == kKindProduce) {
            int32_t target = neighbour(lane.cell_at(slot), lane.pending_direction[slot], size.width);

            if (target < 0) {
                target += size.cells;
            }

            if (target >= 0 && target < size.cells) {
                shared.scratch.link[target] = 1;
            }
        }

        if (kind == kKindProduce && slot >= size.neutral) {
            const int32_t block = (slot - size.neutral) / size.capacity;
            const int32_t produced = clip(lane.pending_produced_type[slot], 0, size.types - 1);
            atomicAdd(&shared.facts->reserved[block], static_cast<uint32_t>(lane.cost(produced)));
        }
    }
}

template <typename Slot, typename Cell>
__device__ void stage_candidates(const Lane<Slot, Cell>& lane, const Shared& shared) {
    const Extents& size = lane.size;
    const Candidates& candidates = shared.candidates;

    for (int32_t slot = threadIdx.x; slot < size.entities; slot += blockDim.x) {
        const int32_t born = lane.birth[slot];

        if (born == kAbsent) {
            continue;
        }

        const int32_t type = lane.type_of(slot);
        const int32_t roles = (lane.enemy(slot) ? kEnemyRole : 0) | (lane.at(type, kIsResource) != 0 ? kResourceRole : 0) | (lane.at(type, kIsStockpile) != 0 && lane.owner[slot] == lane.player ? kStockpileRole : 0);

        if (roles == 0) {
            continue;
        }

        const int32_t cell = lane.cell_at(slot);
        const int32_t index = atomicAdd(&shared.facts->candidate_count, 1);
        candidates.birth[index] = born;
        candidates.x[index] = static_cast<int16_t>(astar::floor_mod(cell, size.width));
        candidates.y[index] = static_cast<int16_t>(astar::floor_div(cell, size.width));
        candidates.slot[index] = static_cast<int16_t>(slot);
        candidates.roles[index] = static_cast<int16_t>(roles);
    }
}

template <typename Slot, typename Cell>
__device__ void load_own_slot(const Inputs<Slot, Cell>& in, const Lane<Slot, Cell>& lane, const Shared& shared, int64_t lane_index, Unit& unit, Entry& entry) {
    const Extents& size = lane.size;
    const int32_t thread = threadIdx.x;
    const int32_t first = clip(size.neutral + lane.player * size.capacity, 0, size.entities - size.capacity);
    const int32_t slot = first + thread;
    unit.birth = lane.birth[slot];
    unit.present = unit.birth != kAbsent;
    unit.cell = lane.cell_at(slot);
    unit.type = lane.type_of(slot);
    unit.carried = lane.carried[slot];
    unit.available = unit.present && lane.pending_kind[slot] == kKindAbsent;
    shared.slots.birth[thread] = unit.birth;
    const int32_t* row[kEntryRows];

    for (int k = 0; k < kEntryRows; ++k) {
        row[k] = in.entries[k].at(lane_index);
    }

    entry = Entry{row[kEntryKind][thread], row[kEntryUnitBirth][thread], row[kEntryOrder][thread], row[kEntryTarget][thread], row[kEntryTargetBirth][thread], row[kEntryBase][thread], row[kEntryBaseBirth][thread], row[kEntryCell][thread], row[kEntryUnitType][thread], in.trained.at(lane_index)[thread]};

    if (!unit.present) {
        return;
    }

    Facts* facts = shared.facts;
    atomicMax(&facts->last_present, thread + 1);

    if (unit.type == kTypeBase) {
        atomicOr(&facts->any_base, 1);
        atomicMax(&facts->last_base, latest(unit.birth, thread));
    }

    if (unit.type == kTypeBarracks) {
        atomicOr(&facts->any_barracks, 1);
    }

    if (unit.type == kTypeWorker) {
        atomicAdd(&facts->workers_held, 1);
    }

    if (lane.at(unit.type, kCanHarvest) != 0) {
        atomicMin(&facts->first_worker, earliest(unit.birth, thread));
    }
}

template <typename Slot, typename Cell>
__device__ void flag_cells(const Lane<Slot, Cell>& lane, const Shared& shared) {
    for (int32_t cell = threadIdx.x; cell < lane.size.cells; cell += blockDim.x) {
        const bool empty = !lane.terrain[cell] && static_cast<int32_t>(lane.entity_at[cell]) == kAbsent;
        const bool pending = shared.scratch.link[cell] != 0;
        shared.flags[cell] = (empty ? kEmpty : 0) | (pending ? kTaken : 0) | (empty && !pending ? kOpen : 0);
    }
}

__device__ void find_second_worker_and_base(const Shared& shared, bool worker, Unit& unit) {
    Facts* facts = shared.facts;
    const int32_t thread = threadIdx.x;

    if (worker && earliest(unit.birth, thread) != facts->first_worker) {
        atomicMin(&facts->second_worker, earliest(unit.birth, thread));
    }

    if (unit.present && unit.type == kTypeBase && latest(unit.birth, thread) == facts->last_base) {
        facts->base_cell = unit.cell;
    }
}

__device__ int32_t rank_among_present(const Slots& slots, int32_t last_present, int32_t birth) {
    int32_t rank = 0;

    for (int32_t slot = 0; slot < last_present; ++slot) {
        const int32_t born = slots.birth[slot];
        rank += born != kAbsent && born < birth;
    }

    return rank;
}

template <typename Slot, typename Cell>
__device__ bool completed(const Lane<Slot, Cell>& lane, const Entry& entry, const Unit& unit) {
    if (entry.kind == kAttack) {
        return !lane.exists(entry.target, entry.target_birth);
    }

    if (entry.kind == kHarvest) {
        return unit.carried > 0 ? !lane.exists(entry.base, entry.base_birth) : !lane.exists(entry.target, entry.target_birth);
    }

    if (entry.kind == kTrain) {
        return entry.trained;
    }

    if (entry.kind == kBuild) {
        return entry.cell != kAbsent && static_cast<int32_t>(lane.entity_at[clip(entry.cell, 0, lane.size.cells - 1)]) != kAbsent;
    }

    return false;
}

__device__ void record_row(const Shared& shared, const Entry& entry, const Unit& unit, const Row& row, bool standing, bool executes) {
    const Slots& slots = shared.slots;
    const int32_t thread = threadIdx.x;
    slots.order[thread] = entry.order;
    slots.goal[thread] = row.goal;
    slots.radius[thread] = row.radius;
    slots.claim[thread] = row.fallback.claimed;
    slots.cost[thread] = row.fallback.cost;
    slots.start[thread] = static_cast<int16_t>(unit.cell);
    slots.rank[thread] = static_cast<int16_t>(kAbsent);
    slots.selector[thread] = kFellBack;
    slots.direction[thread] = static_cast<int8_t>(kAbsent);
    slots.marks[thread] = (executes ? kExecutes : 0) | (standing ? kStanding : 0) | (row.fallback.kind != kKindAbsent ? kEligible : 0);

    if (executes) {
        atomicAdd(&shared.facts->queued, 1);
    }

    if (standing) {
        atomicAdd(&shared.facts->standing, 1);
        atomicMax(&shared.facts->last_standing, thread + 1);
    }
}

__device__ int32_t queue_slot_and_settle(const Slots& slots, int32_t last_standing, const Entry& entry, bool executes) {
    const int32_t thread = threadIdx.x;
    const int32_t key = executes ? entry.order : kLast;
    int32_t position = 0;
    int32_t settled = 0;

    for (int32_t slot = 0; slot < last_standing; ++slot) {
        const uint8_t marks = slots.marks[slot];
        const int32_t order = slots.order[slot];
        const int32_t other_key = (marks & kExecutes) != 0 ? order : kLast;
        position += other_key < key || (other_key == key && slot < thread);
        settled += (marks & kStanding) != 0 && order < entry.order;
    }

    slots.queue[position] = static_cast<int16_t>(thread);
    return settled;
}

__device__ int32_t row_words(int32_t width) {
    return (width + kWordBits - 1) / kWordBits;
}

__device__ bool floods(const Extents& size) {
    return size.cells > kFloodBudget && (kSignals + int64_t{kFloodBoards} * size.height * row_words(size.width)) * static_cast<int64_t>(sizeof(uint32_t)) <= kBytesPerEntity * size.entities;
}

__device__ uint32_t run_fill(uint32_t passable, uint32_t seeds) {
    return (((passable + seeds) ^ passable) & passable) | seeds;
}

template <bool InWorkspace>
__device__ __noinline__ bool flood_reaches(uint32_t* signals, const uint8_t* state, int32_t start, int32_t target, int32_t range, int32_t width, int32_t height) {
    const int32_t across = row_words(width);
    const int32_t words = height * across;
    uint32_t* const open = signals + kSignals;
    uint32_t* const goal = open + words;
    uint32_t* const reached = goal + words;
    const int32_t target_x = astar::floor_mod(target, width);
    const int32_t target_y = astar::floor_div(target, width);
    const int32_t squared_range = static_cast<int32_t>(static_cast<uint32_t>(range) * static_cast<uint32_t>(range));
    const int32_t lane = threadIdx.x % kWordBits;

    for (int32_t word = threadIdx.x / kWordBits; word < words; word += blockDim.x / kWordBits) {
        const int32_t y = word / across;
        const int32_t x = (word - y * across) * kWordBits + lane;
        const int32_t cell = y * width + x;
        const bool inside = x < width;
        const int32_t dx = x - target_x;
        const int32_t dy = y - target_y;
        const uint32_t passable = __ballot_sync(kEveryLane, inside && (state[cell] & astar::kFree) != 0);
        const uint32_t near = __ballot_sync(kEveryLane, inside && dx * dx + dy * dy <= squared_range);
        const uint32_t seed = __ballot_sync(kEveryLane, inside && (cell == start || (state[cell] & astar::kSeenBit) != 0));

        if (lane == 0) {
            open[word] = passable;
            goal[word] = near;
            reached[word] = seed;
        }
    }

    if (threadIdx.x < kParked - kHit) {
        signals[kHit + threadIdx.x] = 0u;
    }

    const int32_t first_row = threadIdx.x / across;
    const int32_t first_column = threadIdx.x - first_row * across;
    const int32_t rows_apart = blockDim.x / across;
    const int32_t columns_apart = blockDim.x - rows_apart * across;
    __syncthreads();

    for (int32_t round = 0;; ++round) {
        bool grew = false;
        bool hit = false;
        int32_t y = first_row;
        int32_t column = first_column;

        for (int32_t word = threadIdx.x; word < words; word += blockDim.x) {
            const uint32_t was = reached[word];
            const uint32_t passable = open[word];
            uint32_t beside = was << 1 | was >> 1;

            if (y > 0) {
                beside |= reached[word - across];
            }

            if (y < height - 1) {
                beside |= reached[word + across];
            }

            if (column > 0) {
                beside |= reached[word - 1] >> (kWordBits - 1);
            }

            if (column < across - 1) {
                beside |= reached[word + 1] << (kWordBits - 1);
            }

            const uint32_t seeds = (was | beside) & passable;
            const uint32_t now = was | run_fill(passable, seeds) | __brev(run_fill(__brev(passable), __brev(seeds)));
            hit = hit || (now & goal[word]) != 0u;

            if (now != was) {
                reached[word] = now;
                grew = true;
            }

            y += rows_apart;
            column += columns_apart;

            if (column >= across) {
                column -= across;
                ++y;
            }
        }

        if (hit) {
            signals[kHit + round % 2] = 1u;
        }

        if (grew) {
            signals[kGrew + round % 3] = 1u;
        }

        if (threadIdx.x == 0) {
            signals[kGrew + (round + 1) % 3] = 0u;
        }

        __syncthreads();

        if (signals[kHit + round % 2] != 0u) {
            return true;
        }

        if (signals[kGrew + round % 3] == 0u) {
            return false;
        }
    }
}

__device__ void settle_row(const Slots& slots, uint8_t* flags, const Extents& size, const Usage& usage, bool moves_allowed, int32_t slot, const astar::Path& path, uint32_t& kept_cost, int32_t& kept_count) {
    const int32_t start = slots.start[slot];
    const bool stepped = path.step != astar::kAbsent;
    int32_t selector = kFellBack;
    int32_t direction = kAbsent;
    bool eligible = (slots.marks[slot] & kEligible) != 0;
    int32_t claim = slots.claim[slot];
    int32_t cost = slots.cost[slot];

    if (stepped && moves_allowed) {
        selector = kMoved;
        direction = path.step;
        eligible = true;
        claim = neighbour(start, direction, size.width);
        cost = 0;
    } else if (stepped) {
        selector = kBlocked;
        eligible = false;
        claim = kAbsent;
        cost = 0;
    }

    const bool on_board = claim >= 0 && claim < size.cells;
    const bool conflicting = on_board && (flags[claim] & kTaken) != 0;
    const bool overdrawn = cost > 0 && static_cast<int32_t>(usage.reserved + kept_cost + static_cast<uint32_t>(cost)) > usage.balance;
    const bool kept = eligible && !conflicting && !overdrawn;

    if (on_board) {
        flags[claim] = (flags[claim] & ~kOpen) | (kept ? kTaken : 0);
    }

    slots.rank[slot] = static_cast<int16_t>(kept ? kept_count : kAbsent);
    slots.selector[slot] = static_cast<uint8_t>(selector);
    slots.direction[slot] = static_cast<int8_t>(direction);

    if (kept) {
        kept_cost += static_cast<uint32_t>(cost);
        ++kept_count;
    }
}

__device__ void remember_exhausted(uint8_t* state, int32_t cells) {
    constexpr uint32_t kSeen = 0x01010101u * astar::kSeenBit;
    uint4* words = reinterpret_cast<uint4*>(state);
    const int32_t whole = cells / static_cast<int32_t>(sizeof(uint4));

    for (int32_t at = threadIdx.x; at < whole; at += blockDim.x) {
        uint4 word = words[at];
        word.x = (word.x & ~kSeen) | ((word.x & kSeen) << kRememberShift);
        word.y = (word.y & ~kSeen) | ((word.y & kSeen) << kRememberShift);
        word.z = (word.z & ~kSeen) | ((word.z & kSeen) << kRememberShift);
        word.w = (word.w & ~kSeen) | ((word.w & kSeen) << kRememberShift);
        words[at] = word;
    }

    for (int32_t cell = whole * static_cast<int32_t>(sizeof(uint4)) + threadIdx.x; cell < cells; cell += blockDim.x) {
        const uint8_t was = state[cell];
        state[cell] = static_cast<uint8_t>((was & ~astar::kSeenBit) | ((was & astar::kSeenBit) << kRememberShift));
    }
}

__device__ astar::Path answered(const uint8_t* state, const Extents& size, int32_t start, int32_t goal, int32_t radius, uint8_t exhausted) {
    const astar::Path searched{astar::kUnfinished, astar::kAbsent, astar::kAbsent, 0};
    const astar::Path unreached{0, astar::kAbsent, astar::kAbsent, 0};

    if (start < 0 || start >= size.cells || radius < 0 || radius > kAnsweredRange) {
        return searched;
    }

    const int32_t width = size.width;
    const int32_t target_x = astar::floor_mod(goal, width);
    const int32_t target_y = astar::floor_div(goal, width);
    const int32_t start_x = astar::floor_mod(start, width);
    const int32_t start_y = astar::floor_div(start, width);
    const int32_t squared = radius * radius;

    if ((start_x - target_x) * (start_x - target_x) + (start_y - target_y) * (start_y - target_y) <= squared) {
        return astar::Path{1, astar::kAbsent, 0, 1};
    }

    uint8_t inside = 0;

    for (int32_t dy = -radius; dy <= radius; ++dy) {
        for (int32_t dx = -radius; dx <= radius; ++dx) {
            const int32_t x = target_x + dx;
            const int32_t y = target_y + dy;

            if (dx * dx + dy * dy <= squared && x >= 0 && x < width && y >= 0 && y < size.height) {
                inside |= state[y * width + x];
            }

            if ((inside & astar::kFree) != 0 && (exhausted == 0 || (inside & exhausted) != 0)) {
                return searched;
            }
        }
    }

    if ((inside & astar::kFree) == 0) {
        return unreached;
    }

    const uint8_t up = start_y > 0 ? state[start - width] : uint8_t{0};
    const uint8_t right = start_x < width - 1 ? state[start + 1] : uint8_t{0};
    const uint8_t down = start_y < size.height - 1 ? state[start + width] : uint8_t{0};
    const uint8_t left = start_x > 0 ? state[start - 1] : uint8_t{0};
    const auto closed = [exhausted](uint8_t cell) { return (cell & astar::kFree) == 0 || (cell & exhausted) != 0; };
    return closed(up) && closed(right) && closed(down) && closed(left) ? unreached : searched;
}

__device__ int32_t settle_answered(const Slots& slots, uint8_t* flags, const Extents& size, const Usage& usage, bool moves_allowed, int32_t position, int32_t queued, uint8_t exhausted, uint32_t& kept_cost, int32_t& kept_count) {
    for (; position < queued && size.cells <= kFloodBudget; ++position) {
        const int32_t slot = slots.queue[position];
        const astar::Path path = answered(flags, size, slots.start[slot], slots.goal[slot], slots.radius[slot], exhausted);

        if (path.found == astar::kUnfinished) {
            break;
        }

        settle_row(slots, flags, size, usage, moves_allowed, slot, path, kept_cost, kept_count);
    }

    return position;
}

template <bool kAnswers, bool InWorkspace>
__device__ void run_ordered_pass(const Shared& shared, const Extents& size, const Usage& usage) {
    const Slots& slots = shared.slots;
    astar::CompactScratch scratch = shared.scratch;
    uint8_t* flags = shared.flags;
    Facts* const facts = shared.facts;
    uint32_t* const signals = reinterpret_cast<uint32_t*>(shared.candidates.birth);
    astar::Search* const parked = reinterpret_cast<astar::Search*>(signals + kParked);
    const bool flooded = floods(size);
    const int32_t queued = facts->queued;
    const bool moves_allowed = usage.other_within && (usage.reserved == 0u || static_cast<int32_t>(usage.reserved) <= usage.balance);
    uint32_t kept_cost = 0;
    int32_t kept_count = 0;
    int32_t position = -1;
    uint8_t exhausted = 0;

    if (flooded && threadIdx.x == 0) {
        signals[kTriggered] = 0u;
    }

    if constexpr (kAnswers) {
        __syncthreads();

        if (threadIdx.x == 0) {
            facts->position = settle_answered(slots, flags, size, usage, moves_allowed, 0, queued, exhausted, kept_cost, kept_count);
        }
    }

    while (true) {
        __syncthreads();
        const bool paused = flooded && signals[kTriggered] != 0u;
        bool reached = false;

        if constexpr (kAnswers) {
            position = facts->position;
        }

        if (paused) {
            const int32_t slot = slots.queue[position];
            reached = flood_reaches<InWorkspace>(signals, scratch.state, slots.start[slot], slots.goal[slot], slots.radius[slot], size.width, size.height);
        } else {
            if constexpr (!kAnswers) {
                ++position;
            }

            if (position == queued) {
                break;
            }

            if (kAnswers && facts->exhausted != 0) {
                remember_exhausted(scratch.state, size.cells);
            } else {
                scratch.clear_seen(size.cells);
            }

            __syncthreads();
        }

        if (threadIdx.x != 0) {
            continue;
        }

        const int32_t slot = slots.queue[position];
        astar::Search search = paused ? *parked : astar::begin(scratch, slots.start[slot], slots.goal[slot], slots.radius[slot], size.width, size.height);
        const astar::Path path = paused && !reached ? astar::Path{0, astar::kAbsent, astar::kAbsent, search.pops} : astar::advance(scratch, search, size.width, size.height, flooded && !paused ? kFloodBudget : kWholeSearch);

        if (flooded) {
            signals[kTriggered] = path.found == astar::kUnfinished ? 1u : 0u;
            *parked = search;
        }

        if (path.found != astar::kUnfinished) {
            settle_row(slots, flags, size, usage, moves_allowed, slot, path, kept_cost, kept_count);

            if constexpr (kAnswers) {
                const bool emptied = path.found == 0 && search.open == 0;
                facts->position = settle_answered(slots, flags, size, usage, moves_allowed, position + 1, queued, emptied ? exhausted | astar::kSeenBit : exhausted, kept_cost, kept_count);
                facts->exhausted = emptied ? 1 : 0;

                if (emptied) {
                    exhausted = kExhausted;
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        facts->kept_count = kept_count;
    }
}

__device__ void decided_desire(const Slots& slots, const Row& row, Desire& decided, int32_t& rank) {
    const int32_t thread = threadIdx.x;
    rank = slots.rank[thread];

    if (rank == kAbsent) {
        return;
    }

    const int32_t selector = slots.selector[thread];

    if (selector == kMoved) {
        decided.kind = kKindMove;
        decided.direction = slots.direction[thread];
    } else if (selector == kFellBack) {
        decided = row.fallback;
    }
}

__device__ void write_commands(const Outputs& out, int64_t lane_index, int32_t capacity, int32_t player, const Desire& decided, int32_t rank, bool filler, int32_t filler_order) {
    using nanorts::classic::whole_act::kCommandFields;
    using nanorts::classic::whole_act::kPlayers;
    const bool kept = rank != kAbsent;
    int32_t command[kCommandFields];
    command[kCommandKind] = kept ? decided.kind : filler ? kKindNone : kKindAbsent;
    command[kCommandDirection] = kept ? decided.direction : kAbsent;
    command[kCommandNoneDuration] = kept && decided.kind == kKindNone ? decided.none_duration : filler ? kFillerDuration : 0;
    command[kCommandTargetCell] = kept ? decided.target_cell : kAbsent;
    command[kCommandProducedType] = kept ? decided.produced_type : kAbsent;
    command[kCommandRequestOrder] = kept ? rank : filler ? filler_order : kAbsent;
    int32_t unissued[kCommandFields];
    unissued[kCommandKind] = kKindAbsent;
    unissued[kCommandDirection] = kAbsent;
    unissued[kCommandNoneDuration] = 0;
    unissued[kCommandTargetCell] = kAbsent;
    unissued[kCommandProducedType] = kAbsent;
    unissued[kCommandRequestOrder] = kAbsent;
    int32_t* commands = out.commands + lane_index * kCommandFields * kPlayers * capacity;

    for (int field = 0; field < kCommandFields; ++field) {
        for (int32_t who = 0; who < kPlayers; ++who) {
            commands[(field * kPlayers + who) * capacity + threadIdx.x] = who == player ? command[field] : unissued[field];
        }
    }
}

__device__ void write_carry(const Outputs& out, int64_t lane_index, int32_t capacity, const Entry& entry, int32_t settled, bool standing, bool executes) {
    const int64_t at = lane_index * capacity + threadIdx.x;
    const int32_t held[kEntryRows] = {entry.kind, entry.unit_birth, settled, entry.target, entry.target_birth, entry.base, entry.base_birth, entry.cell, entry.unit_type};

    for (int k = 0; k < kEntryRows; ++k) {
        out.entries[k][at] = standing ? held[k] : kAbsent;
    }

    out.trained[at] = standing && (entry.trained || (executes && (entry.kind == kTrain || entry.kind == kTrainDirection)));
}

template <typename Slot, typename Cell, int Bound, bool InWorkspace>
__device__ __forceinline__ void act_lane(const Inputs<Slot, Cell>& in, const Outputs& out, const Extents& size, const Strategy& strategy, int64_t lane_index, char* workspace) {
    extern __shared__ __align__(16) uint64_t memory[];
    const int32_t capacity = size.capacity;
    const bool owns = static_cast<int32_t>(threadIdx.x) < capacity;
    const Lane<Slot, Cell> lane(in, lane_index, size);
    const Shared shared = Shared::carve<InWorkspace>(memory, size, InWorkspace ? workspace + lane_index * workspace_bytes(size.capacity, size.entities) : nullptr);
    Facts* facts = shared.facts;
    const int32_t own = gathered(lane.player, nanorts::classic::whole_act::kPlayers);
    const int32_t other = gathered(1 - lane.player, nanorts::classic::whole_act::kPlayers);

    mark_pending_claims(lane, shared);
    stage_candidates(lane, shared);
    Unit unit{kAbsent, kAbsent, 0, 0, 0, false, false};
    Entry entry{};
    const uint32_t next_order = static_cast<uint32_t>(in.next_order.at(lane_index)[0]);

    if (owns) {
        load_own_slot(in, lane, shared, lane_index, unit, entry);
    }

    __syncthreads();
    flag_cells(lane, shared);
    const bool worker = unit.present && lane.at(unit.type, kCanHarvest) != 0;
    find_second_worker_and_base(shared, worker, unit);

    if (owns) {
        unit.rank = rank_among_present(shared.slots, facts->last_present, unit.birth);
    }

    const int32_t count = facts->candidate_count;
    Closest enemy;
    Closest resource;
    Closest stockpile;
    closest_units(shared.candidates, count, size.width, unit, worker, enemy, resource, stockpile);
    __syncthreads();

    decide(lane, shared.flags, facts, strategy, entry, unit, enemy, resource, stockpile, next_order);

    const bool alive = entry.kind != kNoAction && entry.unit_birth == unit.birth;
    const bool standing = owns && alive && !completed(lane, entry, unit);
    const bool executes = standing && unit.available;
    const Usage usage{facts->reserved[own], lane.balance(own), facts->reserved[other] == 0u || static_cast<int32_t>(facts->reserved[other]) <= lane.balance(other)};
    Row row{};

    if (owns) {
        row = plan(lane, shared.flags, shared.candidates, count, usage, entry, unit);
        record_row(shared, entry, unit, row, standing, executes);
    }

    __syncthreads();
    const int32_t last_standing = facts->last_standing;
    const int32_t settled = static_cast<int32_t>(threadIdx.x) < last_standing ? queue_slot_and_settle(shared.slots, last_standing, entry, executes) : 0;

    run_ordered_pass<Bound <= nanorts::classic::whole_act::kMaxThreads, InWorkspace>(shared, size, usage);

    Desire decided;
    int32_t rank = kAbsent;
    bool filler = false;

    if (owns) {
        decided_desire(shared.slots, row, decided, rank);
        filler = unit.available && rank == kAbsent;

        if (filler) {
            shared.slots.marks[threadIdx.x] |= kFiller;
        }
    }

    __syncthreads();

    if (!owns) {
        return;
    }

    int32_t filler_rank = 0;
    const int32_t last_present = facts->last_present;

    for (int32_t slot = 0; slot < last_present; ++slot) {
        filler_rank += (shared.slots.marks[slot] & kFiller) != 0 && shared.slots.birth[slot] < unit.birth;
    }

    write_commands(out, lane_index, capacity, lane.player, decided, rank, filler, facts->kept_count + filler_rank);
    write_carry(out, lane_index, capacity, entry, settled, standing, executes);

    if (threadIdx.x == 0) {
        out.next_order[lane_index] = facts->standing;
    }
}

template <typename Slot, typename Cell, int Bound, bool InWorkspace>
__global__ void __launch_bounds__(Bound) act_kernel(Inputs<Slot, Cell> in, Outputs out, Extents size, Strategy strategy, const int32_t* order, char* workspace) {
    act_lane<Slot, Cell, Bound, InWorkspace>(in, out, size, strategy, order == nullptr ? int64_t{blockIdx.x} : int64_t{order[int64_t{blockIdx.x} * kScratchColumns]}, workspace);
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kKeyWarps * kWordBits) key_kernel(Inputs<Slot, Cell> in, Extents size, int64_t lanes, int32_t* scratch) {
    const int64_t lane_index = int64_t{blockIdx.x} * kKeyWarps + threadIdx.x / kWordBits;

    if (lane_index >= lanes) {
        return;
    }

    const int32_t* birth = in.state.birth.at(lane_index);
    const int8_t* pending_kind = in.state.pending_kind.at(lane_index);
    const int32_t first = clip(size.neutral + in.player.at(lane_index)[0] * size.capacity, 0, size.entities - size.capacity);
    int32_t available = 0;

    for (int32_t slot = threadIdx.x % kWordBits; slot < size.capacity; slot += kWordBits) {
        available += birth[first + slot] != kAbsent && pending_kind[first + slot] == kKindAbsent;
    }

    available = __reduce_add_sync(kEveryLane, available);

    if (threadIdx.x % kWordBits == 0) {
        scratch[lane_index * kScratchColumns + kKeyColumn] = min(available, kOrderKeys - 1);
    }
}

__global__ void __launch_bounds__(kOrderKeys) order_kernel(int32_t* scratch, int64_t lanes) {
    __shared__ int32_t start[kOrderKeys];
    __shared__ int32_t warp_totals[kOrderKeys / kWordBits];
    const int32_t key = kOrderKeys - 1 - static_cast<int32_t>(threadIdx.x);
    const int32_t lane = threadIdx.x % kWordBits;
    start[threadIdx.x] = 0;
    __syncthreads();

    for (int64_t at = threadIdx.x; at < lanes; at += blockDim.x) {
        atomicAdd(&start[scratch[at * kScratchColumns + kKeyColumn]], 1);
    }

    __syncthreads();
    const int32_t count = start[key];
    int32_t running = count;

    for (int32_t apart = 1; apart < kWordBits; apart *= 2) {
        const int32_t below = __shfl_up_sync(kEveryLane, running, apart);
        running += lane >= apart ? below : 0;
    }

    if (lane == kWordBits - 1) {
        warp_totals[threadIdx.x / kWordBits] = running;
    }

    __syncthreads();

    if (threadIdx.x < kWordBits) {
        int32_t total = warp_totals[threadIdx.x];

        for (int32_t apart = 1; apart < kWordBits; apart *= 2) {
            const int32_t below = __shfl_up_sync(kEveryLane, total, apart);
            total += lane >= apart ? below : 0;
        }

        warp_totals[threadIdx.x] = total;
    }

    __syncthreads();
    const int32_t warp = threadIdx.x / kWordBits;
    start[key] = running - count + (warp > 0 ? warp_totals[warp - 1] : 0);
    __syncthreads();

    for (int64_t at = threadIdx.x; at < lanes; at += blockDim.x) {
        const int32_t placed = atomicAdd(&start[scratch[at * kScratchColumns + kKeyColumn]], 1);
        scratch[int64_t{placed} * kScratchColumns + kOrderColumn] = static_cast<int32_t>(at);
    }
}

constexpr int kGroupsPerLaunch = 16;

template <typename Slot, typename Cell>
struct Groups {
    Inputs<Slot, Cell> in[kGroupsPerLaunch];
    Outputs out[kGroupsPerLaunch];
    Strategy strategy[kGroupsPerLaunch];
    uint32_t first_block[kGroupsPerLaunch];
};

template <typename Slot, typename Cell, int Bound>
__global__ void __launch_bounds__(Bound) act_groups_kernel(const __grid_constant__ Groups<Slot, Cell> groups, Extents size) {
    int32_t group = 0;

#pragma unroll
    for (int32_t later = 1; later < kGroupsPerLaunch; ++later) {
        group += blockIdx.x >= groups.first_block[later];
    }

    act_lane<Slot, Cell, Bound, false>(groups.in[group], groups.out[group], size, groups.strategy[group], blockIdx.x - groups.first_block[group], nullptr);
}

template <typename Slot, typename Cell>
ffi::Error bind_inputs(nanorts::classic::whole_act::Operands& operands, const Extents& size, Inputs<Slot, Cell>& in) {
    if (auto e = nanorts::classic::whole_act::bind_state(operands, size, in.state); e.failure()) {
        return e;
    }

    if (auto e = operands.next(int64_t{size.types} * kTableColumns, in.table); e.failure()) {
        return e;
    }

    if (auto e = operands.next(int64_t{1}, in.player); e.failure()) {
        return e;
    }

    for (int k = 0; k < kEntryRows; ++k) {
        if (auto e = operands.next(int64_t{size.capacity}, in.entries[k]); e.failure()) {
            return e;
        }
    }

    if (auto e = operands.next(int64_t{size.capacity}, in.trained); e.failure()) {
        return e;
    }

    return operands.next(int64_t{1}, in.next_order);
}

int64_t one_wave(const void* kernel, int threads, int64_t shared) {
    int device = 0;
    int processors = 0;
    int blocks = 0;

    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, static_cast<size_t>(shared)) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }

    return int64_t{blocks} * processors;
}

template <typename Slot, typename Cell, int Bound>
ffi::Error launch(cudaStream_t stream, nanorts::classic::whole_act::Operands& operands, const Outputs& outputs, const Extents& size, const Strategy& strategy, int64_t lanes, int32_t* scratch, char* workspace) {
    Inputs<Slot, Cell> in{};

    if (auto e = bind_inputs(operands, size, in); e.failure()) {
        return e;
    }

    const int threads = nanorts::classic::whole_act::threads_for(size.capacity);
    const int64_t shared = shared_bytes(size.cells, size.capacity, size.entities);
    static nanorts::classic::whole_act::SharedOptIn opt_in;

    if (auto e = opt_in.allow(operands, nanorts::kernel(act_kernel<Slot, Cell, Bound, false>), shared); e.failure()) {
        return e;
    }

    const int32_t* order = nullptr;
    const int64_t wave = size.cells > kFloodBudget ? one_wave(nanorts::kernel(act_kernel<Slot, Cell, Bound, false>), threads, shared) : 0;

    if (wave > 0 && lanes > wave) {
        key_kernel<Slot, Cell><<<static_cast<unsigned>((lanes + kKeyWarps - 1) / kKeyWarps), kKeyWarps * kWordBits, 0, stream>>>(in, size, lanes, scratch);

        if (ffi::Error error = nanorts::launched(); error.failure()) {
            return error;
        }

        order_kernel<<<1, kOrderKeys, 0, stream>>>(scratch, lanes);

        if (ffi::Error error = nanorts::launched(); error.failure()) {
            return error;
        }

        order = scratch + kOrderColumn;
    }

    if constexpr (Bound > nanorts::classic::whole_act::kMaxThreads) {
        if (workspace != nullptr && wave > 0 && lanes > kWorkspaceWaves * wave) {
            const int64_t kept = workspace_shared_bytes(size.cells);
            static nanorts::classic::whole_act::SharedOptIn workspace_opt_in;

            if (auto e = workspace_opt_in.allow(operands, nanorts::kernel(act_kernel<Slot, Cell, Bound, true>), kept); e.failure()) {
                return e;
            }

            if (one_wave(nanorts::kernel(act_kernel<Slot, Cell, Bound, true>), threads, kept) > wave) {
                act_kernel<Slot, Cell, Bound, true><<<static_cast<unsigned>(lanes), threads, static_cast<size_t>(kept), stream>>>(in, outputs, size, strategy, order, workspace);
                return nanorts::launched();
            }
        }
    }

    act_kernel<Slot, Cell, Bound, false><<<static_cast<unsigned>(lanes), threads, static_cast<size_t>(shared), stream>>>(in, outputs, size, strategy, order, nullptr);
    return nanorts::launched();
}

constexpr int64_t kReadOperands = nanorts::classic::whole_act::kStateOperands + 2;
constexpr int64_t kCarryLeaves = kEntryRows + 2;
constexpr int64_t kOperands = kReadOperands + kCarryLeaves;
constexpr int64_t kResults = kCarryLeaves + 1;

struct Call {
    Extents size{};
    ffi::DataType slot = ffi::DataType::INVALID;
    ffi::DataType cell = ffi::DataType::INVALID;
    int64_t lanes = 0;
    Outputs outputs{};
    Strategy strategy{};
};

ffi::Error bind_call(std::string_view target, ffi::RemainingArgs args, ffi::RemainingRets results, int64_t group, int64_t code, int64_t trained, Call& call) {
    const int64_t first_result = group * kResults;
    auto commands = results.get<ffi::AnyBuffer>(first_result + kCarryLeaves);

    if (!commands.has_value()) {
        return commands.error();
    }

    ffi::AnyBuffer table_rows = *args.get<ffi::AnyBuffer>(group * kOperands + nanorts::classic::whole_act::kStateOperands);
    const auto issued = (*commands)->dimensions();
    const auto table = table_rows.dimensions();

    if ((*commands)->element_type() != ffi::S32 || issued.size() != 4 || issued[1] != nanorts::classic::whole_act::kCommandFields || issued[2] != nanorts::classic::whole_act::kPlayers || table.size() != 3 || table[2] != kTableColumns || table_rows.element_type() != ffi::S32) {
        return ffi::Error::InvalidArgument("the Commands are `[lanes, 6, 2, C]` int32 and the unit table `[1, T, 6]` int32");
    }

    const int64_t lanes = issued[0];
    nanorts::classic::whole_act::Operands operands(target, args, lanes, group * kOperands);
    Extents& size = call.size;

    if (auto e = nanorts::classic::whole_act::read_state(operands, size, call.slot, call.cell); e.failure()) {
        return e;
    }

    size.capacity = static_cast<int32_t>(issued[3]);
    size.neutral = size.entities - nanorts::classic::whole_act::kPlayers * size.capacity;
    size.types = static_cast<int32_t>(table[1]);
    const int64_t shared = shared_bytes(size.cells, size.capacity, size.entities);

    if (size.cells <= 0 || size.cells > INT16_MAX || size.width > astar::kMaxSide || size.height > astar::kMaxSide || size.capacity <= 0 || size.neutral < 0 || size.types <= 0 || shared > nanorts::classic::whole_act::kSharedOptInLimit || nanorts::classic::whole_act::threads_for(size.capacity) > nanorts::classic::whole_act::kBigMaxThreads || (code != kWorkerRush && code != kBarracksRush && code != kWorkerDefense && code != kBarracksDefense) || (trains_at_barracks(code) && (trained < 0 || trained >= size.types)) || size.types <= kTypeWorker) {
        return ffi::Error::InvalidArgument(
            "a strategy and trained type the table holds, over a field of at most 255 cells "
            "a side and 32,767 cells whose act fits one block's threads and shared memory");
    }

    Outputs& outputs = call.outputs;

    for (int k = 0; k < kEntryRows; ++k) {
        if (auto e = nanorts::classic::whole_act::carry_result(operands, results, first_result + k, kReadOperands + k, lanes, size.capacity, outputs.entries[k]); e.failure()) {
            return e;
        }
    }

    if (auto e = nanorts::classic::whole_act::carry_result(operands, results, first_result + kEntryRows, kReadOperands + kEntryRows, lanes, size.capacity, outputs.trained); e.failure()) {
        return e;
    }

    if (auto e = nanorts::classic::whole_act::carry_result(operands, results, first_result + kEntryRows + 1, kReadOperands + kEntryRows + 1, lanes, 1, outputs.next_order); e.failure()) {
        return e;
    }

    outputs.commands = static_cast<int32_t*>((*commands)->untyped_data());
    call.lanes = lanes;
    call.strategy = Strategy{static_cast<int32_t>(code), static_cast<int32_t>(trains_at_barracks(code) ? trained : kAbsent)};
    return ffi::Error::Success();
}

ffi::Error Act(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets results, std::string_view build_id, int64_t code, int64_t trained) {
    constexpr std::string_view kTarget = "nanorts_classic_abstraction_act";

    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    if (args.size() != kOperands || (results.size() != kResults + 1 && results.size() != kResults + 2)) {
        return ffi::Error::InvalidArgument(
            "nanorts_classic_abstraction_act takes the State leaves, the unit table, the player and "
            "the carry, and returns the carry, the Commands, an int32 [lanes, 2] scratch and "
            "optionally an int32 per-lane workspace");
    }

    Call call;

    if (auto e = bind_call(kTarget, args, results, 0, code, trained, call); e.failure()) {
        return e;
    }

    if (call.lanes == 0) {
        return ffi::Error::Success();
    }

    auto scratch = results.get<ffi::AnyBuffer>(kResults);

    if (!scratch.has_value()) {
        return scratch.error();
    }

    if ((*scratch)->element_type() != ffi::S32 || static_cast<int64_t>((*scratch)->size_bytes()) != call.lanes * kScratchColumns * static_cast<int64_t>(sizeof(int32_t))) {
        return ffi::Error::InvalidArgument("nanorts_classic_abstraction_act: the scratch is int32 [lanes, 2]");
    }

    int32_t* rows = static_cast<int32_t*>((*scratch)->untyped_data());
    char* workspace = nullptr;

    if (results.size() == kResults + 2) {
        auto requested = results.get<ffi::AnyBuffer>(kResults + 1);

        if (!requested.has_value()) {
            return requested.error();
        }

        if ((*requested)->element_type() != ffi::S32 || static_cast<int64_t>((*requested)->size_bytes()) != call.lanes * workspace_bytes(call.size.capacity, call.size.entities)) {
            return ffi::Error::InvalidArgument("nanorts_classic_abstraction_act: the workspace is int32 [lanes, " + std::to_string(workspace_bytes(call.size.capacity, call.size.entities) / static_cast<int64_t>(sizeof(int32_t))) + "]");
        }

        workspace = static_cast<char*>((*requested)->untyped_data());
    }

    nanorts::classic::whole_act::Operands operands(kTarget, args, call.lanes);
    return nanorts::classic::whole_act::with_instance<nanorts::classic::whole_act::kBigMaxThreads>(call.slot, call.cell, call.size.capacity, [&](auto slot_type, auto cell_type, auto bound) {
        return launch<decltype(slot_type), decltype(cell_type), decltype(bound)::value>(stream, operands, call.outputs, call.size, call.strategy, call.lanes, rows, workspace);
    });
}

bool same_extents(const Extents& a, const Extents& b) {
    return a.width == b.width && a.height == b.height && a.cells == b.cells && a.entities == b.entities && a.neutral == b.neutral && a.capacity == b.capacity && a.types == b.types;
}

int heaviest_first(int64_t code) {
    return code == kWorkerRush ? 0 : code == kWorkerDefense ? 1 : code == kBarracksRush ? 2 : 3;
}

template <typename Slot, typename Cell, int Bound>
ffi::Error launch_groups(cudaStream_t stream, std::string_view target, ffi::RemainingArgs args, const std::vector<Call>& calls, const std::vector<int64_t>& order) {
    const Extents& size = calls[0].size;
    const int threads = nanorts::classic::whole_act::threads_for(size.capacity);
    const int64_t shared = shared_bytes(size.cells, size.capacity, size.entities);
    static nanorts::classic::whole_act::SharedOptIn opt_in;
    Groups<Slot, Cell> table{};

    for (size_t chunk = 0; chunk < order.size(); chunk += kGroupsPerLaunch) {
        int64_t blocks = 0;

        for (int group = 0; group < kGroupsPerLaunch; ++group) {
            if (chunk + group >= order.size()) {
                table.first_block[group] = UINT32_MAX;
                continue;
            }

            const int64_t index = order[chunk + group];
            const Call& call = calls[static_cast<size_t>(index)];
            nanorts::classic::whole_act::Operands operands(target, args, call.lanes, index * kOperands);

            if (auto e = bind_inputs(operands, size, table.in[group]); e.failure()) {
                return e;
            }

            if (group == 0) {
                if (auto e = opt_in.allow(operands, nanorts::kernel(act_groups_kernel<Slot, Cell, Bound>), shared); e.failure()) {
                    return e;
                }
            }

            table.out[group] = call.outputs;
            table.strategy[group] = call.strategy;
            table.first_block[group] = static_cast<uint32_t>(blocks);
            blocks += call.lanes;

            if (blocks > INT32_MAX) {
                return ffi::Error::InvalidArgument(std::string(target) + ": one launch holds at most 2^31 - 1 lanes");
            }
        }

        act_groups_kernel<Slot, Cell, Bound><<<static_cast<unsigned>(blocks), threads, static_cast<size_t>(shared), stream>>>(table, size);

        if (ffi::Error error = nanorts::launched(); error.failure()) {
            return error;
        }
    }

    return ffi::Error::Success();
}

ffi::Error ActGroups(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets results, ffi::Dictionary attributes) {
    constexpr std::string_view kTarget = "nanorts_classic_abstraction_act_groups";
    auto build_id = attributes.get<std::string_view>("build_id");

    if (build_id.has_error()) {
        return build_id.error();
    }

    if (ffi::Error error = nanorts::check_build_id(*build_id); error.failure()) {
        return error;
    }

    auto counted = attributes.get<int64_t>("groups");

    if (counted.has_error()) {
        return counted.error();
    }

    const int64_t groups = *counted;

    if (groups < 1 || static_cast<int64_t>(args.size()) != groups * kOperands || static_cast<int64_t>(results.size()) != groups * kResults) {
        return ffi::Error::InvalidArgument(
            "nanorts_classic_abstraction_act_groups takes, per group, the State leaves, the unit "
            "table, the player and the carry, with its strategy and trained type as the attributes "
            "strategy_<group> and trained_<group>, and returns the carry and the Commands");
    }

    std::vector<Call> calls(static_cast<size_t>(groups));
    std::vector<int64_t> codes(static_cast<size_t>(groups));
    std::vector<int64_t> order;

    for (int64_t group = 0; group < groups; ++group) {
        auto code = attributes.get<int64_t>("strategy_" + std::to_string(group));
        auto trained = attributes.get<int64_t>("trained_" + std::to_string(group));

        if (code.has_error()) {
            return code.error();
        }

        if (trained.has_error()) {
            return trained.error();
        }

        Call& call = calls[static_cast<size_t>(group)];

        if (auto e = bind_call(kTarget, args, results, group, *code, *trained, call); e.failure()) {
            return e;
        }

        if (!same_extents(call.size, calls[0].size) || call.slot != calls[0].slot || call.cell != calls[0].cell) {
            return ffi::Error::InvalidArgument("nanorts_classic_abstraction_act_groups: the groups' Buckets disagree");
        }

        codes[static_cast<size_t>(group)] = *code;

        if (call.lanes > 0) {
            order.push_back(group);
        }
    }

    if (order.empty()) {
        return ffi::Error::Success();
    }

    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return heaviest_first(codes[static_cast<size_t>(a)]) < heaviest_first(codes[static_cast<size_t>(b)]); });
    return nanorts::classic::whole_act::with_instance<nanorts::classic::whole_act::kBigMaxThreads>(calls[0].slot, calls[0].cell, calls[0].size.capacity, [&](auto slot_type, auto cell_type, auto bound) {
        return launch_groups<decltype(slot_type), decltype(cell_type), decltype(bound)::value>(stream, kTarget, args, calls, order);
    });
}

const nanorts::Kernels nanorts_classic_abstraction_act_kernels("nanorts_classic_abstraction_act", nanorts::classic::whole_act::instances<nanorts::classic::whole_act::kBigMaxThreads>([](auto slot, auto cell, auto bound) { return nanorts::kernel(act_kernel<decltype(slot), decltype(cell), decltype(bound)::value, false>); }));

const nanorts::Kernels nanorts_classic_abstraction_act_workspace_kernels("nanorts_classic_abstraction_act", {nanorts::kernel(act_kernel<int16_t, int16_t, nanorts::classic::whole_act::kBigMaxThreads, true>), nanorts::kernel(act_kernel<int16_t, int32_t, nanorts::classic::whole_act::kBigMaxThreads, true>), nanorts::kernel(act_kernel<int32_t, int16_t, nanorts::classic::whole_act::kBigMaxThreads, true>), nanorts::kernel(act_kernel<int32_t, int32_t, nanorts::classic::whole_act::kBigMaxThreads, true>)});

const nanorts::Kernels nanorts_classic_abstraction_act_groups_kernels("nanorts_classic_abstraction_act_groups", nanorts::classic::whole_act::instances<nanorts::classic::whole_act::kBigMaxThreads>([](auto slot, auto cell, auto bound) { return nanorts::kernel(act_groups_kernel<decltype(slot), decltype(cell), decltype(bound)::value>); }));

}

NANORTS_HANDLER(nanorts_classic_abstraction_act, Act,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("strategy")
                    .Attr<int64_t>("trained"));

NANORTS_HANDLER(nanorts_classic_abstraction_act_groups, ActGroups,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attrs());
