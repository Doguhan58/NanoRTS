#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "admission.cuh"
#include "completion.cuh"
#include "nanorts_ffi.cuh"
#include "outcome.cuh"
#include "pending.cuh"

namespace nanorts::core::cycle {

namespace ffi = xla::ffi;

constexpr int kWarpsPerBlock = 4;

constexpr int kDenseBlocks = 6;

constexpr int64_t kSharedBytes = 48 * 1024;

constexpr int64_t kSharedBytesPerProcessor = 64 * 1024;

constexpr int64_t kCacheLineBytes = 128;

constexpr int kScannedChunks = 16;

constexpr int32_t kListedSlots = 64 * 32;

constexpr int32_t kBoundedEntries = 128;

template <typename Cell>
struct PackedRetainedActor {
    int32_t birth;
    int32_t carried;
    Cell cell;
    Cell target_cell;
    int8_t kind;
    int8_t direction;
    int8_t produced_type;
    int8_t owner;
    int8_t unit_type;

    __device__ RetainedActor retained() const {
        return RetainedActor{kind, direction, target_cell, produced_type, birth, owner, unit_type, cell, carried};
    }
};

static_assert(sizeof(PackedRetainedActor<int16_t>) >= 2 * sizeof(uint64_t));

template <typename Slot, typename Cell>
__host__ __device__ inline int64_t warp_bytes(int64_t owned, int32_t types) {
    const int64_t retained = owned * static_cast<int64_t>(sizeof(PackedRetainedActor<Cell>));
    const int64_t admission = (admitted_words(types) + 32 * kParkedRequestWords) * static_cast<int64_t>(sizeof(int32_t));
    return owned * static_cast<int64_t>(2 * sizeof(Slot)) + (retained < admission ? admission : retained);
}

struct Lanes {
    char* data;
    int64_t stride;

    template <typename T>
    __device__ T* at(int64_t lane) const {
        return reinterpret_cast<T*>(data + lane * stride);
    }
};

constexpr int kCommandSlots = 6;

enum Operand : int {
    kInKey,
    kInCommands,
    kInTerrain = kInCommands + kCommandSlots,
    kInTable,
    kInTimings,
    kInLeaves,
    kInOperands = kInLeaves + 23,
};

template <typename Commands>
struct CommandOperands;

enum Leaf : int {
    kBirth,
    kUnitType,
    kOwner,
    kCell,
    kHitPoints,
    kCarriedResources,
    kPendingKind,
    kPendingDirection,
    kPendingNoneDuration,
    kPendingTargetCell,
    kPendingProducedType,
    kPendingIssuedAt,
    kPendingCompletesAt,
    kPendingOrder,
    kEntityAt,
    kTime,
    kPlayerResources,
    kNextBirth,
    kNextPendingOrder,
    kAlternatingConflictCount,
    kGameOver,
    kWinner,
    kSpawnOverflow,
    kStateLeaves,
};

enum Result : int {
    kAdmittedHarvest = kStateLeaves,
    kAdmittedReturn,
    kAdmittedProduce,
    kAdmittedAttack,
    kIsMember,
    kInt32Records,
    kIndexRecords,
    kInt8Records,
    kResults,
};

struct StepLanes {
    Lanes operand[kInOperands];
    Lanes result[kResults];
};

__host__ __device__ inline const Lanes& row_of(const StepLanes& lanes, int row) {
    return row < kInOperands ? lanes.operand[row] : lanes.result[row - kInOperands];
}

__device__ inline void prefetch_bytes(const char* row, int64_t bytes) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(row);

    for (uintptr_t line = (begin & ~static_cast<uintptr_t>(kCacheLineBytes - 1)) + (threadIdx.x % 32) * kCacheLineBytes; line < begin + bytes; line += 32 * kCacheLineBytes) {
        asm volatile("prefetch.global.L2 [%0];" ::"l"(line < begin ? begin : line));
    }
}

struct LaneRows {
    const StepLanes& lanes;
    int64_t environment;

    template <typename T>
    __device__ T* operand(int index) const {
        return lanes.operand[index].at<T>(environment);
    }

    template <typename T>
    __device__ T* result(int index) const {
        return lanes.result[index].at<T>(environment);
    }

    __device__ void prefetch(int row) const {
        const Lanes& place = row_of(lanes, row);
        prefetch_bytes(place.at<const char>(environment), place.stride);
    }
};

constexpr int kRows = kInOperands + kResults;

template <typename Slot, typename Cell, typename Rows>
__device__ LaneState<Slot, Cell> state_of(const Rows& rows) {
    LaneState<Slot, Cell> state{};
    state.birth = rows.template result<int32_t>(kBirth);
    state.unit_type = rows.template result<int8_t>(kUnitType);
    state.owner = rows.template result<int8_t>(kOwner);
    state.cell = rows.template result<Cell>(kCell);
    state.hit_points = rows.template result<int16_t>(kHitPoints);
    state.carried_resources = rows.template result<int32_t>(kCarriedResources);
    state.pending_kind = rows.template result<int8_t>(kPendingKind);
    state.pending_direction = rows.template result<int8_t>(kPendingDirection);
    state.pending_none_duration = rows.template result<int32_t>(kPendingNoneDuration);
    state.pending_target_cell = rows.template result<Cell>(kPendingTargetCell);
    state.pending_produced_type = rows.template result<int8_t>(kPendingProducedType);
    state.pending_issued_at = rows.template result<int32_t>(kPendingIssuedAt);
    state.pending_completes_at = rows.template result<int32_t>(kPendingCompletesAt);
    state.pending_order = rows.template result<int32_t>(kPendingOrder);
    state.entity_at = rows.template result<Slot>(kEntityAt);
    state.time = rows.template result<int32_t>(kTime);
    state.player_resources = rows.template result<int32_t>(kPlayerResources);
    state.next_birth = rows.template result<int32_t>(kNextBirth);
    state.next_pending_order = rows.template result<int32_t>(kNextPendingOrder);
    state.alternating_conflict_count = rows.template result<int32_t>(kAlternatingConflictCount);
    state.spawn_overflow = rows.template result<int32_t>(kSpawnOverflow);
    return state;
}

template <typename Rows>
__device__ void carry_row(const Rows& rows, int leaf, int elements) {
    const int32_t* from = rows.template operand<const int32_t>(kInLeaves + leaf);
    int32_t* to = rows.template result<int32_t>(leaf);

    for (int k = 0; k < elements; ++k) {
        to[k] = from[k];
    }
}

template <typename Rows>
__device__ void carry_counters(const Rows& rows) {
    carry_row(rows, kTime, 1);
    carry_row(rows, kPlayerResources, kPlayers);
    carry_row(rows, kNextBirth, 1);
    carry_row(rows, kNextPendingOrder, 1);
    carry_row(rows, kAlternatingConflictCount, 1);
    carry_row(rows, kSpawnOverflow, kPlayers);
}

static_assert(kPlayers * kTargetOwners <= 32);

__device__ inline void publish_admitted(const Admitted& tallied, const Admitted& admitted, int32_t types) {
    const int lane = threadIdx.x % 32;

    if (lane < kPlayers) {
        admitted.harvest[lane] = tallied.harvest[lane];
        admitted.return_[lane] = tallied.return_[lane];
    }

    if (lane < kPlayers * kTargetOwners) {
        admitted.attack_by_target_owner[lane] = tallied.attack_by_target_owner[lane];
    }

    for (int32_t index = lane; index < kPlayers * types; index += 32) {
        admitted.produce[index] = tallied.produce[index];
    }
}

template <typename Slot, typename Cell>
__device__ void retire_batch(const LaneState<Slot, Cell>& state, const Slot* held, int32_t holders, int32_t time) {
    for (int32_t position = threadIdx.x % 32; position < holders; position += 32) {
        const int32_t slot = held[position];

        if (state.pending_kind[slot] != kKindAbsent && state.pending_completes_at[slot] <= time) {
            state.clear_pending(slot);
        }
    }

    __syncwarp();
}

template <typename Slot, typename Cell>
__device__ void retain_batch(const LaneState<Slot, Cell>& state, const Extents& size, const Slot* member_order, int32_t members, uint8_t* is_member, PackedRetainedActor<Cell>* retained_actors) {
    const int lane = threadIdx.x % 32;

    for (int32_t slot = lane; slot < size.entities; slot += 32) {
        is_member[slot] = 0;
    }

    __syncwarp();

    for (int32_t position = lane; position < members; position += 32) {
        is_member[member_order[position]] = 1;
        const RetainedActor retained = retained_actor_at(state, member_order[position]);
        retained_actors[position] = PackedRetainedActor<Cell>{
            retained.birth, retained.carried, static_cast<Cell>(retained.cell), static_cast<Cell>(retained.target_cell), static_cast<int8_t>(retained.kind), static_cast<int8_t>(retained.direction), static_cast<int8_t>(retained.produced_type), static_cast<int8_t>(retained.owner), static_cast<int8_t>(retained.unit_type),
        };
    }

    __syncwarp();
}

__device__ inline unsigned warp_or(unsigned value) {
#if __CUDA_ARCH__ >= 800
    return __reduce_or_sync(kWarp, value);
#else
    for (int distance = 16; distance > 0; distance >>= 1) {
        value |= __shfl_xor_sync(kWarp, value, distance);
    }

    return value;
#endif
}

struct ListedCounts {
    int32_t requests;
    int32_t holders;
};

template <bool Bounded, typename Slot, typename Cell, typename Commands>
__device__ ListedCounts list_owned(const LaneState<Slot, Cell>& state, const Extents& size, const Commands& commands, uint64_t* request_keys, uint64_t* holder_keys) {
    const int lane = threadIdx.x % 32;
    uint64_t lane_live = 0;
    uint64_t live_chunks = 0;

    for (int32_t base = 0; base < size.owned; base += kScannedChunks * 32) {
        unsigned step_live = 0;

#pragma unroll
        for (int chunk = 0; chunk < kScannedChunks; ++chunk) {
            const int32_t local = base + chunk * 32 + lane;
            step_live |= static_cast<unsigned>(local < size.owned && state.owner[size.neutral + local] != kAbsent) << chunk;
        }

        lane_live |= static_cast<uint64_t>(step_live) << (base / 32);
        live_chunks |= static_cast<uint64_t>(warp_or(step_live)) << (base / 32);
    }

    ListedCounts counts{0, 0};

    for (; live_chunks != 0; live_chunks &= live_chunks - 1) {
        const int chunk = __ffsll(live_chunks) - 1;
        const int32_t local = chunk * 32 + lane;
        const bool live = (lane_live >> chunk) & 1u;
        const int32_t birth = live ? state.birth[size.neutral + local] : kAbsent;
        const int32_t kind = commands.listed_kind(state, size, local, live);
        const int32_t order = live ? state.pending_order[size.neutral + local] : kAbsent;
        const bool issues = birth != kAbsent && kind != kKindAbsent;
        const int32_t requested = commands.requested(local, issues);
        const bool holds = order != kAbsent;
        const unsigned issuing_lanes = __ballot_sync(kWarp, issues);
        const unsigned holding_lanes = __ballot_sync(kWarp, holds);

        if (issues) {
            const uint64_t key = request_key(size, local, requested, birth);
            const int32_t place = counts.requests + __popc(issuing_lanes & lanes_below());

            if (!Bounded || place < kBoundedEntries) {
                request_keys[place] = key;
            }
        }

        if (holds) {
            const uint64_t key = ranked_entry(0, order, local);
            const int32_t place = counts.holders + __popc(holding_lanes & lanes_below());

            if (!Bounded || place < kBoundedEntries) {
                holder_keys[place] = key;
            }
        }

        counts.requests += __popc(issuing_lanes);
        counts.holders += __popc(holding_lanes);
    }

    return counts;
}

template <typename Slot>
__device__ void order_listed(const uint64_t* keys, int32_t count, int32_t neutral, Slot* ordered) {
    for (int32_t position = threadIdx.x % 32; position < count; position += 32) {
        const uint64_t entry = keys[position];
        int32_t place = 0;

        for (int32_t other = 0; other < count; ++other) {
            place += keys[other] < entry;
        }

        ordered[place] = static_cast<Slot>(neutral + ranked_local(entry));
    }
}

template <typename Slot, typename Cell, typename Commands, typename Rules>
__device__ int32_t admit_requests(const LaneState<Slot, Cell>& state, const Extents& size, const Content& content, const Commands& commands, Strategy strategy, nanorts::draws::Key root, const ListedCounts& counts, uint64_t* request_keys, const uint64_t* holder_keys, Slot* request_order, Slot* held, const Rules& rules) {
    const int lane = threadIdx.x % 32;
    const bool leader = lane == 0;
    order_listed(request_keys, counts.requests, size.neutral, request_order);
    order_listed(holder_keys, counts.holders, size.neutral, held);
    __syncwarp();
    int32_t* tallies = reinterpret_cast<int32_t*>(request_keys);

    for (int32_t word = lane; word < admitted_words(size.types); word += 32) {
        tallies[word] = 0;
    }

    __syncwarp();
    const Admitted tallied = admitted_in(tallies);
    int32_t* parked = tallies + admitted_words(size.types);
    const int32_t time = *state.time;
    int32_t next_order = *state.next_pending_order;
    int32_t alternating_count = *state.alternating_conflict_count;
    int32_t holders = counts.holders;

    for (int32_t base = 0; base < counts.requests; base += 32) {
        const int32_t position = base + lane;
        const bool issues = position < counts.requests;
        const int32_t slot = issues ? static_cast<int32_t>(request_order[position]) : size.neutral;
        const Admissions admissions = admit_claimless(state, size, content, tallied, time, next_order, held + holders, parked, issues, slot, issues ? commands.at(state, size, slot - size.neutral) : Command{}, rules);
        __syncwarp();

        for (unsigned ordered = admissions.ordered; ordered != 0; ordered &= ordered - 1) {
            const int32_t first = __ffs(ordered) - 1;
            const int32_t appended_before = __popc(admissions.appending & ((1u << first) - 1u));
            const int32_t ordered_slot = request_order[base + first];
            admit_one(state, size, content, held, holders + appended_before, strategy, root, time, wrapping_add(next_order, appended_before), alternating_count, parked + first * kParkedRequestWords, ordered_slot, commands.at(state, size, ordered_slot - size.neutral));
        }

        holders += __popc(admissions.appending);
        next_order = wrapping_add(next_order, __popc(admissions.appending));
    }

    if (leader) {
        *state.next_pending_order = next_order;
        *state.alternating_conflict_count = alternating_count;
    }

    return holders;
}

template <typename Rows>
__device__ void prefetch_scanned_rows(const Rows& rows) {
    rows.prefetch(kInOperands + kOwner);
}

enum class Lists { kShared, kBounded, kScratch };

template <Lists Where, typename Slot, typename Cell, typename Commands, typename Rows, typename Rules>
__device__ __forceinline__ bool step_lane(const Rows& rows, const Extents& size, Strategy strategy, char* scratch, const Rules& rules) {
    using Index = std::conditional_t<sizeof(Slot) == 2 && sizeof(Cell) == 2, int16_t, int32_t>;
    extern __shared__ __align__(8) int32_t working[];
    const int lane = threadIdx.x % 32;
    const bool leader = lane == 0;

    LaneState<Slot, Cell> state = state_of<Slot, Cell>(rows);
    state.terrain = rows.template operand<const uint8_t>(kInTerrain);
    const Content content{UnitTable{rows.template operand<const int32_t>(kInTable), size.types}, rows.template operand<const int32_t>(kInTimings)};
    const Commands commands = CommandOperands<Commands>::of(rows);

    prefetch_scanned_rows(rows);

    const uint32_t* key = rows.template operand<const uint32_t>(kInKey);
    const nanorts::draws::Key root{key[0], key[1]};
    uint8_t* is_member = rows.template result<uint8_t>(kIsMember);
    int32_t* int32_records = rows.template result<int32_t>(kInt32Records);
    Index* index_records = rows.template result<Index>(kIndexRecords);
    int8_t* int8_records = rows.template result<int8_t>(kInt8Records);
    const int32_t entries = Where == Lists::kBounded ? kBoundedEntries : size.owned;
    char* warp_memory = Where == Lists::kScratch ? scratch : reinterpret_cast<char*>(working) + (threadIdx.x / 32) * warp_bytes<Slot, Cell>(entries, size.types);
    Slot* order = reinterpret_cast<Slot*>(warp_memory);
    Slot* held = order + entries;
    PackedRetainedActor<Cell>* retained_actors = reinterpret_cast<PackedRetainedActor<Cell>*>(held + entries);

    if (leader) {
        carry_counters(rows);
    }

    __syncwarp();

    uint64_t* listed = reinterpret_cast<uint64_t*>(retained_actors);
    const ListedCounts counts = list_owned<Where == Lists::kBounded>(state, size, commands, listed, listed + entries);
    __syncwarp();

    if (Where == Lists::kBounded && (counts.requests > kBoundedEntries || counts.holders + counts.requests > kBoundedEntries)) {
        return false;
    }

    const int32_t holders = admit_requests(state, size, content, commands, strategy, root, counts, listed, listed + entries, order, held, rules);
    const Admitted admitted{
        rows.template result<int32_t>(kAdmittedHarvest),
        rows.template result<int32_t>(kAdmittedReturn),
        rows.template result<int32_t>(kAdmittedProduce),
        rows.template result<int32_t>(kAdmittedAttack),
    };
    publish_admitted(admitted_in(reinterpret_cast<int32_t*>(listed)), admitted, size.types);

    if (leader) {
        *state.time = wrapping_add(*state.time, 1);
    }

    __syncwarp();
    const int32_t time = *state.time;
    const int32_t members = batch_order(state, held, holders, order);
    retain_batch(state, size, order, members, is_member, retained_actors);
    retire_batch(state, held, holders, time);

    for (int32_t position = 0; position < members; ++position) {
        const int32_t slot = order[position];
        Row records;
        take_turn(state, size, content, slot, retained_actors[position].retained(), records, rules);

        if (leader) {
            records.store(int32_records + static_cast<int64_t>(slot) * kInt32Columns, index_records + static_cast<int64_t>(slot) * kIndexColumns, int8_records + static_cast<int64_t>(slot) * kInt8Columns);
        }

        __syncwarp();
    }

    decide(state, size, rows.template result<uint8_t>(kGameOver), rows.template result<int32_t>(kWinner), rules);
    return true;
}

template <typename Slot, typename Cell, typename Commands>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, CommandOperands<Commands>::kMinBlocks) step(StepLanes lanes, Extents size, Strategy strategy, int64_t environments) {
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= environments) {
        return;
    }

    step_lane<Lists::kShared, Slot, Cell, Commands>(LaneRows{lanes, environment}, size, strategy, nullptr, NoExtension{});
}

template <typename Slot, typename Cell, typename Commands>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, kDenseBlocks) step_dense(StepLanes lanes, Extents size, Strategy strategy, int64_t environments) {
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= environments) {
        return;
    }

    step_lane<Lists::kShared, Slot, Cell, Commands>(LaneRows{lanes, environment}, size, strategy, nullptr, NoExtension{});
}

template <typename Slot, typename Cell, typename Commands>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) step_bounded(StepLanes lanes, Extents size, Strategy strategy, int64_t environments, Lanes scratch) {
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= environments) {
        return;
    }

    const LaneRows rows{lanes, environment};

    if (!step_lane<Lists::kBounded, Slot, Cell, Commands>(rows, size, strategy, nullptr, NoExtension{})) {
        step_lane<Lists::kScratch, Slot, Cell, Commands>(rows, size, strategy, scratch.at<char>(environment), NoExtension{});
    }
}

template <typename Slot, typename Cell, typename Commands>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, CommandOperands<Commands>::kMinBlocks) step_extended(StepLanes lanes, Extents size, Strategy strategy, int64_t environments, Extension extension) {
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= environments) {
        return;
    }

    step_lane<Lists::kShared, Slot, Cell, Commands>(LaneRows{lanes, environment}, size, strategy, nullptr, extension);
}

template <typename Slot, typename Cell, typename Commands>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, kDenseBlocks) step_dense_extended(StepLanes lanes, Extents size, Strategy strategy, int64_t environments, Extension extension) {
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= environments) {
        return;
    }

    step_lane<Lists::kShared, Slot, Cell, Commands>(LaneRows{lanes, environment}, size, strategy, nullptr, extension);
}

template <typename Slot, typename Cell, typename Commands>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) step_bounded_extended(StepLanes lanes, Extents size, Strategy strategy, int64_t environments, Lanes scratch, Extension extension) {
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= environments) {
        return;
    }

    const LaneRows rows{lanes, environment};

    if (!step_lane<Lists::kBounded, Slot, Cell, Commands>(rows, size, strategy, nullptr, extension)) {
        step_lane<Lists::kScratch, Slot, Cell, Commands>(rows, size, strategy, scratch.at<char>(environment), extension);
    }
}

template <typename Commands>
std::vector<const void*> step_instances() {
    return {
        nanorts::kernel(step<int16_t, int16_t, Commands>), nanorts::kernel(step<int16_t, int32_t, Commands>), nanorts::kernel(step<int32_t, int16_t, Commands>), nanorts::kernel(step<int32_t, int32_t, Commands>),
        nanorts::kernel(step_dense<int16_t, int16_t, Commands>), nanorts::kernel(step_dense<int16_t, int32_t, Commands>), nanorts::kernel(step_dense<int32_t, int16_t, Commands>), nanorts::kernel(step_dense<int32_t, int32_t, Commands>),
        nanorts::kernel(step_bounded<int16_t, int16_t, Commands>), nanorts::kernel(step_bounded<int16_t, int32_t, Commands>), nanorts::kernel(step_bounded<int32_t, int16_t, Commands>), nanorts::kernel(step_bounded<int32_t, int32_t, Commands>),
        nanorts::kernel(step_extended<int16_t, int16_t, Commands>), nanorts::kernel(step_extended<int16_t, int32_t, Commands>), nanorts::kernel(step_extended<int32_t, int16_t, Commands>), nanorts::kernel(step_extended<int32_t, int32_t, Commands>),
        nanorts::kernel(step_dense_extended<int16_t, int16_t, Commands>), nanorts::kernel(step_dense_extended<int16_t, int32_t, Commands>), nanorts::kernel(step_dense_extended<int32_t, int16_t, Commands>), nanorts::kernel(step_dense_extended<int32_t, int32_t, Commands>),
        nanorts::kernel(step_bounded_extended<int16_t, int16_t, Commands>), nanorts::kernel(step_bounded_extended<int16_t, int32_t, Commands>), nanorts::kernel(step_bounded_extended<int32_t, int16_t, Commands>), nanorts::kernel(step_bounded_extended<int32_t, int32_t, Commands>),
    };
}

inline ffi::ErrorOr<Lanes> lanes_of(const ffi::AnyBuffer& buffer, int64_t environments, int64_t elements, ffi::DataType type, std::string_view name, std::string_view target) {
    const int64_t extent = nanorts::lanes(buffer);

    if (buffer.element_type() != type) {
        return ffi::Error::InvalidArgument(std::string(target) + ": " + std::string(name) + " has another dtype");
    }

    if (extent == 0 || (extent != 1 && extent != environments)) {
        return ffi::Error::InvalidArgument(std::string(target) + ": " + std::string(name) + " holds one row for every lane or one shared row");
    }

    const int64_t row_bytes = static_cast<int64_t>(buffer.size_bytes()) / extent;

    if (row_bytes != elements * static_cast<int64_t>(ffi::ByteWidth(type))) {
        return ffi::Error::InvalidArgument(std::string(target) + ": " + std::string(name) + " has another row");
    }

    return Lanes{static_cast<char*>(buffer.untyped_data()), extent == 1 ? 0 : row_bytes};
}

struct BoundLanes {
    StepLanes lanes;
    Extents size;
    ffi::DataType slot;
    ffi::DataType cell;
    int64_t environments;
};

inline ffi::Error collect_buffers(ffi::RemainingArgs args, ffi::RemainingRets rets, std::vector<ffi::AnyBuffer>& operand, std::vector<ffi::AnyBuffer>& result) {
    for (size_t k = 0; k < args.size(); ++k) {
        auto buffer = args.get<ffi::AnyBuffer>(k);

        if (!buffer.has_value()) {
            return buffer.error();
        }

        operand.push_back(*buffer);
    }

    for (size_t k = 0; k < rets.size(); ++k) {
        auto buffer = rets.get<ffi::AnyBuffer>(k);

        if (!buffer.has_value()) {
            return buffer.error();
        }

        result.push_back(**buffer);
    }

    return ffi::Error::Success();
}

enum CommandRow : int {
    kKindRow,
    kDirectionRow,
    kNoneDurationRow,
    kTargetCellRow,
    kProducedTypeRow,
    kRequestOrderRow,
    kCommandRows,
};

static_assert(kCommandRows == kCommandSlots);

template <>
struct CommandOperands<CommandTable> {
    static constexpr const char* kTarget = "nanorts_step";
    static constexpr int kOperands = kCommandRows;
    static constexpr int kMinBlocks = 0;

    template <typename Rows>
    static __device__ __forceinline__ CommandTable of(const Rows& rows) {
        return CommandTable{
            rows.template operand<const int32_t>(kInCommands + kKindRow), rows.template operand<const int32_t>(kInCommands + kDirectionRow), rows.template operand<const int32_t>(kInCommands + kNoneDurationRow), rows.template operand<const int32_t>(kInCommands + kTargetCellRow), rows.template operand<const int32_t>(kInCommands + kProducedTypeRow), rows.template operand<const int32_t>(kInCommands + kRequestOrderRow),
        };
    }

    static ffi::ErrorOr<int64_t> bind(const ffi::AnyBuffer* commands, int64_t environments, Lanes* lanes, std::string_view target) {
        constexpr const char* names[kOperands] = {"kind", "direction", "none_duration", "target_cell", "produced_type", "request_order"};
        auto owned = commands[0].dimensions();

        if (owned.size() != 3 || owned[1] != kPlayers) {
            return ffi::Error::InvalidArgument(std::string(target) + " takes `kind[L, 2, C]`");
        }

        for (int row = 0; row < kOperands; ++row) {
            auto read = lanes_of(commands[row], environments, kPlayers * owned[2], ffi::DataType::S32, names[row], target);

            if (read.has_error()) {
                return read.error();
            }

            lanes[row] = *read;
        }

        return owned[2];
    }
};

template <typename Commands>
ffi::ErrorOr<BoundLanes> bind_lanes(cudaStream_t stream, const ffi::AnyBuffer* operands, ffi::AnyBuffer* result, std::string_view target) {
    using Form = CommandOperands<Commands>;
    auto operand_at = [&](int index) -> const ffi::AnyBuffer& { return operands[index < kInTerrain ? index : index - kCommandSlots + Form::kOperands]; };
    const int64_t environments = nanorts::lanes(result[0]);
    auto slots = operand_at(kInLeaves + kBirth).dimensions();
    auto board = operand_at(kInLeaves + kEntityAt).dimensions();
    auto table = operand_at(kInTimings).dimensions();

    if (slots.size() != 2 || board.size() != 3 || table.size() != 3 || table[2] != kTimings) {
        return ffi::Error::InvalidArgument(std::string(target) + " takes `birth[L, E]`, `entity_at[L, H, W]` and `timings[L, T, 7]`");
    }

    StepLanes lanes{};
    auto capacity = Form::bind(operands + kInCommands, environments, lanes.operand + kInCommands, target);

    if (capacity.has_error()) {
        return capacity.error();
    }

    Extents size{};
    size.height = static_cast<int32_t>(board[1]);
    size.width = static_cast<int32_t>(board[2]);
    size.cells = size.height * size.width;
    size.entities = static_cast<int32_t>(slots[1]);
    size.capacity = static_cast<int32_t>(*capacity);
    size.owned = kPlayers * size.capacity;
    size.neutral = size.entities - size.owned;
    size.types = static_cast<int32_t>(table[1]);

    if (size.neutral < 0 || size.types <= 0 || size.cells <= 0) {
        return ffi::Error::InvalidArgument(std::string(target) + ": the extents disagree");
    }

    if (size.owned > kListedSlots) {
        return ffi::Error::InvalidArgument(std::string(target) + ": a Bucket holds at most 2,048 owned slots");
    }

    using ffi::DataType;
    const DataType cell = operand_at(kInLeaves + kCell).element_type();
    const DataType slot = operand_at(kInLeaves + kEntityAt).element_type();

    if ((cell != DataType::S16 && cell != DataType::S32) || (slot != DataType::S16 && slot != DataType::S32)) {
        return ffi::Error::InvalidArgument(std::string(target) + ": an index leaf is neither int16 nor int32");
    }

    struct Expected {
        int index;
        int64_t elements;
        DataType type;
        const char* name;
    };

    const Expected reads[] = {
        {kInKey, 2, DataType::U32, "key"},
        {kInTerrain, size.cells, DataType::PRED, "terrain"},
        {kInTable, int64_t{size.types} * (kProduces + size.types), DataType::S32, "table"},
        {kInTimings, int64_t{size.types} * kTimings, DataType::S32, "timings"},
    };

    for (const Expected& e : reads) {
        auto read = lanes_of(operand_at(e.index), environments, e.elements, e.type, e.name, target);

        if (read.has_error()) {
            return read.error();
        }

        lanes.operand[e.index] = *read;
    }

    const int64_t per_slot = size.entities;
    const Expected leaves[kStateLeaves] = {
        {kBirth, per_slot, DataType::S32, "birth"},
        {kUnitType, per_slot, DataType::S8, "unit_type"},
        {kOwner, per_slot, DataType::S8, "owner"},
        {kCell, per_slot, cell, "cell"},
        {kHitPoints, per_slot, DataType::S16, "hit_points"},
        {kCarriedResources, per_slot, DataType::S32, "carried_resources"},
        {kPendingKind, per_slot, DataType::S8, "pending_kind"},
        {kPendingDirection, per_slot, DataType::S8, "pending_direction"},
        {kPendingNoneDuration, per_slot, DataType::S32, "pending_none_duration"},
        {kPendingTargetCell, per_slot, cell, "pending_target_cell"},
        {kPendingProducedType, per_slot, DataType::S8, "pending_produced_type"},
        {kPendingIssuedAt, per_slot, DataType::S32, "pending_issued_at"},
        {kPendingCompletesAt, per_slot, DataType::S32, "pending_completes_at"},
        {kPendingOrder, per_slot, DataType::S32, "pending_order"},
        {kEntityAt, size.cells, slot, "entity_at"},
        {kTime, 1, DataType::S32, "time"},
        {kPlayerResources, kPlayers, DataType::S32, "player_resources"},
        {kNextBirth, 1, DataType::S32, "next_birth"},
        {kNextPendingOrder, 1, DataType::S32, "next_pending_order"},
        {kAlternatingConflictCount, 1, DataType::S32, "alternating_conflict_count"},
        {kGameOver, 1, DataType::PRED, "game_over"},
        {kWinner, 1, DataType::S32, "winner"},
        {kSpawnOverflow, kPlayers, DataType::S32, "spawn_overflow"},
    };

    for (const Expected& e : leaves) {
        const ffi::AnyBuffer& source = operand_at(kInLeaves + e.index);
        ffi::AnyBuffer& place = result[e.index];
        const bool aliased = e.index < kTime;

        if (nanorts::lanes(place) != environments || (aliased && (nanorts::lanes(source) != environments || source.size_bytes() != place.size_bytes()))) {
            return ffi::Error::InvalidArgument(std::string(target) + ": a written leaf's result has its operand's lanes");
        }

        auto read = lanes_of(source, environments, e.elements, e.type, e.name, target);

        if (read.has_error()) {
            return read.error();
        }

        auto written = lanes_of(place, environments, e.elements, e.type, e.name, target);

        if (written.has_error()) {
            return written.error();
        }

        if (aliased && source.untyped_data() != place.untyped_data() && place.size_bytes() > 0 && cudaMemcpyAsync(place.untyped_data(), source.untyped_data(), place.size_bytes(), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            return ffi::Error::Internal(std::string(target) + ": cannot copy a leaf into place");
        }

        if (!aliased) {
            lanes.operand[kInLeaves + e.index] = *read;
        }

        lanes.result[e.index] = *written;
    }

    const Expected writes[] = {
        {kAdmittedHarvest, kPlayers, DataType::S32, "admitted_harvest"},
        {kAdmittedReturn, kPlayers, DataType::S32, "admitted_return"},
        {kAdmittedProduce, kPlayers * int64_t{size.types}, DataType::S32, "admitted_produce"},
        {kAdmittedAttack, kPlayers * int64_t{kTargetOwners}, DataType::S32, "admitted_attack_by_target_owner"},
        {kIsMember, per_slot, DataType::PRED, "member"},
        {kInt32Records, per_slot * kInt32Columns, DataType::S32, "wide"},
        {kIndexRecords, per_slot * kIndexColumns, slot == DataType::S16 && cell == DataType::S16 ? DataType::S16 : DataType::S32, "index"},
        {kInt8Records, per_slot * kInt8Columns, DataType::S8, "narrow"},
    };

    for (const Expected& e : writes) {
        auto written = lanes_of(result[e.index], environments, e.elements, e.type, e.name, target);

        if (written.has_error()) {
            return written.error();
        }

        lanes.result[e.index] = *written;
    }

    return BoundLanes{lanes, size, slot, cell, environments};
}

template <typename Launch>
void with_index_types(ffi::DataType slot, ffi::DataType cell, Launch launch) {
    using ffi::DataType;

    if (slot == DataType::S16 && cell == DataType::S16) {
        launch(int16_t{}, int16_t{});
    } else if (slot == DataType::S16) {
        launch(int16_t{}, int32_t{});
    } else if (cell == DataType::S16) {
        launch(int32_t{}, int16_t{});
    } else {
        launch(int32_t{}, int32_t{});
    }
}

constexpr int64_t kIndexableThreads = int64_t{1} << 32;

struct Geometry {
    int64_t warps;
    unsigned threads;
    size_t shared;

    int64_t blocks(int64_t environments) const {
        return (environments + warps - 1) / warps;
    }

    bool indexable(int64_t blocks) const {
        return blocks * threads <= kIndexableThreads;
    }
};

inline int64_t warp_bytes_of(const BoundLanes& lanes, int64_t entries) {
    int64_t bytes = 0;
    with_index_types(lanes.slot, lanes.cell, [&](auto slot, auto cell) { bytes = warp_bytes<decltype(slot), decltype(cell)>(entries, lanes.size.types); });
    return bytes;
}

inline ffi::ErrorOr<Geometry> geometry_for(const BoundLanes& lanes, bool bounded, std::string_view target) {
    const int64_t per_warp = warp_bytes_of(lanes, bounded ? kBoundedEntries : lanes.size.owned);
    const int64_t warps = std::min<int64_t>(kWarpsPerBlock, kSharedBytes / per_warp);

    if (warps < 1) {
        return ffi::Error::InvalidArgument(std::string(target) + ": one warp's working set exceeds the shared memory of a block");
    }

    return Geometry{warps, static_cast<unsigned>(warps * 32), static_cast<size_t>(warps * per_warp)};
}

inline int64_t resident_lanes(const Geometry& launch, const void* kernel) {
    int blocks = 0;

    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, static_cast<int>(launch.threads), launch.shared) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }

    return blocks * launch.warps;
}

inline bool dense_takes_fewer_rounds(const Geometry& launch, int64_t lanes, const void* regular, const void* dense) {
    int device = 0;
    int processors = 0;
    int reserved = 0;

    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    const int64_t wave = resident_lanes(launch, regular) * processors;

    if (wave == 0 || lanes <= wave) {
        return false;
    }

    const int64_t within_budget = kSharedBytesPerProcessor / (static_cast<int64_t>(launch.shared) + reserved) * launch.warps;
    const int64_t dense_wave = std::min(resident_lanes(launch, dense), within_budget) * processors;
    return dense_wave > 0 && (lanes + dense_wave - 1) / dense_wave < (lanes + wave - 1) / wave;
}

inline ffi::ErrorOr<Extension> extension_of(const ffi::AnyBuffer& buffer, const Extents& size, std::string_view target) {
    auto dimensions = buffer.dimensions();
    const int64_t header = extension_offsets_at(size.types) + kAreaCells;

    if (buffer.element_type() != ffi::DataType::S32 || dimensions.size() != 2 || dimensions[0] != 1 || dimensions[1] < header) {
        return ffi::Error::InvalidArgument(std::string(target) + ": the extension is one shared int32 row of the window radius, the damage table, the type flags, the aim patterns and the placement disc");
    }

    return Extension{static_cast<const int32_t*>(buffer.untyped_data()), size.types, static_cast<int32_t>(dimensions[1] - header)};
}

inline ffi::ErrorOr<char*> scratch_of(const ffi::AnyBuffer& buffer, const BoundLanes& lanes, std::string_view target) {
    if (buffer.element_type() != ffi::DataType::U8 || nanorts::lanes(buffer) != lanes.environments || static_cast<int64_t>(buffer.size_bytes()) != lanes.environments * warp_bytes_of(lanes, lanes.size.owned)) {
        return ffi::Error::InvalidArgument(std::string(target) + ": the scratch holds one uint8 row of every owned slot's lists for every lane");
    }

    return static_cast<char*>(buffer.untyped_data());
}

template <typename Commands>
ffi::Error StepWith(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, std::string_view build_id, int64_t strategy) {
    using Form = CommandOperands<Commands>;
    constexpr std::string_view target = Form::kTarget;
    constexpr int operands = kInOperands - kCommandSlots + Form::kOperands;

    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    const bool extended = args.size() == operands + 1;

    if ((args.size() != operands && !extended) || (rets.size() != kResults && rets.size() != kResults + 1) || strategy < kCancelBoth || strategy > kCancelAlternating) {
        return ffi::Error::InvalidArgument(std::string(target) + " takes " + std::to_string(operands) + " operands, plus an extension row, and a strategy, and returns 31 results, plus a scratch on a bounded Bucket");
    }

    const bool bounded = rets.size() > kResults;

    std::vector<ffi::AnyBuffer> operand;
    std::vector<ffi::AnyBuffer> result;

    if (ffi::Error error = collect_buffers(args, rets, operand, result); error.failure()) {
        return error;
    }

    auto bound = bind_lanes<Commands>(stream, operand.data(), result.data(), target);

    if (bound.has_error()) {
        return bound.error();
    }

    auto geometry = geometry_for(*bound, bounded, target);

    if (geometry.has_error()) {
        return geometry.error();
    }

    if (!geometry->indexable(geometry->blocks(bound->environments))) {
        return ffi::Error::InvalidArgument(std::string(target) + ": one launch indexes at most 2^27 lanes");
    }

    if (bound->environments == 0) {
        return ffi::Error::Success();
    }

    const BoundLanes& lanes = *bound;
    const Geometry& launch = *geometry;
    const Strategy chosen = static_cast<Strategy>(strategy);
    Extension extension{};

    if (extended) {
        auto bound_extension = extension_of(operand[operands], lanes.size, target);

        if (bound_extension.has_error()) {
            return bound_extension.error();
        }

        extension = *bound_extension;
    }

    auto run = [&](auto* regular, auto* dense, auto... rules) {
        const bool denser = dense_takes_fewer_rounds(launch, lanes.environments, nanorts::kernel(regular), nanorts::kernel(dense));
        (denser ? dense : regular)<<<static_cast<unsigned>(launch.blocks(lanes.environments)), launch.threads, launch.shared, stream>>>(lanes.lanes, lanes.size, chosen, lanes.environments, rules...);
    };

    if (!bounded) {
        with_index_types(lanes.slot, lanes.cell, [&](auto slot, auto cell) {
            using Slot = decltype(slot);
            using Cell = decltype(cell);

            if (extended) {
                run(step_extended<Slot, Cell, Commands>, step_dense_extended<Slot, Cell, Commands>, extension);
            } else {
                run(step<Slot, Cell, Commands>, step_dense<Slot, Cell, Commands>);
            }
        });

        return nanorts::launched();
    }

    auto scratch = scratch_of(result[kResults], lanes, target);

    if (scratch.has_error()) {
        return scratch.error();
    }

    const Lanes scratch_lanes{*scratch, warp_bytes_of(lanes, lanes.size.owned)};

    with_index_types(lanes.slot, lanes.cell, [&](auto slot, auto cell) {
        using Slot = decltype(slot);
        using Cell = decltype(cell);
        const unsigned blocks = static_cast<unsigned>(launch.blocks(lanes.environments));

        if (extended) {
            step_bounded_extended<Slot, Cell, Commands><<<blocks, launch.threads, launch.shared, stream>>>(lanes.lanes, lanes.size, chosen, lanes.environments, scratch_lanes, extension);
        } else {
            step_bounded<Slot, Cell, Commands><<<blocks, launch.threads, launch.shared, stream>>>(lanes.lanes, lanes.size, chosen, lanes.environments, scratch_lanes);
        }
    });

    return nanorts::launched();
}

}
