#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../../../core/cuda/conflict_draw.cuh"
#include "../../../core/cuda/groups.cuh"
#include "../../../core/cuda/step.cuh"
#include "nanorts_ffi.cuh"

namespace {

namespace ffi = xla::ffi;
using namespace nanorts::core;
using namespace nanorts::core::cycle;

constexpr std::string_view kTarget = "nanorts_jaxmarl_step_groups";

constexpr int kCoreRows = kEntityAt + 1;

constexpr int kMaxCarries = 17;

constexpr int kTailLeaves = kCoreRows + kMaxCarries;

constexpr int64_t kResetAlignment = 16;

constexpr int32_t kSeatStream = static_cast<int32_t>(0xFFFFFFFEu);

constexpr int32_t kNoSeat = -1;

constexpr int32_t kDrawnSeat = kPlayers;

enum ResetScalar : int {
    kResetTime,
    kResetPlayerResources,
    kResetNextBirth = kResetPlayerResources + kPlayers,
    kResetNextPendingOrder,
    kResetAlternatingConflictCount,
    kResetGameOver,
    kResetWinner,
    kResetSpawnOverflow,
    kResetScalars = kResetSpawnOverflow + kPlayers,
};

constexpr int64_t kResetScalarBytes = (kResetScalars * static_cast<int64_t>(sizeof(int32_t)) + kResetAlignment - 1) / kResetAlignment * kResetAlignment;

enum Published : int {
    kTerminated,
    kTruncated,
    kDone,
    kEndingWinner,
    kEndingSpawnOverflow,
    kSpawnOverflowed,
    kReward,
    kPublished,
};

struct GroupTail {
    const char* reset;
    int32_t offset[kTailLeaves + 1];
    int32_t bytes[kTailLeaves];
    const char* carry_in[kMaxCarries];
    char* carry_out[kMaxCarries];
    const uint32_t* episode_in;
    uint32_t* episode_out;
    const uint32_t* root;
    const int32_t* seat_in;
    int32_t* seat_out;
    uint8_t* terminated;
    uint8_t* truncated;
    uint8_t* done;
    int32_t* winner;
    int32_t* spawn_overflow;
    uint8_t* spawn_overflowed;
    float* reward;
    int32_t carries;
    int32_t seat;
    int32_t max_cycles;
    uint32_t first_lane;
};

struct GroupTails {
    GroupTail group[kGroupsPerLaunch];
};

static_assert(sizeof(GroupLanes) + sizeof(GroupScratch) + sizeof(GroupTails) + sizeof(GroupExtensions) + sizeof(Extents) + sizeof(Strategy) <= 32764);

template <typename Unit>
__device__ void copy_units(const char* source, char* destination, int32_t bytes, int lane) {
    const Unit* from = reinterpret_cast<const Unit*>(source);
    Unit* to = reinterpret_cast<Unit*>(destination);
    const int32_t units = bytes / static_cast<int32_t>(sizeof(Unit));

    for (int32_t unit = lane; unit < units; unit += 32) {
        to[unit] = from[unit];
    }
}

__device__ void copy_bytes(const char* source, char* destination, int32_t bytes, int lane) {
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination) | static_cast<uintptr_t>(bytes);

    if (alignment % 16 == 0) {
        copy_units<uint4>(source, destination, bytes, lane);
    } else if (alignment % 8 == 0) {
        copy_units<uint2>(source, destination, bytes, lane);
    } else if (alignment % 4 == 0) {
        copy_units<uint32_t>(source, destination, bytes, lane);
    } else if (alignment % 2 == 0) {
        copy_units<uint16_t>(source, destination, bytes, lane);
    } else {
        copy_units<uint8_t>(source, destination, bytes, lane);
    }
}

__device__ __forceinline__ float sparse_reward(bool ended, int32_t player, int32_t winner) {
    return ended ? (player == winner ? 1.0f : -1.0f) : 0.0f;
}

__device__ void end_lane(const GroupRows& rows, const GroupTail& tail, int64_t local) {
    const int lane = threadIdx.x % 32;
    const bool over = *rows.result<uint8_t>(kGameOver) != 0;
    const bool truncated = !over && *rows.result<int32_t>(kTime) >= tail.max_cycles;
    const bool done = over || truncated;
    __syncwarp();

    if (lane == 0) {
        const int32_t* scalars = reinterpret_cast<const int32_t*>(tail.reset + tail.offset[kTailLeaves]);
        int32_t* winner = rows.result<int32_t>(kWinner);
        int32_t* overflow = rows.result<int32_t>(kSpawnOverflow);
        int32_t* player_resources = rows.result<int32_t>(kPlayerResources);
        const int32_t ended_winner = *winner;
        bool overflowed = false;

        for (int player = 0; player < kPlayers; ++player) {
            tail.spawn_overflow[kPlayers * local + player] = overflow[player];
            overflowed |= overflow[player] > 0;
        }

        tail.terminated[local] = over;
        tail.truncated[local] = truncated;
        tail.done[local] = done;
        tail.winner[local] = ended_winner;
        tail.spawn_overflowed[local] = overflowed;
        uint32_t episode = tail.episode_in[local];

        if (tail.seat == kNoSeat) {
            for (int player = 0; player < kPlayers; ++player) {
                tail.reward[kPlayers * local + player] = sparse_reward(done, player, ended_winner);
            }
        } else {
            const int32_t carried = tail.seat_in[local];
            const int32_t learner = tail.seat == kDrawnSeat ? carried : tail.seat;
            int32_t following = carried;
            tail.reward[local] = sparse_reward(done, learner, ended_winner);

            if (done) {
                if (tail.seat == kDrawnSeat) {
                    const nanorts::draws::Key root{tail.root[2 * local], tail.root[2 * local + 1]};
                    following = nanorts::draws::randint01(nanorts::draws::fold_in(nanorts::draws::fold_in(root, static_cast<int32_t>(episode + 1u)), kSeatStream));
                } else {
                    following = tail.seat;
                }
            }

            tail.seat_out[local] = following;
        }

        if (done) {
            episode += 1u;
            *rows.result<int32_t>(kTime) = scalars[kResetTime];
            *rows.result<int32_t>(kNextBirth) = scalars[kResetNextBirth];
            *rows.result<int32_t>(kNextPendingOrder) = scalars[kResetNextPendingOrder];
            *rows.result<int32_t>(kAlternatingConflictCount) = scalars[kResetAlternatingConflictCount];
            *rows.result<uint8_t>(kGameOver) = scalars[kResetGameOver] != 0;
            *winner = scalars[kResetWinner];

            for (int player = 0; player < kPlayers; ++player) {
                player_resources[player] = scalars[kResetPlayerResources + player];
                overflow[player] = scalars[kResetSpawnOverflow + player];
            }
        }

        tail.episode_out[local] = episode;
    }

    if (done) {
        for (int leaf = 0; leaf < kCoreRows; ++leaf) {
            copy_bytes(tail.reset + tail.offset[leaf], rows.result<char>(leaf), tail.bytes[leaf], lane);
        }
    }

    for (int carry = 0; carry < tail.carries; ++carry) {
        const int32_t bytes = tail.bytes[kCoreRows + carry];
        char* destination = tail.carry_out[carry] + local * bytes;

        if (done) {
            copy_bytes(tail.reset + tail.offset[kCoreRows + carry], destination, bytes, lane);
        } else if (tail.carry_in[carry] != tail.carry_out[carry]) {
            copy_bytes(tail.carry_in[carry] + local * bytes, destination, bytes, lane);
        }
    }
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) jaxmarl_step_groups(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupTails tails) {
    const int32_t group = group_of(lanes);
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    const GroupRows rows{lanes.data[group], lanes.stride, environment};
    step_lane<Lists::kShared, Slot, Cell, CommandTable>(rows, size, strategy, nullptr, NoExtension{});
    end_lane(rows, tails.group[group], environment - tails.group[group].first_lane);
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) jaxmarl_step_groups_bounded(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupScratch scratch, const __grid_constant__ GroupTails tails) {
    const int32_t group = group_of(lanes);
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    const GroupRows rows{lanes.data[group], lanes.stride, environment};

    if (!step_lane<Lists::kBounded, Slot, Cell, CommandTable>(rows, size, strategy, nullptr, NoExtension{})) {
        step_lane<Lists::kScratch, Slot, Cell, CommandTable>(rows, size, strategy, scratch.data[group] + environment * scratch.stride, NoExtension{});
    }

    end_lane(rows, tails.group[group], environment - tails.group[group].first_lane);
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) jaxmarl_step_groups_extended(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupTails tails, const __grid_constant__ GroupExtensions extensions) {
    const int32_t group = group_of(lanes);
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    const GroupRows rows{lanes.data[group], lanes.stride, environment};
    step_lane<Lists::kShared, Slot, Cell, CommandTable>(rows, size, strategy, nullptr, extensions.of(group));
    end_lane(rows, tails.group[group], environment - tails.group[group].first_lane);
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) jaxmarl_step_groups_bounded_extended(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupScratch scratch, const __grid_constant__ GroupTails tails, const __grid_constant__ GroupExtensions extensions) {
    const int32_t group = group_of(lanes);
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    const GroupRows rows{lanes.data[group], lanes.stride, environment};
    const Extension extension = extensions.of(group);

    if (!step_lane<Lists::kBounded, Slot, Cell, CommandTable>(rows, size, strategy, nullptr, extension)) {
        step_lane<Lists::kScratch, Slot, Cell, CommandTable>(rows, size, strategy, scratch.data[group] + environment * scratch.stride, extension);
    }

    end_lane(rows, tails.group[group], environment - tails.group[group].first_lane);
}

ffi::Error invalid(const std::string& message) {
    return ffi::Error::InvalidArgument(std::string(kTarget) + ": " + message);
}

ffi::ErrorOr<int64_t> attribute(const ffi::Dictionary& attributes, const std::string& name) {
    auto value = attributes.get<int64_t>(name);

    if (value.has_error()) {
        return value.error();
    }

    return *value;
}

struct TailShape {
    int64_t carries;
    int32_t seat;
    int32_t max_cycles;
};

int64_t tail_operands(const TailShape& shape) {
    return 3 + (shape.seat == kNoSeat ? 0 : 1) + shape.carries;
}

int64_t tail_results(const TailShape& shape) {
    return 1 + (shape.seat == kNoSeat ? 0 : 1) + shape.carries + kPublished;
}

template <typename T>
ffi::ErrorOr<T*> lane_data(const ffi::AnyBuffer& buffer, int64_t environments, int64_t elements, ffi::DataType type, const char* name) {
    if (buffer.element_type() != type || nanorts::lanes(buffer) != environments || static_cast<int64_t>(buffer.size_bytes()) != environments * elements * static_cast<int64_t>(ffi::ByteWidth(type))) {
        return invalid(std::string(name) + " holds one row of " + std::to_string(elements) + " for every lane");
    }

    return static_cast<T*>(buffer.untyped_data());
}

ffi::ErrorOr<GroupTail> bind_tail(const ffi::AnyBuffer* operand, ffi::AnyBuffer* result, const ffi::AnyBuffer* core_result, const TailShape& shape, int64_t environments) {
    GroupTail tail{};

    if (shape.carries < 0 || shape.carries > kMaxCarries || shape.seat < kNoSeat || shape.seat > kDrawnSeat) {
        return invalid("a group's tail takes at most 17 carry leaves and a seat of -1, 0, 1 or 2");
    }

    tail.carries = static_cast<int32_t>(shape.carries);
    tail.seat = shape.seat;
    tail.max_cycles = shape.max_cycles;
    const ffi::AnyBuffer& packed = operand[0];

    if (packed.element_type() != ffi::DataType::U8 || packed.dimensions().size() != 2 || nanorts::lanes(packed) != 1 || reinterpret_cast<uintptr_t>(packed.untyped_data()) % kResetAlignment != 0) {
        return invalid("a group's reset rows are one shared, 16-byte aligned uint8 row");
    }

    const int64_t seated = shape.seat == kNoSeat ? 0 : 1;
    int64_t offset = 0;

    for (int leaf = 0; leaf < kCoreRows + tail.carries; ++leaf) {
        const ffi::AnyBuffer& written = leaf < kCoreRows ? core_result[leaf] : result[1 + seated + (leaf - kCoreRows)];
        const int64_t bytes = environments == 0 ? 0 : static_cast<int64_t>(written.size_bytes()) / environments;

        if (nanorts::lanes(written) != environments) {
            return invalid("every reset leaf has one row for every lane");
        }

        tail.offset[leaf] = static_cast<int32_t>(offset);
        tail.bytes[leaf] = static_cast<int32_t>(bytes);
        offset += (bytes + kResetAlignment - 1) / kResetAlignment * kResetAlignment;
    }

    tail.offset[kTailLeaves] = static_cast<int32_t>(offset);

    if (environments > 0 && offset + kResetScalarBytes != static_cast<int64_t>(packed.size_bytes())) {
        return invalid("a group's packed row holds each leaf's row at the next 16-byte offset, then the reset scalars");
    }

    tail.reset = static_cast<const char*>(packed.untyped_data());

    for (int64_t carry = 0; carry < shape.carries; ++carry) {
        const ffi::AnyBuffer& next = operand[3 + seated + carry];
        const ffi::AnyBuffer& out = result[1 + seated + carry];

        if (next.element_type() != out.element_type() || next.size_bytes() != out.size_bytes() || nanorts::lanes(next) != environments) {
            return invalid("each carry result has its carry leaf's type and lanes");
        }

        tail.carry_in[carry] = static_cast<const char*>(next.untyped_data());
        tail.carry_out[carry] = static_cast<char*>(out.untyped_data());
    }

    auto episode_in = lane_data<const uint32_t>(operand[1], environments, 1, ffi::DataType::U32, "episode_index");
    auto episode_out = lane_data<uint32_t>(result[0], environments, 1, ffi::DataType::U32, "the next episode_index");
    auto root = lane_data<const uint32_t>(operand[2], environments, 2, ffi::DataType::U32, "environment_root");

    if (episode_in.has_error()) {
        return episode_in.error();
    }

    if (episode_out.has_error()) {
        return episode_out.error();
    }

    if (root.has_error()) {
        return root.error();
    }

    tail.episode_in = *episode_in;
    tail.episode_out = *episode_out;
    tail.root = *root;

    if (seated) {
        auto seat_in = lane_data<const int32_t>(operand[3], environments, 1, ffi::DataType::S32, "seat");
        auto seat_out = lane_data<int32_t>(result[1], environments, 1, ffi::DataType::S32, "the next seat");

        if (seat_in.has_error()) {
            return seat_in.error();
        }

        if (seat_out.has_error()) {
            return seat_out.error();
        }

        tail.seat_in = *seat_in;
        tail.seat_out = *seat_out;
    }

    ffi::AnyBuffer* published = result + 1 + seated + shape.carries;
    auto terminated = lane_data<uint8_t>(published[kTerminated], environments, 1, ffi::DataType::PRED, "terminated");
    auto truncated = lane_data<uint8_t>(published[kTruncated], environments, 1, ffi::DataType::PRED, "truncated");
    auto done = lane_data<uint8_t>(published[kDone], environments, 1, ffi::DataType::PRED, "done");
    auto winner = lane_data<int32_t>(published[kEndingWinner], environments, 1, ffi::DataType::S32, "the ending winner");
    auto overflow = lane_data<int32_t>(published[kEndingSpawnOverflow], environments, kPlayers, ffi::DataType::S32, "the ending spawn_overflow");
    auto overflowed = lane_data<uint8_t>(published[kSpawnOverflowed], environments, 1, ffi::DataType::PRED, "spawn_overflowed");
    auto reward = lane_data<float>(published[kReward], environments, seated ? 1 : kPlayers, ffi::DataType::F32, "reward");

    for (const auto* error : {&terminated, &truncated, &done, &overflowed}) {
        if (error->has_error()) {
            return error->error();
        }
    }

    if (winner.has_error()) {
        return winner.error();
    }

    if (overflow.has_error()) {
        return overflow.error();
    }

    if (reward.has_error()) {
        return reward.error();
    }

    tail.terminated = *terminated;
    tail.truncated = *truncated;
    tail.done = *done;
    tail.winner = *winner;
    tail.spawn_overflow = *overflow;
    tail.spawn_overflowed = *overflowed;
    tail.reward = *reward;
    return tail;
}

ffi::Error JaxmarlStepGroups(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, ffi::Dictionary attributes) {
    auto build_id = attributes.get<std::string_view>("build_id");

    if (build_id.has_error()) {
        return build_id.error();
    }

    if (ffi::Error error = nanorts::check_build_id(*build_id); error.failure()) {
        return error;
    }

    auto strategy = attribute(attributes, "strategy");
    auto counted = attribute(attributes, "groups");
    auto bounded_flag = attribute(attributes, "bounded");

    for (const auto* value : {&strategy, &counted, &bounded_flag}) {
        if (value->has_error()) {
            return value->error();
        }
    }

    const int64_t groups = *counted;
    const bool bounded = *bounded_flag != 0;

    if (groups < 1 || *strategy < kCancelBoth || *strategy > kCancelAlternating) {
        return invalid("takes at least one group and a strategy");
    }

    std::vector<ffi::AnyBuffer> operand;
    std::vector<ffi::AnyBuffer> result;

    if (ffi::Error error = collect_buffers(args, rets, operand, result); error.failure()) {
        return error;
    }

    std::vector<BoundLanes> bound;
    std::vector<GroupTail> tails;
    std::vector<char*> scratch_rows;
    std::vector<TailShape> shapes;
    std::vector<Extension> extension_rows;
    const int64_t core_results = bounded ? kResults + 1 : kResults;
    int64_t plain_operands = 0;
    size_t operand_at = 0;
    size_t result_at = 0;

    for (int64_t group = 0; group < groups; ++group) {
        const std::string suffix = "_" + std::to_string(group);
        auto carries = attribute(attributes, "carries" + suffix);
        auto seat = attribute(attributes, "seat" + suffix);
        auto max_cycles = attribute(attributes, "max_cycles" + suffix);

        for (const auto* value : {&carries, &seat, &max_cycles}) {
            if (value->has_error()) {
                return value->error();
            }
        }

        shapes.push_back(TailShape{*carries, static_cast<int32_t>(*seat), static_cast<int32_t>(*max_cycles)});
        plain_operands += kInOperands + tail_operands(shapes.back());
    }

    const bool extended = static_cast<int64_t>(operand.size()) == plain_operands + groups;
    const size_t extension_operands = extended ? 1 : 0;

    for (int64_t group = 0; group < groups; ++group) {
        const TailShape& shape = shapes[static_cast<size_t>(group)];

        if (operand.size() < operand_at + kInOperands + extension_operands + tail_operands(shape) || result.size() < result_at + core_results + tail_results(shape)) {
            return invalid("a group misses operands or results");
        }

        auto group_lanes = bind_lanes<CommandTable>(stream, operand.data() + operand_at, result.data() + result_at, kTarget);

        if (group_lanes.has_error()) {
            return group_lanes.error();
        }

        if (!bound.empty() && (!same_extents(group_lanes->size, bound[0].size) || group_lanes->slot != bound[0].slot || group_lanes->cell != bound[0].cell)) {
            return invalid("the groups' Buckets disagree");
        }

        if (extended) {
            if (ffi::Error error = bind_group_extension(operand[operand_at + kInOperands], group_lanes->size, kTarget, extension_rows); error.failure()) {
                return error;
            }
        }

        auto tail = bind_tail(operand.data() + operand_at + kInOperands + extension_operands, result.data() + result_at + core_results, result.data() + result_at, shape, group_lanes->environments);

        if (tail.has_error()) {
            return tail.error();
        }

        if (bounded) {
            auto rows = scratch_of(result[result_at + kResults], *group_lanes, kTarget);

            if (rows.has_error()) {
                return rows.error();
            }

            scratch_rows.push_back(*rows);
        }

        bound.push_back(*group_lanes);
        tails.push_back(*tail);
        operand_at += kInOperands + extension_operands + tail_operands(shape);
        result_at += core_results + tail_results(shape);
    }

    if (operand_at != operand.size() || result_at != result.size()) {
        return invalid("takes every group's operands and returns every group's results, in group order");
    }

    GroupLanes table{};

    for (int row = 0; row < kRows; ++row) {
        bool strided = false;

        for (const BoundLanes& group_lanes : bound) {
            if (group_lanes.environments < 2) {
                continue;
            }

            const int64_t stride = row_of(group_lanes.lanes, row).stride;

            if (strided && stride != table.stride[row]) {
                return invalid("the groups' rows disagree");
            }

            table.stride[row] = stride;
            strided = true;
        }
    }

    const Extents& size = bound[0].size;
    auto geometry = geometry_for(bound[0], bounded, kTarget);

    if (geometry.has_error()) {
        return geometry.error();
    }

    const Geometry& launch = *geometry;
    const Strategy chosen = static_cast<Strategy>(*strategy);
    GroupScratch scratch{};
    scratch.stride = warp_bytes_of(bound[0], size.owned);
    GroupExtensions extensions = group_extensions(extension_rows, size.types);

    for (int64_t chunk = 0; chunk < groups; chunk += kGroupsPerLaunch) {
        const int64_t chunk_groups = std::min<int64_t>(kGroupsPerLaunch, groups - chunk);
        GroupTails chunk_tails{};
        int64_t blocks = 0;

        for (int32_t group = 0; group < kGroupsPerLaunch; ++group) {
            if (group >= chunk_groups) {
                table.first_block[group] = UINT32_MAX;
                table.lane_end[group] = 0;
                scratch.data[group] = nullptr;
                extensions.row[group] = nullptr;
                continue;
            }

            const size_t index = static_cast<size_t>(chunk + group);
            const BoundLanes& group_lanes = bound[index];
            extensions.row[group] = extended ? extension_rows[index].row : nullptr;
            const int64_t first = blocks * launch.warps;

            for (int row = 0; row < kRows; ++row) {
                table.data[group][row] = reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(row_of(group_lanes.lanes, row).data) - static_cast<uintptr_t>(first * table.stride[row]));
            }

            if (bounded) {
                scratch.data[group] = reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(scratch_rows[index]) - static_cast<uintptr_t>(first * scratch.stride));
            }

            chunk_tails.group[group] = tails[index];
            chunk_tails.group[group].first_lane = static_cast<uint32_t>(first);
            table.first_block[group] = static_cast<uint32_t>(blocks);
            table.lane_end[group] = static_cast<uint32_t>(first + group_lanes.environments);
            blocks += launch.blocks(group_lanes.environments);

            if (!launch.indexable(blocks)) {
                return invalid("one launch indexes at most 2^27 lanes");
            }
        }

        if (blocks == 0) {
            continue;
        }

        with_index_types(bound[0].slot, bound[0].cell, [&](auto slot, auto cell) {
            using Slot = decltype(slot);
            using Cell = decltype(cell);

            if (bounded && extended) {
                jaxmarl_step_groups_bounded_extended<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, scratch, chunk_tails, extensions);
            } else if (bounded) {
                jaxmarl_step_groups_bounded<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, scratch, chunk_tails);
            } else if (extended) {
                jaxmarl_step_groups_extended<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, chunk_tails, extensions);
            } else {
                jaxmarl_step_groups<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, chunk_tails);
            }
        });

        if (ffi::Error error = nanorts::launched(); error.failure()) {
            return error;
        }
    }

    return ffi::Error::Success();
}

const nanorts::Kernels nanorts_jaxmarl_step_groups_kernels("nanorts_jaxmarl_step_groups", {nanorts::kernel(jaxmarl_step_groups<int16_t, int16_t>), nanorts::kernel(jaxmarl_step_groups<int16_t, int32_t>), nanorts::kernel(jaxmarl_step_groups<int32_t, int16_t>), nanorts::kernel(jaxmarl_step_groups<int32_t, int32_t>), nanorts::kernel(jaxmarl_step_groups_bounded<int16_t, int16_t>), nanorts::kernel(jaxmarl_step_groups_bounded<int16_t, int32_t>), nanorts::kernel(jaxmarl_step_groups_bounded<int32_t, int16_t>), nanorts::kernel(jaxmarl_step_groups_bounded<int32_t, int32_t>), nanorts::kernel(jaxmarl_step_groups_extended<int16_t, int16_t>), nanorts::kernel(jaxmarl_step_groups_extended<int16_t, int32_t>), nanorts::kernel(jaxmarl_step_groups_extended<int32_t, int16_t>), nanorts::kernel(jaxmarl_step_groups_extended<int32_t, int32_t>), nanorts::kernel(jaxmarl_step_groups_bounded_extended<int16_t, int16_t>), nanorts::kernel(jaxmarl_step_groups_bounded_extended<int16_t, int32_t>), nanorts::kernel(jaxmarl_step_groups_bounded_extended<int32_t, int16_t>), nanorts::kernel(jaxmarl_step_groups_bounded_extended<int32_t, int32_t>)});

}

NANORTS_HANDLER(nanorts_jaxmarl_step_groups, JaxmarlStepGroups,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attrs());
