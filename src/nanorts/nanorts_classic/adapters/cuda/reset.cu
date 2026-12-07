#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "nanorts_ffi.cuh"

namespace {

namespace ffi = xla::ffi;

constexpr int64_t kMaxLeaves = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kBlocksPerSm = 6;
static_assert(kWarpsPerBlock <= 32);
constexpr int64_t kPackedRowAlignment = 16;

struct Leaf {
    const char* reset;
    const char* next;
    char* out;
    int64_t row_bytes;
    int64_t reset_stride;
};

struct Leaves {
    Leaf leaf[kMaxLeaves];
    int64_t count;
    bool in_place;
};

template <typename Unit>
__device__ void copy_row(const char* source, char* destination, int64_t bytes, int lane) {
    const Unit* from = reinterpret_cast<const Unit*>(source);

    Unit* to = reinterpret_cast<Unit*>(destination);

    const int64_t units = bytes / static_cast<int64_t>(sizeof(Unit));

    for (int64_t unit_index = lane; unit_index < units; unit_index += 32) {
        to[unit_index] = from[unit_index];
    }
}

__device__ void copy_leaf(const Leaf& leaf, bool finished, int64_t environment, int lane) {
    const char* source = finished ? leaf.reset + environment * leaf.reset_stride : leaf.next + environment * leaf.row_bytes;
    char* destination = leaf.out + environment * leaf.row_bytes;

    if (source == destination) {
        return;
    }

    const uintptr_t alignment = reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination) | static_cast<uintptr_t>(leaf.row_bytes);

    if (alignment % 16 == 0) {
        copy_row<uint4>(source, destination, leaf.row_bytes, lane);
    } else if (alignment % 8 == 0) {
        copy_row<uint2>(source, destination, leaf.row_bytes, lane);
    } else if (alignment % 4 == 0) {
        copy_row<uint32_t>(source, destination, leaf.row_bytes, lane);
    } else if (alignment % 2 == 0) {
        copy_row<uint16_t>(source, destination, leaf.row_bytes, lane);
    } else {
        copy_row<uint8_t>(source, destination, leaf.row_bytes, lane);
    }
}

__device__ __forceinline__ void reset_block(const uint8_t* done, int64_t done_stride, const Leaves& leaves, int64_t lanes, int64_t block) {
    const int64_t first = block * kWarpsPerBlock;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const bool finished = lane < kWarpsPerBlock && first + lane < lanes && done[(first + lane) * done_stride] != 0;
    const unsigned finished_lanes = __ballot_sync(0xffffffffu, finished);

    if (leaves.in_place) {
        for (unsigned rest = finished_lanes; rest != 0; rest &= rest - 1) {
            const int64_t environment = first + (__ffs(rest) - 1);

            for (int64_t leaf_index = warp; leaf_index < leaves.count; leaf_index += kWarpsPerBlock) {
                copy_leaf(leaves.leaf[leaf_index], true, environment, lane);
            }
        }

        return;
    }

    const int64_t environment = first + warp;

    if (environment >= lanes) {
        return;
    }

    for (int64_t leaf_index = 0; leaf_index < leaves.count; ++leaf_index) {
        copy_leaf(leaves.leaf[leaf_index], ((finished_lanes >> warp) & 1u) != 0, environment, lane);
    }
}

__global__ void __launch_bounds__(kWarpsPerBlock * 32, kBlocksPerSm) reset_where_done(const uint8_t* done, int64_t done_stride, Leaves leaves, int64_t lanes) {
    reset_block(done, done_stride, leaves, lanes, blockIdx.x);
}

constexpr int kGroupsPerLaunch = 16;
constexpr int kGroupBlocksPerSm = 4;

struct ResetGroups {
    Leaves leaves[kGroupsPerLaunch];
    const uint8_t* done[kGroupsPerLaunch];
    int64_t lanes[kGroupsPerLaunch];
    uint32_t first_block[kGroupsPerLaunch];
};

static_assert(sizeof(ResetGroups) <= 32764);

__global__ void __launch_bounds__(kWarpsPerBlock * 32, kGroupBlocksPerSm) reset_groups_where_done(const __grid_constant__ ResetGroups groups) {
    int32_t group = 0;

#pragma unroll
    for (int32_t later = 1; later < kGroupsPerLaunch; ++later) {
        group += blockIdx.x >= groups.first_block[later];
    }

    reset_block(groups.done[group], 1, groups.leaves[group], groups.lanes[group], blockIdx.x - groups.first_block[group]);
}

struct ResetRow {
    const char* data;
    int64_t stride;
};

struct BoundLeaves {
    Leaves leaves;
    int64_t lanes;
};

template <typename ResetRowOf>
ffi::ErrorOr<BoundLeaves> bind_leaves(std::string_view target, ffi::RemainingArgs operands, ffi::RemainingRets results, int64_t count, int64_t first_next, int64_t first_result, ResetRowOf reset_row_of) {
    if (count < 0 || count > kMaxLeaves || results.size() < static_cast<size_t>(first_result + count) || operands.size() < static_cast<size_t>(first_next + count)) {
        return ffi::Error::InvalidArgument(std::string(target) + " takes the reset rows and `leaves` next and result buffers");
    }

    BoundLeaves bound{};
    bound.leaves.count = count;
    bound.leaves.in_place = true;
    bound.lanes = -1;

    for (int64_t k = 0; k < count; ++k) {
        auto next = operands.get<ffi::AnyBuffer>(first_next + k);
        auto out = results.get<ffi::AnyBuffer>(first_result + k);

        if (!next.has_value()) {
            return next.error();
        }

        if (!out.has_value()) {
            return out.error();
        }

        ffi::AnyBuffer result = **out;
        const int64_t extent = nanorts::lanes(result);

        if (k == 0) {
            bound.lanes = extent;
        }

        if (extent != bound.lanes || nanorts::lanes(*next) != bound.lanes) {
            return ffi::Error::InvalidArgument("every leaf has the same lane count");
        }

        if (next->size_bytes() != result.size_bytes() || next->element_type() != result.element_type()) {
            return ffi::Error::InvalidArgument("each result has its next leaf's type");
        }

        bound.leaves.in_place &= next->untyped_data() == result.untyped_data();
        const int64_t row_bytes = bound.lanes == 0 ? 0 : static_cast<int64_t>(result.size_bytes()) / bound.lanes;
        auto reset = reset_row_of(k, result, row_bytes, bound.lanes);

        if (reset.has_error()) {
            return reset.error();
        }

        bound.leaves.leaf[k] = Leaf{reset->data, static_cast<const char*>(next->untyped_data()), static_cast<char*>(result.untyped_data()), row_bytes, reset->stride};
    }

    return bound;
}

ffi::Error launch(cudaStream_t stream, ffi::Buffer<ffi::PRED> done, const BoundLeaves& bound) {
    const int64_t flags = done.dimensions().size() == 0 ? 0 : done.dimensions()[0];

    if (bound.leaves.count > 0 && flags != 1 && flags != bound.lanes) {
        return ffi::Error::InvalidArgument("one done flag for every lane or one shared");
    }

    if (bound.leaves.count == 0 || bound.lanes == 0) {
        return ffi::Error::Success();
    }

    const int64_t blocks = (bound.lanes + kWarpsPerBlock - 1) / kWarpsPerBlock;
    reset_where_done<<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, 0, stream>>>(reinterpret_cast<const uint8_t*>(done.typed_data()), flags == 1 ? 0 : 1, bound.leaves, bound.lanes);
    return nanorts::launched();
}

ffi::Error ResetWhereDone(cudaStream_t stream, ffi::Buffer<ffi::PRED> done, ffi::RemainingArgs operands, ffi::RemainingRets results, std::string_view build_id, int64_t count) {
    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    if (results.size() != static_cast<size_t>(count)) {
        return ffi::Error::InvalidArgument("nanorts_classic_reset_where_done takes the reset rows and `leaves` next and result buffers");
    }

    auto bound = bind_leaves("nanorts_classic_reset_where_done", operands, results, count, count, 0, [&](int64_t k, const ffi::AnyBuffer& result, int64_t row_bytes, int64_t lanes) -> ffi::ErrorOr<ResetRow> {
        auto reset = operands.get<ffi::AnyBuffer>(k);

        if (!reset.has_value()) {
            return reset.error();
        }

        if (reset->element_type() != result.element_type()) {
            return ffi::Error::InvalidArgument("a reset leaf has its result's dtype");
        }

        const int64_t shared = nanorts::lanes(*reset);

        if ((shared != 1 && shared != lanes) || static_cast<int64_t>(reset->size_bytes()) != shared * row_bytes) {
            return ffi::Error::InvalidArgument("a reset leaf holds one row for every lane or one shared row");
        }

        return ResetRow{static_cast<const char*>(reset->untyped_data()), shared == 1 ? 0 : row_bytes};
    });

    if (bound.has_error()) {
        return bound.error();
    }

    return launch(stream, done, *bound);
}

int64_t packed_row_bytes(int64_t row_bytes) {
    return (row_bytes + kPackedRowAlignment - 1) / kPackedRowAlignment * kPackedRowAlignment;
}

ffi::Error ResetPackedWhereDone(cudaStream_t stream, ffi::Buffer<ffi::PRED> done, ffi::AnyBuffer packed, ffi::RemainingArgs operands, ffi::RemainingRets results, std::string_view build_id, int64_t count) {
    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    if (packed.element_type() != ffi::DataType::U8 || packed.dimensions().size() != 2 || nanorts::lanes(packed) != 1) {
        return ffi::Error::InvalidArgument("nanorts_classic_reset_packed_where_done takes the reset rows as one shared uint8 row");
    }

    if (results.size() != static_cast<size_t>(count)) {
        return ffi::Error::InvalidArgument("nanorts_classic_reset_packed_where_done takes the reset rows and `leaves` next and result buffers");
    }

    const char* rows = static_cast<const char*>(packed.untyped_data());
    int64_t offset = 0;
    auto bound = bind_leaves("nanorts_classic_reset_packed_where_done", operands, results, count, 0, 0, [&](int64_t, const ffi::AnyBuffer&, int64_t row_bytes, int64_t) -> ffi::ErrorOr<ResetRow> {
        const ResetRow row{rows + offset, 0};
        offset += packed_row_bytes(row_bytes);
        return row;
    });

    if (bound.has_error()) {
        return bound.error();
    }

    if (bound->lanes > 0 && offset != static_cast<int64_t>(packed.size_bytes())) {
        return ffi::Error::InvalidArgument("nanorts_classic_reset_packed_where_done: the packed row holds each leaf's row at the next 16-byte offset");
    }

    return launch(stream, done, *bound);
}

ffi::Error ResetPackedGroupsWhereDone(cudaStream_t stream, ffi::RemainingArgs operands, ffi::RemainingRets results, ffi::Dictionary attributes) {
    constexpr std::string_view kTarget = "nanorts_classic_reset_packed_groups_where_done";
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

    if (groups < 1) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + " takes, per group, the done flags, the packed reset row and `leaves_<group>` next rows, then the ordering operands");
    }

    std::vector<const uint8_t*> dones(static_cast<size_t>(groups));
    std::vector<BoundLeaves> bound(static_cast<size_t>(groups));
    int64_t operand = 0;
    int64_t result = 0;

    for (int64_t group = 0; group < groups; ++group) {
        auto count = attributes.get<int64_t>("leaves_" + std::to_string(group));

        if (count.has_error()) {
            return count.error();
        }

        if (operands.size() < static_cast<size_t>(operand + 2)) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": a group misses its done flags or packed reset row");
        }

        auto done = operands.get<ffi::AnyBuffer>(operand);
        auto packed = operands.get<ffi::AnyBuffer>(operand + 1);

        if (!done.has_value()) {
            return done.error();
        }

        if (!packed.has_value()) {
            return packed.error();
        }

        if (done->element_type() != ffi::DataType::PRED || done->dimensions().size() != 1) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": a group's done flags are `bool[lanes]`");
        }

        if (packed->element_type() != ffi::DataType::U8 || packed->dimensions().size() != 2 || nanorts::lanes(*packed) != 1) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": a group's reset rows are one shared uint8 row");
        }

        const char* rows = static_cast<const char*>(packed->untyped_data());
        int64_t offset = 0;
        auto leaves = bind_leaves(kTarget, operands, results, *count, operand + 2, result, [&](int64_t, const ffi::AnyBuffer&, int64_t row_bytes, int64_t) -> ffi::ErrorOr<ResetRow> {
            const ResetRow row{rows + offset, 0};
            offset += packed_row_bytes(row_bytes);
            return row;
        });

        if (leaves.has_error()) {
            return leaves.error();
        }

        if (leaves->lanes > 0 && offset != static_cast<int64_t>(packed->size_bytes())) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": a group's packed row holds each leaf's row at the next 16-byte offset");
        }

        if (*count > 0 && done->dimensions()[0] != leaves->lanes) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": a group has one done flag for every lane");
        }

        dones[static_cast<size_t>(group)] = reinterpret_cast<const uint8_t*>(done->untyped_data());
        bound[static_cast<size_t>(group)] = *leaves;
        operand += 2 + *count;
        result += *count;
    }

    if (results.size() != static_cast<size_t>(result) || operands.size() < static_cast<size_t>(operand)) {
        return ffi::Error::InvalidArgument(std::string(kTarget) + " returns every group's rows, in group order");
    }

    for (int64_t chunk = 0; chunk < groups; chunk += kGroupsPerLaunch) {
        const int64_t chunk_groups = std::min<int64_t>(kGroupsPerLaunch, groups - chunk);
        ResetGroups table{};
        int64_t blocks = 0;

        for (int32_t slot = 0; slot < kGroupsPerLaunch; ++slot) {
            table.first_block[slot] = UINT32_MAX;
        }

        for (int32_t slot = 0; slot < chunk_groups; ++slot) {
            const BoundLeaves& leaves = bound[static_cast<size_t>(chunk + slot)];
            const int64_t lanes = leaves.leaves.count == 0 ? 0 : leaves.lanes;
            table.leaves[slot] = leaves.leaves;
            table.done[slot] = dones[static_cast<size_t>(chunk + slot)];
            table.lanes[slot] = lanes;
            table.first_block[slot] = static_cast<uint32_t>(blocks);
            blocks += (lanes + kWarpsPerBlock - 1) / kWarpsPerBlock;
        }

        if (blocks == 0) {
            continue;
        }

        if (blocks > INT32_MAX) {
            return ffi::Error::InvalidArgument(std::string(kTarget) + ": one launch indexes at most 2^31 - 1 blocks");
        }

        reset_groups_where_done<<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, 0, stream>>>(table);
    }

    return nanorts::launched();
}

const nanorts::Kernels nanorts_classic_reset_where_done_kernels("nanorts_classic_reset_where_done", {nanorts::kernel(reset_where_done)});
const nanorts::Kernels nanorts_classic_reset_packed_where_done_kernels("nanorts_classic_reset_packed_where_done", {nanorts::kernel(reset_where_done)});
const nanorts::Kernels nanorts_classic_reset_packed_groups_where_done_kernels("nanorts_classic_reset_packed_groups_where_done", {nanorts::kernel(reset_groups_where_done)});

}

NANORTS_HANDLER(nanorts_classic_reset_where_done, ResetWhereDone,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::Buffer<ffi::PRED>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("leaves"));

NANORTS_HANDLER(nanorts_classic_reset_packed_where_done, ResetPackedWhereDone,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::Buffer<ffi::PRED>>()
                    .Arg<ffi::AnyBuffer>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("leaves"));

NANORTS_HANDLER(nanorts_classic_reset_packed_groups_where_done, ResetPackedGroupsWhereDone,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attrs());
