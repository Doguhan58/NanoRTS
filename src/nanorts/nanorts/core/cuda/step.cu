#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "groups.cuh"
#include "nanorts_ffi.cuh"
#include "step.cuh"

namespace {

namespace ffi = xla::ffi;
using namespace nanorts::core;
using namespace nanorts::core::cycle;

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) step_groups(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy) {
    int32_t group = 0;

#pragma unroll
    for (int32_t later = 1; later < kGroupsPerLaunch; ++later) {
        group += blockIdx.x >= lanes.first_block[later];
    }

    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    step_lane<Lists::kShared, Slot, Cell, CommandTable>(GroupRows{lanes.data[group], lanes.stride, environment}, size, strategy, nullptr, NoExtension{});
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) step_groups_bounded(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupScratch scratch) {
    int32_t group = 0;

#pragma unroll
    for (int32_t later = 1; later < kGroupsPerLaunch; ++later) {
        group += blockIdx.x >= lanes.first_block[later];
    }

    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    const GroupRows rows{lanes.data[group], lanes.stride, environment};

    if (!step_lane<Lists::kBounded, Slot, Cell, CommandTable>(rows, size, strategy, nullptr, NoExtension{})) {
        step_lane<Lists::kScratch, Slot, Cell, CommandTable>(rows, size, strategy, scratch.data[group] + environment * scratch.stride, NoExtension{});
    }
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) step_groups_extended(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupExtensions extensions) {
    const int32_t group = group_of(lanes);
    const uint32_t environment = (blockIdx.x * blockDim.x + threadIdx.x) / 32;

    if (environment >= lanes.lane_end[group]) {
        return;
    }

    step_lane<Lists::kShared, Slot, Cell, CommandTable>(GroupRows{lanes.data[group], lanes.stride, environment}, size, strategy, nullptr, extensions.of(group));
}

template <typename Slot, typename Cell>
__global__ void __launch_bounds__(kWarpsPerBlock * 32, 4) step_groups_bounded_extended(const __grid_constant__ GroupLanes lanes, Extents size, Strategy strategy, const __grid_constant__ GroupScratch scratch, const __grid_constant__ GroupExtensions extensions) {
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
}

ffi::Error StepGroups(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, std::string_view build_id, int64_t strategy, int64_t groups) {
    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    const bool bounded = groups >= 1 && rets.size() == static_cast<size_t>(groups * (kResults + 1));
    const int64_t per_group = bounded ? kResults + 1 : kResults;
    const bool extended = groups >= 1 && args.size() == static_cast<size_t>(groups * (kInOperands + 1));
    const int64_t operands_per_group = extended ? kInOperands + 1 : kInOperands;

    if (groups < 1 || args.size() != static_cast<size_t>(groups * operands_per_group) || rets.size() != static_cast<size_t>(groups * per_group) || strategy < kCancelBoth || strategy > kCancelAlternating) {
        return ffi::Error::InvalidArgument("nanorts_step_groups takes 33 operands per group, plus an extension row per group, and a strategy, and returns 31 results per group, plus a scratch on a bounded Bucket");
    }

    std::vector<ffi::AnyBuffer> operand;
    std::vector<ffi::AnyBuffer> result;

    if (ffi::Error error = collect_buffers(args, rets, operand, result); error.failure()) {
        return error;
    }

    std::vector<BoundLanes> bound;
    std::vector<Extension> extension_rows;

    for (int64_t group = 0; group < groups; ++group) {
        auto group_lanes = bind_lanes<CommandTable>(stream, operand.data() + group * operands_per_group, result.data() + group * per_group, "nanorts_step_groups");

        if (group_lanes.has_error()) {
            return group_lanes.error();
        }

        if (!bound.empty() && (!same_extents(group_lanes->size, bound[0].size) || group_lanes->slot != bound[0].slot || group_lanes->cell != bound[0].cell)) {
            return ffi::Error::InvalidArgument("nanorts_step_groups: the groups' Buckets disagree");
        }

        if (extended) {
            if (ffi::Error error = bind_group_extension(operand[static_cast<size_t>(group * operands_per_group + kInOperands)], group_lanes->size, "nanorts_step_groups", extension_rows); error.failure()) {
                return error;
            }
        }

        bound.push_back(*group_lanes);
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
                return ffi::Error::InvalidArgument("nanorts_step_groups: the groups' rows disagree");
            }

            table.stride[row] = stride;
            strided = true;
        }
    }

    const Extents& size = bound[0].size;
    auto geometry = geometry_for(bound[0], bounded, "nanorts_step_groups");

    if (geometry.has_error()) {
        return geometry.error();
    }

    const Geometry& launch = *geometry;
    const Strategy chosen = static_cast<Strategy>(strategy);
    GroupScratch scratch{};
    scratch.stride = warp_bytes_of(bound[0], size.owned);
    GroupExtensions extensions = group_extensions(extension_rows, size.types);

    for (int64_t chunk = 0; chunk < groups; chunk += kGroupsPerLaunch) {
        const int64_t chunk_groups = std::min<int64_t>(kGroupsPerLaunch, groups - chunk);
        int64_t blocks = 0;

        for (int32_t group = 0; group < kGroupsPerLaunch; ++group) {
            if (group >= chunk_groups) {
                table.first_block[group] = UINT32_MAX;
                table.lane_end[group] = 0;
                scratch.data[group] = nullptr;
                extensions.row[group] = nullptr;
                continue;
            }

            const BoundLanes& group_lanes = bound[static_cast<size_t>(chunk + group)];
            extensions.row[group] = extended ? extension_rows[static_cast<size_t>(chunk + group)].row : nullptr;
            const int64_t first = blocks * launch.warps;

            for (int row = 0; row < kRows; ++row) {
                table.data[group][row] = reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(row_of(group_lanes.lanes, row).data) - static_cast<uintptr_t>(first * table.stride[row]));
            }

            if (bounded) {
                auto rows = scratch_of(result[static_cast<size_t>((chunk + group) * per_group + kResults)], group_lanes, "nanorts_step_groups");

                if (rows.has_error()) {
                    return rows.error();
                }

                scratch.data[group] = reinterpret_cast<char*>(reinterpret_cast<uintptr_t>(*rows) - static_cast<uintptr_t>(first * scratch.stride));
            }

            table.first_block[group] = static_cast<uint32_t>(blocks);
            table.lane_end[group] = static_cast<uint32_t>(first + group_lanes.environments);
            blocks += launch.blocks(group_lanes.environments);

            if (!launch.indexable(blocks)) {
                return ffi::Error::InvalidArgument("nanorts_step_groups: one launch indexes at most 2^27 lanes");
            }
        }

        if (blocks == 0) {
            continue;
        }

        with_index_types(bound[0].slot, bound[0].cell, [&](auto slot, auto cell) {
            using Slot = decltype(slot);
            using Cell = decltype(cell);

            if (bounded && extended) {
                step_groups_bounded_extended<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, scratch, extensions);
            } else if (bounded) {
                step_groups_bounded<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, scratch);
            } else if (extended) {
                step_groups_extended<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen, extensions);
            } else {
                step_groups<Slot, Cell><<<static_cast<unsigned>(blocks), launch.threads, launch.shared, stream>>>(table, size, chosen);
            }
        });

        if (ffi::Error error = nanorts::launched(); error.failure()) {
            return error;
        }
    }

    return ffi::Error::Success();
}

const nanorts::Kernels nanorts_step_kernels("nanorts_step", step_instances<CommandTable>());

const nanorts::Kernels nanorts_step_groups_kernels("nanorts_step_groups", {nanorts::kernel(step_groups<int16_t, int16_t>), nanorts::kernel(step_groups<int16_t, int32_t>), nanorts::kernel(step_groups<int32_t, int16_t>), nanorts::kernel(step_groups<int32_t, int32_t>), nanorts::kernel(step_groups_bounded<int16_t, int16_t>), nanorts::kernel(step_groups_bounded<int16_t, int32_t>), nanorts::kernel(step_groups_bounded<int32_t, int16_t>), nanorts::kernel(step_groups_bounded<int32_t, int32_t>), nanorts::kernel(step_groups_extended<int16_t, int16_t>), nanorts::kernel(step_groups_extended<int16_t, int32_t>), nanorts::kernel(step_groups_extended<int32_t, int16_t>), nanorts::kernel(step_groups_extended<int32_t, int32_t>), nanorts::kernel(step_groups_bounded_extended<int16_t, int16_t>), nanorts::kernel(step_groups_bounded_extended<int16_t, int32_t>), nanorts::kernel(step_groups_bounded_extended<int32_t, int16_t>), nanorts::kernel(step_groups_bounded_extended<int32_t, int32_t>)});

}

NANORTS_HANDLER(nanorts_step, StepWith<CommandTable>,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("strategy"));

NANORTS_HANDLER(nanorts_step_groups, StepGroups,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("strategy")
                    .Attr<int64_t>("groups"));
