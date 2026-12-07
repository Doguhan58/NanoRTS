#pragma once

#include <cstdint>

#include "step.cuh"

namespace nanorts::classic::core::cycle {

constexpr int kGroupsPerLaunch = 16;

struct GroupLanes {
    char* data[kGroupsPerLaunch][kRows];
    int64_t stride[kRows];
    uint32_t first_block[kGroupsPerLaunch];
    uint32_t lane_end[kGroupsPerLaunch];
};

struct GroupRows {
    char* const* data;
    const int64_t* stride;
    int64_t environment;

    template <typename T>
    __device__ T* operand(int index) const {
        return reinterpret_cast<T*>(data[index] + environment * stride[index]);
    }

    template <typename T>
    __device__ T* result(int index) const {
        return reinterpret_cast<T*>(data[kInOperands + index] + environment * stride[kInOperands + index]);
    }

    __device__ void prefetch(int row) const {
        prefetch_bytes(data[row] + environment * stride[row], stride[row]);
    }
};

struct GroupScratch {
    char* data[kGroupsPerLaunch];
    int64_t stride;
};

__device__ __forceinline__ int32_t group_of(const GroupLanes& lanes) {
    int32_t group = 0;

#pragma unroll
    for (int32_t later = 1; later < kGroupsPerLaunch; ++later) {
        group += blockIdx.x >= lanes.first_block[later];
    }

    return group;
}

inline bool same_extents(const Extents& a, const Extents& b) {
    return a.width == b.width && a.height == b.height && a.cells == b.cells && a.entities == b.entities && a.neutral == b.neutral && a.capacity == b.capacity && a.owned == b.owned && a.types == b.types;
}

}
