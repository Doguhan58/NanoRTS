#pragma once

#include <cstdint>

#include "state.cuh"
#include "units.cuh"

namespace nanorts::classic::core {

template <typename Slot, typename Cell>
__device__ int32_t batch_order(const LaneState<Slot, Cell>& state, const Slot* held, int32_t holders, Slot* members) {
    const int lane = threadIdx.x % 32;
    const int32_t time = *state.time;
    int32_t count = 0;

    for (int32_t base = 0; base < holders; base += 32) {
        const int32_t position = base + lane;
        bool acting = false;
        int32_t slot = 0;

        if (position < holders) {
            slot = held[position];
            const int32_t kind = state.pending_kind[slot];
            acting = kind != kKindAbsent && kind != kKindNone && state.pending_completes_at[slot] <= time;
        }

        const unsigned acting_lanes = __ballot_sync(kWarp, acting);

        if (acting) {
            members[count + __popc(acting_lanes & ((1u << lane) - 1u))] = static_cast<Slot>(slot);
        }

        count += __popc(acting_lanes);
    }

    __syncwarp();
    return count;
}

}
