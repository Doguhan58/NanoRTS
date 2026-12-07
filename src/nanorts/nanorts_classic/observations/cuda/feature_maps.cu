#include <cstdint>

#include "nanorts_ffi.cuh"

namespace {

namespace ffi = xla::ffi;

constexpr int32_t kAbsent = -1;

constexpr int64_t kChannels = 6;

constexpr size_t kPairBytes = 2 * kChannels;

constexpr int kCarriedShift = 8;

constexpr int kOwnerShift = 16;

constexpr int kUnitTypeShift = 24;

constexpr int kKindShift = 32;

constexpr int kTerrainShift = 40;

constexpr int kThreads = 256;

template <typename T>
struct Rows {
    const T* data;
    uint32_t stride;

    __device__ __forceinline__ const T* of(uint32_t lane) const { return data + static_cast<size_t>(lane) * stride; }
};

struct Slots {
    Rows<int16_t> hit_points;
    Rows<int32_t> carried;
    Rows<int8_t> owner;
    Rows<int8_t> unit_type;
    Rows<int8_t> pending_kind;
    int32_t capacity;
};

__device__ __forceinline__ uint64_t record(const Slots& slots, uint32_t lane, int32_t occupant, uint32_t terrain) {
    uint64_t bytes = static_cast<uint64_t>(terrain) << kTerrainShift;

    if (occupant != kAbsent) {
        const int32_t slot = min(max(occupant, 0), slots.capacity - 1);
        const uint32_t hit_points = static_cast<uint8_t>(slots.hit_points.of(lane)[slot]);
        const uint32_t carried = static_cast<uint8_t>(slots.carried.of(lane)[slot]);
        const int32_t owner = slots.owner.of(lane)[slot];
        const uint32_t code = owner >= 0 ? static_cast<uint32_t>(owner & 1) + 1 : 0;
        const uint32_t unit_type = static_cast<uint8_t>(slots.unit_type.of(lane)[slot] + 1);
        const uint32_t kind = static_cast<uint8_t>(max(static_cast<int32_t>(slots.pending_kind.of(lane)[slot]), 0));
        bytes |= hit_points | carried << kCarriedShift | code << kOwnerShift | unit_type << kUnitTypeShift | static_cast<uint64_t>(kind) << kKindShift;
    }

    return bytes;
}

__device__ __forceinline__ uint64_t swap_owner_code(uint64_t bytes) {
    return ((bytes >> kOwnerShift) & 3) == 0 ? bytes : bytes ^ (3ull << kOwnerShift);
}

__device__ __forceinline__ void store_pair(uint8_t* map, uint32_t pair, uint64_t even, uint64_t odd) {
    uint32_t* words = reinterpret_cast<uint32_t*>(map + pair * kPairBytes);
    words[0] = static_cast<uint32_t>(even);
    words[1] = static_cast<uint32_t>(even >> 32) | static_cast<uint32_t>(odd) << 16;
    words[2] = static_cast<uint32_t>(odd >> 16);
}

__device__ __forceinline__ void occupants(const Rows<int16_t>& entity_at, uint32_t lane, uint32_t pair, int32_t& even, int32_t& odd) {
    const uint32_t both = reinterpret_cast<const uint32_t*>(entity_at.of(lane))[pair];
    even = static_cast<int16_t>(both & 0xffffu);
    odd = static_cast<int16_t>(both >> 16);
}

__device__ __forceinline__ void occupants(const Rows<int32_t>& entity_at, uint32_t lane, uint32_t pair, int32_t& even, int32_t& odd) {
    const int2 both = reinterpret_cast<const int2*>(entity_at.of(lane))[pair];
    even = both.x;
    odd = both.y;
}

template <typename Slot>
__global__ void __launch_bounds__(kThreads) feature_maps(Rows<Slot> entity_at, Slots slots, Rows<uint8_t> terrain, uint32_t pairs, uint32_t total, uint8_t* first_observer, uint8_t* second_observer) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= total) {
        return;
    }

    const uint32_t lane = index / pairs;
    const uint32_t pair = index - lane * pairs;
    int32_t even_occupant;
    int32_t odd_occupant;
    occupants(entity_at, lane, pair, even_occupant, odd_occupant);
    const uint32_t ground = reinterpret_cast<const uint16_t*>(terrain.of(lane))[pair];
    const uint64_t even = record(slots, lane, even_occupant, ground & 0xffu);
    const uint64_t odd = record(slots, lane, odd_occupant, ground >> 8);
    const size_t offset = static_cast<size_t>(lane) * pairs * kPairBytes;
    store_pair(first_observer + offset, pair, even, odd);
    store_pair(second_observer + offset, pair, swap_owner_code(even), swap_owner_code(odd));
}

template <typename T>
Rows<T> rows(const ffi::AnyBuffer& leaf) {
    return Rows<T>{static_cast<const T*>(leaf.untyped_data()), nanorts::lanes(leaf) == 1 ? 0u : static_cast<uint32_t>(leaf.element_count() / nanorts::lanes(leaf))};
}

ffi::Error FeatureMaps(cudaStream_t stream, ffi::AnyBuffer entity_at, ffi::AnyBuffer hit_points, ffi::AnyBuffer carried, ffi::AnyBuffer owner, ffi::AnyBuffer unit_type, ffi::AnyBuffer pending_kind, ffi::AnyBuffer terrain, ffi::Result<ffi::AnyBuffer> first_observer, ffi::Result<ffi::AnyBuffer> second_observer, std::string_view build_id) {
    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    if ((entity_at.element_type() != ffi::S16 && entity_at.element_type() != ffi::S32) || hit_points.element_type() != ffi::S16 || carried.element_type() != ffi::S32 || owner.element_type() != ffi::S8 || unit_type.element_type() != ffi::S8 || pending_kind.element_type() != ffi::S8 || terrain.element_type() != ffi::PRED || first_observer->element_type() != ffi::U8 || second_observer->element_type() != ffi::U8) {
        return ffi::Error::InvalidArgument("nanorts_classic_feature_maps takes int16 or int32 entity_at, int16 hit_points, int32 carried_resources, int8 owner, unit_type and pending_kind, and bool terrain, and returns two uint8 maps");
    }

    const int64_t lanes = nanorts::lanes(*first_observer);

    if (lanes == 0) {
        return ffi::Error::Success();
    }

    const auto shared_or_per_lane = [lanes](const ffi::AnyBuffer& leaf) {
        const int64_t extent = nanorts::lanes(leaf);
        return extent == 1 || extent == lanes;
    };

    const auto row_of = [](const ffi::AnyBuffer& leaf) { return static_cast<int64_t>(leaf.element_count()) / nanorts::lanes(leaf); };

    for (const ffi::AnyBuffer* leaf : {&entity_at, &hit_points, &carried, &owner, &unit_type, &pending_kind, &terrain}) {
        if (!shared_or_per_lane(*leaf)) {
            return ffi::Error::InvalidArgument("each operand holds one row per lane or one shared row");
        }
    }

    const int64_t cells = row_of(entity_at);
    const int64_t capacity = row_of(hit_points);

    if (row_of(terrain) != cells || row_of(carried) != capacity || row_of(owner) != capacity || row_of(unit_type) != capacity || row_of(pending_kind) != capacity || capacity <= 0) {
        return ffi::Error::InvalidArgument("the terrain holds one row of the field's cells, and every per-slot leaf one row of the capacity");
    }

    const int64_t bytes = lanes * kChannels * cells;

    if (cells <= 0 || cells % 2 != 0 || static_cast<int64_t>(first_observer->element_count()) != bytes || static_cast<int64_t>(second_observer->element_count()) != bytes || lanes * (cells / 2) > static_cast<int64_t>(UINT32_MAX) - kThreads) {
        return ffi::Error::InvalidArgument("the field holds an even cell count, each result one [height, width, 6] map per lane, and the lanes fewer than 2^32 - 256 cell pairs");
    }

    const Slots slots{rows<int16_t>(hit_points), rows<int32_t>(carried), rows<int8_t>(owner), rows<int8_t>(unit_type), rows<int8_t>(pending_kind), static_cast<int32_t>(capacity)};
    const uint32_t pairs = static_cast<uint32_t>(cells / 2);
    const uint32_t total = static_cast<uint32_t>(lanes * (cells / 2));
    const unsigned blocks = (total + kThreads - 1) / kThreads;
    uint8_t* first_map = static_cast<uint8_t*>(first_observer->untyped_data());
    uint8_t* second_map = static_cast<uint8_t*>(second_observer->untyped_data());

    if (entity_at.element_type() == ffi::S16) {
        feature_maps<int16_t><<<blocks, kThreads, 0, stream>>>(rows<int16_t>(entity_at), slots, rows<uint8_t>(terrain), pairs, total, first_map, second_map);
    } else {
        feature_maps<int32_t><<<blocks, kThreads, 0, stream>>>(rows<int32_t>(entity_at), slots, rows<uint8_t>(terrain), pairs, total, first_map, second_map);
    }

    return nanorts::launched();
}

const nanorts::Kernels nanorts_classic_feature_maps_kernels("nanorts_classic_feature_maps", {nanorts::kernel(feature_maps<int16_t>), nanorts::kernel(feature_maps<int32_t>)});

}

NANORTS_HANDLER(nanorts_classic_feature_maps, FeatureMaps,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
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
