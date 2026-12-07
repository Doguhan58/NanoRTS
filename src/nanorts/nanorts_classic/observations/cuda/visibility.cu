#include <cstdint>

#include "nanorts_ffi.cuh"

namespace {

namespace ffi = xla::ffi;

constexpr int32_t kAbsent = -1;

constexpr int64_t kMaxCells = 48 * 1024;

constexpr int kCellsPerWord = 32;

constexpr int kFlagsPerStore = 4;

constexpr int kStoresPerWord = kCellsPerWord / kFlagsPerStore;

constexpr uint32_t kLanesPerBlock = 4;

constexpr int kSlotsInFlight = 4;

static_assert(kLanesPerBlock * kMaxCells / kCellsPerWord * sizeof(uint32_t) <= 48 * 1024);

template <typename T>
struct Rows {
    const T* data;
    int64_t stride;
};

__device__ __forceinline__ void see_span(uint32_t* seen, uint32_t first_cell, uint32_t length) {
    uint32_t word = first_cell / kCellsPerWord;
    uint32_t bit = first_cell % kCellsPerWord;

    while (length > 0) {
        const uint32_t taken = min(length, kCellsPerWord - bit);
        atomicOr(seen + word, (0xffffffffu >> (kCellsPerWord - taken)) << bit);
        length -= taken;
        ++word;
        bit = 0;
    }
}

__device__ __forceinline__ uint32_t reach_of(int32_t sight_radius, int width, int height) {
    const uint32_t magnitude = sight_radius < 0 ? 0u - static_cast<uint32_t>(sight_radius) : static_cast<uint32_t>(sight_radius);
    return min(magnitude, static_cast<uint32_t>(width + height));
}

__device__ __forceinline__ void see_disc(uint32_t* seen, int unit_cell, int32_t sight_radius, int width, int height) {
    const int x = unit_cell % width;
    const int y = unit_cell / width;
    const uint32_t reach = reach_of(sight_radius, width, height);
    const uint32_t squared_reach = reach * reach;
    const uint32_t rows = min(reach, static_cast<uint32_t>(max(y, height - 1 - y)));
    uint32_t half_width = reach;

    for (uint32_t dy = 0; dy <= rows; ++dy) {
        const uint32_t budget = squared_reach - dy * dy;

        while (half_width * half_width > budget) {
            --half_width;
        }

        const int left = max(x - static_cast<int>(half_width), 0);
        const uint32_t length = static_cast<uint32_t>(min(x + static_cast<int>(half_width), width - 1) - left + 1);

        if (y + static_cast<int>(dy) < height) {
            see_span(seen, static_cast<uint32_t>((y + static_cast<int>(dy)) * width + left), length);
        }

        if (dy != 0 && static_cast<int>(dy) <= y) {
            see_span(seen, static_cast<uint32_t>((y - static_cast<int>(dy)) * width + left), length);
        }
    }
}

template <typename Cell>
__device__ __forceinline__ void stamp(uint32_t* seen, uint32_t lane, Rows<int32_t> birth, Rows<int8_t> unit_type, Rows<Cell> cell, const int32_t* radius, int type_count, int first, int count, int width, int height) {
    const int cells = width * height;
    const int32_t* births = birth.data + lane * birth.stride;
    const int8_t* unit_types = unit_type.data + lane * unit_type.stride;
    const Cell* unit_cells = cell.data + lane * cell.stride;
    const int stride = static_cast<int>(blockDim.x);
    const int stop = first + count;

    for (int base = first + static_cast<int>(threadIdx.x); base < stop; base += kSlotsInFlight * stride) {
        bool seeing[kSlotsInFlight];
        int unit_cell[kSlotsInFlight];
        int32_t sight_radius[kSlotsInFlight];

#pragma unroll
        for (int k = 0; k < kSlotsInFlight; ++k) {
            const int slot = base + k * stride;
            seeing[k] = slot < stop && births[slot] != kAbsent;
        }

#pragma unroll
        for (int k = 0; k < kSlotsInFlight; ++k) {
            const int slot = base + k * stride;
            const int unit_type_index = seeing[k] ? static_cast<int>(unit_types[slot]) : -1;
            unit_cell[k] = seeing[k] ? static_cast<int>(unit_cells[slot]) : -1;
            seeing[k] = seeing[k] && unit_cell[k] >= 0 && unit_cell[k] < cells && unit_type_index >= 0 && unit_type_index < type_count;
            sight_radius[k] = seeing[k] ? radius[unit_type_index] : 0;
        }

#pragma unroll
        for (int k = 0; k < kSlotsInFlight; ++k) {
            if (seeing[k]) {
                see_disc(seen, unit_cell[k], sight_radius[k], width, height);
            }
        }
    }
}

template <bool kPacked, typename Cell>
__global__ void visible(Rows<int32_t> birth, Rows<int8_t> unit_type, Rows<Cell> cell, const int32_t* radius, int type_count, int first, int count, int width, int height, uint32_t lanes, void* visible_out) {
    extern __shared__ uint32_t fields[];
    const uint32_t lane = blockIdx.x * blockDim.y + threadIdx.y;

    if (lane >= lanes) {
        return;
    }

    const int cells = width * height;
    const int words = (cells + kCellsPerWord - 1) / kCellsPerWord;
    uint32_t* seen = fields + threadIdx.y * words;

    for (int word = static_cast<int>(threadIdx.x); word < words; word += static_cast<int>(blockDim.x)) {
        seen[word] = 0;
    }

    __syncwarp();
    stamp(seen, lane, birth, unit_type, cell, radius, type_count, first, count, width, height);
    __syncwarp();

    if constexpr (kPacked) {
        uint32_t* out = static_cast<uint32_t*>(visible_out) + static_cast<int64_t>(lane) * words;

        for (int word = static_cast<int>(threadIdx.x); word < words; word += static_cast<int>(blockDim.x)) {
            out[word] = seen[word];
        }
    } else if (cells % kFlagsPerStore == 0) {
        uint32_t* out = static_cast<uint32_t*>(visible_out) + static_cast<int64_t>(lane) * (cells / kFlagsPerStore);

        for (int store = static_cast<int>(threadIdx.x); store < cells / kFlagsPerStore; store += static_cast<int>(blockDim.x)) {
            const uint32_t bits = seen[store / kStoresPerWord] >> (store % kStoresPerWord * kFlagsPerStore) & 0xfu;
            out[store] = bits * 0x00204081u & 0x01010101u;
        }
    } else {
        bool* out = static_cast<bool*>(visible_out) + static_cast<int64_t>(lane) * cells;

        for (int cell_index = static_cast<int>(threadIdx.x); cell_index < cells; cell_index += static_cast<int>(blockDim.x)) {
            out[cell_index] = (seen[cell_index / kCellsPerWord] >> (cell_index % kCellsPerWord) & 1u) != 0;
        }
    }
}

template <typename T>
Rows<T> rows(const ffi::AnyBuffer& leaf, int64_t slots) {
    return Rows<T>{static_cast<const T*>(leaf.untyped_data()), nanorts::lanes(leaf) == 1 ? 0 : slots};
}

template <bool kPacked, typename Cell>
ffi::Error launch(cudaStream_t stream, const ffi::AnyBuffer& birth, const ffi::AnyBuffer& unit_type, const ffi::AnyBuffer& cell, const ffi::AnyBuffer& radius, ffi::Result<ffi::AnyBuffer>& out, int64_t lanes, int64_t slots, int64_t first, int64_t count, int width, int height) {
    const int64_t words = (int64_t{width} * height + kCellsPerWord - 1) / kCellsPerWord;
    const dim3 block(32, kLanesPerBlock);
    const unsigned blocks = static_cast<unsigned>((lanes + kLanesPerBlock - 1) / kLanesPerBlock);
    visible<kPacked, Cell><<<blocks, block, static_cast<size_t>(kLanesPerBlock * words * sizeof(uint32_t)), stream>>>(rows<int32_t>(birth, slots), rows<int8_t>(unit_type, slots), rows<Cell>(cell, slots), static_cast<const int32_t*>(radius.untyped_data()), static_cast<int>(radius.element_count()), static_cast<int>(first), static_cast<int>(count), width, height, static_cast<uint32_t>(lanes), out->untyped_data());
    return nanorts::launched();
}

template <bool kPacked>
ffi::Error Visible(cudaStream_t stream, ffi::AnyBuffer birth, ffi::AnyBuffer unit_type, ffi::AnyBuffer cell, ffi::AnyBuffer radius, ffi::Result<ffi::AnyBuffer> out, std::string_view build_id, int64_t first, int64_t count, int64_t width, int64_t height) {
    if (ffi::Error error = nanorts::check_build_id(build_id); error.failure()) {
        return error;
    }

    if (birth.element_type() != ffi::S32 || unit_type.element_type() != ffi::S8 || radius.element_type() != ffi::S32 || out->element_type() != (kPacked ? ffi::U32 : ffi::PRED)) {
        return ffi::Error::InvalidArgument(
            kPacked ? "nanorts_classic_visible_words takes int32 birth, int8 unit_type, int32 radius "
                      "and returns uint32"
                    : "nanorts_classic_visible_cells takes int32 birth, int8 unit_type, int32 radius "
                      "and returns bool");
    }

    const int64_t lanes = nanorts::lanes(*out);
    const int64_t cells = width * height;
    const int64_t cells_per_element = kPacked ? kCellsPerWord : 1;

    if (width <= 0 || height <= 0 || cells > kMaxCells || cells % cells_per_element != 0 || static_cast<int64_t>(out->element_count()) != lanes * (cells / cells_per_element)) {
        return ffi::Error::InvalidArgument(kPacked ? "the result is one word per 32 cells per lane, and 32 divides the cell count" : "the result is one [height, width] field per lane");
    }

    if (lanes == 0) {
        return ffi::Error::Success();
    }

    if (lanes > int64_t{UINT32_MAX} - kLanesPerBlock) {
        return ffi::Error::InvalidArgument("the lane count fits 32 bits");
    }

    const auto shared_or_per_lane = [lanes](const ffi::AnyBuffer& leaf) {
        const int64_t extent = nanorts::lanes(leaf);
        return extent == 1 || extent == lanes;
    };

    if (!shared_or_per_lane(birth) || !shared_or_per_lane(unit_type) || !shared_or_per_lane(cell) || nanorts::lanes(radius) != 1) {
        return ffi::Error::InvalidArgument(
            "each per-slot leaf holds one row per lane or one shared row, the radius "
            "table one shared row");
    }

    const auto slots_of = [](const ffi::AnyBuffer& leaf) { return static_cast<int64_t>(leaf.element_count()) / nanorts::lanes(leaf); };
    const int64_t slots = slots_of(birth);

    if (slots_of(unit_type) != slots || slots_of(cell) != slots || first < 0 || count < 0 || first + count > slots || radius.element_count() == 0) {
        return ffi::Error::InvalidArgument("the block lies inside every per-slot leaf");
    }

    const int w = static_cast<int>(width), h = static_cast<int>(height);

    switch (cell.element_type()) {
        case ffi::S8:
            return launch<kPacked, int8_t>(stream, birth, unit_type, cell, radius, out, lanes, slots, first, count, w, h);
        case ffi::S16:
            return launch<kPacked, int16_t>(stream, birth, unit_type, cell, radius, out, lanes, slots, first, count, w, h);
        case ffi::S32:
            return launch<kPacked, int32_t>(stream, birth, unit_type, cell, radius, out, lanes, slots, first, count, w, h);
        default:
            return ffi::Error::InvalidArgument("cell is int8, int16 or int32");
    }
}

const nanorts::Kernels nanorts_classic_visible_cells_kernels("nanorts_classic_visible_cells", {nanorts::kernel(visible<false, int8_t>), nanorts::kernel(visible<false, int16_t>), nanorts::kernel(visible<false, int32_t>)});

const nanorts::Kernels nanorts_classic_visible_words_kernels("nanorts_classic_visible_words", {nanorts::kernel(visible<true, int8_t>), nanorts::kernel(visible<true, int16_t>), nanorts::kernel(visible<true, int32_t>)});

}

NANORTS_HANDLER(nanorts_classic_visible_cells, Visible<false>,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Ret<ffi::AnyBuffer>()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("first")
                    .Attr<int64_t>("count")
                    .Attr<int64_t>("width")
                    .Attr<int64_t>("height"));

NANORTS_HANDLER(nanorts_classic_visible_words, Visible<true>,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Arg<ffi::AnyBuffer>()
                    .Ret<ffi::AnyBuffer>()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("first")
                    .Attr<int64_t>("count")
                    .Attr<int64_t>("width")
                    .Attr<int64_t>("height"));
