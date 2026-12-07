#pragma once

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "nanorts_ffi.cuh"

namespace nanorts::classic::whole_act {

namespace ffi = xla::ffi;

constexpr int kPlayers = 2;
constexpr int kCommandFields = 6;
constexpr int kWarp = 32;
constexpr int kMinThreads = 64;
constexpr int kMaxThreads = 256;
constexpr int kBigMaxThreads = 1024;
constexpr int64_t kSharedLimit = 49152;
constexpr int64_t kSharedOptInLimit = 232448;
constexpr int kMaxDevices = 64;

template <typename T>
struct Lanes {
    const T* data;
    int64_t stride;

    __device__ const T* at(int64_t lane) const {
        return data + lane * stride;
    }
};

template <typename Slot, typename Cell>
struct StateRows {
    Lanes<int32_t> birth;
    Lanes<int8_t> unit_type;
    Lanes<int8_t> owner;
    Lanes<Cell> cell;
    Lanes<int32_t> carried;
    Lanes<int8_t> pending_kind;
    Lanes<int8_t> pending_direction;
    Lanes<int8_t> pending_produced_type;
    Lanes<Slot> entity_at;
    Lanes<int32_t> resources;
    Lanes<bool> terrain;
};

constexpr int kStateOperands = 11;
constexpr int kCellOperand = 3;
constexpr int kBoardOperand = 8;

struct Extents {
    int32_t width;
    int32_t height;
    int32_t cells;
    int32_t entities;
    int32_t neutral;
    int32_t capacity;
    int32_t types;
};

inline int threads_for(int64_t capacity) {
    const int64_t rounded = (capacity + kWarp - 1) / kWarp * kWarp;
    return rounded < kMinThreads ? kMinThreads : static_cast<int>(rounded);
}

template <int Bound>
using ThreadBound = std::integral_constant<int, Bound>;

template <int Big>
constexpr ThreadBound<Big> big_bound() {
    static_assert(Big > kMaxThreads && Big <= kBigMaxThreads && Big % kWarp == 0, "a second whole-act instance is bound past 256 threads, at most 1,024, in whole warps");
    return {};
}

template <int Big, typename Launch>
ffi::Error with_instance(ffi::DataType slot, ffi::DataType cell, int64_t capacity, Launch launch) {
    using ffi::DataType;
    const auto with_index_types = [&](auto bound) {
        if (slot == DataType::S16 && cell == DataType::S16) {
            return launch(int16_t{}, int16_t{}, bound);
        }

        if (slot == DataType::S16) {
            return launch(int16_t{}, int32_t{}, bound);
        }

        if (cell == DataType::S16) {
            return launch(int32_t{}, int16_t{}, bound);
        }

        return launch(int32_t{}, int32_t{}, bound);
    };

    if (threads_for(capacity) > kMaxThreads) {
        return with_index_types(big_bound<Big>());
    }

    return with_index_types(ThreadBound<kMaxThreads>{});
}

template <int Big, typename Instance>
std::vector<const void*> instances(Instance instance) {
    const ThreadBound<kMaxThreads> first{};
    const ThreadBound<Big> second = big_bound<Big>();
    return {instance(int16_t{}, int16_t{}, first), instance(int16_t{}, int32_t{}, first), instance(int32_t{}, int16_t{}, first), instance(int32_t{}, int32_t{}, first), instance(int16_t{}, int16_t{}, second), instance(int16_t{}, int32_t{}, second), instance(int32_t{}, int16_t{}, second), instance(int32_t{}, int32_t{}, second)};
}

inline bool index_type(ffi::DataType type) {
    return type == ffi::DataType::S16 || type == ffi::DataType::S32;
}

class Operands {
  public:
    Operands(std::string_view target, ffi::RemainingArgs args, int64_t lanes, int64_t first = 0) : target_(target), args_(args), lanes_(lanes), first_(first) {}

    template <typename T>
    ffi::Error next(int64_t elements, Lanes<T>& into) {
        const int64_t index = taken_++;
        auto buffer = args_.get<ffi::AnyBuffer>(first_ + index);

        if (!buffer.has_value()) {
            return buffer.error();
        }

        const int64_t extent = nanorts::lanes(*buffer);

        if ((extent != 1 && extent != lanes_) || ffi::ByteWidth(buffer->element_type()) != sizeof(T) || static_cast<int64_t>(buffer->size_bytes()) != extent * elements * static_cast<int64_t>(sizeof(T))) {
            return refused("operand " + std::to_string(index) + " is not one row per lane or one shared row");
        }

        into = Lanes<T>{static_cast<const T*>(buffer->untyped_data()), extent == 1 ? 0 : elements};
        return ffi::Error::Success();
    }

    ffi::ErrorOr<ffi::AnyBuffer> at(int64_t index) const {
        return args_.get<ffi::AnyBuffer>(first_ + index);
    }

    int64_t count() const {
        return static_cast<int64_t>(args_.size()) - first_;
    }

    ffi::Error refused(const std::string& why) const {
        return ffi::Error::InvalidArgument(std::string(target_) + ": " + why);
    }

  private:
    std::string_view target_;
    ffi::RemainingArgs args_;
    int64_t lanes_;
    int64_t first_;
    int64_t taken_ = 0;
};

class SharedOptIn {
  public:
    ffi::Error allow(const Operands& operands, const void* kernel, int64_t shared) {
        if (shared <= kSharedLimit) {
            return ffi::Error::Success();
        }

        int device = 0;
        const cudaError_t error = cudaGetDevice(&device);

        if (error != cudaSuccess) {
            return ffi::Error::Internal(cudaGetErrorString(error));
        }

        if (device < 0 || device >= kMaxDevices) {
            return operands.refused("device " + std::to_string(device) + " is past the first " + std::to_string(kMaxDevices));
        }

        std::call_once(once_[device], [&] { granted_[device] = grant(kernel, device); });

        if (shared > granted_[device]) {
            return operands.refused("a lane needs " + std::to_string(shared) + " B of shared memory, and device " + std::to_string(device) + " grants a block " + std::to_string(granted_[device]) + " B");
        }

        return ffi::Error::Success();
    }

  private:
    static int64_t grant(const void* kernel, int device) {
        int opt_in = 0;

        if (cudaDeviceGetAttribute(&opt_in, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
            cudaGetLastError();
            return kSharedLimit;
        }

        const int64_t limit = std::min<int64_t>(opt_in, kSharedOptInLimit);

        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(limit)) != cudaSuccess) {
            cudaGetLastError();
            return kSharedLimit;
        }

        return limit;
    }

    std::once_flag once_[kMaxDevices];
    int64_t granted_[kMaxDevices] = {};
};

inline ffi::Error read_state(const Operands& operands, Extents& size, ffi::DataType& slot, ffi::DataType& cell) {
    using ffi::DataType;
    constexpr DataType kIndex = DataType::INVALID;
    const DataType expected[kStateOperands] = {
        DataType::S32,
        DataType::S8,
        DataType::S8,
        kIndex,
        DataType::S32,
        DataType::S8,
        DataType::S8,
        DataType::S8,
        kIndex,
        DataType::S32,
        DataType::PRED
    };

    if (operands.count() < kStateOperands) {
        return operands.refused("the State leaves are missing");
    }

    for (int k = 0; k < kStateOperands; ++k) {
        auto buffer = operands.at(k);

        if (!buffer.has_value()) {
            return buffer.error();
        }

        const DataType type = buffer->element_type();

        if (expected[k] == kIndex ? !index_type(type) : type != expected[k]) {
            return operands.refused("State leaf " + std::to_string(k) + " has another dtype");
        }
    }

    const auto entities = operands.at(0)->dimensions();
    const auto field = operands.at(kBoardOperand)->dimensions();

    if (entities.size() != 2 || field.size() != 3) {
        return operands.refused("`birth` is `[lanes, E]` and `entity_at` `[lanes, H, W]`");
    }

    size.entities = static_cast<int32_t>(entities[1]);
    size.height = static_cast<int32_t>(field[1]);
    size.width = static_cast<int32_t>(field[2]);
    size.cells = size.height * size.width;
    slot = operands.at(kBoardOperand)->element_type();
    cell = operands.at(kCellOperand)->element_type();
    return ffi::Error::Success();
}

template <typename Slot, typename Cell>
ffi::Error bind_state(Operands& operands, const Extents& size, StateRows<Slot, Cell>& rows) {
    const int64_t entities = size.entities;

    if (auto e = operands.next(entities, rows.birth); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.unit_type); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.owner); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.cell); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.carried); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.pending_kind); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.pending_direction); e.failure()) {
        return e;
    }

    if (auto e = operands.next(entities, rows.pending_produced_type); e.failure()) {
        return e;
    }

    if (auto e = operands.next(int64_t{size.cells}, rows.entity_at); e.failure()) {
        return e;
    }

    if (auto e = operands.next(int64_t{kPlayers}, rows.resources); e.failure()) {
        return e;
    }

    return operands.next(int64_t{size.cells}, rows.terrain);
}

template <typename T>
ffi::Error carry_result(const Operands& operands, ffi::RemainingRets results, int64_t result, int64_t operand, int64_t lanes, int64_t elements, T*& into) {
    auto out = results.get<ffi::AnyBuffer>(result);

    if (!out.has_value()) {
        return out.error();
    }

    auto given = operands.at(operand);

    if (!given.has_value()) {
        return given.error();
    }

    ffi::AnyBuffer buffer = **out;

    if (buffer.element_type() != given->element_type() || ffi::ByteWidth(buffer.element_type()) != sizeof(T) || nanorts::lanes(*given) != lanes || static_cast<int64_t>(buffer.size_bytes()) != lanes * elements * static_cast<int64_t>(sizeof(T))) {
        return operands.refused("carry result " + std::to_string(result) + " is not its operand's row on every lane");
    }

    into = static_cast<T*>(buffer.untyped_data());
    return ffi::Error::Success();
}

}
