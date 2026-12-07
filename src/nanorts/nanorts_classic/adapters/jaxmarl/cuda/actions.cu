#include <cstdint>
#include <string>
#include <string_view>

#include "../../../core/cuda/step.cuh"
#include "nanorts_ffi.cuh"

namespace {

namespace ffi = xla::ffi;
using namespace nanorts::classic::core;
using namespace nanorts::classic::core::cycle;

constexpr int kFactors = 7;

constexpr int kKindFactor = 0;

constexpr int kMoveDirectionFactor = 1;

constexpr int kHarvestDirectionFactor = 2;

constexpr int kReturnDirectionFactor = 3;

constexpr int kProduceDirectionFactor = 4;

static_assert(kMoveDirectionFactor == kKindMove && kHarvestDirectionFactor == kKindHarvest && kReturnDirectionFactor == kKindReturn && kProduceDirectionFactor == kKindProduce);

constexpr int kProducedTypeFactor = 5;

constexpr int kAttackOffsetFactor = 6;

constexpr int64_t kAttackOffsets = 256;

constexpr int32_t kNoneDuration = 1;

struct ActionCommands {
    const uint8_t* first;
    const uint8_t* second;
    const int32_t* attack_steps;

    __device__ const uint8_t* row(const Extents& size, int32_t local) const {
        return local < size.capacity ? first + kFactors * local : second + kFactors * (local - size.capacity);
    }

    template <typename Slot, typename Cell>
    __device__ int32_t listed_kind(const LaneState<Slot, Cell>& state, const Extents& size, int32_t local, bool live) const {
        return live && state.pending_kind[size.neutral + local] == kKindAbsent ? static_cast<int32_t>(row(size, local)[kKindFactor]) : kKindAbsent;
    }

    __device__ int32_t requested(int32_t, bool) const {
        return kAbsent;
    }

    template <typename Slot, typename Cell>
    __device__ Command at(const LaneState<Slot, Cell>& state, const Extents& size, int32_t local) const {
        const uint8_t* factors = row(size, local);
        const int32_t kind = factors[kKindFactor];
        const bool directed = kind >= kMoveDirectionFactor && kind <= kProduceDirectionFactor;
        return Command{
            kind,
            directed ? static_cast<int32_t>(factors[kind]) : kAbsent,
            kind == kKindNone ? kNoneDuration : 0,
            kind == kKindAttack ? attack_target(state, size, local, factors[kAttackOffsetFactor]) : kAbsent,
            kind == kKindProduce ? static_cast<int32_t>(factors[kProducedTypeFactor]) : kAbsent,
        };
    }

    template <typename Slot, typename Cell>
    __device__ int32_t attack_target(const LaneState<Slot, Cell>& state, const Extents& size, int32_t local, int32_t offset) const {
        const int32_t cell = static_cast<int32_t>(state.cell[size.neutral + local]);
        const int32_t x = floor_mod(cell, size.width) + attack_steps[2 * offset];
        const int32_t y = floor_div(cell, size.width) + attack_steps[2 * offset + 1];
        return x >= 0 && x < size.width && y >= 0 && y < size.height ? y * size.width + x : kAbsent;
    }
};

}

namespace nanorts::classic::core::cycle {

template <>
struct CommandOperands<ActionCommands> {
    static constexpr const char* kTarget = "nanorts_classic_jaxmarl_step";
    static constexpr int kOperands = kPlayers + 1;
    static constexpr int kMinBlocks = 4;

    template <typename Rows>
    static __device__ __forceinline__ ActionCommands of(const Rows& rows) {
        return ActionCommands{rows.template operand<const uint8_t>(kInCommands), rows.template operand<const uint8_t>(kInCommands + 1), rows.template operand<const int32_t>(kInCommands + kPlayers)};
    }

    static ffi::ErrorOr<int64_t> bind(const ffi::AnyBuffer* operands, int64_t environments, Lanes* lanes, std::string_view target) {
        auto actions = operands[0].dimensions();
        auto second = operands[1].dimensions();

        if (actions.size() != 3 || actions[2] != kFactors || second.size() != 3 || second[1] != actions[1] || second[2] != kFactors) {
            return ffi::Error::InvalidArgument(std::string(target) + " takes each agent's `actions[L, C, 7]`");
        }

        const char* names[kPlayers] = {"the first agent's actions", "the second agent's actions"};

        for (int player = 0; player < kPlayers; ++player) {
            auto read = lanes_of(operands[player], environments, actions[1] * kFactors, ffi::DataType::U8, names[player], target);

            if (read.has_error()) {
                return read.error();
            }

            lanes[player] = *read;
        }

        auto steps = lanes_of(operands[kPlayers], environments, 2 * kAttackOffsets, ffi::DataType::S32, "attack_steps", target);

        if (steps.has_error()) {
            return steps.error();
        }

        lanes[kPlayers] = *steps;
        return actions[1];
    }
};

}

namespace {

const nanorts::Kernels nanorts_classic_jaxmarl_step_kernels("nanorts_classic_jaxmarl_step", step_instances<ActionCommands>());

}

NANORTS_HANDLER(nanorts_classic_jaxmarl_step, StepWith<ActionCommands>,
                ffi::Ffi::Bind()
                    .Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .RemainingArgs()
                    .RemainingRets()
                    .Attr<std::string_view>("build_id")
                    .Attr<int64_t>("strategy"));
