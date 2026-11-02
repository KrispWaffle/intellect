#ifndef SCRATCH_PLAN_HPP
#define SCRATCH_PLAN_HPP

#include "compiler/kernel.hpp"
#include <optional>
#include <span>
#include <vector>

namespace cuda_detail {
struct ScratchAccess {
  size_t destination_buffer;
  size_t output_numel;
  std::vector<size_t> read_buffers;
};
struct ScratchAllocationPlan {
  std::vector<size_t> slot_bytes;
  std::vector<std::optional<size_t>> binding_slots;
};
using ScratchAccesses = std::optional<std::span<const ScratchAccess>>;

ScratchAllocationPlan plan_scratch(std::span<const BufferBinding>,
                                   ScratchAccesses);
void validate_scratch_plan(std::span<const BufferBinding>, ScratchAccesses,
                           const ScratchAllocationPlan &);
}

#endif
