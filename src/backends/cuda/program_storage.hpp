#ifndef CUDA_PROGRAM_STORAGE_HPP
#define CUDA_PROGRAM_STORAGE_HPP

#include "compiler/program_plan.hpp"
#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cuda_detail {
struct ProgramStoragePlan {
  std::vector<size_t> value_slots;
  std::vector<size_t> slot_bytes;
  // Only the final occupant of a slot can be downloaded after a run. Inputs,
  // requested results and both sides of every state swap are always retained.
  std::vector<bool> readable;
};

// The caller validates the completed program and state swaps before planning
// storage. Closed lifetimes include the producing stage and every consuming
// stage: a stage output can never alias one of that stage's input buffers.
inline ProgramStoragePlan plan_program_storage(
    const program_detail::ProgramPlan &program,
    std::span<const std::pair<program_detail::ValueId,
                              program_detail::ValueId>> swaps = {}) {
  using program_detail::ValueId;
  ProgramStoragePlan result;
  const size_t count = program.values.size();
  result.value_slots.resize(count);
  result.readable.resize(count, true);
  std::vector<size_t> bytes(count), last_read(count);
  std::vector<bool> retained(count);
  for (ValueId id = 0; id < count; ++id) {
    const auto elements = static_cast<size_t>(checked_numel(program.values[id].shape));
    if (elements > std::numeric_limits<size_t>::max() / sizeof(float))
      throw std::invalid_argument("cuda program: value size overflows");
    bytes[id] = elements * sizeof(float);
    retained[id] = bool(program.values[id].input);
  }
  for (ValueId id : program.results) retained[id] = true;
  for (auto [before, after] : swaps) retained[before] = retained[after] = true;
  for (size_t index = 0; index < program.stages.size(); ++index) {
    const auto &stage = program.stages[index];
    for (const auto &binding : stage.kernel.bindings)
      if (binding.role != BufferRole::Scratch)
        last_read[stage.binding_values[binding.argument_index]] = index;
  }

  std::vector<ValueId> occupants;
  auto allocate = [&](ValueId id) {
    const size_t slot = result.slot_bytes.size();
    result.slot_bytes.push_back(bytes[id]);
    occupants.push_back(id);
    result.value_slots[id] = slot;
    return slot;
  };
  for (ValueId id = 0; id < count; ++id)
    if (retained[id]) allocate(id);

  // Expire slots in consumer order, then prefer the smallest available slot
  // that fits. If none fits, grow the largest free slot. Graph capture uses
  // the final capacities, so both replay parities keep stable addresses.
  using Expiration = std::pair<size_t, size_t>;
  std::priority_queue<Expiration, std::vector<Expiration>,
                      std::greater<Expiration>> active;
  std::multimap<size_t, size_t> free;
  for (size_t index = 0; index < program.stages.size(); ++index) {
    while (!active.empty() && active.top().first < index) {
      const auto slot = active.top().second;
      active.pop();
      free.emplace(result.slot_bytes[slot], slot);
    }
    const auto &stage = program.stages[index];
    for (const auto &binding : stage.kernel.bindings) {
      if (binding.role != BufferRole::Output) continue;
      const ValueId id = stage.binding_values[binding.argument_index];
      if (retained[id]) continue;
      size_t slot;
      if (free.empty()) {
        slot = allocate(id);
      } else {
        auto available = free.lower_bound(bytes[id]);
        if (available == free.end()) --available;
        slot = available->second;
        free.erase(available);
        result.readable[occupants[slot]] = false;
        occupants[slot] = id;
        result.value_slots[id] = slot;
        result.slot_bytes[slot] = std::max(result.slot_bytes[slot], bytes[id]);
      }
      active.emplace(last_read[id], slot);
    }
  }
  size_t total = 0;
  for (size_t capacity : result.slot_bytes) {
    if (capacity > std::numeric_limits<size_t>::max() - total)
      throw std::invalid_argument("cuda program: storage size overflows");
    total += capacity;
  }
  return result;
}
} // namespace cuda_detail

#endif
