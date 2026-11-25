#ifndef INTELLECT_PROGRAM_STORAGE_HPP
#define INTELLECT_PROGRAM_STORAGE_HPP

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

namespace program_detail {
struct ProgramStoragePlan {
  std::vector<size_t> value_slots;
  std::vector<size_t> slot_bytes;
  std::vector<bool> readable;
};

// The output value of the stage's kernel.
inline ValueId stage_output(const ProgramStage &stage) {
  return stage.binding_values[stage.kernel.bindings.back().argument_index];
}

// For the output of each in-place stage, the state whose storage holds it;
// no_value for every other value. Throws unless the two are a swap pair: a
// run then replaces the state with the value that already has its storage.
inline std::vector<ValueId> states_updated_in_place(const ProgramPlan &program,
                                                    std::span<const std::pair<ValueId, ValueId>> swaps) {
  std::vector<ValueId> states(program.values.size(), no_value);
  for (const auto &stage : program.stages) {
    if (stage.updates == no_value) continue;
    const ValueId output = stage_output(stage);
    if (std::find(swaps.begin(), swaps.end(), std::pair(stage.updates, output)) == swaps.end())
      throw std::invalid_argument("program: an in-place stage needs the state swap of its values");
    states[output] = stage.updates;
  }
  return states;
}

inline ProgramStoragePlan plan_program_storage(
    const ProgramPlan &program,
    std::span<const std::pair<ValueId, ValueId>> swaps = {}) {
  ProgramStoragePlan result;
  const size_t count = program.values.size();
  result.value_slots.resize(count);
  result.readable.resize(count, true);
  std::vector<size_t> bytes(count), last_read(count);
  std::vector<bool> retained(count);
  for (ValueId id = 0; id < count; ++id) {
    bytes[id] = value_bytes(program.values[id]);
    retained[id] = bool(program.values[id].input);
  }
  for (ValueId id : program.results) retained[id] = true;
  for (auto [before, after] : swaps) retained[before] = retained[after] = true;
  const auto shares = states_updated_in_place(program, swaps);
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
    if (retained[id] && shares[id] == no_value) allocate(id);
  // An in-place stage's output lives in the slot of the state it updates.
  for (ValueId id = 0; id < count; ++id)
    if (shares[id] != no_value) result.value_slots[id] = result.value_slots[shares[id]];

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
      throw std::invalid_argument("program: storage size overflows");
    total += capacity;
  }
  return result;
}
}

#endif
