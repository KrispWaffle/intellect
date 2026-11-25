#include "runtime/program_storage.hpp"
#include "frontend/autograd.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <set>

namespace {
using namespace program_detail;
using Swaps = std::vector<std::pair<ValueId, ValueId>>;

size_t total_bytes(const ProgramStoragePlan &storage) {
  return std::accumulate(storage.slot_bytes.begin(), storage.slot_bytes.end(), size_t{0});
}

void valid_storage(const ProgramPlan &program,
                   const ProgramStoragePlan &storage,
                   const Swaps &swaps = {}) {
  check(storage.value_slots.size() == program.values.size(), "every value has a slot");
  check(storage.readable.size() == program.values.size(), "every value has readback metadata");
  std::set<ValueId> retained(program.results.begin(), program.results.end());
  for (ValueId id = 0; id < program.values.size(); ++id)
    if (program.values[id].input) retained.insert(id);
  for (auto [before, after] : swaps) {
    retained.insert(before);
    retained.insert(after);
  }
  std::vector<size_t> first(program.values.size()), last(program.values.size());
  for (size_t stage_index = 0; stage_index < program.stages.size(); ++stage_index) {
    const auto &stage = program.stages[stage_index];
    for (const auto &binding : stage.kernel.bindings) {
      if (binding.role == BufferRole::Scratch) continue;
      const ValueId id = stage.binding_values[binding.argument_index];
      if (binding.role == BufferRole::Output) first[id] = stage_index;
      last[id] = stage_index;
    }
  }
  for (ValueId id : retained) {
    first[id] = 0;
    last[id] = program.stages.size();
    check(storage.readable[id], "externally visible and state values survive readback");
  }
  const auto shares = states_updated_in_place(program, swaps);
  std::set<size_t> used;
  for (ValueId id = 0; id < program.values.size(); ++id) {
    const auto slot = storage.value_slots[id];
    check(slot < storage.slot_bytes.size(), "slot exists");
    used.insert(slot);
    check(storage.slot_bytes[slot] >=
              static_cast<size_t>(checked_numel(program.values[id].shape)) * sizeof(float),
          "slot fits its value");
    bool final_occupant = true;
    for (ValueId other = 0; other < program.values.size(); ++other) {
      if (id == other || slot != storage.value_slots[other]) continue;
      if (shares[id] == other || shares[other] == id) continue;
      check(last[id] < first[other] || last[other] < first[id],
            "shared slot has disjoint closed lifetimes");
      if (first[other] > first[id]) final_occupant = false;
    }
    check(storage.readable[id] == final_occupant, "readback rejects overwritten values");
  }
  check(used.size() == storage.slot_bytes.size(), "no unused allocations");
}

void long_chain() {
  auto input = zeros({4, 4});
  auto value = input;
  for (int i = 0; i < 16; ++i) value = matmul(value, value);
  const auto program = plan_program({value});
  check(program.stages.size() >= 16, "chain has many materialized stages");
  const auto storage = plan_program_storage(program);
  valid_storage(program, storage);
  check(storage.slot_bytes.size() <= 4, "chain needs input, output and at most two temporary slots");
  check(total_bytes(storage) <= 4 * 16 * sizeof(float), "chain storage is bounded by live values");
  check(std::count(storage.readable.begin(), storage.readable.end(), false) >= 12,
        "expired chain intermediates no longer retain readback storage");

  ValueId before = no_value, after = no_value;
  for (ValueId id = 0; id < program.values.size(); ++id) {
    if (program.values[id].input == input) before = id;
    if (after == no_value && !program.values[id].input && program.values[id].shape == input->shape)
      after = id;
  }
  check(before != no_value && after != no_value, "state values found");
  const Swaps swaps{{before, after}};
  const auto state_storage = plan_program_storage(program, swaps);
  valid_storage(program, state_storage, swaps);
  check(state_storage.value_slots[before] != state_storage.value_slots[after],
        "state publication keeps distinct current and candidate buffers");
  check(state_storage.slot_bytes.size() <= 5, "state pinning adds one persistent slot");
}

void branches_and_sizes() {
  auto x = zeros({4, 8});
  auto shared = exp(x);
  auto a = sum(shared, {1});
  auto b = sum(transpose(shared), {1});
  auto c = exp(a);
  auto d = exp(b);
  const auto program = plan_program({sum(c), sum(d), shared, sum(c), x});
  const auto storage = plan_program_storage(program);
  valid_storage(program, storage);
  check(program.results[0] == program.results[3], "duplicate roots retain one value");
  check(storage.value_slots[program.results[0]] == storage.value_slots[program.results[3]],
        "duplicate result uses the same slot");
  check(storage.readable[program.results[2]], "shared requested intermediate stays available");
}

void rejects_live_slot_reuse() {
  auto x = zeros({8, 16}), w1 = zeros({16, 32}), w2 = zeros({32, 4});
  auto loss = mean(pow(matmul(relu(matmul(x, w1)), w2), tensor(2.0f)));
  const auto grads = gradients(loss, {w1, w2});
  const auto program = plan_program({loss, w1 - grads[0], w2 - grads[1]});
  auto storage = plan_program_storage(program);
  valid_storage(program, storage);
  check(storage.slot_bytes.size() < program.values.size(), "a training step reuses slots");

  ValueId read = no_value, written = no_value;
  for (const auto &stage : program.stages) {
    ValueId input = no_value, output = no_value;
    for (const auto &binding : stage.kernel.bindings) {
      const ValueId id = stage.binding_values[binding.argument_index];
      if (binding.role == BufferRole::Input && !program.values[id].input) input = id;
      if (binding.role == BufferRole::Output) output = id;
    }
    if (input != no_value && output != no_value) {
      read = input;
      written = output;
      break;
    }
  }
  check(read != no_value, "a stage reads a produced value");
  storage.value_slots[written] = storage.value_slots[read];
  check(rejects<std::runtime_error>([&] { valid_storage(program, storage); },
                                    "a slot reused while its value is live") ==
            "shared slot has disjoint closed lifetimes",
        "the checker names the overlapping lifetimes");
}

void in_place_state() {
  auto cache = zeros({64, 8}), at = zeros({1}), row = zeros({1, 8});
  auto next = scatter(cache, at, row);
  auto program = plan_program({next + next, next});
  ValueId state = no_value;
  for (ValueId id = 0; id < program.values.size(); ++id)
    if (program.values[id].input == cache) state = id;
  const ValueId written = program.results[1];
  program.results.resize(1);
  const Swaps swaps{{state, written}};
  const auto copying = plan_program_storage(program, swaps);
  valid_storage(program, copying, swaps);
  check(copying.value_slots[state] != copying.value_slots[written], "a copying scatter keeps two buffers");
  scatter_states_in_place(program, swaps);
  const auto storage = plan_program_storage(program, swaps);
  valid_storage(program, storage, swaps);
  check(storage.value_slots[state] == storage.value_slots[written], "the state and its new value share one slot");
  check(storage.slot_bytes.size() + 1 == copying.slot_bytes.size() &&
            total_bytes(storage) + 64 * 8 * sizeof(float) == total_bytes(copying),
        "in place, the program holds one table less");
  rejects<std::invalid_argument>([&] { plan_program_storage(program); }, "an in-place stage without swaps");
  rejects<std::invalid_argument>([&] { plan_program_storage(program, Swaps{{state, program.results[0]}}); },
                                 "an in-place stage whose state swaps with another value");
}

void empty_values() {
  auto x = zeros({0, 4});
  auto value = exp(transpose(x));
  const auto program = plan_program({value, sum(value), x});
  const auto storage = plan_program_storage(program);
  valid_storage(program, storage);
  check(total_bytes(storage) == sizeof(float), "empty values allocate no device bytes");
  const auto none = plan_program_storage(plan_program({}));
  check(none.value_slots.empty() && none.slot_bytes.empty() && none.readable.empty(),
        "empty program needs no storage");
}
}

int main() {
  try {
    long_chain();
    branches_and_sizes();
    rejects_live_slot_reuse();
    in_place_state();
    empty_values();
    std::cout << "Program storage: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Program storage failure: " << error.what() << '\n';
    return 1;
  }
}
