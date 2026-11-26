#ifndef INTELLECT_TESTS_STATE_SCATTER_CASES_HPP
#define INTELLECT_TESTS_STATE_SCATTER_CASES_HPP

#include "intellect.hpp"
#include "runtime/program.hpp"
#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

// Resident states whose new value is a scatter, for every backend that runs a
// jit() function as a program. Each case runs one step twice on the same
// devices: as a resident function, which may update a state's buffer in
// place, and as a function that writes its states back on the host, whose
// scatter always copies its table. Both must give the same bits. `takes` says
// whether the resident function's options make its programs update states in
// place; where they do not, every scatter into a state must copy.
namespace state_scatter {
using T = std::shared_ptr<Tensor>;
using Step = std::function<TensorList(const TensorList &states, const TensorList &in)>;

struct State {
  std::vector<int> shape;
  std::vector<float> values;
};

// What a step's programs must hold: the scatter stages that update a state in
// place, and the scatter stages that bind a state as an input, which copy it.
struct Stages {
  size_t in_place = 0, copying = 0;
  bool operator==(const Stages &) const = default;
};

inline std::vector<float> ramp(const std::vector<int> &shape, float first, float step) {
  std::vector<float> values(static_cast<size_t>(checked_numel(shape)));
  for (size_t i = 0; i < values.size(); ++i) values[i] = first + step * static_cast<float>(i);
  return values;
}

inline std::vector<float> host_values(const T &t) {
  const auto v = std::as_const(*t).values();
  return {v.begin(), v.end()};
}

// Counted from each scatter stage's kernel: the buffers it binds, and whether
// its program gives it a state's storage.
inline Stages scatter_stages(const CompiledFunction &f, const std::vector<std::vector<int>> &shapes,
                             const TensorList &states) {
  std::vector<const program_detail::ProgramPlan *> plans = FunctionAccess::parts(f, shapes);
  if (const auto *own = FunctionAccess::plan(f, shapes)) plans.push_back(own);
  Stages found;
  for (const auto *plan : plans)
    for (const auto &stage : plan->stages) {
      const auto &planned = stage.kernel.plan.stages;
      if (std::none_of(planned.begin(), planned.end(), [](const StagePlan &s) {
            return s.compute && (s.compute->op == Op::SCATTER || s.compute->op == Op::SCATTER_ADD);
          }))
        continue;
      const bool binds_state =
          std::any_of(stage.kernel.bindings.begin(), stage.kernel.bindings.end(), [&](const BufferBinding &b) {
            return b.role == BufferRole::Input && std::find(states.begin(), states.end(), b.input) != states.end();
          });
      const bool updates = stage.updates != program_detail::no_value;
      check(!(updates && binds_state), "an in-place stage binds no state");
      found.in_place += updates;
      found.copying += binds_state;
    }
  return found;
}

struct Case {
  std::string name;
  std::vector<State> states;
  Step step;
  std::vector<TensorList> calls;
  Stages expected;
  // The step returns a state unchanged, as an output or as another state's
  // new value. With the states placed on another device, the function's own
  // program would read a state that another program updates, which a
  // resident function refuses.
  bool returns_a_state = false;
};

inline void run(const Case &c, const FunctionOptions &base, bool takes, std::optional<Device> placed = {}) {
  auto make = [&] {
    TensorList states;
    for (const State &s : c.states) {
      states.push_back(tensor(s.shape, s.values));
      if (placed) place(states.back(), *placed);
    }
    return states;
  };
  auto build = [&](const TensorList &states, bool resident) {
    FunctionOptions options = base;
    options.write_back = states;
    options.resident = resident;
    if (!resident) options.in_place_states.reset();
    return jit([states, step = c.step](const TensorList &in) { return step(states, in); }, options);
  };
  const TensorList kept = make(), copied = make();
  auto in_place = build(kept, true), copy = build(copied, false);
  auto same_call = [&](const TensorList &in, const std::string &what) {
    const auto got = in_place(in), want = copy(in);
    check(got.size() == want.size(), what + ": outputs");
    for (size_t i = 0; i < got.size(); ++i)
      equal_bits(host_values(got[i]), host_values(want[i]), what + ": output " + std::to_string(i));
    in_place.download_state();
    for (size_t j = 0; j < kept.size(); ++j)
      equal_bits(host_values(kept[j]), host_values(copied[j]), what + ": state " + std::to_string(j));
  };
  for (size_t call = 0; call < c.calls.size(); ++call)
    same_call(c.calls[call], c.name + ", call " + std::to_string(call));
  for (const TensorList *states : {&kept, &copied})
    for (const T &state : *states) {
      const auto fresh = ramp(state->shape, -3.0f, 0.75f);
      std::copy(fresh.begin(), fresh.end(), state->values().begin());
    }
  in_place.upload_state();
  same_call(c.calls.at(0), c.name + ", after upload_state()");

  std::vector<std::vector<int>> shapes;
  for (const T &input : c.calls.at(0)) shapes.push_back(input->shape);
  const Stages found = scatter_stages(in_place, shapes, kept),
               expected = takes ? c.expected : Stages{0, c.expected.in_place + c.expected.copying};
  check(found == expected, c.name + ": " + std::to_string(found.in_place) + " scatter stages update a state in place and " +
                               std::to_string(found.copying) + " copy one, expected " +
                               std::to_string(expected.in_place) + " and " + std::to_string(expected.copying));
  check(scatter_stages(copy, shapes, copied).in_place == 0, c.name + ": a state on the host is never updated in place");
}

inline T ids(std::vector<float> values) {
  const int count = static_cast<int>(values.size());
  return tensor({count}, std::move(values));
}

inline T rows(const std::vector<int> &shape, float first) { return tensor(shape, ramp(shape, first, 0.5f)); }

// The step most cases share: one state, scattered into along `axis`, and an
// output that reads the new value.
inline Step writes(int axis, bool add) {
  return [axis, add](const TensorList &s, const TensorList &in) -> TensorList {
    auto next = add ? scatter_add(s[0], in[0], in[1], axis) : scatter(s[0], in[0], in[1], axis);
    return {next + next, next};
  };
}

inline std::vector<Case> cases() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<Case> all;
  all.push_back({"one row along the first axis",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 writes(0, false),
                 {{ids({2}), rows({1, 4}, -1)}, {ids({5}), rows({1, 4}, 20)}, {ids({0}), rows({1, 4}, 40)}},
                 {1, 0}});
  all.push_back({"a decode step's keys and values along the second axis",
                 {{{3, 8, 4}, ramp({3, 8, 4}, 0, 1)}, {{3, 8, 4}, ramp({3, 8, 4}, 100, -1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto keys = scatter(s[0], in[0], in[1], 1), values = scatter(s[1], in[0], in[1] * tensor(2.0f), 1);
                   return {matmul(keys, transpose(values)), keys, values};
                 },
                 {{ids({0}), rows({3, 1, 4}, 1)}, {ids({1}), rows({3, 1, 4}, 2)}, {ids({7}), rows({3, 1, 4}, 3)},
                  {ids({1}), rows({3, 1, 4}, 4)}},
                 {2, 0}});
  all.push_back({"duplicate ids keep the last position",
                 {{{5, 3}, ramp({5, 3}, 1, 1)}},
                 writes(0, false),
                 {{ids({1, 3, 1}), rows({3, 3}, 10)}, {ids({4, 4, 4}), rows({3, 3}, 30)}},
                 {1, 0}});
  all.push_back({"scatter_add adds duplicate ids in position order",
                 {{{5, 3}, std::vector<float>(15, 0x1p24f)}},
                 writes(0, true),
                 {{ids({1, 1, 4}), tensor({3, 3}, {1, 1, 1, 1, 3, 1, 2, 2, 2})}, {ids({0, 1, 0}), rows({3, 3}, 1)}},
                 {1, 0}});
  for (bool add : {false, true})
    all.push_back({std::string("ids that name no row write nothing, ") + (add ? "scatter_add" : "scatter"),
                   {{{6, 2}, {1, -0.0f, nan, 4, 5, 6, 7, 8, 9, 10, 11, 12}}},
                   writes(0, add),
                   {{ids({-1, 6, 2.5f, nan, -0.0f, 3}), rows({6, 2}, 0.25f)},
                    {ids({7, 7, 7, 7, 7, 7}), rows({6, 2}, 50)}},
                   {1, 0}});
  all.push_back({"the last axis",
                 {{{2, 3, 5}, ramp({2, 3, 5}, 1, 1)}},
                 writes(2, false),
                 {{ids({4, 0}), rows({2, 3, 2}, -5)}, {ids({2, 2}), rows({2, 3, 2}, 60)}},
                 {1, 0}});
  all.push_back({"scatter_add of several ids along a middle axis",
                 {{{2, 4, 3}, ramp({2, 4, 3}, 0.5f, 0.25f)}},
                 writes(1, true),
                 {{ids({3, 1, 3}), rows({2, 3, 3}, 1)}, {ids({0, 0, 0}), rows({2, 3, 3}, -2)}},
                 {1, 0}});
  all.push_back({"values that an earlier stage reads from the old value",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto next = scatter(s[0], in[0], slice(s[0], 0, 0, 1) + in[1], 0);
                   return {next + next, next};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({0}), rows({1, 4}, 9)}, {ids({5}), rows({1, 4}, 3)}},
                 {1, 0}});

  all.push_back({"a later stage reads the old value",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto next = scatter(s[0], in[0], in[1], 0);
                   return {next - s[0], next};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({2}), rows({1, 4}, 9)}},
                 {0, 1}});
  all.push_back({"the old value is an output",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   return {s[0], scatter(s[0], in[0], in[1], 0)};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({3}), rows({1, 4}, 9)}},
                 {0, 1},
                 true});
  all.push_back({"the values are the old value itself",
                 {{{4, 3}, ramp({4, 3}, 1, 1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto next = scatter(s[0], in[0], s[0], 0);
                   return {next + next, next};
                 },
                 {{ids({3, 2, 1, 0})}, {ids({1, 0, 3, 3})}},
                 {0, 1}});
  all.push_back({"no ids",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 writes(0, false),
                 {{tensor({0}, std::vector<float>{}), tensor({0, 4}, std::vector<float>{})}},
                 {0, 1}});
  all.push_back({"more ids than rows",
                 {{{2, 3}, ramp({2, 3}, 1, 1)}},
                 writes(0, false),
                 {{ids({0, 1, 0}), rows({3, 3}, 10)}},
                 {0, 1}});
  all.push_back({"the new value of another state is the old value",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}, {{6, 4}, ramp({6, 4}, -1, -1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto next = scatter(s[0], in[0], in[1], 0);
                   return {next + next, next, s[0]};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({3}), rows({1, 4}, 9)}},
                 {0, 1},
                 true});
  all.push_back({"the scatter is also an output",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto next = scatter(s[0], in[0], in[1], 0);
                   return {next, next};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({3}), rows({1, 4}, 9)}},
                 {0, 1}});
  all.push_back({"the new value is computed from the scatter",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 [](const TensorList &s, const TensorList &in) -> TensorList {
                   auto next = scatter(s[0], in[0], in[1], 0) * tensor(1.5f);
                   return {next + next, next};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({3}), rows({1, 4}, 9)}},
                 {0, 1}});
  const T other = tensor({6, 4}, ramp({6, 4}, 7, -1));
  all.push_back({"the table is another tensor than the state",
                 {{{6, 4}, ramp({6, 4}, 1, 1)}},
                 [other](const TensorList &, const TensorList &in) -> TensorList {
                   auto next = scatter(other, in[0], in[1], 0);
                   return {next + next, next};
                 },
                 {{ids({2}), rows({1, 4}, -1)}, {ids({3}), rows({1, 4}, 9)}},
                 {0, 0}});
  return all;
}

inline void run_all(const FunctionOptions &base, bool takes, std::optional<Device> placed = {}) {
  size_t ran = 0;
  for (const Case &c : cases()) {
    if (placed && c.returns_a_state) continue;
    try {
      run(c, base, takes, placed);
    } catch (const std::exception &e) {
      const std::string what = e.what();
      throw std::runtime_error((placed ? "states placed: " : "") + (what.rfind(c.name, 0) ? c.name + ": " : "") + what);
    }
    ++ran;
  }
  check(ran >= 16, "every state scatter case ran");
}
}

#endif
