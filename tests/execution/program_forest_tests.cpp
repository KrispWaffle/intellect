#include "intellect.hpp"
#include "compiler/graph.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/program_plan.hpp"
#include "support/check.hpp"
#include "support/reference.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
IOpPtr lower(const std::shared_ptr<Tensor> &value) {
  ComputationGraph graph;
  return graph.lower(value);
}

uint32_t bits(const IOpPtr &value) {
  check(value->op == Op::CONST, "expected a folded constant");
  return std::bit_cast<uint32_t>(std::get<float>(value->arg));
}

void shared_forward() {
  auto x = tensor({2}, {1.0f, 2.0f});
  auto y = x * (tensor(2.0f) + tensor(1.0f));
  ComputationGraph graph;
  std::vector<IOpPtr> roots{
      graph.lower(sum(y)), graph.lower(y), graph.lower(mean(y)), graph.lower(y)};
  const auto original = roots;
  size_t rewrites = 0;
  graph.optimize_forest(roots, [&](const RewriteEvent &event) {
    check(event.rule.name == "const_fold", "only the shared scale folds");
    check(&event.original == original[1]->src[1].get(), "observer identifies original node");
    ++rewrites;
  });
  check(rewrites == 1, "shared forward operation rewrites once across roots");
  check(roots[0]->src[0] == roots[1] && roots[2]->src[0] == roots[1],
        "consumers retain one canonical forward value");
  check(roots[1] == roots[3], "repeated roots retain output order and identity");
  check(roots[1]->op == Op::MUL && bits(roots[1]->src[1]) == std::bit_cast<uint32_t>(3.0f),
        "the shared scale is folded");
  check(roots[1]->src[0]->tensor == x, "ARRAY retains the live original Tensor");
  check(original[1]->op == Op::MUL && original[0]->src[0] == original[1] &&
            original[1]->src[1]->op == Op::ADD,
        "input IOp graph is unchanged");
  check(y->op == Op::MUL && y->src[0] == x, "caller Tensor graph is unchanged");
  check(graph.lowered.at(y.get()) == original[1], "lowering cache is unchanged");
}

void canonical_roots() {
  auto x = tensor({2}, {3.0f, 4.0f});
  auto other = tensor({2}, {3.0f, 4.0f});
  std::vector<IOpPtr> roots{
      lower(x * (tensor(1.0f) + tensor(1.0f))), lower(x * tensor(2.0f)),
      lower(other * tensor(2.0f)),
      lower(sum(x, {0}, true)), lower(sum(x, {0}, false))};
  check(roots[0]->src[0] != roots[1]->src[0], "fixture starts with distinct lowerings");
  ComputationGraph graph;
  graph.optimize_forest(roots);
  check(roots[0] == roots[1], "cross-root rewrites share a canonical expression");
  check(roots[1] != roots[2], "equal-valued distinct ARRAY inputs never merge");
  check(roots[2]->src[0]->tensor == other, "second ARRAY identity survives");
  check(roots[3] != roots[4] && roots[3]->shape == std::vector<int>{1} &&
            roots[4]->shape.empty(),
        "reduction shapes and keepdims are preserved");
  check(roots[3]->reduction.keepdims && !roots[4]->reduction.keepdims,
        "reduction metadata is preserved");
}

void arithmetic_order() {
  auto a = tensor(1.0e20f), b = tensor(-1.0e20f), c = tensor(3.0f);
  auto x = tensor(std::vector<int>{}, std::vector<float>{1.0f});
  auto y = tensor(std::vector<int>{}, std::vector<float>{2.0f});
  auto z = tensor(std::vector<int>{}, std::vector<float>{3.0f});
  std::vector<IOpPtr> roots{
      lower((a + b) + c), lower(a + (b + c)), lower((x + y) + z),
      lower(x + (y + z)), lower(x - y), lower(y - x),
      lower(tensor(0.0f)), lower(tensor(-0.0f)),
      lower(tensor(std::bit_cast<float>(uint32_t{0x7fc00001}))),
      lower(tensor(std::bit_cast<float>(uint32_t{0x7fc00002})))};
  auto independent = roots;
  ComputationGraph graph;
  for (auto &root : independent)
    graph.optimize(root);
  graph.optimize_forest(roots);
  check(bits(roots[0]) == std::bit_cast<uint32_t>(3.0f) && bits(roots[1]) == 0,
        "constant folding retains cancellation order");
  check(bits(roots[0]) == bits(independent[0]) && bits(roots[1]) == bits(independent[1]),
        "forest folding agrees with independent optimization");
  check(roots[2] != roots[3] && roots[2]->src[0]->op == Op::ADD &&
            roots[3]->src[1]->op == Op::ADD,
        "dynamic additions are not reassociated");
  check(roots[4] != roots[5] && roots[4]->src[0]->tensor == x &&
            roots[5]->src[0]->tensor == y,
        "source order is preserved");
  check(roots[6] != roots[7] && bits(roots[6]) == 0 && bits(roots[7]) == 0x80000000u,
        "signed zero constants stay distinct");
  check(roots[8] != roots[9] && bits(roots[8]) == 0x7fc00001u &&
            bits(roots[9]) == 0x7fc00002u,
        "NaN payload constants stay distinct");
}

void observer_order() {
  auto x = tensor({2}, {1.0f, 2.0f});
  std::vector<IOpPtr> roots{
      lower(x * (tensor(1.0f) + tensor(2.0f)) + tensor(3.0f) * tensor(4.0f)),
      lower(x / (tensor(5.0f) - tensor(6.0f)))};
  using Event = std::pair<std::string, int>;
  std::vector<Event> single_events, forest_events;
  ComputationGraph graph;
  for (auto root : roots)
    graph.optimize(root, [&](const RewriteEvent &event) {
      single_events.emplace_back(event.rule.name, event.original.id);
    });
  graph.optimize_forest(roots, [&](const RewriteEvent &event) {
    forest_events.emplace_back(event.rule.name, event.original.id);
  });
  check(single_events == forest_events && single_events.size() == 3,
        "forest visits roots and sources in existing observer order");
}

void failure_recovery() {
  ComputationGraph graph;
  auto x = tensor({2}, {1.0f, 2.0f});
  auto valid = lower(x * (tensor(1.0f) + tensor(1.0f)));
  std::vector<IOpPtr> roots{valid, nullptr};
  rejects_exactly<std::invalid_argument>([&] { graph.optimize_forest(roots); },
      "null root", "cannot optimize a null IOp");
  check(roots[0] == valid && !roots[1] && valid->op == Op::MUL && valid->src[1]->op == Op::ADD,
        "failed forest does not publish partial rewrites");

  auto bad = std::make_shared<IOp>();
  bad->op = Op::ADD;
  bad->src = {nullptr, lower(tensor(1.0f))};
  roots = {valid, bad};
  rejects_exactly<std::invalid_argument>([&] { graph.optimize_forest(roots); },
      "null source", "cannot optimize a null IOp");
  check(roots[0] == valid && roots[1] == bad, "null source leaves roots unchanged");

  auto cycle = std::make_shared<IOp>();
  cycle->op = Op::ADD;
  cycle->src = {lower(tensor(1.0f)), cycle};
  roots = {valid, cycle};
  struct BreakCycle {
    IOpPtr node;
    ~BreakCycle() { node->src.clear(); }
  } cleanup{cycle};
  rejects_exactly<std::invalid_argument>([&] { graph.optimize_forest(roots); },
      "cycle", "IOp graph has a cycle");
  check(roots[0] == valid && roots[1] == cycle, "cycle leaves roots unchanged");

  roots = {valid, lower(x * (tensor(2.0f) + tensor(2.0f)))};
  const auto original = roots;
  size_t observed = 0;
  rejects_exactly<std::runtime_error>([&] {
    graph.optimize_forest(roots, [&](const RewriteEvent &) {
      if (++observed == 2)
        throw std::runtime_error("observer failure");
    });
  }, "observer exception", "observer failure");
  check(roots == original && valid->op == Op::MUL && valid->src[1]->op == Op::ADD,
        "observer exception preserves input graphs and root vector");
  graph.optimize_forest(roots);
  check(bits(roots[0]->src[1]) == std::bit_cast<uint32_t>(2.0f) &&
            bits(roots[1]->src[1]) == std::bit_cast<uint32_t>(4.0f),
        "same forest can be optimized after a failure");
  std::vector<IOpPtr> changed_shape{valid};
  const auto before_shape_failure = changed_shape;
  rejects_exactly<std::logic_error>([&] {
    graph.optimize_forest(changed_shape, [](const RewriteEvent &event) {
      event.after->shape = {99};
    });
  }, "observer changes output shape", "optimizer changed");
  check(changed_shape == before_shape_failure && changed_shape[0]->shape == x->shape,
        "shape failure preserves the entire original forest");
  std::vector<IOpPtr> empty;
  graph.optimize_forest(empty, [](const RewriteEvent &) {
    throw std::runtime_error("empty forest called observer");
  });
  check(empty.empty(), "empty forest is a no-op");
}

void narrow_array_widening_preserved() {
  for (StorageType type : {StorageType::F16, StorageType::BF16}) {
    auto narrow = tensor({4}, type, {0x3c00, 0x4000, 0x4200, 0x4400});
    for (const auto &[label, expr] : {
             std::pair{"narrow * 1", narrow * tensor(1.0f)},
             std::pair{"1 * narrow", tensor(1.0f) * narrow},
             std::pair{"narrow / 1", narrow / tensor(1.0f)},
             std::pair{"narrow + -0", narrow + tensor(-0.0f)},
             std::pair{"narrow - +0", narrow - tensor(+0.0f)},
         }) {
      ComputationGraph graph;
      auto root = graph.lower(expr);
      graph.optimize(root);
      const bool stripped_to_narrow =
          root->op == Op::ARRAY && root->tensor && root->tensor->storage_type() != StorageType::F32;
      check(!stripped_to_narrow,
            std::string("optimizer must not strip widening op from narrow-storage ARRAY (") +
                storage_name(type) + " " + label + ")");
    }
  }
}

void rule_returns_its_argument() {
  auto x = tensor({2}, {1.0f, 2.0f});
  size_t calls = 0;
  auto counted = [&](IOpPtr n) {
    if (++calls > 100)
      throw std::logic_error("rules ran again on a node they did not change");
    return n;
  };
  std::vector<OptimizationRule> rules{
      {"none", [](const IOpPtr &) { return IOpPtr{}; }},
      {"same", [&](const IOpPtr &n) { return counted(n); }},
      {"equal", [&](const IOpPtr &n) { return counted(std::make_shared<IOp>(*n)); }}};
  size_t rewrites = 0;
  auto root = apply_optimizations(lower(x * tensor(3.0f)), rules,
                                  [&](const RewriteEvent &) { ++rewrites; });
  check(rewrites == 0, "returning the argument or an equal node is no rewrite");
  check(root->op == Op::MUL && root->src[0]->tensor == x && bits(root->src[1]) ==
            std::bit_cast<uint32_t>(3.0f),
        "a rule that changes nothing leaves the graph as it was");
}

void deep_forest() {
  constexpr int depth = 20000;
  auto leaf = lower(tensor(std::vector<int>{}, std::vector<float>{1.0f}));
  auto one = lower(tensor(1.0f));
  auto value = leaf;
  IOpPtr middle;
  for (int i = 0; i < depth; ++i) {
    auto next = std::make_shared<IOp>();
    next->op = Op::ADD;
    next->dtype = Dtype::FLOAT;
    next->id = i + 2;
    next->src = {value, one};
    value = std::move(next);
    if (i + 1 == depth / 2)
      middle = value;
  }
  std::vector<IOpPtr> roots{value, middle, value};
  ComputationGraph graph;
  graph.optimize_forest(roots);
  check(roots[0] == roots[2], "deep duplicate root remains shared");
  auto cursor = roots[0];
  for (int i = depth; i > 0; --i) {
    check(cursor->op == Op::ADD, "deep chain keeps every addition");
    if (i == depth / 2)
      check(cursor == roots[1], "deep interior root remains shared");
    cursor = cursor->src[0];
  }
  check(cursor->op == Op::ARRAY && cursor->tensor == leaf->tensor,
        "deep forest reaches the original ARRAY without recursion");
}

struct Forest {
  HostRandom &random;
  std::vector<TensorPtr> values;
  std::string text;
  std::vector<TensorPtr> constants{tensor(0.5f), tensor(1.5f), tensor(2.5f)};
  TensorPtr spread;

  int pick(int n) { return random.below(n); }
  TensorPtr input(std::vector<int> shape) {
    std::vector<float> data(static_cast<size_t>(checked_numel(shape)));
    for (float &v : data) v = random.value();
    return std::make_shared<Tensor>(shape, data);
  }
  void add(TensorPtr t, const std::string &what) {
    text += "v" + std::to_string(values.size()) + "=" + what + "; ";
    values.push_back(std::move(t));
  }

  void grow() {
    const int n = static_cast<int>(values.size());
    const int index = n - 1 - std::min(n - 1, pick(4) == 0 ? pick(n) : pick(3));
    const TensorPtr a = values[static_cast<size_t>(index)];
    const std::string at = "v" + std::to_string(index);
    const int rank = static_cast<int>(a->shape.size());
    switch (pick(19)) {
    case 0: add(exp(a), "exp(" + at + ")"); break;
    case 1: add(relu(a), "relu(" + at + ")"); break;
    case 2: add(tanh(a), "tanh(" + at + ")"); break;
    case 3: add(sqrt(abs(a)), "sqrt(abs(" + at + "))"); break;
    case 4: case 5: {
      auto broadcasts = [&](const std::vector<int> &shape) {
        if (shape.size() != a->shape.size()) return false;
        for (size_t d = 0; d < shape.size(); ++d)
          if (shape[d] != a->shape[d] && shape[d] != 1) return false;
        return true;
      };
      std::vector<int> same;
      for (int i = 0; i < n; ++i)
        if (i != index && broadcasts(values[static_cast<size_t>(i)]->shape)) same.push_back(i);
      TensorPtr b;
      std::string other;
      if (!same.empty() && pick(3)) {
        const int i = same[static_cast<size_t>(pick(static_cast<int>(same.size())))];
        b = values[static_cast<size_t>(i)];
        other = "v" + std::to_string(i);
      } else if (pick(2)) {
        const int c = pick(3);
        b = constants[static_cast<size_t>(c)];
        other = "c" + std::to_string(c);
      } else {
        b = input(a->shape);
        other = "input";
      }
      const int op = pick(4);
      add(op == 0 ? a + b : op == 1 ? a * b : op == 2 ? a - b : maximum(a, b),
          std::string(1, "+*-m"[op]) + "(" + at + "," + other + ")");
      break;
    }
    case 6: case 7: {
      if (!rank) break;
      const int axis = pick(rank);
      const bool keep = pick(2);
      const int kind = pick(3);
      add(kind == 0 ? sum(a, {axis}, keep) : kind == 1 ? max(a, {axis}, keep) : mean(a, {axis}, keep),
          std::string(kind == 0 ? "sum" : kind == 1 ? "max" : "mean") + "(" + at + "," + std::to_string(axis) +
              (keep ? ",keep" : "") + ")");
      if (keep && pick(2)) add(a - values.back(), "-(" + at + ",v" + std::to_string(values.size() - 1) + ")");
      break;
    }
    case 8: case 9: {
      if (!rank) break;
      const int columns = std::vector<int>{1, 3, 8, 17, 64}[static_cast<size_t>(pick(5))];
      add(matmul(a, input({a->shape.back(), columns})), "matmul(" + at + "," + std::to_string(columns) + ")");
      break;
    }
    case 10:
      if (rank >= 2) add(transpose(a), "transpose(" + at + ")");
      break;
    case 11:
      if (rank) add(nn::softmax(a, -1), "softmax(" + at + ")");
      break;
    case 12:
      if (rank) add(reshape(a, {checked_numel(a->shape)}), "flat(" + at + ")");
      break;
    case 13:
      if (rank && a->shape[0] > 0) {
        std::vector<float> ids;
        for (int i = 0, count = 1 + pick(5); i < count; ++i) ids.push_back(static_cast<float>(pick(a->shape[0])));
        const int count = static_cast<int>(ids.size());
        add(gather(a, pick(2) ? tensor({count}, ids) : input({count}) * tensor(0.0f), 0), "gather(" + at + ")");
      }
      break;
    case 14:
      if (rank && a->shape.back() > 1) add(slice(a, rank - 1, 1, a->shape.back()), "slice(" + at + ")");
      break;
    case 15:
      if (rank) {
        std::vector<std::pair<int, int>> widths(static_cast<size_t>(rank), {0, 0});
        widths.back() = {1, 2};
        add(pad(a, widths), "pad(" + at + ")");
      }
      break;
    case 16: {
      auto unit = a->shape, wide = a->shape;
      unit.insert(unit.begin(), 1);
      wide.insert(wide.begin(), 3);
      add(expand(reshape(a, unit), wide), "expand3(" + at + ")");
      break;
    }
    case 17:
      if (rank) add(cumsum(a, rank - 1), "cumsum(" + at + ")");
      break;
    case 18:
      if (rank && spread && spread->shape.size() == a->shape.size() && spread->shape[0] == a->shape[0]) {
        const int axis = pick(rank);
        add(sum(a * spread, {axis}), "sum(" + at + "*expand(c)," + std::to_string(axis) + ")");
      }
      break;
    }
  }

  std::vector<TensorPtr> roots() {
    const std::vector<std::vector<int>> shapes{{4, 16}, {3, 33}, {8, 64}, {2, 3, 16}, {17}, {1, 300}, {64, 512}, {5, 1}};
    auto shape = [&] { return shapes[static_cast<size_t>(pick(static_cast<int>(shapes.size())))]; };
    for (int i = 0, count = 1 + pick(2); i < count; ++i) add(input(shape()), "input");
    if (pick(2)) {
      auto column = values[0]->shape;
      column.back() = 1;
      spread = expand(constants[static_cast<size_t>(pick(3))], column);
      add(spread, "expand(c)");
    }
    for (int i = 0, count = 1 + pick(10); i < count; ++i) {
      try {
        grow();
      } catch (const std::invalid_argument &) {
      }
    }
    const int n = static_cast<int>(values.size());
    std::vector<TensorPtr> out;
    for (int i = 0, count = 1 + pick(4); i < count; ++i) {
      const int r = n - 1 - std::min(n - 1, pick(2) ? 0 : pick(n));
      out.push_back(values[static_cast<size_t>(r)]);
      text += "root v" + std::to_string(r) + "; ";
    }
    if (pick(3) == 0) {
      std::vector<TensorPtr> inputs;
      for (const auto &v : values)
        if (v->op == Op::ARRAY) inputs.push_back(v);
      const auto last = values.back();
      for (const auto &g : gradients(sum(last * last), inputs)) out.push_back(g);
      text += "gradients of sum(v" + std::to_string(n - 1) + "^2); ";
    }
    if (spread && pick(2)) {
      out.push_back(spread);
      text += "root expand(c); ";
    }
    if (pick(4) == 0) {
      const int c = pick(3);
      out.push_back(constants[static_cast<size_t>(c)]);
      text += "root c" + std::to_string(c) + "; ";
    }
    return out;
  }
};

std::string cut_graph_difference(const program_detail::ProgramStage &stage, const GenerateOptions &options) {
  const KernelPlan &recorded = stage.kernel.plan;
  KernelPlan alone;
  try {
    alone = plan_stages(recorded.root, options.backend, options.schedule);
  } catch (const std::exception &e) {
    return std::string("the cut graph does not plan: ") + e.what();
  }
  if (alone.stages.size() != recorded.stages.size())
    return "the cut graph plans " + std::to_string(alone.stages.size()) + " stages, not " +
           std::to_string(recorded.stages.size());
  const StagePlan &a = alone.stages[0], &b = recorded.stages.at(0);
  const std::string plans = "\nalone:\n" + pretty_print_plan(alone) + "recorded:\n" + pretty_print_plan(recorded);
  if (a.compute != b.compute) return "the compute differs" + plans;
  if (a.destination_buffer != b.destination_buffer) return "the destination differs" + plans;
  if (!(a.schedule == b.schedule)) return "the schedule differs" + plans;
  if (a.reason != b.reason) return "the reason differs: " + a.reason + " alone, " + b.reason + " recorded";
  if (a.read_buffers != b.read_buffers) return "the reads differ" + plans;
  if (pretty_print_plan(alone) != pretty_print_plan(recorded)) return "the plan differs" + plans;
  if (alone.buffer_specs.size() != recorded.buffer_specs.size()) return "the buffers differ" + plans;
  for (size_t i = 0; i < alone.buffer_specs.size(); ++i) {
    const auto &x = alone.buffer_specs[i], &y = recorded.buffer_specs[i];
    if (x.role != y.role || x.shape != y.shape || x.source != y.source) return "buffer " + std::to_string(i) + " differs" + plans;
  }
  GenerateOptions named = options;
  named.kernel_name = stage.kernel.kernel_name;
  if (kernel_detail::render_plan(alone, named).source != stage.kernel.source) return "the source differs" + plans;
  return {};
}

void forest_stages_match_cut_graphs(uint64_t seed, int forests) {
  size_t programs = 0, stages = 0, multi_stage = 0, scheduled = 0, fused = 0;
  HostRandom random(seed);
  for (int f = 0; f < forests; ++f) {
    Forest forest{random, {}, {}};
    const auto roots = forest.roots();
    for (const auto &[backend, backend_name] : {std::pair{genType::C, "C"}, std::pair{genType::CUDA, "CUDA"},
                                                 std::pair{genType::WGSL, "WGSL"}})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (bool optimize : {false, true}) {
          GenerateOptions options{backend};
          options.schedule = mode;
          options.optimize = optimize;
          const auto plan = program_detail::plan_program(roots, options);
          const std::string where = "forest " + std::to_string(f) + " of seed " + std::to_string(seed) + " (" +
                                    backend_name + (mode == ScheduleMode::Baseline ? ", Baseline" : ", Default") +
                                    (optimize ? ", optimized): " : "): ") + forest.text;
          ++programs;
          multi_stage += plan.stages.size() > 1;
          for (size_t s = 0; s < plan.stages.size(); ++s) {
            const auto &stage = plan.stages[s].kernel.plan.stages.at(0);
            scheduled += !(stage.schedule == StageSchedule{});
            fused += stage.compute && stage.compute != stage.value;
            const auto difference = cut_graph_difference(plan.stages[s], options);
            check(difference.empty(), "stage " + std::to_string(s) + " of " + where + ": " + difference);
            ++stages;
          }
        }
  }
  std::cout << "Forest fuzz seed " << seed << ": " << forests << " forests, " << programs << " programs, "
            << multi_stage << " with several stages, " << stages << " stages, "
            << scheduled << " scheduled, " << fused << " fused\n";
  check(multi_stage > 0 && scheduled > 0 && fused > 0, "the forests reach multi-stage, scheduled and fused stages");
}

void cut_graph_difference_rejects() {
  GenerateOptions options{genType::C};
  options.schedule = ScheduleMode::Default;
  auto plan = program_detail::plan_program({matmul(tensor({64, 512}, std::vector<float>(64 * 512, 1)),
                                                   tensor({512, 64}, std::vector<float>(512 * 64, 1)))},
                                           options);
  auto &stage = plan.stages.at(0);
  check(cut_graph_difference(stage, options).empty(), "a planned stage matches its cut graph");
  check(!(stage.kernel.plan.stages.at(0).schedule == StageSchedule{}), "the C matmul takes a schedule");
  auto unscheduled = stage;
  unscheduled.kernel.plan.stages.at(0).schedule = {};
  check(cut_graph_difference(unscheduled, options).find("the schedule differs") == 0,
        "a stage without the cut graph's schedule is rejected");
  auto renamed = stage;
  renamed.kernel.plan.stages.at(0).reason += " (changed)";
  check(cut_graph_difference(renamed, options).find("the reason differs") == 0,
        "a stage with another reason is rejected");
  auto moved = stage;
  ++moved.kernel.plan.stages.at(0).destination_buffer;
  check(cut_graph_difference(moved, options).find("the destination differs") == 0,
        "a stage with another destination is rejected");
  auto twice = stage;
  twice.kernel.plan.stages.push_back(twice.kernel.plan.stages.at(0));
  check(cut_graph_difference(twice, options).find("the cut graph plans 1 stages, not 2") == 0,
        "a recorded plan with another stage count is rejected");
  auto edited = stage;
  edited.kernel.source += "\n";
  check(cut_graph_difference(edited, options).find("the source differs") == 0,
        "a stage with other source is rejected");
}
}

int main(int argc, char **argv) {
  try {
    uint64_t seed = 20261122;
    int forests = 400;
    for (int i = 1; i < argc; i += 2) {
      const std::string arg = argv[i];
      if (i + 1 < argc && arg == "--seed") seed = std::stoull(argv[i + 1]);
      else if (i + 1 < argc && arg == "--forests") forests = std::stoi(argv[i + 1]);
      else throw std::invalid_argument("unknown or incomplete argument: " + arg);
    }
    shared_forward();
    canonical_roots();
    arithmetic_order();
    observer_order();
    failure_recovery();
    rule_returns_its_argument();
    narrow_array_widening_preserved();
    deep_forest();
    cut_graph_difference_rejects();
    forest_stages_match_cut_graphs(seed, forests);
    std::cout << "Program forest: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Program forest failure: " << error.what() << '\n';
    return 1;
  }
}
