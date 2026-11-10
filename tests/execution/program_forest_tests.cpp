#include "compiler/graph.hpp"
#include "support/check.hpp"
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
  // Separate lowering contexts intentionally have distinct ARRAY IOp objects.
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
  // Break the deliberate ownership cycle even if the assertion fails.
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
} // namespace

int main() {
  try {
    shared_forward();
    canonical_roots();
    arithmetic_order();
    observer_order();
    failure_recovery();
    rule_returns_its_argument();
    deep_forest();
    std::cout << "Program forest: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Program forest failure: " << error.what() << '\n';
    return 1;
  }
}
