// Prints the internal graph and linearized instructions before and after
// optimization. Matmul and reduction lower to loops and accumulators.
// The last section selects explicit CPU output blocks and CUDA reduction tiles.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <functional>
#include <iostream>
#include <stdexcept>
#include <vector>

// Explicit schedules are opt-in. `schedule` writes a stage's; it is kept only
// if validate_plan accepts it, otherwise the stage keeps its own schedule and
// its reason records the rejection.
static KernelPlan choose(KernelPlan plan, genType backend,
                         const std::function<StageSchedule(const StagePlan &)> &schedule) {
  for (size_t i = 0; i < plan.stages.size(); i++) {
    auto trial = plan;
    try {
      trial.stages[i].schedule = schedule(plan.stages[i]);
      validate_plan(trial, backend);
      plan.stages[i].schedule = trial.stages[i].schedule;
      plan.stages[i].reason = "explicit " + schedule_text(plan.stages[i].schedule);
    } catch (const std::invalid_argument &e) {
      plan.stages[i].reason += std::string("; explicit schedule rejected: ") + e.what();
    }
  }
  return plan;
}

int main() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  auto bias = tensor({2}, {10, 20});
  auto scale = tensor(0.5f) + tensor(0.5f);
  auto expr = sum(matmul(a, b) * scale + bias * tensor(2.0f),
                  std::vector<int>{1});

  std::cout << "Expression: sum(matmul(a, b) * (0.5 + 0.5) + bias * 2, axis=1)\n"
            << "Shapes: a=[2,3], b=[3,2], bias=[2], output=[2]\n";

  for (bool optimize : {false, true}) {
    // Lower independently so each dump starts from the original expression.
    ComputationGraph graph;
    auto root = graph.lower(expr);
    if (optimize)
      graph.optimize(root);

    const char *mode = optimize ? "optimized" : "unoptimized";
    std::cout << "\n==== Graph IR, " << mode << " ====\n"
              << graph.pretty_print(root.get()) << "\n";

    Linearizer lin;
    lin.linearize(root);
    std::cout << "\n==== Linearized IR, " << mode << " ====\n"
              << lin.pretty_print();

    for (auto backend : {genType::C, genType::CUDA}) {
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        auto plan = plan_stages(root, backend, schedule);
        std::cout << "\n==== Stage plan, " << mode << ", "
                  << (backend == genType::CUDA ? "CUDA" : "C") << ", "
                  << (schedule == ScheduleMode::Baseline ? "Baseline" : "Default")
                  << " ====\n" << pretty_print_plan(plan);
      }
    }
  }

  // Suffix, prefix and nonadjacent reductions plus an ordinary matmul. A CUDA
  // reduction tile takes only an unfused suffix reduction. A CPU output block
  // of 4 lanes fits every stage with 4 or more outputs.
  auto x = tensor({2, 4, 3}, {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
                              13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24});
  auto w = tensor({4, 3}, {1, 0, -1, 2, 1, 0, 0.5f, 0.25f, 2, -1, 3, 1});
  auto explicit_expr = matmul(sum(x, {2}), w) +
                       sum((max)(x, {0}), {0}) * sum(mean(x, {0, 2}));
  std::cout << "\nExpression: matmul(sum(x, axis=2), w) + "
               "sum(max(x, axis=0), axis=0) * sum(mean(x, axes=(0,2)))\n"
            << "Shapes: x=[2,4,3], w=[4,3], output=[2,3]\n";
  ComputationGraph graph;
  auto root = graph.lower(explicit_expr);
  auto cpu = choose(plan_stages(root, genType::C), genType::C,
                    [](const StagePlan &) { return unroll_flat(4); });
  std::cout << "\n==== Explicit CPU output blocks, C ====\n" << pretty_print_plan(cpu);
  auto gpu = choose(plan_stages(root, genType::CUDA), genType::CUDA,
                    [](const StagePlan &stage) { return reduction_tile(stage); });
  std::cout << "\n==== Explicit CUDA reduction tiles ====\n" << pretty_print_plan(gpu);
  for (const auto &launch : generate_cuda(gpu, "explicit").launches)
    std::cout << launch.entry_name << ": " << schedule_text(launch.schedule)
              << " grid=" << launch.grid_x << " block=" << launch.block_x
              << " shared_bytes=" << launch.shared_bytes << "\n";
  return 0;
}
