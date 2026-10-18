// Prints the internal graph and linearized instructions before and after
// optimization. Constant folding removes the multiply by one, and bias * 2
// becomes bias + bias. Matmul and reduction lower to loops and accumulators.
#include "intellect.hpp"
#include <iostream>
#include <vector>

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
  return 0;
}
