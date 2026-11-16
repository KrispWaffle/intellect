#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
  const bool required = argc == 2 && std::string(argv[1]) == "--require";
  if (argc != 1 && !required) {
    std::cerr << "usage: schedule [--require]\n";
    return 2;
  }
  constexpr int n = 4096;
  auto a = tensor({n, n}, std::vector<float>(n * n, 1.0f));
  auto b = tensor({n, n}, std::vector<float>(n * n, 2.0f));
  auto bias = tensor({n}, std::vector<float>(n, 10.0f));
  auto expr = matmul(a, b) + bias;

  GenerateOptions options{genType::CUDA};
  std::cout << n << "x" << n << " matmul + bias, CUDA plans\n\n";

  options.schedule = ScheduleMode::Baseline;
  auto baseline = generate(expr, options);
  std::cout << "Baseline: separate matmul and bias\n"
            << pretty_print_plan(baseline.plan);

  options.schedule = ScheduleMode::Default;
  auto optimized = generate(expr, options);
  std::cout << "\nDefault: matmul and bias in one stage\n"
            << pretty_print_plan(optimized.plan);

  auto available = CudaJitKernel::availability();
  if (!available.available) {
    std::cout << "CUDA unavailable: " << available.reason << "\n";
    return required ? 1 : 77;
  }

  constexpr int runs = 20;
  double baseline_ms = 0;
  std::cout << "\nAverage of " << runs
            << " runs, including the output download, excluding compilation and the warm-up uploads\n"
            << std::fixed << std::setprecision(3);
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    // Each schedule gets its own bias, so a kernel that writes nothing cannot
    // pass by reading the other schedule's result from reused device memory.
    const float shift = mode == ScheduleMode::Baseline ? 10.0f : 20.0f;
    std::fill(bias->values().begin(), bias->values().end(), shift);
    const float expected = 2.0f * n + shift;
    CompileOptions execution{Device::cuda(0)};
    execution.graph.emplace().schedule = mode;
    auto kernel = Kernel::compile(expr, execution);
    auto result = kernel.run();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i)
      result = kernel.run();
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - start).count() / runs;
    if (result.size() != static_cast<size_t>(n) * n)
      throw std::runtime_error("unexpected output size");
    for (float value : result)
      if (value != expected)
        throw std::runtime_error("incorrect matrix result");
    std::cout << (mode == ScheduleMode::Baseline ? "Baseline" : "Default")
              << ": " << ms << " ms; all " << result.size()
              << " values equal " << expected << "\n";
    if (mode == ScheduleMode::Baseline)
      baseline_ms = ms;
    else
      std::cout << "Speedup (Baseline / Default): " << baseline_ms / ms << "x\n";
  }
  std::cout << "Both schedules passed\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "schedule: " << e.what() << "\n";
  return 1;
}
