// A schedule chooses how to run an expression. The math stays the same.
#include "intellect.hpp"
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
  constexpr int n = 4096; // Change this to try another matrix size.
  auto a = std::make_shared<Tensor>(std::vector<int>{n, n}, std::vector<float>(n * n, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{n, n}, std::vector<float>(n * n, 2.0f));
  auto bias = std::make_shared<Tensor>(std::vector<int>{n}, std::vector<float>(n, 10.0f));
  auto expr = matmul(a, b) + bias;

  // Print both plans, then execute them on the GPU.
  GenerateOptions options{genType::CUDA};
  std::cout << n << "x" << n << " matmul + bias, CUDA plans\n\n";

  // Baseline: compute matmul, then add bias in a separate stage.
  options.schedule = ScheduleMode::Baseline;
  auto baseline = generate(expr, options);
  std::cout << "Baseline: separate matmul and bias\n"
            << pretty_print_plan(baseline.plan);

  // Default: tile this larger matmul and add bias inside the same stage.
  options.schedule = ScheduleMode::Default;
  auto optimized = generate(expr, options);
  std::cout << "\nDefault: matmul and bias in one stage\n"
            << pretty_print_plan(optimized.plan);

  auto available = CudaJitKernel::availability();
  if (!available.available) {
    std::cout << "CUDA unavailable: " << available.reason << "\n";
    return required ? 1 : 77;
  }

  // Every output is n copies of (1 * 2), plus the bias of 10.
  const float expected = 2.0f * n + 10.0f;
  constexpr int runs = 20;
  double baseline_ms = 0;
  std::cout << "\nAverage of " << runs
            << " runs, including transfers and allocations, excluding compilation\n"
            << std::fixed << std::setprecision(3);
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    options.schedule = mode;
    auto kernel = CudaJitKernel::compile(expr, options);
    auto result = kernel.run(); // Warm up before timing.
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < runs; ++i)
      result = kernel.run(); // Upload inputs, execute, and download output.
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
