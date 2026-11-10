#include "intellect.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
static constexpr int M = 65, K = 129, N = 81;

static double elapsed(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

static const char *state_name(CudaTuneState state) {
  switch (state) {
  case CudaTuneState::Disabled: return "Disabled";
  case CudaTuneState::Pending: return "Pending";
  case CudaTuneState::Skipped: return "Skipped";
  case CudaTuneState::Measured: return "Measured";
  case CudaTuneState::CacheHit: return "CacheHit";
  case CudaTuneState::Fallback: return "Fallback";
  }
  throw std::runtime_error("unknown tuning state");
}

static std::vector<float> values(size_t count, int seed) {
  std::vector<float> result(count);
  for (size_t i = 0; i < count; ++i)
    result[i] = static_cast<float>(static_cast<int>((i * 37 + seed * 13) % 127) - 63) / 31.0f;
  return result;
}

struct Workload {
  std::vector<float> a, b, bias;
  std::shared_ptr<Tensor> lhs, rhs, offset, output;
};

static Workload workload(int seed) {
  Workload w;
  w.a = values(M * K, seed);
  w.b = values(K * N, seed + 1);
  w.bias = values(N, seed + 2);
  w.a[K + 1] = std::numeric_limits<float>::quiet_NaN();
  w.lhs = std::make_shared<Tensor>(std::vector<int>{M, K}, w.a);
  w.rhs = std::make_shared<Tensor>(std::vector<int>{K, N}, w.b);
  w.offset = std::make_shared<Tensor>(std::vector<int>{N}, w.bias);
  w.output = matmul(w.lhs, w.rhs) + w.offset;
  return w;
}

static std::vector<float> reference(const Workload &w) {
  std::vector<float> output(M * N);
  for (int row = 0; row < M; ++row)
    for (int col = 0; col < N; ++col) {
      float acc = 0.0f;
      for (int inner = 0; inner < K; ++inner) {
        float product = w.a[row * K + inner] * w.b[inner * N + col];
        acc = acc + product;
      }
      output[row * N + col] = acc + w.bias[col];
    }
  return output;
}

static void check(const std::vector<float> &actual, const Workload &w) {
  const auto expected = reference(w);
  if (actual.size() != expected.size())
    throw std::runtime_error("unexpected output size");
  for (size_t i = 0; i < actual.size(); ++i)
    if (!(std::isnan(actual[i]) && std::isnan(expected[i])) &&
        std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
      throw std::runtime_error("strict reference mismatch at output " + std::to_string(i));
}

static void tuning(const CudaJitKernel &kernel) {
  const auto &info = kernel.tuning();
  std::cout << "tuning=" << state_name(info.state)
            << " extra_compiles=" << info.extra_compiles
            << " validation_runs=" << info.validation_runs
            << " optional_ms_to_commit=" << info.elapsed_ms
            << " budget_exceeded=" << info.budget_exceeded << '\n';
  for (const auto &measurement : info.measurements)
    std::cout << "  " << (measurement.tile16 ? "tile16" : "scalar")
              << " median_execution_ms=" << measurement.execution_ms
              << " samples=" << measurement.samples << '\n';
  if (!info.reason.empty()) std::cout << "  reason=" << info.reason << '\n';
}

static void run(CudaJitKernel &kernel, const Workload &w, const char *label) {
  const auto begin = Clock::now();
  auto result = kernel.run();
  const double wall = elapsed(begin);
  check(result, w);
  const auto &times = kernel.timings();
  std::cout << label << " checked=" << result.size() << " whole_call_ms=" << wall
            << " allocation_ms=" << times.allocation_ms
            << " upload_ms=" << times.upload_ms
            << " execution_ms=" << times.execution_ms
            << " download_ms=" << times.download_ms << '\n';
  tuning(kernel);
}

static CudaJitKernel compile(const Workload &w, const std::string &name,
                             const CudaJitOptions &options) {
  GenerateOptions generation{genType::CUDA};
  generation.kernel_name = name;
  generation.schedule = ScheduleMode::Default;
  const auto begin = Clock::now();
  auto kernel = CudaJitKernel::compile(w.output, generation, options);
  const double wall = elapsed(begin);
  const auto &times = kernel.timings();
  std::cout << name << " compile_wall_ms=" << wall
            << " nvrtc_ms=" << times.nvrtc_ms
            << " module_load_ms=" << times.module_load_ms << '\n';
  tuning(kernel);
  return kernel;
}

static void selected(const CudaJitKernel &kernel) {
  // The opt-in first run may replace this metadata. Fetch it after that run.
  const auto &generated = kernel.generated();
  const auto &scratch = kernel.scratch_info();
  std::cout << generated.kernel_name << " selected plan:\n"
            << pretty_print_plan(generated.plan)
            << "scratch logical_bytes=" << scratch.logical_bytes
            << " physical_bytes=" << scratch.physical_bytes
            << " allocations=" << scratch.allocations
            << " verified_access=" << scratch.verified_access << '\n';
}

int main(int argc, char **argv) {
  const bool required = argc == 2 && std::string(argv[1]) == "--require";
  if (argc != 1 && !required) {
    std::cerr << "usage: cuda_tuning [--require]\n";
    return 2;
  }
  try {
    const auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << "CUDA unavailable: " << available.reason << '\n';
      return required ? 1 : 77;
    }
    std::cout << std::fixed << std::setprecision(6)
              << "strict matmul+bias 65x129 by 129x81; tuning enabled, budget_ms=5000\n"
              << "The API default remains disabled with budget_ms=250.\n"
              << "optional_ms_to_commit stops at the executable swap; whole_call_ms also\n"
              << "includes retiring the old module and the final requested execution.\n";
    CudaJitOptions options;
    options.tune.enabled = true;
    options.tune.budget = std::chrono::milliseconds{5000};
    auto first = workload(7);
    auto kernel = compile(first, "tuning_first", options);
    run(kernel, first, "first run");
    selected(kernel);
    const auto first_state = kernel.tuning().state;

    size_t bias_argument = 0;
    bool found = false;
    for (const auto &binding : kernel.generated().bindings)
      if (binding.role == BufferRole::Input && binding.input == first.offset) {
        bias_argument = binding.argument_index;
        found = true;
      }
    if (!found) throw std::runtime_error("missing bias input");
    kernel.bind_input(bias_argument, std::span<const float>(first.bias));
    first.bias[0] += 0.25f;
    run(kernel, first, "repeated run, changed borrowed bias");
    first.bias[0] -= 0.5f;
    run(kernel, first, "repeated run, changed borrowed bias again");
    kernel.reset_inputs();

    auto fresh = workload(29);
    auto equivalent = compile(fresh, "tuning_fresh_name", options);
    run(equivalent, fresh, "fresh graph, different values and name");
    selected(equivalent);
    if (first_state == CudaTuneState::Measured &&
        equivalent.tuning().state == CudaTuneState::CacheHit)
      std::cout << "The fresh graph reused the measured decision without trials.\n";
    else
      std::cout << "Cache reuse not demonstrated: first=" << state_name(first_state)
                << " fresh=" << state_name(equivalent.tuning().state)
                << ". See diagnostics above; fallback is valid and is not retried.\n";
    std::cout << "All four calls passed the independent bitwise/NaN reference.\n";
  } catch (const std::exception &e) {
    std::cerr << "cuda_tuning: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
