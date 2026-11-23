#include "intellect.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/recipe.hpp"
#include "../../../tests/support/schedule_cases.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
TensorPtr value(const std::string &kind, const TensorPtr &g, const TensorPtr &u) {
  if (kind == "scale") return g * tensor(3.0f);
  if (kind == "relu") return relu(g);
  if (kind == "mul") return g * u;
  if (kind == "fma") return g * u + tensor(1.0f);
  if (kind == "div") return g / (u + tensor(4.0f));
  if (kind == "sqrt") return sqrt(g * g + tensor(1.0f));
  if (kind == "silu") return nn::silu(g) * u;
  if (kind == "exp") return exp(g);
  if (kind == "expu") return exp(g) * u;
  if (kind == "tanhu") return tanh(g) * u;
  if (kind == "sigmoid") return nn::sigmoid(g);
  if (kind == "gelu") return nn::gelu(g) * u;
  if (kind == "poly") return (g * u + tensor(1.0f)) * (g - u) * (g + tensor(2.0f));
  if (kind == "rational") return (g * u + tensor(1.0f)) / (u * u + tensor(2.0f));
  throw std::invalid_argument("unknown kind " + kind);
}

IOpPtr find_value(const IOpPtr &root, const std::vector<int> &shape) {
  std::vector<IOpPtr> pending{root};
  for (size_t i = 0; i < pending.size(); i++) {
    if (pending[i]->shape == shape && pending[i]->op != Op::ARRAY && pending[i]->op != Op::RESHAPE &&
        pending[i]->op != Op::EXPAND)
      return pending[i];
    for (const auto &source : pending[i]->src)
      pending.push_back(source);
  }
  throw std::runtime_error("the plan does not hold f");
}

KernelPlan with_value(KernelPlan plan, const IOpPtr &value, bool store, genType backend, ScheduleMode mode) {
  size_t inputs = 0;
  for (const auto &buffer : plan.buffer_specs)
    inputs += buffer.role == BufferRole::Input;
  auto at = std::find_if(plan.stages.begin(), plan.stages.end(), [&](const auto &s) { return s.value == value; });
  if (store == (at != plan.stages.end()))
    return plan;
  if (store) {
    plan.buffer_specs.insert(plan.buffer_specs.begin() + std::ptrdiff_t(inputs), {BufferRole::Scratch, value->shape, value});
    plan.stages.insert(plan.stages.begin(), {value, nullptr, 0, {}, {}, ""});
  } else {
    plan.buffer_specs.erase(plan.buffer_specs.begin() + std::ptrdiff_t(inputs + size_t(at - plan.stages.begin())));
    plan.stages.erase(at);
  }
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  for (size_t i = 0; i < plan.stages.size(); i++) {
    auto &stage = plan.stages[i];
    stage.destination_buffer = inputs + i;
    stage.read_buffers = test_stage_reads(plan, stage);
    stage.reason.clear();
    stage.schedule = {};
    stage.schedule = mode == ScheduleMode::Baseline ? baseline_recipe(stage, backend, stage.reason)
                                                    : default_recipe(stage, backend, materialized, stage.reason);
  }
  validate_plan(plan, backend, sum_order(mode, backend));
  return plan;
}

void check_gpu_output_against_c_baseline(const std::vector<float> &output, const TensorPtr &root,
                                         const TensorPtr &term_magnitudes, int terms) {
  CompileOptions options;
  options.graph = GraphCompileOptions{};
  options.graph->schedule = ScheduleMode::Baseline;
  const auto reference = Kernel::compile(root, options).run();
  const auto magnitude = Kernel::compile(term_magnitudes, options).run();
  for (size_t i = 0; i < output.size(); i++) {
    const double reordering_bound = 2.0 * terms * 0x1p-24 * magnitude[i] + 1e-6;
    if (!(std::fabs(output[i] - reference[i]) <= reordering_bound) ||
        (std::bit_cast<std::uint32_t>(output[i]) == 0 && reference[i] != 0))
      throw std::runtime_error("output " + std::to_string(i) + " is " + std::to_string(output[i]) +
                               ", the C Baseline sum " + std::to_string(reference[i]));
  }
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}

int main(int argc, char **argv) {
  if (argc != 7 && argc != 8) {
    std::cerr << "usage: reread c|llvm|cuda|wgsl baseline|default KIND N K SAMPLES [J]\n";
    return 2;
  }
  const std::string device = argv[1], schedule = argv[2], kind = argv[3];
  const int n = std::stoi(argv[4]), k = std::stoi(argv[5]), samples = std::stoi(argv[6]);
  const int j = argc == 8 ? std::stoi(argv[7]) : 0;
  std::mt19937 rng(7);
  std::normal_distribution<float> dist;
  auto values = [&](size_t count) {
    std::vector<float> v(count);
    for (auto &x : v) x = dist(rng);
    return v;
  };
  const std::vector<int> shape = j ? std::vector<int>{k, j} : std::vector<int>{1, k};
  auto g = tensor(shape, values(checked_numel(shape))), u = tensor(shape, values(checked_numel(shape)));
  auto w = tensor({n, k}, values(size_t(n) * k));
  auto root = [&] {
    auto f = value(kind, g, u);
    return j ? sum(reshape(f, {1, k, j}) * reshape(w, {n, k, 1}), {1}) : sum(w * f, {1});
  };
  CompileOptions options;
  options.device = device == "cuda" ? Device::cuda() : device == "wgsl" ? Device::webgpu() : Device::cpu();
  options.backend = device == "llvm" ? Backend::LLVM : device == "cuda" ? Backend::CUDA
                    : device == "wgsl" ? Backend::WGSL : Backend::C;
  options.graph = GraphCompileOptions{};
  options.graph->schedule = schedule == "baseline" ? ScheduleMode::Baseline : ScheduleMode::Default;
  const auto backend = device == "llvm" ? genType::LLVM : device == "cuda" ? genType::CUDA
                      : device == "wgsl" ? genType::WGSL : genType::C;
  GenerateOptions generate_options{backend};
  generate_options.schedule = options.graph->schedule;
  options.graph.reset();
  const auto planned = generate(root(), generate_options);
  const auto f = find_value(planned.plan.root, shape);
  auto compile = [&](bool store) {
    return Kernel::compile(kernel_detail::render_plan(
                               with_value(planned.plan, f, store, backend, generate_options.schedule),
                               generate_options),
                           options);
  };
  Kernel kernels[] = {compile(false), compile(true)};
  const size_t stages[] = {kernels[0].generated().plan.stages.size(), kernels[1].generated().plan.stages.size()};
  if (stages[1] != stages[0] + 1)
    throw std::runtime_error("the stored plan does not add one stage: " + std::to_string(stages[0]) + " and " +
                             std::to_string(stages[1]));
  const size_t outputs = size_t(n) * std::max(j, 1);
  std::vector<float> out[2] = {std::vector<float>(outputs), std::vector<float>(outputs)};
  auto run = [&](int which, size_t reps) {
    std::fill(out[which].begin(), out[which].end(), std::nanf(""));
    if (device == "cuda") {
      kernels[which].cuda().run_batched_into(out[which], reps);
      return kernels[which].cuda().timings().execution_ms / double(reps);
    }
    const auto start = std::chrono::steady_clock::now();
    for (size_t r = 0; r < reps; r++)
      kernels[which].run_into(out[which]);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / double(reps);
  };
  const double once = std::min(run(0, 1), run(1, 1));
  for (const auto &output : out)
    for (float x : output)
      if (std::isnan(x)) throw std::runtime_error("unwritten output");
  const bool equal = std::memcmp(out[0].data(), out[1].data(), outputs * sizeof(float)) == 0;
  if (device == "cuda" || device == "wgsl")
    for (const auto &output : out)
      check_gpu_output_against_c_baseline(output, root(), [&] {
        auto terms = j ? reshape(value(kind, g, u), {1, k, j}) * reshape(w, {n, k, 1}) : w * value(kind, g, u);
        return sum(abs(terms), {1});
      }(), k);
  if (!equal && schedule == "baseline" && device != "wgsl")
    throw std::runtime_error("Baseline plans that store and evaluate f give different bits");
  if (samples == 0) {
    std::printf("%s %s %s %d %d%s checked, bits %s\n", device.c_str(), schedule.c_str(), kind.c_str(), n, k,
                j ? (" x " + std::to_string(j)).c_str() : "", equal ? "equal" : "differ");
    return 0;
  }
  const size_t reps = std::clamp<size_t>(size_t(20.0 / std::max(once, 1e-4)), 1, 100000);
  std::vector<double> times[2];
  for (int s = -1; s < samples; s++)
    for (int p = 0; p < 2; p++) {
      const int which = (s + 1 + p) % 2;
      const double t = run(which, reps);
      if (s >= 0) times[which].push_back(t);
    }
  const double fused = median(times[0]), stored = median(times[1]);
  std::printf("%s %s %s %d %d%s fused %.5f stored %.5f ratio %.2f bits %s\n", device.c_str(), schedule.c_str(),
              kind.c_str(), n, k, j ? (" x " + std::to_string(j)).c_str() : "", fused, stored, fused / stored,
              equal ? "equal" : "differ");
}
