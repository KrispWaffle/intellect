#include "runtime/program.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace program_detail;
using Tensors = std::vector<std::shared_ptr<Tensor>>;

namespace {
CompileOptions options;

void same(const std::vector<float> &actual, const std::vector<float> &expected,
          const std::string &context) {
  check(actual.size() == expected.size(), context + " size");
  for (size_t i = 0; i < actual.size(); ++i)
    check((std::isnan(actual[i]) && std::isnan(expected[i])) ||
              std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]),
          context + " element " + std::to_string(i));
}

// Compare each exported root against the unchanged single-output compiler,
// including new data on the same compiled program and live captured ARRAYs.
void differential(const Tensors &roots, const std::function<void(int)> &update,
                  const std::string &name,
                  const std::function<void(const ProgramPlan &, ScheduleMode)> &inspect = {}) {
  for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast})
  for (bool optimize : {false, true}) {
    update(0);
    auto selected = options;
    selected.graph = GraphCompileOptions{};
    selected.graph->optimize = optimize;
    selected.graph->schedule = schedule;
    ProgramExecutor program(plan_program(roots, generate_options(selected)), selected);
    if (inspect) inspect(program.plan(), schedule);
    std::vector<Kernel> baseline;
    auto reference = selected;
    reference.graph->schedule = ScheduleMode::Baseline;
    for (const auto &root : roots)
      baseline.push_back(Kernel::compile(root, reference));
    for (int iteration = 0; iteration < 3; ++iteration) {
      update(iteration);
      const auto &plan = program.plan();
      for (ValueId id = 0; id < plan.values.size(); ++id) {
        if (const auto &input = plan.values[id].input)
          program.upload(id, std::span<const float>(std::get<float *>(input->data),
                                                   checked_numel(input->shape)));
      }
      program.run();
      for (size_t i = 0; i < roots.size(); ++i) {
        std::vector<float> actual(checked_numel(roots[i]->shape));
        program.download(plan.results[i], actual);
        same(actual, baseline[i].run(), name + (optimize ? " optimized" : " unoptimized") +
             " iteration " + std::to_string(iteration) + " root " + std::to_string(i));
      }
    }
  }
}

void minmax_and_partial_reductions() {
  auto x = zeros({2, 3});
  auto y = maximum(x, tensor(-0.0f));
  auto rows = max(y, {1}, true);
  Tensors roots{y, rows, min(y, {0}), y - rows, mean(y, {1}), transpose(y)};
  const float inf = std::numeric_limits<float>::infinity();
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float nan = std::bit_cast<float>(uint32_t{0x7fc00027});
  const std::vector<std::vector<float>> data{
      {0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f},
      {nan, -inf, inf, tiny, -tiny, -0.0f},
      {-3, -2, -1, 3, 2, 1}};
  differential(roots, [&](int iteration) {
    std::copy(data[iteration].begin(), data[iteration].end(), x->values().begin());
  }, "minmax and row broadcast");
  check(y->op == Op::MAXIMUM && roots[3]->src[0] == y && roots[3]->src[1] == rows,
        "sharing keeps caller minmax and reduction nodes intact");
}

void nonlinear_branches() {
  auto x = zeros({2, 3});
  auto bias = tensor({3}, {0.25f, 0.5f, 0.75f});
  auto logged = log(x);
  auto restored = exp(logged);
  auto denominator = sum(restored, {1}, true) + tensor(0.25f);
  auto normalized = restored / denominator + bias;
  // Both exact and structurally equal producers cross output boundaries.
  Tensors roots{sum(normalized), normalized, logged, restored, exp(log(x)),
                sum(restored, {0}, true), sqrt(x)};
  const float tiny = std::numeric_limits<float>::denorm_min();
  const std::vector<std::vector<float>> data{
      {tiny, 0.125f, 1, 2, 16, 256},
      {0, -0.0f, -1, 0.5f, 4, 64},
      {0.25f, 0.5f, 0.75f, 1.25f, 1.5f, 1.75f}};
  differential(roots, [&](int iteration) {
    std::copy(data[iteration].begin(), data[iteration].end(), x->values().begin());
    bias->values()[0] = 0.25f * static_cast<float>(iteration + 1);
    bias->values()[2] = -0.125f * static_cast<float>(iteration);
  }, "nonlinear shared branches");
}

void constant_transcendental_root() {
  auto x = zeros({3});
  auto constant = exp(tensor(0.75f));
  auto shifted = x + constant;
  Tensors roots{constant, shifted, log(shifted), sum(shifted)};
  differential(roots, [&](int iteration) {
    x->values()[0] = static_cast<float>(iteration);
    x->values()[1] = 0.25f;
    x->values()[2] = 2.0f;
  }, "constant transcendental materialization");
}

void shared_blocked_matmul() {
  auto a = zeros({9, 65}), b = zeros({65, 33}), bias = zeros({33});
  auto product = matmul(a, b);
  for (const auto &roots : {Tensors{product + bias}, Tensors{product + bias, product}})
    differential(roots, [&](int iteration) {
      for (size_t i = 0; i < a->values().size(); ++i)
        a->values()[i] = static_cast<float>(static_cast<int>((i + iteration) % 17) - 8) / 7.0f;
      for (size_t i = 0; i < b->values().size(); ++i)
        b->values()[i] = static_cast<float>(static_cast<int>((i + iteration) % 13) - 6) / 11.0f;
      for (size_t i = 0; i < bias->values().size(); ++i)
        bias->values()[i] = static_cast<float>(static_cast<int>(i) - iteration) / 3.0f;
    }, roots.size() == 2 ? "shared blocked matmul" : "blocked matmul bias",
    [separate = roots.size() == 2](const ProgramPlan &plan, ScheduleMode mode) {
      // Only an unshared matmul fuses its add, into the same automatic block.
      const bool fused = !separate && mode != ScheduleMode::Baseline;
      check(plan.stages.size() == (fused ? 1u : 2u), "matmul and bias each execute once");
      size_t matmuls = 0;
      for (const auto &program_stage : plan.stages) {
        check(program_stage.kernel.backend == genType::C, "shared matmul uses C");
        for (const auto &stage : program_stage.kernel.plan.stages) {
          if (!stage.compute || stage.compute->op != Op::MATMUL) continue;
          ++matmuls;
          check((stage.value != stage.compute) == fused, "only an unshared matmul fuses");
          const int width = mode == ScheduleMode::Baseline ? 0 : 4;
          check(stage.schedule.kind == (width ? ScheduleKind::CpuOutputBlock : ScheduleKind::Scalar) &&
                    stage.schedule.output_block == width,
                "shared matmul selects the automatic block");
        }
      }
      check(matmuls == 1, "matmul executes once");
    });
}
} // namespace

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (i + 1 < argc && argument == "--work-root") options.native.work_root = argv[++i];
      else if (i + 1 < argc && argument == "--cc") options.native.compiler = argv[++i];
      else throw std::invalid_argument("unknown argument " + argument);
    }
    check(!options.native.work_root.empty() && !options.native.compiler.empty(),
          "required work-root and cc arguments");
    fs::create_directories(options.native.work_root);
    minmax_and_partial_reductions();
    nonlinear_branches();
    constant_transcendental_root();
    shared_blocked_matmul();
    check(fs::is_empty(options.native.work_root), "numerical program artifacts cleaned up");
    std::cout << "Program numerical: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Program numerical failure after " << checks << " checks: "
              << error.what() << '\n';
    return 1;
  }
}
