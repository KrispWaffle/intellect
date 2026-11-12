// Default's CUDA matmul tiles before and after it writes them as
// transformations (#93 step 3). "after" is the Default plan; "before" is the
// same plan with each tile of transformations replaced by the handwritten
// tile of its size, which is what Default picked until then. GPU-event
// medians of 7 samples of the two kernels alternating, the output of every
// call compared bitwise with the Baseline kernel's on the other of two input
// sets than the call before. The plan column is the matmul stage's schedule.
//   intellect default_tiles.cpp > default-tiles-pass1.csv
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
struct Case {
  const char *name;
  std::vector<std::vector<int>> inputs;
  std::function<TensorPtr(const std::vector<TensorPtr> &)> build;
  // Whether Default must write this case's tile as transformations.
  bool recipe;
};
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
} // namespace

int main() {
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  auto plain = [](const std::vector<TensorPtr> &x) { return matmul(x[0], x[1]); };
  auto layer = [](const std::vector<TensorPtr> &x) { return relu(matmul(x[0], x[1]) + x[2]); };
  auto transposed = [](const std::vector<TensorPtr> &x) { return matmul(x[0], transpose(x[1])); };
  auto heads = [](const std::vector<TensorPtr> &x) { return matmul(x[0], permute(x[1], {0, 2, 1})); };
  const Case cases[] = {
      {"matmul 512x512x512", {{512, 512}, {512, 512}}, plain, true},
      {"matmul 1024x1024x1024", {{1024, 1024}, {1024, 1024}}, plain, true},
      {"matmul 2048x2048x2048", {{2048, 2048}, {2048, 2048}}, plain, true},
      {"matmul 1024x128x1024", {{1024, 128}, {128, 1024}}, plain, true},
      {"relu(x @ w + b) 512x1024x1024", {{512, 1024}, {1024, 1024}, {1024}}, layer, true},
      {"relu(x @ w + b) 4096x256x256", {{4096, 256}, {256, 256}, {256}}, layer, true},
      {"batched matmul 12x512x64x512", {{12, 512, 64}, {12, 64, 512}}, plain, true},
      {"batched matmul 12x512x512x64", {{12, 512, 512}, {12, 512, 64}}, plain, true},
      {"batched matmul 2x64x784x256", {{2, 64, 784}, {2, 784, 256}}, plain, true},
      {"matmul 520x500x517", {{520, 500}, {500, 517}}, plain, false},
      {"matmul 512x512x512 of a transposed view", {{512, 512}, {512, 512}}, transposed, true},
      {"matmul 1024x1024x1024 of a transposed view", {{1024, 1024}, {1024, 1024}}, transposed, true},
      {"attention QK^T 12x512x64x512", {{12, 512, 64}, {12, 512, 64}}, heads, true},
  };
  nn::manual_seed(11);
  std::cout << "case,before_ms,after_ms,after_over_before,plan\n";
  for (const auto &c : cases) {
    std::vector<TensorPtr> sets[2];
    for (auto &set : sets)
      for (const auto &shape : c.inputs) set.push_back(nn::uniform(shape, -1.0f, 1.0f));
    const TensorPtr out = c.build(sets[0]);
    GenerateOptions options{genType::CUDA}, baseline{genType::CUDA};
    baseline.schedule = ScheduleMode::Baseline;
    GeneratedKernel after = generate(out, options), before = after;
    size_t recipes = 0;
    std::string plan;
    for (auto &stage : before.plan.stages) {
      if (!stage.compute || stage.compute->op != Op::MATMUL) continue;
      plan = schedule_text(stage.schedule) + " " + stage.reason;
      if (!block_local(stage.schedule)) continue;
      int lanes = 1;
      for (const Transform &t : stage.schedule.transforms)
        if (t.kind == TransformKind::Unroll) lanes = t.amount;
      stage.schedule = {ScheduleKind::CudaMatmul, 16 * lanes, 16 * lanes, 16};
      ++recipes;
    }
    if (recipes != size_t(c.recipe)) {
      std::cerr << c.name << ": " << recipes << " tiles of transformations, expected " << c.recipe << '\n';
      return 1;
    }
    auto code = generate_cuda(before.plan, before.kernel_name);
    before.source = std::move(code.source);
    before.launches = std::move(code.launches);
    CudaJitKernel kernels[2] = {CudaJitKernel::compile(before), CudaJitKernel::compile(after)};
    CudaJitKernel reference = CudaJitKernel::compile(generate(out, baseline));
    auto bind = [&](CudaJitKernel &kernel, const GeneratedKernel &g, int set) {
      for (const auto &binding : g.bindings) {
        if (binding.role != BufferRole::Input) continue;
        const auto at = std::find(sets[0].begin(), sets[0].end(), binding.input);
        if (at == sets[0].end()) throw std::runtime_error("unexpected input binding");
        kernel.bind_input(binding.argument_index, sets[set][static_cast<size_t>(at - sets[0].begin())]);
      }
    };
    const size_t count = after.bindings.back().numel;
    std::vector<float> expected[2] = {std::vector<float>(count), std::vector<float>(count)}, output(count);
    const GeneratedKernel base = reference.generated();
    for (int set : {0, 1}) {
      bind(reference, base, set);
      reference.run_into(expected[set]);
    }
    if (expected[0] == expected[1]) { std::cerr << "both input sets give the same result\n"; return 1; }
    auto run = [&](size_t k, int set, size_t reps) {
      bind(kernels[k], after, set);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      if (reps) kernels[k].run_batched_into(output, reps);
      else kernels[k].run_into(output);
      if (std::memcmp(output.data(), expected[set].data(), count * sizeof(float)) != 0) {
        std::cerr << "MISMATCH " << (k ? "after " : "before ") << c.name << '\n';
        std::exit(1);
      }
      return kernels[k].timings().execution_ms;
    };
    const double single = std::min(run(0, 0, 0), run(1, 0, 0));
    const size_t reps = std::clamp<size_t>(size_t(10.0 / std::max(single, 1e-4)), 1, 2000);
    std::vector<double> times[2];
    for (int sample = -1; sample < 7; ++sample)
      for (size_t k : {size_t(0), size_t(1)}) {
        const double ms = run(k, (sample + 2) % 2, reps);
        if (sample >= 0) times[k].push_back(ms / double(reps));
      }
    const double b = median(times[0]), a = median(times[1]);
    std::cout << '"' << c.name << "\"," << std::fixed << std::setprecision(4) << b << ',' << a << ','
              << std::setprecision(3) << a / b << ",\"" << plan << "\"" << std::endl;
  }
  return 0;
}
