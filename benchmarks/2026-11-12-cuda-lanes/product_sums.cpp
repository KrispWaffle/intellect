// CUDA sums of products over non-trailing axes, convolutions above all, with
// lanes per thread against Default's plan (#93 step 3). "rule" takes the
// output block WebGPU's Default plan gives the same sum; cRxC unrolls R output
// channels (axis 1) by C output columns (the last axis). GPU-event medians of
// 7 samples, variant order rotating, the output of every call compared bitwise
// with the scalar stage's. A variant that is not legal for a case is left out
// (nan); each case names how many are legal.
//   intellect product_sums.cpp > product-sums-pass1.csv
// The recorded passes ran at the commit that gave Default its output blocks on
// CUDA, so "default" is the block where the plan column names one.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {
struct Case { const char *name; std::shared_ptr<Tensor> out; size_t legal; };
// channels -1 is the WebGPU rule's block.
struct Variant { const char *name; int channels, columns; };
const Variant variants[] = {{"scalar", 1, 1}, {"default", 0, 0}, {"rule", -1, 0}, {"c2x4", 2, 4},
                            {"c4x4", 4, 4},    {"c8x4", 8, 4},   {"c16x4", 16, 4}, {"c8x2", 8, 2}};
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// rule is the schedule of the WebGPU plan's reduction stage, whose output has
// the same shape, so its transformations apply to the CUDA stage as they are.
GeneratedKernel forced(GeneratedKernel g, const Variant &v, const StageSchedule &rule) {
  if (!v.channels) return g;
  int changed = 0;
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::REDUCE) {
      s.schedule = {};
      if (v.channels < 0) {
        if (rule.transforms.empty()) throw std::invalid_argument("the rule takes no block");
        s.schedule = rule;
        ++changed;
        continue;
      }
      // The sum's output is [N, C, H, W] or, for the grouped form, has C and W
      // as its second and last axes.
      const int rank = static_cast<int>(s.value->shape.size());
      if (v.channels > 1) s.schedule = unroll_axis(s, 1, v.channels);
      if (v.columns > 1) s.schedule = unroll_axis(s, rank - 1, v.columns);
      ++changed;
    }
  if (changed != 1) throw std::runtime_error("expected exactly one reduction stage");
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return g;
}
} // namespace

int main() {
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  nn::manual_seed(7);
  auto u = [](std::vector<int> shape) { return nn::uniform(shape, -1.0f, 1.0f); };
  auto conv = [&](std::vector<int> x, std::vector<int> w, int stride, int padding, int groups = 1) {
    return nn::conv2d(u(x), u(w), nullptr, stride, padding, 1, groups);
  };
  const Case cases[] = {
      {"conv 3x3 [1,3,32,32] to 16", conv({1, 3, 32, 32}, {16, 3, 3, 3}, 1, 1), 7},
      {"conv 3x3 [2,8,64,64] to 16", conv({2, 8, 64, 64}, {16, 8, 3, 3}, 1, 1), 8},
      {"conv 3x3 [2,8,128,128] to 16", conv({2, 8, 128, 128}, {16, 8, 3, 3}, 1, 1), 8},
      {"conv 3x3 [8,32,32,32] to 64", conv({8, 32, 32, 32}, {64, 32, 3, 3}, 1, 1), 8},
      {"conv 3x3 [1,64,56,56] to 64", conv({1, 64, 56, 56}, {64, 64, 3, 3}, 1, 1), 8},
      {"conv 3x3 [2,320,64,64] to 320", conv({2, 320, 64, 64}, {320, 320, 3, 3}, 1, 1), 8},
      {"conv 3x3 [4,512,28,28] to 512", conv({4, 512, 28, 28}, {512, 512, 3, 3}, 1, 1), 8},
      {"conv 1x1 [2,320,64,64] to 320", conv({2, 320, 64, 64}, {320, 320, 1, 1}, 1, 0), 8},
      {"conv 1x1 [2,64,32,32] to 64", conv({2, 64, 32, 32}, {64, 64, 1, 1}, 1, 0), 8},
      {"conv 3x3 stride 2 [2,64,64,64] to 128", conv({2, 64, 64, 64}, {128, 64, 3, 3}, 2, 1), 8},
      {"conv 3x3 groups 2 [1,64,64,64] to 64", conv({1, 64, 64, 64}, {64, 32, 3, 3}, 1, 1, 2), 4},
      {"sum(a*b,{2}) [8,64,64,1] by [8,1,64,64]", sum(u({8, 64, 64, 1}) * u({8, 1, 64, 64}), {2}), 8},
      {"sum(a*b,{2}) [4,128,256,1] by [4,1,256,128]", sum(u({4, 128, 256, 1}) * u({4, 1, 256, 128}), {2}), 8},
      {"sum(x*v,{0}) [1024,4096] by [1024,1]", sum(u({1024, 4096}) * u({1024, 1}), {0}), 2},
  };
  std::cout << "case";
  for (const auto &v : variants) std::cout << ',' << v.name << "_ms";
  std::cout << ",default_plan\n";
  for (const auto &c : cases) {
    GenerateOptions options{genType::CUDA};
    GeneratedKernel g = generate(c.out, options);
    std::string plan;
    for (const auto &s : g.plan.stages)
      if (s.compute && s.compute->op == Op::REDUCE) plan = schedule_text(s.schedule) + " " + s.reason;
    StageSchedule rule;
    for (const auto &s : generate(c.out, {genType::WGSL}).plan.stages)
      if (s.compute && s.compute->op == Op::REDUCE) rule = s.schedule;
    plan += "; rule " + (rule.kind == ScheduleKind::Scalar ? schedule_text(rule) : std::string("none"));
    if (rule.kind != ScheduleKind::Scalar) rule = {};
    std::vector<CudaJitKernel> kernels;
    std::vector<size_t> which;
    for (size_t v = 0; v < std::size(variants); ++v) {
      try {
        kernels.push_back(CudaJitKernel::compile(forced(g, variants[v], rule)));
        which.push_back(v);
      } catch (const std::invalid_argument &) {
        if (v == 0) throw;
      }
    }
    if (kernels.size() != c.legal) {
      std::cerr << c.name << ": " << kernels.size() << " legal variants, expected " << c.legal << '\n';
      return 1;
    }
    // Host poisoning cannot reach a kernel's device output, so each call reads
    // the other input set than that kernel's call before it: a call that
    // launches nothing returns the previous set's result and fails.
    std::vector<std::shared_ptr<const Tensor>> sets[2];
    for (const auto &binding : g.bindings)
      if (binding.role == BufferRole::Input) {
        sets[0].push_back(binding.input);
        sets[1].push_back(nn::uniform(binding.shape, -1.0f, 1.0f));
      }
    auto bind = [&](CudaJitKernel &kernel, int set) {
      size_t input = 0;
      for (const auto &binding : g.bindings)
        if (binding.role == BufferRole::Input)
          kernel.bind_input(binding.argument_index, sets[set][input++]);
    };
    const size_t count = g.bindings.back().numel;
    std::vector<float> reference[2] = {std::vector<float>(count), std::vector<float>(count)};
    std::vector<float> output(count);
    for (int set : {0, 1}) {
      bind(kernels[0], set);
      kernels[0].run_into(reference[set]);
    }
    if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
      throw std::runtime_error("both input sets give the same result");
    auto checked = [&](size_t v, int set, size_t reps) {
      bind(kernels[v], set);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      if (reps)
        kernels[v].run_batched_into(output, reps);
      else
        kernels[v].run_into(output);
      if (std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0) {
        std::cerr << "MISMATCH " << variants[which[v]].name << " " << c.name << '\n';
        std::exit(1);
      }
      return kernels[v].timings().execution_ms;
    };
    double single = std::numeric_limits<double>::infinity();
    for (size_t v = 0; v < kernels.size(); ++v)
      single = std::min(single, checked(v, 0, 0));
    const size_t reps = std::clamp<size_t>(size_t(20.0 / std::max(single, 1e-4)), 1, 2000);
    std::vector<std::vector<double>> times(kernels.size());
    for (int i = -1; i < 7; ++i)
      for (size_t p = 0; p < kernels.size(); ++p) {
        const size_t v = (size_t(i + 1) + p) % kernels.size();
        const double ms = checked(v, (i + 2) % 2, reps);
        if (i >= 0) times[v].push_back(ms / double(reps));
      }
    double t[std::size(variants)];
    std::fill(std::begin(t), std::end(t), std::numeric_limits<double>::quiet_NaN());
    for (size_t i = 0; i < kernels.size(); ++i) t[which[i]] = median(times[i]);
    std::cout << '"' << c.name << '"' << std::fixed << std::setprecision(4);
    for (double ms : t) std::cout << ',' << ms;
    std::cout << ",\"" << plan << "\"" << std::endl;
  }
  return 0;
}
