// CUDA row groups with strict sums (CudaRow) against tree sums (CudaTreeRow),
// on kernel_analysis's norm, attention and loss graphs (#93, #39).
//   baseline    the Baseline plan
//   default     the Default plan, whose row groups are CudaRow
//   tree rows   the Default plan with only its row groups made CudaTreeRow
//   fast        the Fast plan: tree rows and tree sums in the other stages
// GPU-event medians of 7 samples after one warm-up, variant order rotating.
// Each call reads the other of two values of x than the call before, so a call
// that launches nothing fails. default must match baseline bit for bit. The
// two reordering variants must repeat their own first result bit for bit and
// stay within 1e-4 of baseline's value (relative, plus 1e-5). The columns
// after row_groups give the largest difference each showed from baseline, and
// that difference over the largest magnitude in baseline's output.
//   intellect row_groups.cpp > row-groups-pass1.csv
// Compiles at d0403cb, the commit before ScheduleMode::Fast, the scalar32 and
// staged4096 layouts and CudaRow were removed; the recorded passes ran there.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <vector>

namespace {
using T = std::shared_ptr<Tensor>;
struct Case { const char *name; int n, heads; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// The graphs of examples/benchmarks/kernel_analysis.cpp.
T graph(const Case &c, const T &x) {
  const int n = c.n, heads = c.heads;
  auto input = [&](std::vector<int> shape) { return nn::uniform(std::move(shape), -0.5f, 0.5f); };
  const std::string name = c.name;
  if (name == "norm") {
    auto gain = input({n}), bias = input({n});
    auto centered = x - mean(x, {-1}, true);
    return centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f)) * gain + bias;
  }
  if (name == "loss") {
    std::vector<float> labels(n);
    for (int i = 0; i < n; ++i) labels[i] = float(i % n);
    return nn::sparse_categorical_crossentropy(x, tensor({n}, labels));
  }
  auto keys = input({n, n}), values = input({n, n});
  const int d = n / heads;
  auto split = [&](const T &t) {
    return heads == 1 ? t : permute(reshape(t, {n, heads, d}), {1, 0, 2});
  };
  auto mask = where(less(reshape(arange(n), {n, 1}), arange(n)), tensor(-1e9f), tensor(0.0f));
  auto scores = matmul(split(x), transpose(split(keys))) / tensor(std::sqrt(float(d))) + mask;
  auto weights = name == "attention" ? nn::softmax(scores) : exp(nn::log_softmax(scores));
  auto out = matmul(weights, split(values));
  return heads == 1 ? out : reshape(permute(out, {1, 0, 2}), {n, n});
}

std::string plan_text(const KernelPlan &plan) {
  std::string s;
  for (const auto &stage : plan.stages)
    s += (s.empty() ? "" : " | ") + schedule_text(stage.schedule) + " " + stage.reason;
  return s;
}
} // namespace

int main() {
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  const Case cases[] = {{"norm", 256, 1},      {"norm", 512, 1},
                        {"attention", 256, 1}, {"attention", 512, 1}, {"attention", 512, 8},
                        {"attention_exp_log_softmax", 256, 1}, {"attention_exp_log_softmax", 512, 1},
                        {"loss", 256, 1},      {"loss", 512, 1}};
  const char *names[] = {"baseline", "default", "tree rows", "fast"};
  std::cout << "case,size,heads,baseline_ms,default_ms,tree_rows_ms,fast_ms,row_groups,"
               "tree_rows_max_diff,tree_rows_diff_of_scale,fast_max_diff,fast_diff_of_scale,default_plan,"
               "fast_plan\n";
  for (const auto &c : cases) {
    nn::manual_seed(42);
    auto x = nn::uniform({c.n, c.n}, -0.5f, 0.5f);
    auto out = graph(c, x);
    std::vector<GeneratedKernel> generated;
    for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Default,
                              ScheduleMode::Fast}) {
      GenerateOptions options{genType::CUDA};
      options.schedule = mode;
      generated.push_back(generate(out, options));
    }
    int rows = 0;
    for (auto &stage : generated[2].plan.stages)
      if (stage.schedule.kind == ScheduleKind::CudaRow) {
        stage.schedule.kind = ScheduleKind::CudaTreeRow;
        ++rows;
      }
    if (!rows) throw std::runtime_error(std::string(c.name) + ": Default plans no row group");
    auto code = generate_cuda(generated[2].plan, generated[2].kernel_name);
    generated[2].source = std::move(code.source);
    generated[2].launches = std::move(code.launches);
    std::vector<CudaJitKernel> kernels;
    for (const auto &g : generated) kernels.push_back(CudaJitKernel::compile(g));

    const T sets[2] = {x, nn::uniform({c.n, c.n}, -0.5f, 0.5f)};
    auto bind = [&](size_t k, int set) {
      int bound = 0;
      for (const auto &binding : generated[k].bindings)
        if (binding.role == BufferRole::Input && binding.input == x) {
          kernels[k].bind_input(binding.argument_index, sets[set]);
          ++bound;
        }
      if (bound != 1) throw std::runtime_error("expected x as one input");
    };
    const size_t count = generated[0].bindings.back().numel;
    std::vector<float> reference[2] = {std::vector<float>(count), std::vector<float>(count)};
    for (int set : {0, 1}) {
      bind(0, set);
      kernels[0].run_into(reference[set]);
    }
    if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
      throw std::runtime_error("both input sets give the same result");
    std::optional<std::vector<float>> first[2][4];
    double max_diff[4] = {}, scale = 0;
    for (const auto &r : reference)
      for (float f : r) scale = std::max(scale, std::abs(double(f)));
    std::vector<float> output(count);
    auto checked = [&](size_t k, int set, size_t reps) {
      bind(k, set);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      if (reps)
        kernels[k].run_batched_into(output, reps);
      else
        kernels[k].run_into(output);
      auto fail = [&](const char *what) {
        std::cerr << "MISMATCH " << names[k] << ' ' << c.name << ' ' << c.n << ": " << what << '\n';
        std::exit(1);
      };
      if (k < 2) {
        if (std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0)
          fail("differs from baseline");
      } else {
        auto &seen = first[set][k];
        if (!seen)
          seen = output;
        else if (std::memcmp(output.data(), seen->data(), count * sizeof(float)) != 0)
          fail("a repeated call changed bits");
        for (size_t i = 0; i < count; ++i) {
          const double want = reference[set][i];
          if (!(std::abs(double(output[i]) - want) <= 1e-4 * std::abs(want) + 1e-5))
            fail("far from baseline");
          max_diff[k] = std::max(max_diff[k], std::abs(double(output[i]) - want));
        }
      }
      return kernels[k].timings().execution_ms;
    };
    size_t reps[4];
    for (size_t k = 0; k < 4; ++k)
      reps[k] = std::clamp<size_t>(size_t(20.0 / std::max(checked(k, 0, 0), 1e-4)), 1, 2000);
    std::vector<double> times[4];
    for (int i = -1; i < 7; ++i)
      for (size_t p = 0; p < 4; ++p) {
        const size_t k = (size_t(i + 1) + p) % 4;
        const double ms = checked(k, (i + 2) % 2, reps[k]);
        if (i >= 0) times[k].push_back(ms / double(reps[k]));
      }
    std::cout << c.name << ',' << c.n << ',' << c.heads << std::fixed << std::setprecision(5);
    for (const auto &t : times) std::cout << ',' << median(t);
    std::cout << ',' << rows << std::scientific << std::setprecision(2) << ',' << max_diff[2] << ','
              << max_diff[2] / scale << ',' << max_diff[3] << ',' << max_diff[3] / scale << ",\"" << plan_text(generated[1].plan) << "\",\"" << plan_text(generated[3].plan)
              << '"' << std::endl;
  }
  return 0;
}
