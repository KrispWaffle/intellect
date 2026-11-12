// CUDA strict sum layouts against what replaces them once Default reorders
// sums (#93, #39): the 256-thread scalar path and the tree reduction. Every
// case is one sum or mean of a stored input, so no producer is fused.
//   scalar256   StageSchedule{}, what Baseline plans
//   scalar32, tile32, staged4096   the three CudaReduction layouts
//   tree        the schedule Fast plans, where that is a tree
//   tree32, tree64, tree256, tree1024   tree_reduction_schedule(threads, 1)
// A variant that is not legal for a case is left out (nan). GPU-event medians
// of 7 samples after one warm-up, variant order rotating. Each call reads the
// other of two input sets than the call before, so a call that launches
// nothing fails. A strict layout must match scalar256 bit for bit. A tree must
// repeat its own first result bit for bit and stay within the rounding bound
// of two orders of one sum, 2 n u sum|x| with u = 2^-24; the last columns give
// the largest difference seen, in ulps of the strict result and as a share of
// that bound.
//   intellect strict_sums.cpp > strict-sums-pass1.csv
// Compiles at cbeb9c6, the commit before ScheduleMode::Fast, the scalar32 and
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
struct Case {
  const char *group;
  std::vector<int> shape, axes;
  bool mean = false;
};
enum class Kind { Scalar, Strict, FastTree, Tree };
struct Variant {
  const char *name;
  Kind kind;
  StageSchedule schedule;
  int threads = 0; // a Tree's lanes
};
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

std::string text(const std::vector<int> &v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "x" : "") + std::to_string(v[i]);
  return s;
}

// Floats as integers in value order, so a difference counts ulps.
std::int64_t ordered(float f) {
  std::int32_t bits;
  std::memcpy(&bits, &f, sizeof bits);
  return bits < 0 ? -std::int64_t(bits & 0x7fffffff) : bits;
}

StagePlan &reduction(GeneratedKernel &g) {
  if (g.plan.stages.size() != 1 || !g.plan.stages[0].compute ||
      g.plan.stages[0].compute->op != Op::REDUCE)
    throw std::runtime_error("expected one reduction stage");
  return g.plan.stages[0];
}

GeneratedKernel forced(GeneratedKernel g, const StageSchedule &schedule) {
  reduction(g).schedule = schedule;
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return g;
}
} // namespace

int main() {
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  nn::manual_seed(7);
  const std::vector<int> all{0, 1};
  std::vector<Case> cases;
  // The shapes docs/performance.md cites for scalar32 and the 32x32 tile.
  for (bool mean : {false, true}) cases.push_back({"cited", {1024, 1024}, {1}, mean});
  cases.push_back({"cited", {64, 8192}, {1}});
  cases.push_back({"cited", {4096, 256}, {1}});
  cases.push_back({"cited", {257, 513}, {1}});
  cases.push_back({"cited", {1023, 1025}, all});
  // scalar32's output limits: 65,536 for a contiguous suffix of 64 or more
  // terms, 4,096 for other axes, 1,024 below 64 terms. Each at and past it.
  for (auto shape : {std::vector<int>{1024, 64}, {1024, 256}, {1024, 4096}, {16384, 256}, {65536, 64},
                     {65536, 256}, {131072, 64}})
    cases.push_back({"contiguous", shape, {1}});
  for (auto shape : {std::vector<int>{4096, 64}, {1024, 512}, {64, 1024}, {256, 1024}, {1024, 1024},
                     {4096, 1024}, {256, 2048}, {64, 4096}, {256, 4096}, {1024, 4096}, {256, 8192}})
    cases.push_back({"strided", shape, {0}});
  cases.push_back({"strided", {64, 256, 64}, {1}});
  for (auto shape : {std::vector<int>{1024, 32}, {1024, 63}, {4096, 32}, {4096, 63}})
    cases.push_back({"short", shape, {1}});
  cases.push_back({"short", {63, 1024}, {0}});
  // One output, staged4096's case: the loss sizes of its table, the 1 to 3
  // terms that table left out, and a mean.
  for (int n : {2, 4, 8, 16, 32, 64, 128, 256, 512}) cases.push_back({"one output", {n, n}, all});
  for (int n : {1, 2, 3, 31}) cases.push_back({"one output", {1, n}, all});
  cases.push_back({"one output", {512, 512}, all, true});
  // Sums below 32 terms, where Fast keeps scalar256.
  for (int outputs : {32, 1024, 4096, 65536})
    for (int terms : {2, 4, 8, 16, 31})
      cases.push_back({"below 32 terms", {outputs, terms}, {1}});
  for (int outputs : {1024, 4096})
    for (int terms : {4, 16, 31})
      cases.push_back({"below 32 terms", {terms, outputs}, {0}});

  std::vector<Variant> variants{{"scalar256", Kind::Scalar, {}},
                                {"scalar32", Kind::Strict, {ScheduleKind::CudaReduction, 0, 0, 0, 32, 0}},
                                {"tile32", Kind::Strict, {ScheduleKind::CudaReduction, 0, 0, 0, 32, 32}},
                                {"staged4096", Kind::Strict, {ScheduleKind::CudaReduction, 0, 0, 0, 1, 4096}},
                                {"tree", Kind::FastTree, {}}};
  const std::pair<const char *, int> trees[] = {{"tree32", 32}, {"tree64", 64}, {"tree256", 256},
                                                {"tree1024", 1024}};
  for (auto [name, threads] : trees)
    variants.push_back({name, Kind::Tree, tree_reduction_schedule(threads, 1), threads});

  std::cout << "group,op,shape,axes,outputs,terms";
  for (const auto &v : variants) std::cout << ',' << v.name << "_ms";
  std::cout << ",default_plan,fast_plan,tree_max_ulps,tree_max_of_bound\n";
  for (const auto &c : cases) {
    auto x = nn::uniform(c.shape, -1.0f, 1.0f);
    auto out = c.mean ? mean(x, c.axes) : sum(x, c.axes);
    GeneratedKernel g = generate(out, {genType::CUDA});
    GenerateOptions fast_options{genType::CUDA};
    fast_options.schedule = ScheduleMode::Fast;
    GeneratedKernel fast = generate(out, fast_options);
    const std::string default_plan = schedule_text(reduction(g).schedule) + " " + reduction(g).reason;
    const std::string fast_plan = schedule_text(reduction(fast).schedule) + " " + reduction(fast).reason;
    size_t terms = 1;
    for (int axis : c.axes) terms *= size_t(c.shape[axis]);
    const size_t count = g.bindings.back().numel;

    std::vector<CudaJitKernel> kernels;
    std::vector<size_t> which;
    for (size_t v = 0; v < variants.size(); ++v) {
      StageSchedule schedule = variants[v].schedule;
      if (variants[v].kind == Kind::FastTree) {
        if (reduction(fast).schedule.transforms.empty()) continue;
        schedule = reduction(fast).schedule;
      }
      try {
        kernels.push_back(CudaJitKernel::compile(forced(g, schedule)));
        which.push_back(v);
      } catch (const std::invalid_argument &) {
        if (variants[v].kind == Kind::Scalar) throw;
      }
    }
    // sum|x| over the same axes, for the rounding bound.
    GenerateOptions baseline{genType::CUDA};
    baseline.schedule = ScheduleMode::Baseline;
    auto magnitude = CudaJitKernel::compile(generate(sum(abs(x), c.axes), baseline));

    std::vector<std::shared_ptr<const Tensor>> sets{x, nn::uniform(c.shape, -1.0f, 1.0f)};
    std::vector<float> reference[2], total[2];
    for (int set : {0, 1}) {
      reference[set].resize(count);
      total[set].resize(count);
      kernels[0].bind_input(0, sets[set]);
      kernels[0].run_into(reference[set]);
      magnitude.bind_input(0, sets[set]);
      magnitude.run_into(total[set]);
    }
    if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
      throw std::runtime_error("both input sets give the same result");
    std::vector<std::optional<std::vector<float>>> first[2];
    first[0].resize(kernels.size());
    first[1].resize(kernels.size());
    std::vector<float> output(count);
    double max_ulps = 0, max_of_bound = 0;
    auto checked = [&](size_t k, int set, size_t reps) {
      const Variant &variant = variants[which[k]];
      kernels[k].bind_input(0, sets[set]);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      if (reps)
        kernels[k].run_batched_into(output, reps);
      else
        kernels[k].run_into(output);
      auto fail = [&](const char *what) {
        std::cerr << "MISMATCH " << variant.name << ' ' << text(c.shape) << " axes " << text(c.axes)
                  << ": " << what << '\n';
        std::exit(1);
      };
      const bool tree = variant.kind == Kind::FastTree || variant.kind == Kind::Tree;
      if (!tree) {
        if (std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0)
          fail("differs from scalar256");
      } else {
        auto &seen = first[set][k];
        if (!seen)
          seen = output;
        else if (std::memcmp(output.data(), seen->data(), count * sizeof(float)) != 0)
          fail("a repeated call changed bits");
        for (size_t i = 0; i < count; ++i) {
          const double difference = std::abs(double(output[i]) - double(reference[set][i]));
          const double scale = c.mean ? double(terms) : 1.0;
          // Both orders round each of at most n - 1 adds; a mean rounds once more.
          const double bound = 2.0 * double(terms) * 0x1p-24 * double(total[set][i]) * 1.01 / scale +
                               2.0 * 0x1p-24 * std::abs(double(reference[set][i]));
          if (!(difference <= bound)) fail("outside the rounding bound");
          if (bound > 0) max_of_bound = std::max(max_of_bound, difference / bound);
          max_ulps = std::max(max_ulps,
                              double(std::llabs(ordered(output[i]) - ordered(reference[set][i]))));
        }
      }
      return kernels[k].timings().execution_ms;
    };
    std::vector<size_t> reps(kernels.size());
    for (size_t k = 0; k < kernels.size(); ++k)
      reps[k] = std::clamp<size_t>(size_t(20.0 / std::max(checked(k, 0, 0), 1e-4)), 1, 2000);
    std::vector<std::vector<double>> times(kernels.size());
    for (int i = -1; i < 7; ++i)
      for (size_t p = 0; p < kernels.size(); ++p) {
        const size_t k = (size_t(i + 1) + p) % kernels.size();
        const double ms = checked(k, (i + 2) % 2, reps[k]);
        if (i >= 0) times[k].push_back(ms / double(reps[k]));
      }
    std::vector<double> t(variants.size(), std::numeric_limits<double>::quiet_NaN());
    for (size_t k = 0; k < kernels.size(); ++k) t[which[k]] = median(times[k]);
    std::cout << c.group << ',' << (c.mean ? "mean" : "sum") << ',' << text(c.shape) << ','
              << text(c.axes) << ',' << count << ',' << terms << std::fixed << std::setprecision(5);
    for (double ms : t) std::cout << ',' << ms;
    std::cout << ",\"" << default_plan << "\",\"" << fast_plan << "\"," << std::setprecision(0)
              << max_ulps << ',' << std::setprecision(3) << max_of_bound << std::endl;
  }
  return 0;
}
