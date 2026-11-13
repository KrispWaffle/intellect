// The handwritten 32x32 CUDA reduction tile (ScheduleKind::CudaReduction)
// against the same tile written as loop transformations (#93). Every case is
// one reduction of a stored input over trailing axes, which is what the
// handwritten tile takes.
//   scalar256   StageSchedule{}, what Baseline plans
//   local32     local(0,32): the scalar stage in 32-thread blocks
//   tile32      the handwritten tile, {ScheduleKind::CudaReduction, 32, 32}
//   r<N>x<S>    reduction_tile(stage, N, S): N outputs to a block, a thread
//               each, and chunks of S terms
//   tree        the tree Default plans, where it plans one
// A variant that is not legal for a case is left out (nan). GPU-event medians
// of 7 samples after one warm-up, variant order rotating. Each call reads the
// other of two input sets than the call before and starts from an output of
// NaN, so a call that launches nothing or skips its stores fails. Every
// variant but a tree of a sum or mean must match scalar256 bit for bit; such
// a tree must repeat its own first result bit for bit and stay within the
// rounding bound of two orders of one sum, 2 n u sum|x| with u = 2^-24.
//   intellect reduction_tile.cpp > tile-pass1.csv
//   intellect reduction_tile.cpp --set probe   ten shapes, to pick the recipe's block and chunk
// Compiles at the commit README.md names, which has both tiles.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <vector>

namespace {
enum class Reduce { Sum, Mean, Min, Max };
const char *name(Reduce r) {
  switch (r) {
  case Reduce::Sum: return "sum";
  case Reduce::Mean: return "mean";
  case Reduce::Min: return "min";
  default: return "max";
  }
}
struct Case {
  const char *group;
  std::vector<int> shape, axes;
  Reduce op = Reduce::Sum;
};
// nullopt where the variant does not apply to the stage.
using Build = std::function<std::optional<StageSchedule>(const StagePlan &)>;
struct Variant {
  const char *name;
  Build schedule;
  bool tree = false;
};
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

std::string text(const std::vector<int> &v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "x" : "") + std::to_string(v[i]);
  return s;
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

Build tile(int outputs, int steps) {
  return [=](const StagePlan &stage) { return reduction_tile(stage, outputs, steps); };
}

} // namespace

int main(int argc, char **argv) {
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  const std::string set = argc == 3 && std::string(argv[1]) == "--set" ? argv[2] : "all";
  const bool probe = set == "probe";
  if ((argc != 1 && argc != 3) || (set != "all" && set != "probe" && set != "none")) {
    std::cerr << "usage: reduction_tile [--set probe|none]\n";
    return 2;
  }
  // run_passes.sh compiles the program with this.
  if (set == "none") return 0;
  nn::manual_seed(7);
  const std::vector<int> all{0, 1};
  std::vector<Case> cases;
  if (probe) {
    for (auto shape : {std::vector<int>{4096, 32}, {4096, 64}, {65536, 32}, {65536, 64}, {131072, 64},
                       {16384, 256}, {65536, 256}, {65537, 64}, {1024, 1024}})
      cases.push_back({"probe", shape, {1}});
    cases.push_back({"probe", {65536, 64}, {1}, Reduce::Max});
  } else {
    // Where the 32x32 tile beat every other strict layout and the tree, and
    // the other sums docs/performance.md cites for it.
    for (auto shape : {std::vector<int>{65536, 64}, {131072, 64}, {4096, 32}, {16384, 256}, {65536, 256}})
      cases.push_back({"cited", shape, {1}});
    // The trailing-axis sums of benchmarks/2026-11-12-cuda-strict-sums.
    for (Reduce op : {Reduce::Sum, Reduce::Mean}) cases.push_back({"strict sums", {1024, 1024}, {1}, op});
    for (auto shape : {std::vector<int>{64, 8192}, {4096, 256}, {257, 513}, {1024, 64}, {1024, 256},
                       {1024, 4096}, {1024, 32}, {1024, 63}, {4096, 63}})
      cases.push_back({"strict sums", shape, {1}});
    cases.push_back({"strict sums", {1023, 1025}, all});
    for (int n : {2, 4, 8, 16, 32, 64, 128, 256, 512}) cases.push_back({"one output", {n, n}, all});
    for (int n : {1, 2, 3, 31}) cases.push_back({"one output", {1, n}, all});
    cases.push_back({"one output", {512, 512}, all, Reduce::Mean});
    for (int outputs : {32, 1024, 4096, 65536})
      for (int terms : {2, 4, 8, 16, 31})
        cases.push_back({"below 32 terms", {outputs, terms}, {1}});
    // 32 and 64 terms from 1,024 to 262,144 outputs.
    for (int terms : {32, 64})
      for (int outputs = 1024; outputs <= 262144; outputs *= 2)
        cases.push_back({"outputs", {outputs, terms}, {1}});
    // Below, at and above a chunk and two, and no multiple of one.
    for (int outputs : {4096, 65536})
      for (int terms : {33, 63, 65, 100, 256})
        cases.push_back({"terms", {outputs, terms}, {1}});
    // Output counts that 32 does not divide, which the recipe pads.
    for (auto shape : {std::vector<int>{1000, 64}, {4097, 64}, {65537, 64}, {100000, 64}, {65537, 33},
                       {100000, 100}, {4097, 32}, {33, 4096}})
      cases.push_back({"ragged outputs", shape, {1}});
    // Rank 3, over the last axis and the last two.
    for (auto shape : {std::vector<int>{256, 256, 64}, {64, 1024, 64}, {100, 41, 64}, {16, 4096, 32}})
      cases.push_back({"rank 3", shape, {2}});
    for (auto shape : {std::vector<int>{4096, 8, 8}, {65536, 8, 8}, {65537, 4, 16}, {16384, 16, 16}})
      cases.push_back({"rank 3", shape, {1, 2}});
    for (Reduce op : {Reduce::Mean, Reduce::Min, Reduce::Max}) {
      for (auto shape : {std::vector<int>{65536, 64}, {131072, 64}, {4096, 32}, {16384, 256}, {65537, 64},
                         {4096, 100}})
        cases.push_back({"kinds", shape, {1}, op});
      cases.push_back({"kinds", {256, 256, 64}, {2}, op});
      cases.push_back({"kinds", {65536, 8, 8}, {1, 2}, op});
    }
  }

  const Build scalar = [](const StagePlan &) { return StageSchedule{}; };
  const Build local32 = [](const StagePlan &) {
    StageSchedule s;
    s.transforms = {{TransformKind::Local, 0, 32}};
    return s;
  };
  const Build handwritten = [](const StagePlan &) {
    return StageSchedule{ScheduleKind::CudaReduction, 32, 32};
  };
  std::vector<Variant> variants{{"scalar256", scalar},      {"local32", local32},
                                {"tile32", handwritten},    {"r32x32", tile(32, 32)},
                                {"r64x32", tile(64, 32)},   {"r128x32", tile(128, 32)},
                                {"r256x32", tile(256, 32)}, {"r64x16", tile(64, 16)},
                                {"r64x64", tile(64, 64)},   {"tree", nullptr, true}};

  std::cout << "group,op,shape,axes,outputs,terms";
  for (const auto &v : variants) std::cout << ',' << v.name << "_ms";
  std::cout << ",default_plan,tree_max_of_bound\n";
  for (const auto &c : cases) {
    auto x = nn::uniform(c.shape, -1.0f, 1.0f);
    auto reduce = [&](const std::shared_ptr<Tensor> &t) {
      switch (c.op) {
      case Reduce::Sum: return sum(t, c.axes);
      case Reduce::Mean: return mean(t, c.axes);
      case Reduce::Min: return min(t, c.axes);
      default: return max(t, c.axes);
      }
    };
    auto out = reduce(x);
    GenerateOptions baseline{genType::CUDA};
    baseline.schedule = ScheduleMode::Baseline;
    GeneratedKernel g = generate(out, baseline);
    GeneratedKernel planned = generate(out, {genType::CUDA});
    const StagePlan &chosen = reduction(planned);
    const std::string default_plan = schedule_text(chosen.schedule) + " " + chosen.reason;
    const bool sums = c.op == Reduce::Sum || c.op == Reduce::Mean;
    size_t terms = 1;
    for (int axis : c.axes) terms *= size_t(c.shape[axis]);
    const size_t count = g.bindings.back().numel;

    std::vector<CudaJitKernel> kernels;
    std::vector<size_t> which;
    for (size_t v = 0; v < variants.size(); ++v) {
      try {
        std::optional<StageSchedule> schedule;
        if (variants[v].tree) {
          if (groups_steps(chosen.schedule)) schedule = chosen.schedule;
        } else {
          schedule = variants[v].schedule(reduction(g));
        }
        if (!schedule) continue;
        kernels.push_back(CudaJitKernel::compile(forced(g, *schedule)));
        which.push_back(v);
      } catch (const std::invalid_argument &) {
        if (v == 0) throw;
      }
    }
    // sum|x| over the same axes, for a tree sum's rounding bound.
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
    double max_of_bound = 0;
    auto checked = [&](size_t k, int set, size_t reps) {
      const Variant &variant = variants[which[k]];
      kernels[k].bind_input(0, sets[set]);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      if (reps)
        kernels[k].run_batched_into(output, reps);
      else
        kernels[k].run_into(output);
      auto fail = [&](const char *what) {
        std::cerr << "MISMATCH " << variant.name << ' ' << name(c.op) << ' ' << text(c.shape)
                  << " axes " << text(c.axes) << ": " << what << '\n';
        std::exit(1);
      };
      if (!(variant.tree && sums)) {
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
          const double scale = c.op == Reduce::Mean ? double(terms) : 1.0;
          // Both orders round each of at most n - 1 adds; a mean rounds once more.
          const double bound = 2.0 * double(terms) * 0x1p-24 * double(total[set][i]) * 1.01 / scale +
                               2.0 * 0x1p-24 * std::abs(double(reference[set][i]));
          if (!(difference <= bound)) fail("outside the rounding bound");
          if (bound > 0) max_of_bound = std::max(max_of_bound, difference / bound);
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
    std::cout << c.group << ',' << name(c.op) << ',' << text(c.shape) << ',' << text(c.axes) << ','
              << count << ',' << terms << std::fixed << std::setprecision(6);
    for (double ms : t) std::cout << ',' << ms;
    std::cout << ",\"" << default_plan << "\"," << std::setprecision(3) << max_of_bound << std::endl;
  }
  return 0;
}
