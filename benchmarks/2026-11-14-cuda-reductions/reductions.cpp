// CUDA reductions under today's library, for retuning cuda_reduction in the
// default recipe (#95). Ported from
// benchmarks/2026-11-13-cuda-reduction-tile/reduction_tile.cpp without its
// handwritten tile, which no longer exists. Each case is one reduction of a
// stored input.
//   scalar256   StageSchedule{}, what Baseline plans
//   local32     {Local, 0, 32}: the scalar stage in 32-thread blocks
//   r64x32      reduction_tile(stage), its default 64 outputs by 32 terms
//   r64x64      reduction_tile(stage, 64, 64)
//   r128x32     reduction_tile(stage, 128, 32)
//   tree        tree_reduction_schedule(threads, blocks) from a copy of the
//               lane rule in cuda_reduction (src/compiler/recipe.cpp), where
//               that rule picks a tree
//   tree2       the same tree with twice the threads: twice the threads of a
//               block, or at 1,024 twice the blocks
// A variant that is not legal for a case, or a tree where the rule picks
// none, is nan. At startup the program checks, on every case of every set,
// that the copied rule picks a tree exactly where Default plans one and that
// both print the same schedule_text.
// Sets: trailing, the 119 reductions of the 2026-11-13 sweep, over trailing
// axes; strided, sums of T terms over axis 0 of [T, O] for card #95's
// regression at 1,024 sums of 63 and 64 terms, plus mean, min and max at
// [64, 1024]; all, both; smoke, six of them; none, compile only.
// Every row is timed with GPU events: medians of 7 samples after one warm-up,
// variant order rotating, each sample a batch of about 20 ms. Each call reads
// the other of two input sets than the call before, terms in [-1, 1] and in
// [0, 2], so a call that launches nothing or skips its stores leaves the other
// set's result or a stale one and fails. Every
// variant but a tree of a sum or mean must match scalar256 bit for bit; such a
// tree must repeat its own first result bit for bit and stay within
// 2 n u sum|x| (u = 2^-24) of scalar256. A mismatch exits 1.
// The program takes /tmp/intellect-quiet.lock shared while it compiles a row
// and, with /tmp/intellect-gpu.lock, exclusive while it times one; once
// exclusive it keeps both across rows for up to 240 s.
// other_cpus is how many CPUs other processes kept busy while the row was
// timed.
//   intellect reductions.cpp [--set trailing|strided|all|smoke|none] > out.csv
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sys/file.h>
#include <unistd.h>
#include <vector>

namespace {
class MachineLocks {
public:
  enum Mode { Free, Compiling, Timing };
  MachineLocks() : quiet(open_lock("/tmp/intellect-quiet.lock")), gpu(open_lock("/tmp/intellect-gpu.lock")) {}
  // Once exclusive, both locks stay exclusive across rows for up to
  // max_exclusive, so the sweep does not queue for them again behind every
  // other job on each row.
  void hold(Mode mode) {
    const auto now = std::chrono::steady_clock::now();
    if (exclusive && mode != Free && (mode == Timing || now - exclusive_since < max_exclusive))
      return;
    lock(gpu, LOCK_UN);
    lock(quiet, LOCK_UN);
    exclusive = false;
    if (mode == Compiling) lock(quiet, LOCK_SH);
    if (mode == Timing) {
      lock(quiet, LOCK_EX);
      lock(gpu, LOCK_EX);
      exclusive = true;
      exclusive_since = std::chrono::steady_clock::now();
    }
  }

private:
  static constexpr auto max_exclusive = std::chrono::seconds(240);
  int quiet, gpu;
  bool exclusive = false;
  std::chrono::steady_clock::time_point exclusive_since;
  static int open_lock(const char *path) {
    const int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path + ": " + std::strerror(errno));
    return fd;
  }
  static void lock(int fd, int operation) {
    while (flock(fd, operation) != 0)
      if (errno != EINTR) throw std::runtime_error(std::string("flock: ") + std::strerror(errno));
  }
};

// CPU seconds every process has used since boot, from /proc/stat; 0 where
// that file is missing.
double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  // user nice system idle iowait irq softirq steal: all but idle and iowait.
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}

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
  const char *set, *group;
  std::vector<int> shape, axes;
  Reduce op = Reduce::Sum;
};
struct Tree {
  int threads, blocks;
};
struct Variant {
  const char *name;
  std::function<std::optional<StageSchedule>(const StagePlan &, const std::optional<Tree> &)> schedule;
  bool tree = false;
};
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

std::string text(const std::vector<int> &v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "x" : "") + std::to_string(v[i]);
  return s;
}

std::uint64_t outputs(const Case &c) {
  std::uint64_t n = 1;
  for (size_t d = 0; d < c.shape.size(); ++d)
    if (std::find(c.axes.begin(), c.axes.end(), int(d)) == c.axes.end()) n *= std::uint64_t(c.shape[d]);
  return n;
}
std::uint64_t terms(const Case &c) {
  std::uint64_t n = 1;
  for (int axis : c.axes) n *= std::uint64_t(c.shape[size_t(axis)]);
  return n;
}
// Adjacent reduction axes followed only by dimensions of 1.
bool trailing(const Case &c) {
  for (size_t i = 1; i < c.axes.size(); ++i)
    if (c.axes[i] != c.axes[0] + int(i)) return false;
  for (size_t d = size_t(c.axes.back()) + 1; d < c.shape.size(); ++d)
    if (c.shape[d] != 1) return false;
  return true;
}

// A copy of the tree rule and lane rule of cuda_reduction, so that the tree
// columns stay what today's Default plans after the recipe changes.
std::optional<Tree> default_tree(const Case &c) {
  const std::uint64_t n = outputs(c), k = terms(c);
  const bool along = trailing(c);
  if (!n || k < 32 || (!along && n > 1024)) return std::nullopt;
  int threads = 32, blocks = 1;
  const bool narrow = !along && n >= 256;
  while (!narrow && threads < 1024 && n * threads * 2 <= 65536 && std::uint64_t(threads) * 16 <= k)
    threads *= 2;
  while (threads == 1024 && blocks < 32 && n * threads * blocks * 2 <= 65536 &&
         std::uint64_t(threads) * blocks * 16 <= k)
    blocks *= 2;
  return Tree{threads, blocks};
}

std::optional<Tree> doubled(const std::optional<Tree> &tree) {
  if (!tree) return std::nullopt;
  if (tree->threads < 1024) return Tree{tree->threads * 2, tree->blocks};
  if (tree->blocks < 32) return Tree{1024, tree->blocks * 2};
  return std::nullopt;
}

std::shared_ptr<Tensor> reduce(const Case &c, const std::shared_ptr<Tensor> &t) {
  switch (c.op) {
  case Reduce::Sum: return sum(t, c.axes);
  case Reduce::Mean: return mean(t, c.axes);
  case Reduce::Min: return min(t, c.axes);
  default: return max(t, c.axes);
  }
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

std::vector<Case> trailing_cases() {
  const char *set = "trailing";
  const std::vector<int> all{0, 1};
  std::vector<Case> cases;
  for (auto shape : {std::vector<int>{65536, 64}, {131072, 64}, {4096, 32}, {16384, 256}, {65536, 256}})
    cases.push_back({set, "cited", shape, {1}});
  for (Reduce op : {Reduce::Sum, Reduce::Mean}) cases.push_back({set, "strict sums", {1024, 1024}, {1}, op});
  for (auto shape : {std::vector<int>{64, 8192}, {4096, 256}, {257, 513}, {1024, 64}, {1024, 256},
                     {1024, 4096}, {1024, 32}, {1024, 63}, {4096, 63}})
    cases.push_back({set, "strict sums", shape, {1}});
  cases.push_back({set, "strict sums", {1023, 1025}, all});
  for (int n : {2, 4, 8, 16, 32, 64, 128, 256, 512}) cases.push_back({set, "one output", {n, n}, all});
  for (int n : {1, 2, 3, 31}) cases.push_back({set, "one output", {1, n}, all});
  cases.push_back({set, "one output", {512, 512}, all, Reduce::Mean});
  for (int outputs : {32, 1024, 4096, 65536})
    for (int terms : {2, 4, 8, 16, 31})
      cases.push_back({set, "below 32 terms", {outputs, terms}, {1}});
  for (int terms : {32, 64})
    for (int outputs = 1024; outputs <= 262144; outputs *= 2)
      cases.push_back({set, "outputs", {outputs, terms}, {1}});
  for (int outputs : {4096, 65536})
    for (int terms : {33, 63, 65, 100, 256})
      cases.push_back({set, "terms", {outputs, terms}, {1}});
  for (auto shape : {std::vector<int>{1000, 64}, {4097, 64}, {65537, 64}, {100000, 64}, {65537, 33},
                     {100000, 100}, {4097, 32}, {33, 4096}})
    cases.push_back({set, "ragged outputs", shape, {1}});
  for (auto shape : {std::vector<int>{256, 256, 64}, {64, 1024, 64}, {100, 41, 64}, {16, 4096, 32}})
    cases.push_back({set, "rank 3", shape, {2}});
  for (auto shape : {std::vector<int>{4096, 8, 8}, {65536, 8, 8}, {65537, 4, 16}, {16384, 16, 16}})
    cases.push_back({set, "rank 3", shape, {1, 2}});
  for (Reduce op : {Reduce::Mean, Reduce::Min, Reduce::Max}) {
    for (auto shape : {std::vector<int>{65536, 64}, {131072, 64}, {4096, 32}, {16384, 256}, {65537, 64},
                       {4096, 100}})
      cases.push_back({set, "kinds", shape, {1}, op});
    cases.push_back({set, "kinds", {256, 256, 64}, {2}, op});
    cases.push_back({set, "kinds", {65536, 8, 8}, {1, 2}, op});
  }
  return cases;
}

std::vector<Case> strided_cases() {
  std::vector<Case> cases;
  for (int t : {16, 32, 48, 63, 64, 65, 96, 128, 256, 1024})
    for (int o : {256, 512, 1024, 2048, 4096})
      cases.push_back({"strided", "sums", {t, o}, {0}});
  for (Reduce op : {Reduce::Mean, Reduce::Min, Reduce::Max})
    cases.push_back({"strided", "kinds", {64, 1024}, {0}, op});
  return cases;
}

std::vector<Case> smoke_cases() {
  return {{"trailing", "smoke", {4096, 32}, {1}},
          {"trailing", "smoke", {1000, 64}, {1}},
          {"trailing", "smoke", {512, 512}, {0, 1}},
          {"trailing", "smoke", {65536, 64}, {1}, Reduce::Max},
          {"strided", "smoke", {64, 1024}, {0}},
          {"strided", "smoke", {16, 2048}, {0}, Reduce::Mean}};
}

// The copied rule must pick the tree Default plans, on every case.
void check_tree_rule() {
  std::vector<Case> cases = trailing_cases(), strided = strided_cases();
  cases.insert(cases.end(), strided.begin(), strided.end());
  for (const auto &c : cases) {
    GeneratedKernel planned = generate(reduce(c, zeros(c.shape)), {genType::CUDA});
    const StageSchedule &chosen = reduction(planned).schedule;
    const auto tree = default_tree(c);
    const bool plans = cuda_tree(chosen).has_value();
    if (plans != tree.has_value() ||
        (tree && schedule_text(tree_reduction_schedule(tree->threads, tree->blocks)) != schedule_text(chosen))) {
      std::cerr << "TREE RULE " << name(c.op) << ' ' << text(c.shape) << " axes " << text(c.axes)
                << ": Default plans \"" << schedule_text(chosen) << "\", the copied rule "
                << (tree ? schedule_text(tree_reduction_schedule(tree->threads, tree->blocks)) : "no tree") << '\n';
      std::exit(1);
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  const std::string set = argc == 3 && std::string(argv[1]) == "--set" ? argv[2] : "all";
  const std::vector<std::string> sets{"trailing", "strided", "all", "smoke", "none"};
  if ((argc != 1 && argc != 3) || std::find(sets.begin(), sets.end(), set) == sets.end()) {
    std::cerr << "usage: reductions [--set trailing|strided|all|smoke|none]\n";
    return 2;
  }
  // run_passes.sh compiles the program with this.
  if (set == "none") return 0;
  MachineLocks locks;
  locks.hold(MachineLocks::Compiling);
  check_tree_rule();
  std::vector<Case> cases;
  if (set == "trailing" || set == "all") cases = trailing_cases();
  if (set == "strided" || set == "all")
    for (auto &c : strided_cases()) cases.push_back(c);
  if (set == "smoke") cases = smoke_cases();
  nn::manual_seed(7);

  const auto local32 = [](const StagePlan &, const std::optional<Tree> &) {
    StageSchedule s;
    s.transforms = {{TransformKind::Local, 0, 32}};
    return std::optional<StageSchedule>(s);
  };
  const auto tile = [](int n, int steps) {
    return [=](const StagePlan &stage, const std::optional<Tree> &) {
      return std::optional<StageSchedule>(reduction_tile(stage, n, steps));
    };
  };
  const auto tree = [](const StagePlan &, const std::optional<Tree> &t) {
    return t ? std::optional<StageSchedule>(tree_reduction_schedule(t->threads, t->blocks)) : std::nullopt;
  };
  const auto tree2 = [&](const StagePlan &stage, const std::optional<Tree> &t) { return tree(stage, doubled(t)); };
  const std::vector<Variant> variants{
      {"scalar256", [](const StagePlan &, const std::optional<Tree> &) { return std::optional(StageSchedule{}); }},
      {"local32", local32},
      {"r64x32", tile(64, 32)},
      {"r64x64", tile(64, 64)},
      {"r128x32", tile(128, 32)},
      {"tree", tree, true},
      {"tree2", tree2, true}};

  std::cout << "set,group,op,shape,axes,outputs,terms";
  for (const auto &v : variants) std::cout << ',' << v.name << "_ms";
  std::cout << ",tree_plan,tree2_plan,default_plan,default_reason,tree_max_of_bound,other_cpus\n";
  using Clock = std::chrono::steady_clock;
  for (const auto &c : cases) {
    const auto row0 = Clock::now();
    locks.hold(MachineLocks::Compiling);
    auto x = nn::uniform(c.shape, -1.0f, 1.0f);
    // The second set's terms average 1 where the first's average 0, so for up
    // to millions of terms the results a tree sum may round to for one set
    // exclude the other set's and zero, and a stale or missing store fails.
    std::vector<std::shared_ptr<const Tensor>> sets{x, nn::uniform(c.shape, 0.0f, 2.0f)};
    auto out = reduce(c, x);
    GenerateOptions baseline{genType::CUDA};
    baseline.schedule = ScheduleMode::Baseline;
    GeneratedKernel g = generate(out, baseline);
    GeneratedKernel planned = generate(out, {genType::CUDA});
    const StagePlan &chosen = reduction(planned);
    const auto lanes = default_tree(c);
    auto plan_text = [](const std::optional<Tree> &t) {
      return t ? schedule_text(tree_reduction_schedule(t->threads, t->blocks)) : std::string();
    };
    const bool sums = c.op == Reduce::Sum || c.op == Reduce::Mean;
    const size_t n = terms(c);
    const size_t count = g.bindings.back().numel;

    std::vector<CudaJitKernel> kernels;
    std::vector<size_t> which;
    for (size_t v = 0; v < variants.size(); ++v) {
      try {
        const auto schedule = variants[v].schedule(reduction(g), lanes);
        if (!schedule) continue;
        kernels.push_back(CudaJitKernel::compile(forced(g, *schedule)));
        which.push_back(v);
      } catch (const std::invalid_argument &) {
        if (v == 0) throw;
      }
    }
    // sum|x| over the same axes, for a tree sum's rounding bound.
    auto magnitude = CudaJitKernel::compile(generate(sum(abs(x), c.axes), baseline));
    const auto compiled = Clock::now();

    locks.hold(MachineLocks::Timing);
    const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
    const auto timed0 = Clock::now();
    std::vector<float> reference[2], total[2];
    for (int s : {0, 1}) {
      reference[s].resize(count);
      total[s].resize(count);
      kernels[0].bind_input(0, sets[s]);
      kernels[0].run_into(reference[s]);
      magnitude.bind_input(0, sets[s]);
      magnitude.run_into(total[s]);
    }
    if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
      throw std::runtime_error("both input sets give the same result");
    std::vector<std::optional<std::vector<float>>> first[2];
    first[0].resize(kernels.size());
    first[1].resize(kernels.size());
    std::vector<float> output(count);
    double max_of_bound = 0;
    auto checked = [&](size_t k, int s, size_t reps) {
      const Variant &variant = variants[which[k]];
      kernels[k].bind_input(0, sets[s]);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      if (reps)
        kernels[k].run_batched_into(output, reps);
      else
        kernels[k].run_into(output);
      auto fail = [&](const char *what) {
        std::cerr << "MISMATCH " << variant.name << ' ' << name(c.op) << ' ' << text(c.shape) << " axes "
                  << text(c.axes) << ": " << what << '\n';
        std::exit(1);
      };
      if (!(variant.tree && sums)) {
        if (std::memcmp(output.data(), reference[s].data(), count * sizeof(float)) != 0)
          fail("differs from scalar256");
      } else {
        auto &seen = first[s][k];
        if (!seen)
          seen = output;
        else if (std::memcmp(output.data(), seen->data(), count * sizeof(float)) != 0)
          fail("a repeated call changed bits");
        for (size_t i = 0; i < count; ++i) {
          const double difference = std::abs(double(output[i]) - double(reference[s][i]));
          const double scale = c.op == Reduce::Mean ? double(n) : 1.0;
          // Both orders round each of at most n - 1 adds; a mean rounds once more.
          const double bound = 2.0 * double(n) * 0x1p-24 * double(total[s][i]) * 1.01 / scale +
                               2.0 * 0x1p-24 * std::abs(double(reference[s][i]));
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
    const double wall = std::chrono::duration<double>(Clock::now() - timed0).count();
    // clock() counts every thread of this process, so the rest is others'.
    const double other_cpus =
        wall > 0 ? std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall)
                 : 0.0;
    locks.hold(MachineLocks::Free);

    std::vector<double> t(variants.size(), std::numeric_limits<double>::quiet_NaN());
    for (size_t k = 0; k < kernels.size(); ++k) t[which[k]] = median(times[k]);
    std::cout << c.set << ',' << c.group << ',' << name(c.op) << ',' << text(c.shape) << ',' << text(c.axes) << ','
              << count << ',' << n << std::fixed << std::setprecision(6);
    for (double ms : t) std::cout << ',' << ms;
    std::cout << ",\"" << plan_text(lanes) << "\",\"" << plan_text(doubled(lanes)) << "\",\""
              << schedule_text(chosen.schedule) << "\",\"" << chosen.reason << "\"," << std::setprecision(3)
              << max_of_bound << ',' << std::setprecision(2) << other_cpus << std::endl;
    std::cerr << name(c.op) << ' ' << text(c.shape) << " axes " << text(c.axes) << ": compile "
              << std::setprecision(2) << std::chrono::duration<double>(compiled - row0).count() << " s, timed "
              << wall << " s\n";
  }
  return 0;
}
