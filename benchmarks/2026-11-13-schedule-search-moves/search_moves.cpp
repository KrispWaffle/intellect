// What search_schedule selects when it searches loop transformations (#93
// step 5): one row per search, with the requested and the selected plan, the
// search's own times (medians of three rotated rounds, each plan checked
// against the requested one on poisoned outputs before timing), and how far
// the search got. `moves` is 0 where the search kept the requested plan, 1
// where every stage's selected schedule is the requested one or a move of its
// first round (one move from the requested schedule or from the scalar
// stage: a seed or a single step), and 2+ where a stage's is further away.
// The cache is off, so every search measures. The two plan columns are
// quoted: a schedule's text holds commas.
//   intellect search_moves.cpp cpu > cpu-run1.csv
//   intellect search_moves.cpp cuda > cuda-run1.csv
// Each kernel is searched under Baseline and under Default with the default
// budget of 10 s, and again with 60 s if that search ran out of budget. CPU
// rows set the thread count they name. Run with nothing else on the machine,
// and cuda with nothing else on the GPU.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
std::string schedules(const KernelPlan &plan) {
  std::string text;
  for (const auto &stage : plan.stages) {
    const auto &s = stage.schedule;
    if (!text.empty()) text += " | ";
    text += schedule_text(s);
    if (s.reduction_chunk) text += " " + std::to_string(s.reduction_chunk);
  }
  return text;
}

// How far the selection is from the requested plan; see the file comment.
const char *distance(const KernelPlan &requested, const KernelPlan &selected, Backend backend,
                     ScheduleMode mode) {
  const SumOrder sums = sum_order(mode, backend);
  bool changed = false, far = false;
  for (size_t stage = 0; stage < requested.stages.size(); ++stage) {
    const StageSchedule &chosen = selected.stages[stage].schedule;
    if (chosen == requested.stages[stage].schedule) continue;
    changed = true;
    auto first = schedule_moves(requested, stage, backend, sums);
    KernelPlan scalar = requested;
    scalar.stages[stage].schedule = {};
    if (!requested.stages[stage].schedule.transforms.empty())
      for (auto &move : schedule_moves(scalar, stage, backend, sums)) first.push_back(std::move(move));
    far = far || std::find(first.begin(), first.end(), chosen) == first.end();
  }
  return !changed ? "0" : far ? "2+" : "1";
}

using Build = std::function<std::shared_ptr<Tensor>()>;

bool search(const std::string &name, const Build &build, Backend backend, ScheduleMode mode,
            unsigned threads, int budget_s) {
  GenerateOptions options{backend};
  options.schedule = mode;
  const auto requested = generate(build(), options);
  if (backend != Backend::CUDA) set_cpu_threads(threads);
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  search.budget = std::chrono::seconds(budget_s);
  const auto start = std::chrono::steady_clock::now();
  const auto found = search_schedule(requested, {}, search);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const char *backends[] = {"llvm", "c", "asm", "cuda", "wgsl"};
  std::cout << name << ',' << backends[static_cast<int>(backend)] << ','
            << (mode == ScheduleMode::Baseline ? "Baseline" : "Default") << ','
            << (backend == Backend::CUDA ? 0 : threads) << ',' << budget_s << ','
            << '"' << schedules(requested.plan) << "\",\"" << schedules(found.kernel.plan) << "\","
            << std::setprecision(4) << found.requested_ms << ',' << found.selected_ms << ','
            << std::setprecision(3) << found.requested_ms / found.selected_ms << ',' << found.measured << ','
            << found.rejected << ',' << found.rounds << ','
            << distance(requested.plan, found.kernel.plan, backend, mode) << ','
            << (found.complete ? "yes" : "no") << ',' << std::setprecision(3) << seconds << std::endl;
  return found.complete;
}

void row(const std::string &name, const Build &build, Backend backend, unsigned threads = 0) {
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    if (!search(name, build, backend, mode, threads, 10))
      search(name, build, backend, mode, threads, 60);
}
} // namespace

int main(int argc, char **argv) try {
  const std::string device = argc == 2 ? argv[1] : "";
  if (device != "cpu" && device != "cuda") {
    std::cerr << "usage: search_moves cpu|cuda\n";
    return 2;
  }
  nn::manual_seed(42);
  auto uniform = [](std::vector<int> shape) { return nn::uniform(std::move(shape), -1.0f, 1.0f); };
  // Positive terms, so that no order of a sum leaves the search's tolerance.
  auto positive = [](std::vector<int> shape) { return nn::uniform(std::move(shape), 0.25f, 1.25f); };
  auto mm = [&](std::vector<int> a, std::vector<int> b) {
    return [=] { return matmul(uniform(a), uniform(b)); };
  };
  const Build conv = [&] { return nn::conv2d(uniform({8, 16, 32, 32}), uniform({32, 16, 3, 3})); };
  // A kernel of several stages with moves, for the budget: the loss of a
  // two-layer perceptron: 6 stages under Default and 8 under Baseline on
  // the CPU, 4 and 9 on CUDA.
  const Build loss = [&] {
    auto hidden = relu(matmul(uniform({64, 128}), uniform({128, 256})) + uniform({256}));
    return sum(nn::log_softmax(matmul(hidden, uniform({256, 32})) + uniform({32}), 1), {0, 1});
  };
  std::cout << "case,backend,mode,threads,budget_s,requested,selected,requested_ms,selected_ms,speedup,"
               "measured,rejected,rounds,moves,complete,search_s\n";
  if (device == "cuda") {
    // The kernels of ../2026-11-12-schedule-search.
    for (int n : {256, 1024})
      row("matmul " + std::to_string(n) + "^3", mm({n, n}, {n, n}), Backend::CUDA);
    row("max rows [4096 x 1024]", [&] { return max(uniform({4096, 1024}), {1}); }, Backend::CUDA);
    row("matmul [12 x 256 x 64 x 256]", mm({12, 256, 64}, {12, 64, 256}), Backend::CUDA);
    // Reductions the reduction tile ran faster than Default's trees
    // (../2026-11-13-cuda-reduction-tile).
    row("max rows [65536 x 64]", [&] { return max(uniform({65536, 64}), {1}); }, Backend::CUDA);
    row("sum rows [65536 x 64]", [&] { return sum(positive({65536, 64}), {1}); }, Backend::CUDA);
    // Batches Default leaves scalar although a tile was faster
    // (../2026-11-13-default-recipe/cuda-matmul-rule-*.txt).
    for (auto [m, k] : {std::pair{128, 32}, {128, 64}, {256, 32}})
      row("matmul [12 x " + std::to_string(m) + " x " + std::to_string(k) + " x " + std::to_string(m) + "]",
          mm({12, m, k}, {12, k, m}), Backend::CUDA);
    row("conv2d 8x16x32x32 3x3 to 32", conv, Backend::CUDA);
    // Attention's scores: K is read through its transposed view.
    row("QK^T [12 x 512 x 64 x 512]",
        [&] { return matmul(uniform({12, 512, 64}), transpose(uniform({12, 512, 64}), 1, 2)); }, Backend::CUDA);
    row("perceptron loss [64 x 128 x 256 x 32]", loss, Backend::CUDA);
    return 0;
  }
  for (unsigned threads : {1u, 16u}) {
    // The kernels of ../2026-11-12-schedule-search.
    for (auto backend : {Backend::C, Backend::LLVM})
      row("matmul 512^3", mm({512, 512}, {512, 512}), backend, threads);
    for (auto [m, k, n] : {std::tuple{300, 17, 300}, {24, 24, 24}})
      row("matmul " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n),
          mm({m, k}, {k, n}), Backend::LLVM, threads);
    for (auto backend : {Backend::C, Backend::LLVM})
      row("conv2d 8x16x32x32 3x3 to 32", conv, backend, threads);
  }
  // Matmuls where the recipe's pick was not the fastest recorded variant
  // (../2026-11-13-default-recipe/cpu-matmul-rule.txt), on one thread.
  row("matmul [16 x 300 x 17 x 300]", mm({16, 300, 17}, {16, 17, 300}), Backend::C, 1);
  row("matmul [32 x 12 x 12 x 12]", mm({32, 12, 12}, {32, 12, 12}), Backend::LLVM, 1);
  for (auto backend : {Backend::C, Backend::LLVM})
    row("matmul 256x256x2", mm({256, 256}, {256, 2}), backend, 1);
  // A row sum Default splits.
  for (auto backend : {Backend::C, Backend::LLVM})
    row("sum rows [4096 x 1024]", [&] { return sum(positive({4096, 1024}), {1}); }, backend, 1);
  for (auto backend : {Backend::C, Backend::LLVM})
    row("perceptron loss [64 x 128 x 256 x 32]", loss, backend, 1);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "search_moves: " << e.what() << '\n';
  return 1;
}
