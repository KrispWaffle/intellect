// What search_schedule (#3) selects for a few plans, and what the selection
// gains. Each row searches one requested plan with the cache off and prints
// the search's own times: medians of three rotated rounds, each plan checked
// bit for bit against the requested one on poisoned outputs before timing.
//   intellect search_bench.cpp [--cuda] > run1.csv
// CPU rows set the thread count they name. Run with nothing else on the
// machine, and --cuda with nothing else on the GPU.
#include "intellect.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>

namespace {
std::string schedules(const KernelPlan &plan) {
  std::string text;
  for (const auto &stage : plan.stages) {
    const auto &s = stage.schedule;
    if (!text.empty()) text += ' ';
    text += schedule_name(s.kind);
    if (s.kind == ScheduleKind::CudaMatmul) text += std::to_string(s.tile_m);
    else if (s.output_block) text += std::to_string(s.output_block);
    else if (s.reduction_chunk) text += std::to_string(s.reduction_chunk);
  }
  return text;
}

void row(const std::string &name, const std::shared_ptr<Tensor> &expr, Backend backend,
         ScheduleMode mode, unsigned threads) {
  GenerateOptions options{backend};
  options.schedule = mode;
  const auto requested = generate(expr, options);
  if (backend != Backend::CUDA) set_cpu_threads(threads);
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  search.budget = std::chrono::seconds(120);
  const auto start = std::chrono::steady_clock::now();
  const auto found = search_schedule(requested, {}, search);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (!found.complete) throw std::runtime_error(name + ": the search ran out of budget");
  const char *backends[] = {"llvm", "c", "asm", "cuda", "wgsl"};
  std::cout << name << ',' << backends[static_cast<int>(backend)] << ','
            << (mode == ScheduleMode::Baseline ? "Baseline" : "Default") << ','
            << (backend == Backend::CUDA ? 0 : threads) << ',' << schedules(requested.plan) << ','
            << schedules(found.kernel.plan) << ',' << std::setprecision(4) << found.requested_ms << ','
            << found.selected_ms << ',' << std::setprecision(3) << found.requested_ms / found.selected_ms
            << ',' << found.measured << ',' << found.rejected << ',' << std::setprecision(2) << seconds
            << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  const bool cuda = argc == 2 && std::string(argv[1]) == "--cuda";
  if (argc != 1 && !cuda) {
    std::cerr << "usage: search_bench [--cuda]\n";
    return 2;
  }
  nn::manual_seed(42);
  auto uniform = [](std::vector<int> shape) { return nn::uniform(std::move(shape), -1.0f, 1.0f); };
  std::cout << "case,backend,mode,threads,requested,selected,requested_ms,selected_ms,speedup,"
               "measured,rejected,search_s\n";
  if (cuda) {
    for (int n : {256, 1024})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        row("matmul " + std::to_string(n) + "^3", matmul(uniform({n, n}), uniform({n, n})),
            Backend::CUDA, mode, 0);
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      row("max rows [4096 x 1024]", max(uniform({4096, 1024}), {1}), Backend::CUDA, mode, 0);
      row("attention scores [12 x 256 x 64]",
          matmul(uniform({12, 256, 64}), uniform({12, 64, 256})), Backend::CUDA, mode, 0);
    }
    return 0;
  }
  for (unsigned threads : {1u, 16u}) {
    for (auto backend : {Backend::C, Backend::LLVM})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        row("matmul 512^3", matmul(uniform({512, 512}), uniform({512, 512})), backend, mode, threads);
    // The shapes board card #89 lists, where the LLVM block table loses to scalar.
    for (auto [m, k, n] : {std::tuple{300, 17, 300}, {24, 24, 24}})
      row("matmul " + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n),
          matmul(uniform({m, k}), uniform({k, n})), Backend::LLVM, ScheduleMode::Default, threads);
    for (auto backend : {Backend::C, Backend::LLVM})
      row("conv2d 8x16x32x32 3x3 to 32", nn::conv2d(uniform({8, 16, 32, 32}), uniform({32, 16, 3, 3})),
          backend, ScheduleMode::Baseline, threads);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "search_bench: " << e.what() << '\n';
  return 1;
}
