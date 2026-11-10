// Before/after timing for #63: the Default plan of a 2D, a batch-1 and two
// attention matmuls on C (1 and 16 threads) and LLVM, with whichever
// intellect build compiles it. Each row is one warmup then a fixed 7 timed
// run_into calls into a NaN-poisoned output; the output of every timed call
// must equal the build's Baseline plan bit for bit. Compare builds by running
// their CLIs alternately:
//   intellect headline_bench.cpp > run.csv
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Case { std::string name; std::vector<int> a, b; };

std::string plan_text(const GeneratedKernel &g) {
  std::string text;
  for (const auto &s : g.plan.stages) {
    if (!s.compute || s.compute->op != Op::MATMUL) continue;
    text += schedule_name(s.schedule.kind);
    if (s.schedule.output_block) text += std::to_string(s.schedule.output_block);
  }
  return text;
}
} // namespace

int main() try {
  const std::vector<Case> cases = {
      {"2d", {1024, 1024}, {1024, 1024}},
      {"batch1", {1, 1024, 1024}, {1, 1024, 1024}},
      {"attention_qk", {12, 512, 64}, {12, 64, 512}},
      {"attention_pv", {12, 512, 512}, {12, 512, 64}},
  };
  constexpr int rounds = 7;
  std::cout << "case,backend,threads,plan,min_ms,median_ms\n";
  for (const auto &c : cases) {
    nn::manual_seed(11);
    auto a = nn::uniform(c.a, -1.0f, 1.0f), b = nn::uniform(c.b, -1.0f, 1.0f);
    for (auto backend : {genType::C, genType::LLVM}) {
      CompileOptions options;
      options.device = Device::cpu();
      options.backend = backend;
      options.graph = GraphCompileOptions{};
      options.graph->schedule = ScheduleMode::Baseline;
      set_cpu_threads(0);
      auto baseline = Kernel::compile(matmul(a, b), options);
      std::vector<float> expected = baseline.run();
      options.graph->schedule = ScheduleMode::Default;
      auto kernel = Kernel::compile(matmul(a, b), options);
      std::vector<float> out(expected.size());
      // LLVM kernels run on one thread whatever set_cpu_threads says.
      for (unsigned threads : backend == genType::C ? std::vector<unsigned>{1, 0} : std::vector<unsigned>{1}) {
        set_cpu_threads(threads);
        std::vector<double> times;
        for (int r = -1; r < rounds; ++r) {
          std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
          const auto start = Clock::now();
          kernel.run_into(out);
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
          if (std::memcmp(out.data(), expected.data(), out.size() * sizeof(float)) != 0)
            throw std::runtime_error(c.name + ": Default differs from Baseline");
          if (r >= 0) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        std::cout << c.name << ',' << (backend == genType::C ? "c" : "llvm") << ','
                  << (threads ? std::to_string(threads) : std::string("all")) << ',' << plan_text(kernel.generated()) << ','
                  << std::fixed << std::setprecision(2) << times.front() << ',' << times[rounds / 2]
                  << std::endl;
      }
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "headline_bench: " << e.what() << '\n';
  return 1;
}
