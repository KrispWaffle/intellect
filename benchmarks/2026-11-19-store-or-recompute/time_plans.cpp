#include "cases.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>

namespace {
std::uint64_t hash_bits(const std::vector<float> &values) {
  std::uint64_t h = 1469598103934665603ull;
  for (float v : values) {
    h ^= std::bit_cast<std::uint32_t>(v);
    h *= 1099511628211ull;
  }
  return h;
}
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "usage: time_plans KEYS C|LLVM|ASM|CUDA|WGSL SAMPLES\n";
    return 2;
  }
  const std::string backend_name = argv[2];
  const int samples = std::stoi(argv[3]);
  std::set<std::pair<std::string, std::string>> wanted;
  std::ifstream keys(argv[1]);
  for (std::string line; std::getline(keys, line);) {
    const auto a = line.find('\t'), b = line.find('\t', a + 1), c = line.find('\t', b + 1);
    if (line.empty() || line[0] == '#' || line.substr(a + 1, b - a - 1) != backend_name)
      continue;
    wanted.insert({line.substr(0, a), line.substr(b + 1, c == std::string::npos ? c : c - b - 1)});
  }
  CompileOptions options;
  options.backend = backend_name == "LLVM" ? Backend::LLVM : backend_name == "ASM" ? Backend::ASM
                    : backend_name == "CUDA" ? Backend::CUDA : backend_name == "WGSL" ? Backend::WGSL
                                                                                      : Backend::C;
  options.device = backend_name == "CUDA" ? Device::cuda() : backend_name == "WGSL" ? Device::webgpu() : Device::cpu();
  for (const auto &[key, graph] : store_or_recompute::all_graphs())
    for (const char *mode : {"Baseline", "Default"}) {
      if (!wanted.count({key, mode}))
        continue;
      options.graph = GraphCompileOptions{};
      options.graph->schedule = std::string(mode) == "Baseline" ? ScheduleMode::Baseline : ScheduleMode::Default;
      std::printf("%s\t%s\t%s\t", key.c_str(), backend_name.c_str(), mode);
      try {
        auto kernel = Kernel::compile(graph(), options);
        const size_t count = checked_numel(kernel.generated().plan.root->shape);
        std::vector<float> out(count);
        auto run = [&](size_t reps) {
          if (backend_name == "CUDA") {
            kernel.cuda().run_batched_into(out, reps);
            return kernel.cuda().timings().execution_ms / double(reps);
          }
          const auto start = std::chrono::steady_clock::now();
          for (size_t r = 0; r < reps; r++)
            kernel.run_into(out);
          return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() /
                 double(reps);
        };
        std::fill(out.begin(), out.end(), std::bit_cast<float>(0x7fc00001u));
        run(1);
        const auto first = out;
        std::fill(out.begin(), out.end(), std::bit_cast<float>(0x7fc00002u));
        const double once = run(1);
        if (std::memcmp(first.data(), out.data(), count * sizeof(float)) != 0)
          throw std::runtime_error("the output differs between two runs: a value is not written");
        const size_t reps = count == 0 ? 1 : std::clamp<size_t>(size_t(5.0 / std::max(once, 1e-4)), 1, 200000);
        std::vector<double> times;
        for (int s = 0; s < samples; s++)
          times.push_back(run(reps));
        std::sort(times.begin(), times.end());
        std::printf("%.6f\t%.6f\t%.6f\t%zu stages\t%016llx\n", times[times.size() / 2], times.front(),
                    times.back(), kernel.generated().plan.stages.size(),
                    static_cast<unsigned long long>(hash_bits(out)));
      } catch (const std::exception &e) {
        std::printf("throws: %s\n", e.what());
      }
      std::fflush(stdout);
    }
}
