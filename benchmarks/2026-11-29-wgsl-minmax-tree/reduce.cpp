// Times one WebGPU min or max over the last axis under Default, whole calls
// from the host, and checks every call's output bit for bit against a host
// fold. Usage: reduce min|max ROWS TERMS ROUNDS [baseline]; the warm-up lasts
// REDUCE_WARMUP_SECONDS, 1 by default.
#include "intellect.hpp"
#include "compiler/schedule.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>

int main(int argc, char **argv) {
  try {
    if (argc != 5 && argc != 6) throw std::runtime_error("usage: reduce min|max ROWS TERMS ROUNDS [baseline]");
    const bool min = std::string(argv[1]) == "min";
    const int rows = std::stoi(argv[2]), terms = std::stoi(argv[3]), rounds = std::stoi(argv[4]);
    std::mt19937 random(1);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> values(size_t(rows) * size_t(terms));
    for (float &v : values) v = normal(random);
    std::vector<float> want(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      float acc = values[size_t(r) * terms];
      for (int k = 1; k < terms; ++k) {
        const float v = values[size_t(r) * terms + k];
        acc = (min ? acc < v : acc > v) ? acc : v;
      }
      want[size_t(r)] = acc;
    }
    auto x = tensor({rows, terms}, values);
    CompileOptions options{Device::webgpu()};
    options.graph = GraphCompileOptions{};
    options.graph->schedule = argc == 6 ? ScheduleMode::Baseline : ScheduleMode::Default;
    auto kernel = Kernel::compile(reduce(x, min ? ReduceKind::Min : ReduceKind::Max, std::vector<int>{1}), options);
    auto out = kernel.run();
    auto checked_call = [&] {
      std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
      const auto start = std::chrono::steady_clock::now();
      kernel.run_into(out);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      for (size_t i = 0; i < out.size(); ++i)
        if (std::bit_cast<std::uint32_t>(out[i]) != std::bit_cast<std::uint32_t>(want[i]))
          throw std::runtime_error("output " + std::to_string(i) + " differs from the host fold");
      return ms;
    };
    const char *warmup = std::getenv("REDUCE_WARMUP_SECONDS");
    const std::chrono::duration<double> warmup_length(warmup ? std::stod(warmup) : 1.0);
    for (const auto warm = std::chrono::steady_clock::now();
         std::chrono::steady_clock::now() - warm < warmup_length;)
      checked_call();
    std::vector<double> ms;
    for (int r = 0; r < rounds; ++r) ms.push_back(checked_call());
    std::sort(ms.begin(), ms.end());
    std::printf("%s [%d, %d]: median %.4f ms, fastest %.4f ms, %d rounds, schedule %s\n", argv[1], rows, terms,
                ms[ms.size() / 2], ms.front(), rounds,
                schedule_text(kernel.generated().launches.at(0).schedule).c_str());
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "reduce: " << e.what() << '\n';
    return 1;
  }
}
