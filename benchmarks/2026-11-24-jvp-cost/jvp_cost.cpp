// The cost of jvp() against the vjp of the same model and against the
// forward-mode expression written by hand, on the CPU: graph nodes, generated
// stages, generate() time, compile time with no JIT cache, and run time.
//   intellect jvp_cost.cpp --compiles 5 --runs 30 [--row vjp|jvp|forward]
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numbers>
#include <string>
#include <unordered_set>

namespace {
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

size_t nodes(const TensorPtr &root) {
  std::unordered_set<const Tensor *> seen{root.get()};
  std::vector<const Tensor *> stack{root.get()};
  while (!stack.empty()) {
    const Tensor *t = stack.back();
    stack.pop_back();
    for (const auto &s : t->src)
      if (seen.insert(s.get()).second)
        stack.push_back(s.get());
  }
  return seen.size();
}

TensorPtr values(std::vector<int> shape, unsigned seed, float scale) {
  std::vector<float> v(checked_numel(shape));
  for (float &x : v) {
    seed = seed * 1103515245u + 12345u;
    x = (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * scale;
  }
  return tensor(std::move(shape), std::move(v));
}
}

int main(int argc, char **argv) {
  int compiles = 5, runs = 30;
  std::string only;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--compiles"))
      compiles = std::stoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--runs"))
      runs = std::stoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--row"))
      only = argv[i + 1];
  }
  const int batch = 64, width = 256, hidden = 1024;
  auto x = values({batch, width}, 1, 2.0f), w1 = values({width, hidden}, 2, 0.1f);
  auto w2 = values({hidden, width}, 3, 0.1f), cotangent = values({batch, width}, 4, 1.0f);
  auto tangent = values({width, hidden}, 5, 0.1f);
  auto h = matmul(x, w1);
  auto y = matmul(nn::gelu(h), w2);
  const float slope = 2 / std::sqrt(std::numbers::pi_v<float>) / std::sqrt(2.0f);
  auto dgelu = tensor(0.5f) * (tensor(1.0f) + erf(h * tensor(1 / std::sqrt(2.0f)))) +
               h * tensor(slope * 0.5f) * exp(h * h * tensor(-0.5f));
  struct Row {
    const char *name;
    TensorPtr graph;
  } rows[] = {{"vjp", vjp(y, {w1}, cotangent)[0]},
              {"jvp", jvp(y, {w1}, {tangent})},
              {"forward", matmul(dgelu * matmul(x, tangent), w2)}};

  CompileOptions options{Device::cpu()};
  options.native.compile_cache_directory.clear();
  options.native.work_root = std::filesystem::temp_directory_path() / "intellect-jvp-cost";
  std::printf("graph,nodes,stages,source_bytes,generate_ms,compile_ms,run_ms,stage_work\n");
  std::vector<std::vector<float>> results;
  for (const auto &row : rows) {
    if (!only.empty() && only != row.name) {
      results.push_back(Kernel::compile(row.graph, options).run());
      continue;
    }
    std::vector<double> generate_ms, compile_ms, run_ms;
    size_t stages = 0, bytes = 0;
    std::string work;
    for (int c = 0; c < compiles; c++) {
      auto start = Clock::now();
      auto generated = generate(row.graph, GenerateOptions{});
      generate_ms.push_back(ms_since(start));
      stages = generated.cpu_stages.size();
      work.clear();
      for (const auto &stage : generated.cpu_stages)
        work += (work.empty() ? "" : " ") + std::to_string(static_cast<long long>(stage.work));
      bytes = generated.source.size();
      start = Clock::now();
      Kernel::compile(row.graph, options);
      compile_ms.push_back(ms_since(start));
    }
    auto kernel = Kernel::compile(row.graph, options);
    std::vector<float> out(checked_numel(row.graph->shape), std::numeric_limits<float>::quiet_NaN());
    for (int r = 0; r < 3 + runs; r++) {
      std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
      auto start = Clock::now();
      kernel.run_into(out);
      if (r >= 3)
        run_ms.push_back(ms_since(start));
      if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); })) {
        std::fprintf(stderr, "%s wrote a value that is not finite\n", row.name);
        return 1;
      }
    }
    results.push_back(out);
    std::printf("%s,%zu,%zu,%zu,%.2f,%.1f,%.3f,%s\n", row.name, nodes(row.graph), stages, bytes,
                median(generate_ms), median(compile_ms), median(run_ms), work.c_str());
  }
  double left = 0, right = 0, scale = 0;
  for (size_t i = 0; i < results[1].size(); i++) {
    left += static_cast<double>(results[1][i]) * cotangent->values()[i];
    scale += std::fabs(static_cast<double>(results[1][i]) * cotangent->values()[i]);
  }
  for (size_t i = 0; i < results[0].size(); i++)
    right += static_cast<double>(results[0][i]) * tangent->values()[i];
  double by_hand = 0;
  for (size_t i = 0; i < results[2].size(); i++)
    by_hand = std::max(by_hand, std::fabs(static_cast<double>(results[2][i]) - results[1][i]));
  std::printf("# sum(jvp * u) - sum(vjp * t) = %.3g of %.3g; max |jvp - by hand| = %.3g\n",
              left - right, scale, by_hand);
  return std::fabs(left - right) <= 1e-4 * scale && by_hand <= 1e-3 ? 0 : 1;
}
