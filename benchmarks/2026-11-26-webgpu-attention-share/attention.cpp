// attention.cpp [NAME...]: compiles each attention below for WebGPU under
// ScheduleMode::Default, calls it for a second untimed so the GPU reaches the
// clocks a busy loop keeps it at, then 20 times timed, printing the median
// wall time of a call (with its output's readback).
// With stage-times.patch applied, INTELLECT_WEBGPU_STAGE_TIMES=FILE records
// each stage's GPU time, INTELLECT_WEBGPU_STORED_ATTENTION=1 stores every
// attention's scores, and INTELLECT_WEBGPU_ATTENTION_MAX_HEAD=N moves the
// head limit. Kernel names are the attention names, so a stage table splits
// by attention.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
struct Shape {
  const char *name;
  int batch, heads, queries, keys, head;
  enum { None, Causal, Computed, Filled } mask;
};
constexpr Shape shapes[] = {
    {"sd-64x64-self", 2, 8, 4096, 4096, 40, Shape::None},
    {"sd-32x32-self", 2, 8, 1024, 1024, 80, Shape::None},
    {"sd-16x16-self", 2, 8, 256, 256, 160, Shape::None},
    {"sd-16x16-cross", 2, 8, 256, 77, 160, Shape::None},
    {"sd-8x8-self", 2, 8, 64, 64, 160, Shape::None},
    {"gpt2-256", 1, 12, 256, 256, 64, Shape::Causal},
    {"clip-77", 1, 12, 77, 77, 64, Shape::Causal},
    {"smollm2-360m-512", 5, 3, 512, 512, 64, Shape::Causal},
    {"suite-1024x8", 1, 8, 1024, 1024, 128, Shape::Computed},
    {"smollm2-360m-decode", 1, 5, 3, 512, 64, Shape::Filled},
    {"smollm2-1b7-decode", 1, 32, 1, 512, 64, Shape::Filled},
    {"decode-4096", 1, 8, 1, 4096, 64, Shape::Filled},
    {"queries-1-1024", 1, 8, 1, 1024, 64, Shape::Filled},
    {"queries-1-2048", 1, 8, 1, 2048, 64, Shape::Filled},
    {"queries-3", 1, 8, 3, 1024, 64, Shape::Filled},
    {"queries-3-2048", 1, 8, 3, 2048, 64, Shape::Filled},
    {"queries-4", 1, 8, 4, 1024, 64, Shape::Filled},
    {"queries-4-512", 1, 8, 4, 512, 64, Shape::Filled},
    {"queries-6-512", 1, 8, 6, 512, 64, Shape::Filled},
    {"queries-8", 1, 8, 8, 1024, 64, Shape::Filled},
    {"queries-16", 1, 8, 16, 1024, 64, Shape::Filled},
    {"queries-32", 1, 8, 32, 1024, 64, Shape::Filled},
    {"queries-63", 1, 8, 63, 1024, 64, Shape::Filled},
    {"head-64", 1, 8, 1024, 1024, 64, Shape::None},
    {"head-80", 1, 8, 1024, 1024, 80, Shape::None},
    {"head-96", 1, 8, 1024, 1024, 96, Shape::None},
    {"head-112", 1, 8, 1024, 1024, 112, Shape::None},
    {"head-128", 1, 8, 1024, 1024, 128, Shape::None},
    {"head-160", 1, 8, 1024, 1024, 160, Shape::None},
    {"vae", 1, 1, 4096, 4096, 512, Shape::None},
};

TensorPtr attention(const Shape &s) {
  auto tokens = [&](int n) { return nn::uniform({s.batch, n, s.heads * s.head}, -1, 1); };
  auto split = [&](const TensorPtr &t, int n) {
    return permute(reshape(t, {s.batch, n, s.heads, s.head}), {0, 2, 1, 3});
  };
  auto q = split(tokens(s.queries), s.queries), k = split(tokens(s.keys), s.keys), v = split(tokens(s.keys), s.keys);
  auto scores = matmul(q, permute(k, {0, 1, 3, 2})) / tensor(std::sqrt(float(s.head)));
  if (s.mask == Shape::Causal) {
    std::vector<float> mask(size_t(s.queries) * s.keys, 0.0f);
    for (int i = 0; i < s.queries; ++i)
      for (int j = i % s.keys + 1; j < s.keys; ++j) mask[size_t(i) * s.keys + j] = -std::numeric_limits<float>::infinity();
    scores = scores + tensor({s.queries, s.keys}, mask);
  } else if (s.mask == Shape::Filled) {
    std::vector<float> mask(s.keys, 0.0f);
    std::fill(mask.begin() + s.keys / 2, mask.end(), -std::numeric_limits<float>::infinity());
    scores = scores + tensor({1, s.keys}, mask);
  } else if (s.mask == Shape::Computed) {
    scores = scores + where(less(reshape(arange(s.queries), {s.queries, 1}), arange(s.keys)), tensor(-1e9f), tensor(0.0f));
  }
  return matmul(nn::softmax(scores), v);
}
}

int main(int argc, char **argv) {
  for (const Shape &s : shapes) {
    if (argc > 1 && std::none_of(argv + 1, argv + argc, [&](const char *a) { return std::string(a) == s.name; }))
      continue;
    CompileOptions options{Device::webgpu()};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = std::string(s.name);
    std::replace(options.graph->kernel_name.begin(), options.graph->kernel_name.end(), '-', '_');
    const auto root = attention(s);
    const auto kernel = Kernel::compile(root, options);
    std::vector<float> out(root->numel());
    std::vector<double> ms;
    for (const auto warm = std::chrono::steady_clock::now();
         std::chrono::steady_clock::now() - warm < std::chrono::seconds(1);)
      kernel.run_into(out);
    for (int i = 0; i < 20; ++i) {
      const auto start = std::chrono::steady_clock::now();
      kernel.run_into(out);
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s %zu stages %.3f ms\n", s.name, kernel.generated().launches.size(), ms[ms.size() / 2]);
  }
}
