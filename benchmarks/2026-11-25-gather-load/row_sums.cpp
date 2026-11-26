// Times sum(gather(table, ids), {1}) on CUDA, a row sum of gathered rows with
// no other operand, where the unfused sum takes a reduction tile at some
// shapes and the fused one a tree.
// usage: row_sums ROWS WIDTH
// Checks the first call's every row against a sum the host adds in double,
// with the device's buffers poisoned as they are allocated, then times 7
// rounds of 200 calls, each call with other ids.
#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <random>
int main(int argc, char **argv) {
  const int rows = std::stoi(argv[1]), width = std::stoi(argv[2]), table_rows = 50000;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> uniform(-1, 1);
  std::vector<float> values(size_t(table_rows) * width);
  for (auto &v : values) v = uniform(rng);
  const auto table = tensor({table_rows, width}, values);
  // A stage that skips a store leaves NaN on the device, which fails the check.
  std::optional<cuda_detail::test::PoisonedDeviceMemory> poison(std::in_place);
  FunctionOptions options = CompileOptions{Device::cuda()};
  options.resident = true;
  auto step = jit([&](const TensorList &in) { return TensorList{sum(gather(table, in[0]), {1})}; }, options);
  step.compile({{rows}});
  auto ids_of = [&](int call) {
    std::vector<float> ids(rows);
    for (int r = 0; r < rows; ++r) ids[r] = float((size_t(call) * 7919 + size_t(r) * 104729) % table_rows);
    return ids;
  };
  const auto out = zeros({rows});
  {
    const auto ids = ids_of(0);
    std::fill(out->values().begin(), out->values().end(), std::numeric_limits<float>::quiet_NaN());
    step.call_into({tensor({rows}, ids)}, {out});
    const auto got = std::as_const(*out).values();
    for (int r = 0; r < rows; ++r) {
      double sum = 0, magnitude = 0;
      for (int c = 0; c < width; ++c) { sum += values[size_t(ids[r]) * width + c]; magnitude += std::fabs(values[size_t(ids[r]) * width + c]); }
      if (!(std::fabs(got[r] - sum) <= 1e-5 * magnitude + 1e-6)) { std::printf("row %d: %g, expected %g\n", r, got[r], sum); return 1; }
    }
  }
  poison.reset();
  std::vector<TensorList> inputs;
  for (int call = 0; call < 200; ++call) inputs.push_back({tensor({rows}, ids_of(call + 1))});
  std::vector<double> rounds;
  for (int round = 0; round < 7; ++round) {
    const auto begin = std::chrono::steady_clock::now();
    for (const auto &in : inputs) step.call_into(in, {out});
    rounds.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / inputs.size());
  }
  std::sort(rounds.begin(), rounds.end());
  std::printf("%dx%d: best %.1f us, median %.1f us per call, checked %d rows\n", rows, width, rounds.front(), rounds[rounds.size() / 2], rows);
}
