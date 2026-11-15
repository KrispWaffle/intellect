// e-means (Bessa et al., "e-means: outperforming k-means (in one-tenth the
// epochs)", arXiv:2611.09501) against Lloyd's k-means on synthetic data.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Clock = std::chrono::steady_clock;

struct Config {
  int points = 131072, dims = 32, clusters = 1024, lloyd_epochs = 25;
};
const std::vector<int> emeans_epochs{1, 2, 3, 5};
constexpr int eval_chunk = 4096;
constexpr std::uint32_t seed = 7;

// The paper's Table 2 power laws, fit for 1e5 <= n <= 1e8 points and
// 256 <= k <= 65536 clusters.
int batch_law(const Config &c, int epochs) {
  double b = 0.035 * std::pow(c.clusters, 0.13) * std::pow(c.points, 0.88) *
             std::pow(epochs, 0.81);
  if (c.points > 2'000'000)
    b /= 8; // the paper's smaller batch for large datasets
  int batch = 1 << std::max(0, static_cast<int>(std::lround(std::log2(b))));
  return std::min(batch, c.points);
}

double step_law(const Config &c, int batch, int epochs) {
  return std::min(0.824 * std::pow(c.clusters, -0.46) * std::pow(batch, 0.90) *
                      std::pow(c.points, -0.45) * std::pow(epochs, -0.11),
                  1.0);
}

std::vector<float> make_points(const Config &c, std::mt19937 &rng) {
  int components = 2 * c.clusters;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> spread(0.1f, 0.5f);
  std::vector<float> centers(static_cast<size_t>(components) * c.dims), spreads(components);
  std::vector<double> weights(components);
  for (int m = 0; m < components; ++m) {
    for (int i = 0; i < c.dims; ++i)
      centers[static_cast<size_t>(m) * c.dims + i] = normal(rng);
    spreads[m] = spread(rng);
    weights[m] = std::exp(1.5 * normal(rng));
  }
  std::discrete_distribution<int> pick(weights.begin(), weights.end());
  std::vector<float> data(static_cast<size_t>(c.points) * c.dims);
  for (int p = 0; p < c.points; ++p) {
    int m = pick(rng);
    for (int i = 0; i < c.dims; ++i)
      data[static_cast<size_t>(p) * c.dims + i] =
          centers[static_cast<size_t>(m) * c.dims + i] + spreads[m] * normal(rng);
  }
  return data;
}

TensorPtr rows(const std::vector<float> &data, int dims, const int *index, int count) {
  std::vector<float> values(static_cast<size_t>(count) * dims);
  for (int r = 0; r < count; ++r)
    std::copy_n(&data[static_cast<size_t>(index[r]) * dims], dims, &values[static_cast<size_t>(r) * dims]);
  return tensor({count, dims}, std::move(values));
}

struct State {
  TensorPtr sums, counts;
  TensorPtr epoch_sums, epoch_counts;
};

CompiledFunction make_step(const State &st, const Config &c, Device device) {
  FunctionOptions options = CompileOptions{device};
  options.write_back = {st.sums, st.counts, st.epoch_sums, st.epoch_counts};
  const int k = c.clusters, d = c.dims;
  return jit([st, k, d](const TensorList &in) -> TensorList {
    const auto &x = in.at(0), &rate = in.at(1), &record = in.at(2);
    const int batch = x->shape[0];
    auto centroids = st.sums / st.counts;
    auto scores = sum(centroids * centroids, {1}) - tensor(2.0f) * matmul(x, transpose(centroids));
    auto live = reshape(less(tensor(0.0f), st.counts), {k});
    auto nearest = argmin(where(live, scores, tensor(std::numeric_limits<float>::infinity())), 1);
    auto error = x - gather(centroids, nearest);
    auto batch_sums = scatter_add(expand(tensor(0.0f), {k, d}), nearest, x);
    auto batch_counts = scatter_add(expand(tensor(0.0f), {k, 1}), nearest,
                                    expand(tensor(1.0f), {batch, 1}));
    auto keep = tensor(1.0f) - rate;
    return {sum(error * error, {1}),
            keep * st.sums + rate * batch_sums,
            keep * st.counts + rate * batch_counts,
            st.epoch_sums + record * batch_sums,
            st.epoch_counts + record * batch_counts};
  }, options);
}

void seed_centroids(State &st, const std::vector<float> &data, const Config &c) {
  std::mt19937 rng(seed);
  std::vector<int> order(c.points);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  auto sums = st.sums->values(), counts = st.counts->values();
  for (int j = 0; j < c.clusters; ++j) {
    counts[j] = 1e-10f;
    for (int i = 0; i < c.dims; ++i)
      sums[static_cast<size_t>(j) * c.dims + i] =
          counts[j] * data[static_cast<size_t>(order[j]) * c.dims + i];
  }
  std::ranges::fill(st.epoch_sums->values(), 0.0f);
  std::ranges::fill(st.epoch_counts->values(), 0.0f);
}

void take_epoch_means(State &st) {
  std::ranges::copy(st.epoch_sums->values(), st.sums->values().begin());
  std::ranges::copy(st.epoch_counts->values(), st.counts->values().begin());
  std::ranges::fill(st.epoch_sums->values(), 0.0f);
  std::ranges::fill(st.epoch_counts->values(), 0.0f);
}

int revive(State &st, int dims, float threshold, std::mt19937 &rng) {
  constexpr float delta = 0.0078125f;
  auto sums = st.sums->values(), counts = st.counts->values();
  std::vector<double> weights(counts.size());
  std::vector<size_t> dead;
  for (size_t j = 0; j < counts.size(); ++j) {
    if (counts[j] < threshold)
      dead.push_back(j);
    else
      weights[j] = counts[j];
  }
  int revived = 0;
  for (size_t j : dead) {
    if (std::ranges::all_of(weights, [](double w) { return w == 0; }))
      break;
    size_t donor = std::discrete_distribution<size_t>(weights.begin(), weights.end())(rng);
    weights[donor] = 0;
    float half = counts[donor] / 2;
    for (int i = 0; i < dims; ++i) {
      float centroid = sums[donor * dims + i] / counts[donor];
      float sign = i % 2 == 0 ? 1.0f : -1.0f;
      sums[j * dims + i] = centroid * (1 + sign * delta) * half;
      sums[donor * dims + i] = centroid * (1 - sign * delta) * half;
    }
    counts[j] = counts[donor] = half;
    ++revived;
  }
  return revived;
}

double full_pass(CompiledFunction &step, const std::vector<float> &data, const Config &c,
                 float record) {
  double total = 0;
  for (int start = 0; start < c.points; start += eval_chunk) {
    int count = std::min(eval_chunk, c.points - start);
    auto first = data.begin() + static_cast<std::ptrdiff_t>(start) * c.dims;
    auto x = tensor({count, c.dims}, std::vector<float>(first, first + count * c.dims));
    auto out = step({x, tensor({1}, {0.0f}), tensor({1}, {record})});
    for (float distance : out.at(0)->values())
      total += distance;
  }
  return total / c.points;
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct LloydResult {
  std::vector<double> mse;
  double seconds = 0;
};

LloydResult run_lloyd(CompiledFunction &step, State &st, const std::vector<float> &data,
                      const Config &c) {
  std::mt19937 rng(seed);
  seed_centroids(st, data, c);
  LloydResult result;
  auto start = Clock::now();
  for (int epoch = 0; epoch < c.lloyd_epochs; ++epoch) {
    result.mse.push_back(full_pass(step, data, c, 1.0f));
    take_epoch_means(st);
    revive(st, c.dims, 0.5f, rng);
  }
  result.seconds = seconds_since(start);
  result.mse.push_back(full_pass(step, data, c, 0.0f));
  return result;
}

struct EmeansResult {
  int batch = 0;
  double peak_step = 0, mse = 0, seconds = 0;
  int revived = 0;
};

EmeansResult run_emeans(CompiledFunction &step, State &st, const std::vector<float> &data,
                        const Config &c, int epochs) {
  constexpr double floor = 0.1;
  constexpr float tau = 0.1f;
  EmeansResult result;
  result.batch = batch_law(c, epochs);
  result.peak_step = step_law(c, result.batch, epochs);
  const int batches = c.points / result.batch, updates = epochs * batches;
  step.compile({{result.batch, c.dims}, {1}, {1}});

  std::mt19937 rng(seed);
  seed_centroids(st, data, c);
  std::vector<int> order(c.points);
  std::iota(order.begin(), order.end(), 0);
  auto start = Clock::now();
  for (int epoch = 0, t = 0; epoch < epochs; ++epoch) {
    std::shuffle(order.begin(), order.end(), rng);
    const float record = epoch == epochs - 1 ? 1.0f : 0.0f;
    for (int b = 0; b < batches; ++b, ++t) {
      double rate = result.peak_step *
                    (floor + (1 - floor) * 0.5 * (1 + std::cos(std::numbers::pi * t / updates)));
      step({rows(data, c.dims, &order[static_cast<size_t>(b) * result.batch], result.batch),
            tensor({1}, {static_cast<float>(rate)}), tensor({1}, {record})});
      if ((t + 1) % 5 == 0) {
        auto counts = st.counts->values();
        float mean = std::accumulate(counts.begin(), counts.end(), 0.0f) / counts.size();
        result.revived += revive(st, c.dims, tau * mean, rng);
      }
    }
  }
  take_epoch_means(st);
  result.seconds = seconds_since(start);
  result.mse = full_pass(step, data, c, 0.0f);
  return result;
}

int positive(const char *flag, const char *value) {
  size_t used = 0;
  int n = std::stoi(value, &used);
  if (used != std::string(value).size() || n < 1)
    throw std::invalid_argument(std::string(flag) + " needs a positive integer");
  return n;
}
}

int main(int argc, char **argv) {
  try {
    Config c;
    for (int i = 1; i < argc; i += 2) {
      std::string arg = argv[i];
      if (i + 1 == argc)
        throw std::invalid_argument("usage: emeans [--points N] [--dims N] [--clusters N] [--lloyd-epochs N]");
      if (arg == "--points")
        c.points = positive(argv[i], argv[i + 1]);
      else if (arg == "--dims")
        c.dims = positive(argv[i], argv[i + 1]);
      else if (arg == "--clusters")
        c.clusters = positive(argv[i], argv[i + 1]);
      else if (arg == "--lloyd-epochs")
        c.lloyd_epochs = positive(argv[i], argv[i + 1]);
      else
        throw std::invalid_argument("unknown argument " + arg);
    }
    if (c.clusters > c.points)
      throw std::invalid_argument("--clusters must not exceed --points");

    auto device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();
    std::mt19937 rng(seed);
    const auto data = make_points(c, rng);
    State st{zeros({c.clusters, c.dims}), zeros({c.clusters, 1}), zeros({c.clusters, c.dims}),
             zeros({c.clusters, 1})};
    auto step = make_step(st, c, device);
    step.compile({{std::min(eval_chunk, c.points), c.dims}, {1}, {1}});
    if (c.points > eval_chunk && c.points % eval_chunk != 0)
      step.compile({{c.points % eval_chunk, c.dims}, {1}, {1}});
    std::printf("%d points, %d dims, %d clusters, random seeding (%s)\n\n", c.points, c.dims,
                c.clusters, device == Device::cpu() ? "CPU" : "CUDA");

    auto lloyd = run_lloyd(step, st, data, c);
    std::printf("Lloyd's k-means\n  epoch  mse\n");
    for (size_t e = 0; e < lloyd.mse.size(); ++e)
      if (e <= 3 || e % 5 == 0 || e + 1 == lloyd.mse.size())
        std::printf("  %5zu  %.5f\n", e, lloyd.mse[e]);
    const double target = lloyd.mse.back();
    std::printf("  %d epochs in %.2f s\n\n", c.lloyd_epochs, lloyd.seconds);
    if (!(target < lloyd.mse.front())) {
      std::printf("Lloyd's k-means did not lower the mse of its seeds\n");
      return 1;
    }

    std::printf("e-means\n  epochs  batch  peak step  revived  mse      vs Lloyd  seconds\n");
    int matched = 0;
    for (int epochs : emeans_epochs) {
      auto r = run_emeans(step, st, data, c, epochs);
      std::printf("  %6d  %5d  %9.3f  %7d  %.5f  %+6.2f%%  %7.2f\n", epochs, r.batch,
                  r.peak_step, r.revived, r.mse, 100 * (r.mse / target - 1), r.seconds);
      if (!matched && r.mse <= target)
        matched = epochs;
    }
    if (!matched) {
      std::printf("\ne-means did not reach Lloyd's %d-epoch mse in %d epochs\n",
                  c.lloyd_epochs, emeans_epochs.back());
      return 1;
    }
    std::printf("\ne-means reached Lloyd's %d-epoch mse in %d epochs\n", c.lloyd_epochs, matched);
  } catch (const std::exception &e) {
    std::cerr << "emeans: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
