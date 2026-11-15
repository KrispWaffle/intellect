// Uploads and time per Adam TrainStep on WebGPU. Run with INTELLECT_DAWN set
// to libupload_counter.so (see README.md).
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Clock = std::chrono::steady_clock;
using Counts = void (*)(unsigned long long *, unsigned long long *);

constexpr int batch = 128, inputs = 784, hidden = 256, classes = 10;
constexpr int warmup = 3, steps = 50, rounds = 3;

Counts upload_counts() {
  const char *path = std::getenv("INTELLECT_DAWN");
  void *shim = path ? dlopen(path, RTLD_NOW) : nullptr;
  auto counts = shim ? reinterpret_cast<Counts>(dlsym(shim, "upload_counts")) : nullptr;
  if (!counts) throw std::runtime_error("INTELLECT_DAWN must name libupload_counter.so");
  return counts;
}

void run(const char *name, bool frozen_backbone, Counts counts) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> pixel(0.0f, 1.0f);
  std::uniform_int_distribution<int> label(0, classes - 1);
  auto x = zeros({batch, inputs}), y = zeros({batch});
  auto w1 = nn::kaiming_uniform({inputs, hidden}), w2 = nn::kaiming_uniform({hidden, hidden});
  auto head = nn::kaiming_uniform({hidden, classes});
  auto features = relu(matmul(relu(matmul(x, w1)), w2));
  auto loss = nn::sparse_categorical_crossentropy(matmul(features, head), y);
  std::vector<TensorPtr> trained{head};
  if (!frozen_backbone) trained = {w1, w2, head};
  nn::Adam adam(trained, 1e-3f);
  auto step = adam.compile(loss, Device::webgpu());
  auto next_batch = [&] {
    for (float &v : x->values()) v = pixel(rng);
    for (float &v : y->values()) v = static_cast<float>(label(rng));
  };
  float last = 0;
  for (int i = 0; i < warmup; ++i) {
    next_batch();
    last = step();
  }
  for (int r = 0; r < rounds; ++r) {
    unsigned long long calls0, bytes0, calls1, bytes1;
    double seconds = 0;
    counts(&calls0, &bytes0);
    for (int i = 0; i < steps; ++i) {
      next_batch();
      const auto start = Clock::now();
      last = step();
      seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }
    counts(&calls1, &bytes1);
    std::printf("%s round %d: %.1f uploads/step, %.0f bytes/step, %.3f ms/step, loss %.9g\n", name, r,
                double(calls1 - calls0) / steps, double(bytes1 - bytes0) / steps,
                1e3 * seconds / steps, last);
  }
}
}

int main() {
  const Counts counts = upload_counts();
  run("full", false, counts);
  run("head", true, counts);
}
