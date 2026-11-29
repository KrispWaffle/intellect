// Two threads compile, run and destroy distinct WebGPU kernels on one adapter
// while a third runs its own kernel, for the given number of seconds. A
// kernel's destructor releases its Dawn buffers, bind groups and pipelines
// without the device's mutex, so the releases overlap the other threads'
// locked calls. Built against a ThreadSanitizer build of the library:
//
// clang++-21 -std=c++20 -g -fsanitize=thread -I src -I tests release_stress.cpp \
//     build/tsan/libintellect_core.a -ldl -o release_stress
// INTELLECT_DAWN=.../libwebgpu_dawn.so ./release_stress 20
#include "intellect.hpp"
#include "backends/webgpu/jit.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static WebGpuKernel scaled(int n, float by) {
  std::vector<float> values(n);
  for (int i = 0; i < n; ++i) values[i] = float(i);
  return WebGpuKernel::compile(generate(exp(tensor({n}, values) * tensor(by)), {genType::WGSL}));
}

int main(int argc, char **argv) {
  const auto seconds = std::chrono::seconds(argc > 1 ? std::atoi(argv[1]) : 10);
  const auto available = webgpu_availability();
  if (!available.available) return 77;
  const auto until = std::chrono::steady_clock::now() + seconds;
  std::atomic<long> runs{0}, destroyed{0}, wrong{0};
  auto runner = [&] {
    const auto kernel = scaled(1024, 0.001f);
    while (std::chrono::steady_clock::now() < until) {
      wrong += std::fabs(kernel.run()[1] - std::exp(0.001f)) > 1e-5f;
      ++runs;
    }
  };
  auto churn = [&](int n) {
    while (std::chrono::steady_clock::now() < until) {
      {
        const auto kernel = scaled(n, 0.0f);
        wrong += kernel.run()[n - 1] != 1.0f;
      }
      ++destroyed;
    }
  };
  std::thread a(runner), b(churn, 256), c(churn, 4096);
  a.join();
  b.join();
  c.join();
  std::printf("%s: %ld runs beside %ld kernels destroyed on other threads, %ld wrong results\n",
              available.reason.c_str(), runs.load(), destroyed.load(), wrong.load());
  return wrong ? 1 : 0;
}
