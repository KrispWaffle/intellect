// The FFN's relu(matmul(x, w) + b) alone, x [64,128], w [128,512]: one C kernel
// under Default, whose matmul stage evaluates the epilogue, or two stages with
// INTELLECT_FUSE_OFF=matmul-epilogue (knobs.patch). Prints the median of 9
// rounds of 1000 runs after 200 warm-up runs, in microseconds.
//   intellect epilogue.cpp [threads]
// threads is set_cpu_threads' argument, 0 for all. HEADROOM_CC, when set, names
// the C compiler the JIT runs.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
  if (argc > 1)
    set_cpu_threads(std::atoi(argv[1]));
  nn::manual_seed(1);
  auto x = nn::randn({64, 128}), w = nn::randn({128, 512}), b = nn::randn({512});
  CompileOptions options{Device::cpu()};
  if (const char *cc = std::getenv("HEADROOM_CC"))
    options.native.compiler = cc;
  auto kernel = Kernel::compile(relu(matmul(x, w) + b), options);
  for (int i = 0; i < 200; ++i)
    kernel.run();
  std::vector<double> rounds;
  for (int r = 0; r < 9; ++r) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i)
      kernel.run();
    rounds.push_back(
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 1000);
  }
  std::sort(rounds.begin(), rounds.end());
  std::cout << rounds[4] << " us\n";
}
