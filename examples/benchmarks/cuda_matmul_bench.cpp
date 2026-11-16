#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }

int number(std::string_view text, int minimum, int maximum) {
  int value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      value < minimum || value > maximum)
    throw std::invalid_argument("invalid numeric argument: " + std::string(text));
  return value;
}
}

int main(int argc, char **argv) {
  int size = 256, reports = 0;
  bool required = false;
  int device = 0;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      if (option == "--help") {
        std::cout << "usage: cuda_matmul_bench [--size N] [--device N] [--reports N] [--require]\n"
                     "Defaults: size 256, device 0, reports 0 (run until Ctrl+C).\n"
                     "Reports end-to-end and GPU execution FLOPS about once per second.\n"
                     "Unavailable CUDA exits with 77, or 1 with --require.\n";
        return 0;
      }
      if (option == "--require") {
        required = true;
        continue;
      }
      if (option != "--size" && option != "--device" && option != "--reports")
        throw std::invalid_argument("unknown option: " + std::string(option));
      if (++i == argc)
        throw std::invalid_argument("missing value for " + std::string(option));
      if (option == "--size")
        size = number(argv[i], 1, 46340);
      else if (option == "--device")
        device = number(argv[i], 0, std::numeric_limits<int>::max());
      else
        reports = number(argv[i], 0, std::numeric_limits<int>::max());
    }
  } catch (const std::invalid_argument &e) {
    std::cerr << "cuda_matmul_bench: " << e.what() << " (see --help)\n";
    return 2;
  }

  try {
    const auto available = CudaJitKernel::availability(device);
    if (!available.available) {
      std::cout << "CUDA unavailable: " << available.reason << '\n';
      return required ? 1 : 77;
    }
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    const auto count = static_cast<size_t>(size) * size;
    auto a = tensor({size, size}, std::vector<float>(count, 0.5f));
    auto b = tensor({size, size}, std::vector<float>(count, 0.25f));
    std::cout << "Compiling " << size << "x" << size << " float32 matmul on CUDA device "
              << device << "..." << std::endl;
    auto kernel = Kernel::compile(matmul(a, b), Device::cuda(device));
    std::vector<float> output(count);
    const auto check_output = [&] {
      // Binary fractions accumulate exactly for every supported size.
      for (float value : output)
        if (value != static_cast<float>(size) * 0.125f)
          throw std::runtime_error("matmul produced an incorrect result");
    };
    // Reused device buffers keep the last output; the poison hook fills it before
    // each warm-up launch, so a warm-up call that writes nothing fails its check.
    cuda_detail::test::poison_device_memory(true);
    for (int i = 0; i < 3 && !stopped; ++i) {
      kernel.run_into(output);
      check_output();
    }
    cuda_detail::test::poison_device_memory(false);
    if (stopped)
      return 0;
    std::cout << "Warm-up verified. Counting 2*N^3 FLOPs per matmul.\n"
                 "End-to-end includes input comparison, execution, downloads and API overhead;\n"
                 "the inputs do not change, so only warm-up uploads them.\n"
                 "GPU execution uses CUDA events. Device allocations are reused.\n"
                 "Compilation, warm-up, result checks and printing are excluded.\n"
                 "Press Ctrl+C to stop.\n" << std::flush;

    using Clock = std::chrono::steady_clock;
    const double flops_per_matmul = 2.0 * size * size * size;
    int printed = 0;
    while (!stopped && (reports == 0 || printed < reports)) {
      std::uint64_t iterations = 0;
      double gpu_ms = 0, seconds = 0;
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      const auto start = Clock::now();
      do {
        kernel.run_into(output);
        gpu_ms += kernel.cuda().timings().execution_ms;
        ++iterations;
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
      } while (!stopped && seconds < 1.0);
      check_output();
      const double operations = flops_per_matmul * iterations;
      std::cout << std::scientific << std::setprecision(3)
                << operations / seconds << " FLOP/s end-to-end | "
                << std::fixed << std::setprecision(3)
                << operations / seconds / 1e9 << " GFLOP/s end-to-end | ";
      if (gpu_ms > 0)
        std::cout << operations / gpu_ms / 1e6 << " GFLOP/s GPU | ";
      else
        std::cout << "GPU rate unavailable (zero event duration) | ";
      std::cout << gpu_ms / iterations << " ms GPU/matmul | "
                << iterations << " matmuls in " << seconds << " s\n" << std::flush;
      if (reports != 0)
        ++printed;
    }
  } catch (const std::exception &e) {
    std::cerr << "cuda_matmul_bench: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
