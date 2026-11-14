// Shared benchmark driver for JIT and ahead-of-time generated C kernels.
#ifndef MATMUL_BENCH_AOT_SIZE
#include "intellect.hpp"
#endif
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef MATMUL_BENCH_AOT_SIZE
extern "C" void matmul_aot(float *, float *, float *);
struct AotKernel {
  std::vector<float> a, b;
  explicit AotKernel(size_t count) : a(count, 0.5f), b(count, 0.25f) {}
  void run_into(std::vector<float> &output) {
    matmul_aot(a.data(), b.data(), output.data());
  }
};
#endif

namespace {
volatile std::sig_atomic_t stopped = 0;
void stop(int) { stopped = 1; }

struct alignas(64) Progress {
  std::atomic<std::uint64_t> completed{0};
};

int number(std::string_view text, int minimum, int maximum) {
  int value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      value < minimum || value > maximum)
    throw std::invalid_argument("invalid numeric argument: " + std::string(text));
  return value;
}
} // namespace

int main(int argc, char **argv) {
#ifdef MATMUL_BENCH_AOT_SIZE
  int size = MATMUL_BENCH_AOT_SIZE;
#else
  int size = 256;
#endif
  int reports = 0;
  int thread_count = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
#ifndef MATMUL_BENCH_AOT_SIZE
  CompileOptions jit{Device::cpu()};
  jit.native.work_root = "build/matmul-bench-jit";
  // Workers measure independent calls, so by default each runs on its own thread.
  int kernel_threads = 1;
#endif
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      if (option == "--help") {
#ifdef MATMUL_BENCH_AOT_SIZE
        std::cout << "usage: matmul_bench_aot [--reports N] [--threads N]\n"
                     "Size fixed at build time: " << size << "\n"
                     "Defaults: all logical CPU processors, run until Ctrl+C.\n";
#else
        std::cout << "usage: matmul_bench [--size N] [--reports N] [--threads N] "
                     "[--kernel-threads N] [--compiler FILE] [--work-root DIR]\n"
                     "Defaults: size 256, reports 0 (run until Ctrl+C).\n"
                     "Threads (workers) default to all available logical CPU processors.\n"
                     "Kernel threads, which split each call, default to 1; 0 uses all.\n"
                     "Reports completed matmuls approximately every second.\n";
#endif
        return 0;
      }
      if (option != "--size" && option != "--reports" && option != "--threads"
#ifndef MATMUL_BENCH_AOT_SIZE
          && option != "--kernel-threads" && option != "--compiler" && option != "--work-root"
#endif
          )
        throw std::invalid_argument("unknown option: " + std::string(option));
      if (++i == argc)
        throw std::invalid_argument("missing value for " + std::string(option));
      if (option == "--size")
        size = number(argv[i], 1, 46340); // Tensor element counts fit in int.
      else if (option == "--reports")
        reports = number(argv[i], 0, 2147483647);
      else if (option == "--threads")
        thread_count = number(argv[i], 1, 2147483647);
#ifndef MATMUL_BENCH_AOT_SIZE
      else if (option == "--kernel-threads")
        kernel_threads = number(argv[i], 0, 65536);
      else if (option == "--compiler")
        jit.native.compiler = argv[i];
      else
        jit.native.work_root = argv[i];
#endif
    }
#ifdef MATMUL_BENCH_AOT_SIZE
    if (size != MATMUL_BENCH_AOT_SIZE)
      throw std::invalid_argument("AOT size is fixed at build time; set INTELLECT_MATMUL_BENCH_SIZE in CMake");
#endif
  } catch (const std::invalid_argument &e) {
    std::cerr << "matmul_bench: " << e.what() << " (see --help)\n";
    return 2;
  }

  try {
    std::signal(SIGINT, stop);
    std::signal(SIGTERM, stop);
    const auto count = static_cast<size_t>(size) * size;
#ifdef MATMUL_BENCH_AOT_SIZE
    std::vector<AotKernel> kernels;
    std::cout << "Ahead-of-time generated C; no runtime compilation.\n";
#else
    std::vector<Kernel> kernels;
    set_cpu_threads(static_cast<unsigned>(kernel_threads));
    std::cout << "Each call may use " << cpu_threads() << " kernel threads"
              << (cpu_threads() < static_cast<unsigned>(kernel_threads)
                      ? ", every CPU this process may run on.\n"
                      : ".\n");
#endif
    std::vector<std::vector<float>> outputs;
    // These binary fractions accumulate exactly for every supported size.
    const auto correct = [&](const std::vector<float> &output) {
      return std::all_of(output.begin(), output.end(),
                         [&](float value) { return value == static_cast<float>(size) * 0.125f; });
    };
    std::cout << "Preparing " << thread_count << " workers for " << size << "x"
              << size << " float32 matmuls (C backend)..." << std::endl;
    for (int worker = 0; worker < thread_count && !stopped; ++worker) {
#ifdef MATMUL_BENCH_AOT_SIZE
      kernels.emplace_back(count);
#else
      auto a = tensor({size, size}, std::vector<float>(count, 0.5f));
      auto b = tensor({size, size}, std::vector<float>(count, 0.25f));
      // A Kernel does not support concurrent calls on one instance.
      kernels.push_back(Kernel::compile(matmul(a, b), jit));
#endif
      outputs.emplace_back(count);
      for (int i = 0; i < 3 && !stopped; ++i)
        kernels.back().run_into(outputs.back());
      if (stopped)
        return 0;
      if (!correct(outputs.back()))
        throw std::runtime_error("warm-up matmul produced an incorrect result");
      // NaN makes the check after the timed run fail if no timed call writes.
      std::fill(outputs.back().begin(), outputs.back().end(), std::numeric_limits<float>::quiet_NaN());
    }
    if (stopped)
      return 0;

    const double flops_per_matmul = 2.0 * size * size * size;
    std::cout << "Warm-up verified. Reporting combined throughput across "
              << thread_count << " threads. Counting 2*N^3 FLOPs per matmul.\n"
                 "Timing includes execution and worker overhead; excludes compile/warm-up.\n"
                 "Press Ctrl+C to stop.\n" << std::flush;
    using Clock = std::chrono::steady_clock;
    std::vector<Progress> progress(thread_count);
    std::vector<std::exception_ptr> errors(thread_count);
    std::atomic<bool> started{false}, failed{false};
    std::vector<std::jthread> workers;
    for (int worker = 0; worker < thread_count; ++worker) {
      workers.emplace_back([&, worker](std::stop_token token) {
        while (!started.load() && !token.stop_requested())
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        try {
          while (!token.stop_requested()) {
            kernels[worker].run_into(outputs[worker]);
            progress[worker].completed.fetch_add(1, std::memory_order_relaxed);
          }
        } catch (...) {
          errors[worker] = std::current_exception();
          failed.store(true);
        }
      });
    }
    int printed = 0;
    auto start = Clock::now();
    std::uint64_t previous = 0;
    started.store(true);
    while (!stopped && !failed.load() && (reports == 0 || printed < reports)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      const auto now = Clock::now();
      const double seconds = std::chrono::duration<double>(now - start).count();
      if (seconds < 1.0)
        continue;
      std::uint64_t completed = 0;
      for (const auto &p : progress)
        completed += p.completed.load(std::memory_order_relaxed);
      const auto iterations = completed - previous;
      const double flops = flops_per_matmul * iterations / seconds;
      std::cout << std::scientific << std::setprecision(3) << flops << " FLOP/s | "
                << std::fixed << std::setprecision(3) << flops / 1e9
                << " GFLOP/s | " << iterations << " matmuls in "
                << seconds << " s\n" << std::flush;
      previous = completed;
      start = now;
      if (reports != 0)
        ++printed;
    }
    for (auto &worker : workers)
      worker.request_stop();
    for (auto &worker : workers)
      worker.join();
    for (const auto &error : errors)
      if (error)
        std::rethrow_exception(error);
    for (int worker = 0; worker < thread_count; ++worker)
      if (progress[worker].completed.load() != 0 && !correct(outputs[worker]))
        throw std::runtime_error("timed matmul produced an incorrect result");
    std::cout << "Timed results verified.\n";
  } catch (const std::exception &e) {
    std::cerr << "matmul_bench: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
