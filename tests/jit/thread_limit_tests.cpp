// A process that cannot start another thread still runs a kernel whose stages
// split, on the threads it has, with the bits of a single-threaded run.
#include "intellect.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/stage_log.hpp"
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <thread>
#ifdef __linux__
#include <sys/resource.h>
#endif

int main(int argc, char **argv) {
#ifndef __linux__
  (void)argc;
  (void)argv;
  std::cout << "skipped: RLIMIT_NPROC limits threads only on Linux\n";
  return 77;
#else
  // LeakSanitizer starts a thread at exit, so every exit restores the limit.
  rlimit original{};
  if (getrlimit(RLIMIT_NPROC, &original) != 0) {
    std::cout << "Thread limit failure: cannot read RLIMIT_NPROC\n";
    return 1;
  }
  auto restore = [&] { setrlimit(RLIMIT_NPROC, &original); };
  try {
    std::filesystem::path root, cc;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string option = argv[i];
      if (option == "--work-root") root = argv[i + 1];
      else if (option == "--cc") cc = argv[i + 1];
      else throw std::runtime_error("unknown argument: " + option);
    }
    check(!root.empty() && !cc.empty(), "--work-root and --cc are required");
    if (cpu_threads() < 2) {
      std::cout << "skipped: on one CPU every stage runs whole\n";
      return 77;
    }
    std::filesystem::create_directories(root);
    JitOptions options;
    options.work_root = root;
    options.compiler = cc;
    // Compiling starts the compiler as a child process, so it comes first.
    const auto graph = matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                              tensor({192, 192}, pattern(192 * 192, 5)));
    auto kernel = JitKernel::compile(graph, {}, options);
    auto logged = generate(graph);
    const auto log = root / "stage-log.txt";
    log_stages(logged, log, 1);
    auto observed = JitKernel::compile(logged, options);
    set_cpu_threads(1);
    const auto serial = run_poisoned(kernel, "one thread");

    rlimit limit = original;
    limit.rlim_cur = 0;
    check(setrlimit(RLIMIT_NPROC, &limit) == 0, "set RLIMIT_NPROC to 0");
    try {
      std::thread([] {}).join();
      restore();
      std::cout << "skipped: threads still start with RLIMIT_NPROC 0, as for root\n";
      return 77;
    } catch (const std::system_error &) {
    }

    set_cpu_threads(8);
    for (int run = 0; run < 2; ++run) {
      const auto split = run_poisoned(kernel, "eight threads without workers");
      check(split.size() == serial.size(), "output size");
      for (size_t i = 0; i < split.size(); ++i)
        check(std::bit_cast<std::uint32_t>(split[i]) == std::bit_cast<std::uint32_t>(serial[i]),
              "run " + std::to_string(run) + " output " + std::to_string(i) +
                  " matches one thread");
    }
    // The rendezvous that jit's several-threads check relies on fails here,
    // where no worker can join: the first range waits out its timeout and the
    // split stage shows one thread.
    std::filesystem::remove(log);
    const auto start = std::chrono::steady_clock::now();
    observed.run();
    const auto waited = std::chrono::steady_clock::now() - start;
    const auto split = check_stage_log(read_stage_log(log), stage_names(logged), "no workers");
    check(split.ranges >= 2 && split.threads == 1, "without workers a stage splits on its caller alone");
    check(waited >= std::chrono::seconds(1), "the first range waited for a second thread");
    restore();
    std::cout << "Thread limit: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    restore();
    std::cout << "Thread limit failure after " << checks << " checks: " << e.what() << "\n";
    return 1;
  }
#endif
}
