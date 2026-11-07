// The default CPU thread count follows the process's affinity mask, and pool
// workers run on that mask even when the caller that starts them is pinned.
#include "intellect.hpp"
#include "support/check.hpp"
#include "support/stage_log.hpp"
#include <bit>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <set>
#include <string>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

#ifdef __linux__
namespace {
std::set<int> threads_of_process() {
  std::set<int> ids;
  for (const auto &entry : std::filesystem::directory_iterator("/proc/self/task"))
    ids.insert(std::stoi(entry.path().filename().string()));
  return ids;
}

cpu_set_t only(std::initializer_list<int> cpus) {
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int cpu : cpus) CPU_SET(cpu, &set);
  return set;
}
} // namespace
#endif

int main(int argc, char **argv) {
#ifndef __linux__
  (void)argc;
  (void)argv;
  std::cout << "skipped: thread affinity is checked on Linux only\n";
  return 77;
#else
  try {
    std::filesystem::path root, cc;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string option = argv[i];
      if (option == "--work-root") root = argv[i + 1];
      else if (option == "--cc") cc = argv[i + 1];
      else throw std::runtime_error("unknown argument: " + option);
    }
    check(!root.empty() && !cc.empty(), "--work-root and --cc are required");
    cpu_set_t allowed;
    check(sched_getaffinity(0, sizeof allowed, &allowed) == 0, "read the process mask");
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE && cpus.size() < 2; ++cpu)
      if (CPU_ISSET(cpu, &allowed)) cpus.push_back(cpu);
    if (cpus.size() < 2) {
      std::cout << "skipped: the process may run on only one CPU\n";
      return 77;
    }

    // The default is computed on first use, so this is the first call.
    auto one = only({cpus[0]});
    check(sched_setaffinity(0, sizeof one, &one) == 0, "restrict the process to one CPU");
    check(cpu_threads() == 1, "a one-CPU process defaults to one thread, not " +
                                  std::to_string(cpu_threads()));

    const auto process = only({cpus[0], cpus[1]});
    check(sched_setaffinity(0, sizeof process, &process) == 0, "widen the process to two CPUs");
    std::filesystem::create_directories(root);
    JitOptions options;
    options.work_root = root;
    options.compiler = cc;
    auto kernel = JitKernel::compile(matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                                            tensor({192, 192}, pattern(192 * 192, 5))),
                                     {}, options);
    set_cpu_threads(1);
    const auto serial = kernel.run();

    // The first split stage starts the workers on the pinned caller's thread.
    const auto before = threads_of_process();
    std::vector<float> split;
    std::thread caller([&] {
      auto pinned = only({cpus[0]});
      if (sched_setaffinity(0, sizeof pinned, &pinned) != 0) return;
      set_cpu_threads(2);
      split = kernel.run();
    });
    caller.join();
    check(split.size() == serial.size(), "the pinned caller ran the kernel");
    for (size_t i = 0; i < split.size(); ++i)
      check(std::bit_cast<std::uint32_t>(split[i]) == std::bit_cast<std::uint32_t>(serial[i]),
            "output " + std::to_string(i) + " matches one thread");
    size_t workers = 0;
    for (int id : threads_of_process()) {
      if (before.count(id)) continue;
      ++workers;
      cpu_set_t mask;
      check(sched_getaffinity(id, sizeof mask, &mask) == 0, "read a worker's mask");
      check(CPU_EQUAL(&mask, &process), "worker " + std::to_string(id) + " runs on " +
                                            std::to_string(CPU_COUNT(&mask)) +
                                            " CPUs, not the process's two");
    }
    check(workers == 1, "two threads started one worker, not " + std::to_string(workers));
    std::cout << "CPU affinity: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cout << "CPU affinity failure after " << checks << " checks: " << e.what() << "\n";
    return 1;
  }
#endif
}
