#include "runtime/cpu_pool.hpp"
#include "runtime/jit.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <thread>

#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <cmath>
#include <fstream>
#include <sched.h>
#include <string>
#elif defined(_WIN32)
#include <bit>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
#if defined(__linux__)
// Linux has no process-wide CPU mask. The main thread's, which taskset and
// cpuset cgroups set, stands for it; a caller that pins itself does not.
bool process_cpus(cpu_set_t &cpus) {
  return sched_getaffinity(getpid(), sizeof cpus, &cpus) == 0;
}

unsigned cgroup_cpu_quota() {
  std::ifstream groups("/proc/self/cgroup");
  std::string line;
  while (std::getline(groups, line) && line.rfind("0::", 0) != 0) {
  }
  if (line.rfind("0::", 0) != 0)
    return 0;
  const std::string root = "/sys/fs/cgroup";
  std::string dir = root + line.substr(3);
  if (dir.back() == '/')
    dir.pop_back();
  unsigned quota = 0;
  for (;; dir.resize(dir.rfind('/'))) {
    // "max <period>" sets no quota and does not parse as a number.
    std::ifstream file(dir + "/cpu.max");
    double limit, period;
    if (file >> limit >> period && limit > 0 && period > 0) {
      const auto cpus = static_cast<unsigned>(std::ceil(limit / period));
      quota = quota ? std::min(quota, cpus) : cpus;
    }
    if (dir.size() <= root.size())
      return quota;
  }
}
#endif

}

unsigned cpu_detail::available_cpus() {
#if defined(__linux__)
  if (cpu_set_t cpus; process_cpus(cpus)) {
    unsigned count = static_cast<unsigned>(CPU_COUNT(&cpus));
    if (const unsigned quota = cgroup_cpu_quota())
      count = std::min(count, quota);
    return std::max(1u, count);
  }
#elif defined(_WIN32)
  DWORD_PTR process = 0, system = 0;
  if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process)
    return static_cast<unsigned>(std::popcount(process));
#endif
  return std::max(1u, std::thread::hardware_concurrency());
}

namespace {

constexpr double min_range_work = 20000;
constexpr unsigned ranges_per_thread = 8;

std::atomic<unsigned> requested_threads{0};

struct Job {
  cpu_detail::RangeEntry entry;
  float **arguments;
  std::uint64_t count;
  std::uint64_t ranges;
  unsigned threads;
};

class Pool {
public:
  bool try_run(const Job &job) {
    if (busy.exchange(true, std::memory_order_acquire))
      return false;
    // A process may be out of threads (RLIMIT_NPROC, a cgroup pids limit).
    // Ranges are claimed, not assigned, so the job runs with the workers that
    // exist, even none, and the pool stops asking for more.
    while (can_grow && workers.size() + 1 < job.threads) {
      try {
        start_worker();
      } catch (...) {
        can_grow = false;
      }
    }
    const auto threads = static_cast<unsigned>(std::min<std::size_t>(job.threads, workers.size() + 1));
    current = job;
    next.store(0, std::memory_order_relaxed);
    const std::uint32_t generation = ++last_generation;
    state.store(std::uint64_t{generation} << 32 | open, std::memory_order_release);
    for (unsigned w = 0; w + 1 < threads; ++w) {
      workers[w].epoch.store(generation, std::memory_order_release);
      workers[w].epoch.notify_one();
    }
    claim();
    for (auto s = state.fetch_and(~open, std::memory_order_acq_rel) & ~open; s & joined;) {
      state.wait(s, std::memory_order_acquire);
      s = state.load(std::memory_order_acquire);
    }
    busy.store(false, std::memory_order_release);
    return true;
  }

private:
  struct alignas(64) Worker {
    std::atomic<std::uint32_t> epoch{0};
    std::thread thread;
  };

  static constexpr std::uint64_t open = std::uint64_t{1} << 31, joined = open - 1;

  void start_worker() {
    auto &worker = workers.emplace_back();
    try {
      worker.thread = std::thread(&Pool::serve, this, std::ref(worker));
    } catch (...) {
      workers.pop_back();
      throw;
    }
#if defined(__linux__)
    // A Linux thread starts with its creator's mask, and the first caller may
    // be pinned. Windows threads start with the process's mask already.
    if (cpu_set_t cpus; process_cpus(cpus))
      pthread_setaffinity_np(worker.thread.native_handle(), sizeof cpus, &cpus);
#endif
  }

  void claim() {
    const Job &job = current;
    for (std::uint64_t r; (r = next.fetch_add(1, std::memory_order_relaxed)) < job.ranges;)
      job.entry(job.arguments, static_cast<int>(job.count * r / job.ranges),
                static_cast<int>(job.count * (r + 1) / job.ranges));
  }

  bool join(std::uint32_t generation) {
    auto s = state.load(std::memory_order_acquire);
    do {
      if (s >> 32 != generation || !(s & open))
        return false;
    } while (!state.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel,
                                          std::memory_order_acquire));
    return true;
  }

  void serve(Worker &self) {
    for (std::uint32_t seen = 0;;) {
      self.epoch.wait(seen, std::memory_order_acquire);
      seen = self.epoch.load(std::memory_order_acquire);
      if (!join(seen))
        continue;
      claim();
      if (state.fetch_sub(1, std::memory_order_acq_rel) == (std::uint64_t{seen} << 32 | 1))
        state.notify_one();
    }
  }

  std::atomic<bool> busy{false};
  std::uint32_t last_generation = 0;
  Job current{};
  std::atomic<std::uint64_t> next{0};
  std::atomic<std::uint64_t> state{0};
  std::deque<Worker> workers;
  bool can_grow = true;
};

// Never destroyed: exit needs no join, and a kernel run from a static
// destructor still finds a live pool.
std::atomic<Pool *> instance{nullptr};

Pool &pool() {
#if !defined(_WIN32)
  // A forked child has none of the workers, so it starts a pool of its own.
  // The handler runs before fork returns, where allocating can deadlock on a
  // lock another thread held, so it only drops the pointer.
  static const int forks =
      pthread_atfork(nullptr, nullptr, [] { instance.store(nullptr, std::memory_order_relaxed); });
  (void)forks;
#endif
  Pool *current = instance.load(std::memory_order_acquire);
  if (!current) {
    auto *fresh = new Pool;
    if (instance.compare_exchange_strong(current, fresh, std::memory_order_acq_rel))
      current = fresh;
    else
      delete fresh;
  }
  return *current;
}
}

void set_cpu_threads(unsigned threads) {
  requested_threads.store(threads ? std::min(threads, cpu_detail::available_cpus()) : 0,
                          std::memory_order_relaxed);
}

std::uint64_t default_compile_memory_limit() {
  constexpr std::uint64_t most = std::uint64_t{16} << 30;
  std::uint64_t physical = 0;
#ifdef _WIN32
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof status;
  if (GlobalMemoryStatusEx(&status)) physical = status.ullTotalPhys;
#else
  const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page > 0) physical = static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page);
#endif
  return physical ? std::min(physical / 2, most) : most;
}

unsigned cpu_threads() {
  static const unsigned available = cpu_detail::available_cpus();
  const unsigned requested = requested_threads.load(std::memory_order_relaxed);
  return requested ? requested : available;
}

void cpu_detail::run(const LoadedStage &stage, float **arguments) {
  const unsigned threads = cpu_threads();
  const double by_work = stage.work / min_range_work;
  std::uint64_t ranges = std::min<std::uint64_t>(stage.iterations,
                                                 std::uint64_t{threads} * ranges_per_thread);
  if (!(by_work >= static_cast<double>(ranges)))
    ranges = by_work >= 1 ? static_cast<std::uint64_t>(by_work) : 1;
  const auto participants = static_cast<unsigned>(std::min<std::uint64_t>(threads, ranges));
  if (participants > 1 &&
      pool().try_run({stage.entry, arguments, stage.iterations, ranges, participants}))
    return;
  stage.entry(arguments, 0, static_cast<int>(stage.iterations));
}
