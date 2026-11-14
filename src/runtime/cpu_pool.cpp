#include "runtime/cpu_pool.hpp"
#include "runtime/jit.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <thread>

#if !defined(_WIN32)
#include <pthread.h>
#endif
#if defined(__linux__)
#include <cmath>
#include <fstream>
#include <sched.h>
#include <string>
#include <unistd.h>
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

// The tightest cgroup v2 CPU quota on this process's cgroup or an ancestor,
// rounded up to whole CPUs; 0 when none applies or none can be read.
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

// The CPUs this process may run on: its affinity mask, capped on Linux by a
// cgroup v2 CPU quota such as docker --cpus.
unsigned available_cpus() {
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

// Smallest estimated work, in scalar instructions, worth a range of its own,
// and ranges per thread. Threads that finish early claim more ranges, so a
// slow core (an efficiency core or a busy hyperthread) delays a stage by one
// small range instead of a 1/threads share. docs/performance.md has the
// measurements behind both.
constexpr double min_range_work = 20000;
constexpr unsigned ranges_per_thread = 8;

std::atomic<unsigned> requested_threads{0};

struct Job {
  cpu_detail::RangeEntry entry;
  float **arguments;
  std::uint64_t count;
  std::uint64_t ranges; // equal contiguous parts of [0, count)
  unsigned threads;     // that claim them, the caller included
};

// Each worker sleeps on its own epoch, so a job wakes only the workers it
// asks for. A woken worker joins only while the job is open. The caller
// closes it once every range is claimed and then waits only for workers that
// joined, so a worker that wakes late (from a deep idle state, or behind
// another process) costs the stage nothing.
class Pool {
public:
  // False when another caller's job is running.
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
    std::atomic<std::uint32_t> epoch{0}; // the latest job it was asked to join
    std::thread thread;
  };

  // state holds the job's generation, whether it is open, and how many workers joined.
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
    // count fits in int, so every bound does.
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

  // Only a joined worker reads current and next, and the caller changes
  // neither until every joined worker has left.
  void serve(Worker &self) {
    for (std::uint32_t seen = 0;;) {
      self.epoch.wait(seen, std::memory_order_acquire);
      seen = self.epoch.load(std::memory_order_acquire);
      if (!join(seen))
        continue;
      claim();
      // The last worker to leave a closed job wakes the caller.
      if (state.fetch_sub(1, std::memory_order_acq_rel) == (std::uint64_t{seen} << 32 | 1))
        state.notify_one();
    }
  }

  std::atomic<bool> busy{false};
  std::uint32_t last_generation = 0;
  Job current{};
  std::atomic<std::uint64_t> next{0};
  std::atomic<std::uint64_t> state{0};
  std::deque<Worker> workers; // grows only while busy; never shrinks
  bool can_grow = true;        // false once a worker failed to start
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
} // namespace

void set_cpu_threads(unsigned threads) {
  requested_threads.store(threads ? std::min(threads, available_cpus()) : 0, std::memory_order_relaxed);
}

unsigned cpu_threads() {
  static const unsigned available = available_cpus();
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
