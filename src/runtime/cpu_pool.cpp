#include "runtime/cpu_pool.hpp"
#include "runtime/jit.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <thread>

namespace {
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

Pool &pool() {
  // Never destroyed: exit needs no join, and a kernel run from a static
  // destructor still finds a live pool.
  static Pool *instance = new Pool;
  return *instance;
}
} // namespace

void set_cpu_threads(unsigned threads) {
  requested_threads.store(threads, std::memory_order_relaxed);
}

unsigned cpu_threads() {
  static const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
  const unsigned requested = requested_threads.load(std::memory_order_relaxed);
  return requested ? requested : hardware;
}

void cpu_detail::run(const LoadedStage &stage, float **arguments) {
  const unsigned threads = cpu_threads();
  const double by_work = stage.work / min_range_work;
  std::uint64_t ranges = std::min<std::uint64_t>(stage.outputs,
                                                 std::uint64_t{threads} * ranges_per_thread);
  if (!(by_work >= static_cast<double>(ranges)))
    ranges = by_work >= 1 ? static_cast<std::uint64_t>(by_work) : 1;
  const auto participants = static_cast<unsigned>(std::min<std::uint64_t>(threads, ranges));
  if (participants > 1 &&
      pool().try_run({stage.entry, arguments, stage.outputs, ranges, participants}))
    return;
  stage.entry(arguments, 0, static_cast<int>(stage.outputs));
}
