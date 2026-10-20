#ifndef CUDA_TUNE_TEST_HPP
#define CUDA_TUNE_TEST_HPP

#ifdef INTELLECT_CUDA_TEST_HOOKS
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cuda_detail::test {
enum class TuneCheckpoint {
  Begin, BeforeGeneration, AfterGeneration, BeforeCompile, AfterCompile,
  BeforeAllocate, AfterAllocate, BeforeSnapshot, AfterSnapshot,
  BeforeValidation, AfterValidation, BeforeWarmup, AfterWarmup,
  BeforeSample, AfterSample, BeforeCleanup, AfterCleanup,
  BeforeRetirement, AfterRetirement, Count
};
struct TuneCounters {
  uint64_t candidate_compiles = 0, validation_runs = 0, warmups = 0, samples = 0;
  uint64_t cache_lookups = 0, cache_hits = 0, publications = 0;
  uint64_t generations = 0, reservations = 0, trial_executions = 0;
  uint64_t live_modules = 0, peak_modules = 0;
  uint64_t live_trial_bytes = 0, peak_trial_bytes = 0, host_staging_bytes = 0;
  uint64_t injected_compile_failures = 0, forced_mismatches = 0;
  std::array<bool, 6> sample_tile16{};
  std::array<uint64_t, static_cast<size_t>(TuneCheckpoint::Count)> checkpoints{};
};
class ScopedTuneProbe {
public:
  ScopedTuneProbe();
  ~ScopedTuneProbe() noexcept;
  ScopedTuneProbe(const ScopedTuneProbe &) = delete;
  ScopedTuneProbe &operator=(const ScopedTuneProbe &) = delete;
  TuneCounters counters() const noexcept;
  void advance_clock(TuneCheckpoint, std::chrono::milliseconds,
                     size_t occurrence = 1);
  void fail_candidate_compile(size_t occurrence = 1);
  void force_mismatch();
  void sample_durations(const std::array<double, 6> &);

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  friend struct TuneProbeAccess;
};
}
#endif

#endif
