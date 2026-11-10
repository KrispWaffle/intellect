#ifndef CUDA_RUNTIME_TEST_HPP
#define CUDA_RUNTIME_TEST_HPP

#ifdef INTELLECT_CUDA_TEST_HOOKS
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cuda_detail::test {
enum class DriverCall {
  ContextCreate, ContextPush, ContextPop, ContextDestroy,
  ModuleLoad, ModuleUnload, Allocate, Free, HtoD, DtoH,
  Launch, StreamSync, EventSync, Compile, DtoD, GraphCapture, GraphLaunch, Count
};
enum class FaultPoint { Allocation, Launch, ExecutionSync, Free, Unload, ProgramDownload };
enum class RetainedRelease { Succeed, Recoverable, Fatal };
// While on, every device allocation starts filled with a value no check expects,
// so a kernel that skips a store fails whatever memory the driver recycles.
void poison_allocations(bool) noexcept;
struct DriverCounters {
  std::array<uint64_t, static_cast<size_t>(DriverCall::Count)> calls{};
  uint64_t htod_bytes = 0, dtoh_bytes = 0, injected_failures = 0;
  uint64_t dtod_bytes = 0;
  uint64_t released = 0;
};
class ScopedDriverProbe {
public:
  ScopedDriverProbe();
  ~ScopedDriverProbe() noexcept;
  ScopedDriverProbe(const ScopedDriverProbe &) = delete;
  ScopedDriverProbe &operator=(const ScopedDriverProbe &) = delete;
  DriverCounters counters() const noexcept;
  void fail_on(FaultPoint, size_t occurrence = 1);
  // Result of retrying a handle whose injected Free/Unload fault left it retained.
  void retained_releases(RetainedRelease) noexcept;
  size_t held_releases() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  friend void record_call(DriverCall) noexcept;
  friend void record_transfer(DriverCall, size_t) noexcept;
  friend bool fault(FaultPoint) noexcept;
  friend void record_release() noexcept;
  friend RetainedRelease release_fault(FaultPoint, uint64_t) noexcept;
};
}
#endif

#endif
