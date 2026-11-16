#ifndef CUDA_RUNTIME_TEST_HPP
#define CUDA_RUNTIME_TEST_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace cuda_detail::test {
enum class DriverCall {
  ContextCreate, ContextPush, ContextPop, ContextDestroy,
  ModuleLoad, ModuleUnload, Allocate, Free, HtoD, DtoH,
  Launch, StreamSync, EventSync, Compile, DtoD, GraphCapture, GraphLaunch, HostAllocate, Count
};
enum class FaultPoint { Allocation, Launch, ExecutionSync, Free, Unload, ProgramDownload };
enum class RetainedRelease { Succeed, Recoverable, Fatal };
void poison_device_memory(bool) noexcept;
struct PoisonedDeviceMemory {
  PoisonedDeviceMemory() noexcept { poison_device_memory(true); }
  ~PoisonedDeviceMemory() { poison_device_memory(false); }
  PoisonedDeviceMemory(const PoisonedDeviceMemory &) = delete;
  PoisonedDeviceMemory &operator=(const PoisonedDeviceMemory &) = delete;
};
struct DriverCounters {
  std::array<uint64_t, static_cast<size_t>(DriverCall::Count)> calls{};
  uint64_t htod_bytes = 0, dtoh_bytes = 0, injected_failures = 0;
  uint64_t dtod_bytes = 0;
  uint64_t pinned_bytes = 0;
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
