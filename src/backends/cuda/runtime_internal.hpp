#ifndef CUDA_RUNTIME_INTERNAL_HPP
#define CUDA_RUNTIME_INTERNAL_HPP

#include "backends/cuda/device.hpp"
#include "backends/cuda/jit.hpp"
#include "compiler/kernel.hpp"
#include "backends/cuda/runtime_test.hpp"
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#if INTELLECT_ENABLE_CUDA
#include "backends/cuda/driver_compat.hpp"
#endif

namespace cuda_detail {
bool nvrtc_stops_compiles() noexcept;
// While one lives on a thread, CudaJitKernel::run_into fills its device output
// with pattern before each launch, so a check can tell which elements a kernel
// left unwritten even when its inputs live on the host.
struct OutputFill {
  explicit OutputFill(std::uint32_t pattern) noexcept;
  ~OutputFill();
  OutputFill(const OutputFill &) = delete;
  OutputFill &operator=(const OutputFill &) = delete;
};
struct ContextState {
  int ordinal;
  std::mutex mutex;
  bool poisoned = false;
#if INTELLECT_ENABLE_CUDA
  CUdevice device = 0;
  CUcontext context = nullptr;
  CUstream last_async_stream = nullptr;
  std::vector<CUdeviceptr> unreleased_memory;
  std::vector<CUmodule> unreleased_modules;
#endif
  explicit ContextState(int);
  ~ContextState() noexcept;
  void healthy() const;
};

class ContextOperation {
public:
  explicit ContextOperation(std::shared_ptr<ContextState>, bool cleanup = false);
  ~ContextOperation() noexcept;
  ContextOperation(const ContextOperation &) = delete;
  ContextOperation &operator=(const ContextOperation &) = delete;
  void finish();
  ContextState &state() const noexcept;

private:
  std::shared_ptr<ContextState> owner;
  std::unique_lock<std::mutex> lock;
#if INTELLECT_ENABLE_CUDA
  bool active = false;
#endif
  void release_retained() noexcept;
};

class DeviceAllocation {
public:
  explicit DeviceAllocation(std::shared_ptr<ContextState>);
  ~DeviceAllocation() noexcept;
  DeviceAllocation(DeviceAllocation &&) noexcept;
  DeviceAllocation &operator=(DeviceAllocation &&) noexcept;
  DeviceAllocation(const DeviceAllocation &) = delete;
  DeviceAllocation &operator=(const DeviceAllocation &) = delete;
#if INTELLECT_ENABLE_CUDA
  CUdeviceptr pointer() const noexcept;
  void allocate(ContextOperation &, size_t);
  CUresult clear(ContextOperation &) noexcept;
  void abandon() noexcept;
#endif

private:
  std::shared_ptr<ContextState> owner;
#if INTELLECT_ENABLE_CUDA
  CUdeviceptr value = 0;
#endif
  void release() noexcept;
};

constexpr size_t max_pinned_upload = size_t(16) << 10;
constexpr size_t max_pinned_upload_buffer = size_t(256) << 10;
constexpr size_t min_pinned_download = size_t(32) << 10;
constexpr size_t max_pinned_download = size_t(2) << 20;

class PinnedBuffer {
public:
  explicit PinnedBuffer(std::shared_ptr<ContextState>);
  ~PinnedBuffer() noexcept;
  PinnedBuffer(PinnedBuffer &&) noexcept;
  PinnedBuffer &operator=(PinnedBuffer &&) noexcept;
  PinnedBuffer(const PinnedBuffer &) = delete;
  PinnedBuffer &operator=(const PinnedBuffer &) = delete;
#if INTELLECT_ENABLE_CUDA
  char *data() const noexcept;
  size_t capacity() const noexcept;
  void ensure(ContextOperation &, size_t bytes, size_t cap = max_pinned_download);
  CUresult clear(ContextOperation &) noexcept;
  void abandon() noexcept;
#endif

private:
  std::shared_ptr<ContextState> owner;
#if INTELLECT_ENABLE_CUDA
  void *value = nullptr;
  size_t bytes_capacity = 0;
#endif
  void release() noexcept;
};

struct DeviceBufferDescriptor {
  std::vector<int> shape;
  Dtype dtype;
  size_t numel;
  size_t byte_size;
  const void *context_owner;
  const void *allocation_owner;
  uint64_t address;
  bool initialized;
};
void validate_device_buffer(const BufferBinding &, const DeviceBufferDescriptor &,
                            const void *context_owner, bool require_initialized);
bool device_ranges_overlap(uint64_t, size_t, uint64_t, size_t);

namespace test {
void record_call(DriverCall) noexcept;
void record_transfer(DriverCall, size_t) noexcept;
void record_release() noexcept;
bool fault(FaultPoint) noexcept;
RetainedRelease release_fault(FaultPoint, uint64_t) noexcept;
}

std::vector<std::string> nvrtc_options(int compute_target);

inline bool use_cuda_graphs(const CudaJitOptions &options, size_t launches) noexcept {
  if (!launches) return false;
  if (options.graphs.has_value()) return *options.graphs;
  return options.reuse_device_buffers && !options.stage_timing && launches > 1;
}

#if INTELLECT_ENABLE_CUDA
int nvrtc_compute_target(int capability);
void check(CUresult, const char *, ContextState * = nullptr);
void cleanup_result(CUresult, ContextState &) noexcept;
CUresult unload_module(CUmodule, ContextState &) noexcept;
void retain_module(ContextState &, CUmodule) noexcept;
CUresult stream_sync(CUstream);
void poison_output_if_testing(ContextState &, CUdeviceptr, size_t, CUstream);
void fill_output_if_requested(ContextState &, CUdeviceptr, size_t, CUstream);
void execution_sync(ContextOperation &, CUevent);
void execution_stream_sync(ContextOperation &, CUstream);
#endif
}

struct CudaContext::Impl {
  std::shared_ptr<cuda_detail::ContextState> state;
  explicit Impl(std::shared_ptr<cuda_detail::ContextState>);
};
struct CudaDeviceBuffer::Impl {
  std::shared_ptr<cuda_detail::ContextState> state;
  std::vector<int> shape;
  size_t count;
  size_t bytes;
  bool ready;
  cuda_detail::DeviceAllocation allocation;
  Impl(std::shared_ptr<cuda_detail::ContextState>, std::vector<int>, size_t, size_t);
  cuda_detail::DeviceBufferDescriptor descriptor() const;
};

#endif
