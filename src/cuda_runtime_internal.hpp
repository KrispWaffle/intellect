#ifndef CUDA_RUNTIME_INTERNAL_HPP
#define CUDA_RUNTIME_INTERNAL_HPP

#include "cuda_device.hpp"
#include "kernel.hpp"
#include "cuda_runtime_test.hpp"
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>

#if INTELLECT_ENABLE_CUDA
#include <cuda.h>
#endif

namespace cuda_detail {
struct ContextState {
  int ordinal;
  std::mutex mutex;
  bool poisoned = false;
#if INTELLECT_ENABLE_CUDA
  CUdevice device = 0;
  CUcontext context = nullptr;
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
  bool active = false;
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
  void clear(ContextOperation &) noexcept;
  void abandon() noexcept;
#endif

private:
  std::shared_ptr<ContextState> owner;
#if INTELLECT_ENABLE_CUDA
  CUdeviceptr value = 0;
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

#ifdef INTELLECT_CUDA_TEST_HOOKS
namespace test {
void record_call(DriverCall) noexcept;
void record_transfer(DriverCall, size_t) noexcept;
bool fault(FaultPoint) noexcept;
}
#endif

#if INTELLECT_ENABLE_CUDA
void check(CUresult, const char *, ContextState * = nullptr);
void cleanup_result(CUresult, ContextState &) noexcept;
CUresult stream_sync(CUstream);
void execution_sync(ContextOperation &, CUevent);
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
