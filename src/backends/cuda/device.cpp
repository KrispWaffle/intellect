#include "backends/cuda/device.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "viz/trace.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>
#include <stdexcept>

namespace {
[[noreturn]] void reject(const std::string &s) {
  throw std::invalid_argument("cuda device: " + s);
}
[[noreturn]] void fail(const std::string &s) {
  throw std::runtime_error("cuda device: " + s);
}
#if INTELLECT_ENABLE_CUDA
bool fatal(CUresult result) noexcept {
  switch (result) {
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT:
  case CUDA_ERROR_CONTEXT_IS_DESTROYED:
  case CUDA_ERROR_DEVICE_UNAVAILABLE:
  case CUDA_ERROR_ECC_UNCORRECTABLE:
  case CUDA_ERROR_ILLEGAL_ADDRESS:
  case CUDA_ERROR_LAUNCH_TIMEOUT:
  case CUDA_ERROR_ASSERT:
  case CUDA_ERROR_HARDWARE_STACK_ERROR:
  case CUDA_ERROR_ILLEGAL_INSTRUCTION:
  case CUDA_ERROR_MISALIGNED_ADDRESS:
  case CUDA_ERROR_INVALID_ADDRESS_SPACE:
  case CUDA_ERROR_INVALID_PC:
  case CUDA_ERROR_LAUNCH_FAILED:
  case CUDA_ERROR_UNKNOWN:
    return true;
  default:
    return false;
  }
}
CUresult injected(cuda_detail::test::RetainedRelease release) noexcept {
  return release == cuda_detail::test::RetainedRelease::Fatal ? CUDA_ERROR_ILLEGAL_ADDRESS
                                                              : CUDA_ERROR_INVALID_VALUE;
}
CUresult free_memory(CUdeviceptr pointer, cuda_detail::ContextState &state) noexcept {
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::Free);
  auto release = cuda_detail::test::release_fault(cuda_detail::test::FaultPoint::Free, pointer);
  auto result = release == cuda_detail::test::RetainedRelease::Succeed ? cuMemFree(pointer)
                                                                       : injected(release);
  if (result == CUDA_SUCCESS) cuda_detail::test::record_release();
  cuda_detail::cleanup_result(result, state);
  return result;
}
#endif
}

namespace cuda_detail {
namespace {
thread_local std::optional<std::uint32_t> output_fill;
}
OutputFill::OutputFill(std::uint32_t pattern) noexcept { output_fill = pattern; }
OutputFill::~OutputFill() { output_fill.reset(); }
}

namespace cuda_detail::test {
struct ScopedDriverProbe::Impl {
  DriverCounters counts;
  std::optional<FaultPoint> point;
  size_t remaining = 0;
  RetainedRelease retained = RetainedRelease::Succeed;
  std::vector<uint64_t> held;
};
namespace {
thread_local ScopedDriverProbe *probe = nullptr;
std::atomic<bool> poisoning{false};
}
void poison_device_memory(bool on) noexcept { poisoning = on; }
ScopedDriverProbe::ScopedDriverProbe() {
  if (probe) throw std::logic_error("cuda probe: nested scope");
  impl = std::make_unique<Impl>();
  probe = this;
}
ScopedDriverProbe::~ScopedDriverProbe() noexcept { probe = nullptr; }
DriverCounters ScopedDriverProbe::counters() const noexcept { return impl->counts; }
void ScopedDriverProbe::fail_on(FaultPoint point, size_t occurrence) {
  if (!occurrence) throw std::invalid_argument("cuda probe: zero occurrence");
  if (point != FaultPoint::Allocation && point != FaultPoint::Launch &&
      point != FaultPoint::ExecutionSync && point != FaultPoint::Free &&
      point != FaultPoint::Unload && point != FaultPoint::ProgramDownload &&
      point != FaultPoint::Drain)
    throw std::invalid_argument("cuda probe: unknown checkpoint");
  impl->point = point;
  impl->remaining = occurrence;
}
void ScopedDriverProbe::retained_releases(RetainedRelease release) noexcept {
  impl->retained = release;
}
size_t ScopedDriverProbe::held_releases() const noexcept { return impl->held.size(); }
void record_call(DriverCall call) noexcept {
  if (probe) ++probe->impl->counts.calls[static_cast<size_t>(call)];
}
void record_transfer(DriverCall call, size_t bytes) noexcept {
  if (!probe) return;
  if (call == DriverCall::HtoD) probe->impl->counts.htod_bytes += bytes;
  if (call == DriverCall::DtoH) probe->impl->counts.dtoh_bytes += bytes;
  if (call == DriverCall::DtoD) probe->impl->counts.dtod_bytes += bytes;
}
void record_release() noexcept {
  if (probe) ++probe->impl->counts.released;
}
bool fault(FaultPoint point) noexcept {
  if (!probe || probe->impl->point != point) return false;
  if (--probe->impl->remaining) return false;
  probe->impl->point.reset();
  ++probe->impl->counts.injected_failures;
  return true;
}
RetainedRelease release_fault(FaultPoint point, uint64_t handle) noexcept {
  if (!probe) return RetainedRelease::Succeed;
  auto &p = *probe->impl;
  if (auto held = std::find(p.held.begin(), p.held.end(), handle); held != p.held.end()) {
    if (p.retained != RetainedRelease::Succeed) return p.retained;
    p.held.erase(held);
    return RetainedRelease::Succeed;
  }
  if (!fault(point)) return RetainedRelease::Succeed;
  try { p.held.push_back(handle); } catch (...) {}
  return RetainedRelease::Recoverable;
}
}

namespace cuda_detail {
ContextState::ContextState(int device) : ordinal(device) {}
ContextState::~ContextState() noexcept {
#if INTELLECT_ENABLE_CUDA
  if (context) {
    test::record_call(test::DriverCall::ContextDestroy);
    cuCtxDestroy(context);
  }
#endif
}
void ContextState::healthy() const {
  if (poisoned) fail("context is poisoned by an earlier CUDA failure");
}

ContextOperation::ContextOperation(std::shared_ptr<ContextState> state, bool cleanup)
    : owner(std::move(state)), lock(owner->mutex) {
  if (!cleanup) owner->healthy();
#if INTELLECT_ENABLE_CUDA
  if (!owner->context) {
    if (cleanup) return;
    test::record_call(test::DriverCall::ContextCreate);
    check(cuda_detail::create_context(&owner->context, 0, owner->device), "cuCtxCreate", owner.get());
    if (char name[256]{}; viz::enabled() && cuDeviceGetName(name, sizeof name, owner->device) == CUDA_SUCCESS)
      viz::run_detail("devices", "CUDA device " + std::to_string(owner->ordinal), name);
  } else {
    test::record_call(test::DriverCall::ContextPush);
    check(cuCtxPushCurrent(owner->context), "cuCtxPushCurrent", owner.get());
  }
  active = true;
  release_retained();
  if (cleanup || !owner->poisoned) return;
  active = false;
  test::record_call(test::DriverCall::ContextPop);
  CUcontext popped = nullptr;
  cuCtxPopCurrent(&popped);
  owner->healthy();
#else
  if (!cleanup) fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
ContextOperation::~ContextOperation() noexcept {
#if INTELLECT_ENABLE_CUDA
  if (active) {
    test::record_call(test::DriverCall::ContextPop);
    CUcontext popped = nullptr;
    auto result = cuCtxPopCurrent(&popped);
    if (result != CUDA_SUCCESS || popped != owner->context) owner->poisoned = true;
  }
#endif
}
void ContextOperation::finish() {
#if INTELLECT_ENABLE_CUDA
  if (active) {
    active = false;
    test::record_call(test::DriverCall::ContextPop);
    CUcontext popped = nullptr;
    auto result = cuCtxPopCurrent(&popped);
    if (result != CUDA_SUCCESS || popped != owner->context) owner->poisoned = true;
    check(result, "cuCtxPopCurrent", owner.get());
    if (popped != owner->context) fail("cuCtxPopCurrent: unexpected context");
  }
#endif
}
ContextState &ContextOperation::state() const noexcept { return *owner; }
void ContextOperation::release_retained() noexcept {
#if INTELLECT_ENABLE_CUDA
  if (owner->poisoned) return;
  std::erase_if(owner->unreleased_memory, [&](CUdeviceptr p) {
    return free_memory(p, *owner) == CUDA_SUCCESS;
  });
  std::erase_if(owner->unreleased_modules, [&](CUmodule m) {
    return unload_module(m, *owner) == CUDA_SUCCESS;
  });
#endif
}

DeviceAllocation::DeviceAllocation(std::shared_ptr<ContextState> state)
    : owner(std::move(state)) {}
DeviceAllocation::~DeviceAllocation() noexcept { release(); }
DeviceAllocation::DeviceAllocation(DeviceAllocation &&other) noexcept
    : owner(std::move(other.owner)) {
#if INTELLECT_ENABLE_CUDA
  value = other.value;
  other.value = 0;
#endif
}
DeviceAllocation &DeviceAllocation::operator=(DeviceAllocation &&other) noexcept {
  if (this == &other) return *this;
  release();
  owner = std::move(other.owner);
#if INTELLECT_ENABLE_CUDA
  value = other.value;
  other.value = 0;
#endif
  return *this;
}
void DeviceAllocation::release() noexcept {
#if INTELLECT_ENABLE_CUDA
  if (!value) return;
  try {
    ContextOperation operation(owner, true);
    clear(operation);
  } catch (...) {
    try {
      std::lock_guard lock(owner->mutex);
      owner->unreleased_memory.push_back(value);
    } catch (...) {}
    value = 0;
  }
#endif
}
#if INTELLECT_ENABLE_CUDA
CUdeviceptr DeviceAllocation::pointer() const noexcept { return value; }
void DeviceAllocation::allocate(ContextOperation &operation, size_t bytes) {
  if (&operation.state() != owner.get() || value)
    throw std::logic_error("cuda device: invalid allocation owner");
  if (!bytes) return;
  if (test::fault(test::FaultPoint::Allocation))
    check(CUDA_ERROR_OUT_OF_MEMORY, "cuMemAlloc injected", owner.get());
  test::record_call(test::DriverCall::Allocate);
  check(cuMemAlloc(&value, bytes), "cuMemAlloc", owner.get());
  if (test::poisoning) {
    check(cuMemsetD8(value, 0xde, bytes), "cuMemsetD8 poison", owner.get());
    // Kernels run on non-blocking streams, which do not wait for the default stream.
    check(stream_sync(nullptr), "cuStreamSynchronize poison", owner.get());
  }
}
CUresult DeviceAllocation::clear(ContextOperation &operation) noexcept {
  if (!value) return CUDA_SUCCESS;
  if (&operation.state() != owner.get()) {
    owner->poisoned = true;
    value = 0;
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  auto result = free_memory(value, *owner);
  if (result != CUDA_SUCCESS) {
    try { owner->unreleased_memory.push_back(value); } catch (...) {}
  }
  value = 0;
  return result;
}
void DeviceAllocation::abandon() noexcept { value = 0; }
#endif

PinnedBuffer::PinnedBuffer(std::shared_ptr<ContextState> state)
    : owner(std::move(state)) {}
PinnedBuffer::~PinnedBuffer() noexcept { release(); }
PinnedBuffer::PinnedBuffer(PinnedBuffer &&other) noexcept
    : owner(std::move(other.owner)) {
#if INTELLECT_ENABLE_CUDA
  value = other.value;
  bytes_capacity = other.bytes_capacity;
  other.value = nullptr;
  other.bytes_capacity = 0;
#endif
}
PinnedBuffer &PinnedBuffer::operator=(PinnedBuffer &&other) noexcept {
  if (this == &other) return *this;
  release();
  owner = std::move(other.owner);
#if INTELLECT_ENABLE_CUDA
  value = other.value;
  bytes_capacity = other.bytes_capacity;
  other.value = nullptr;
  other.bytes_capacity = 0;
#endif
  return *this;
}
void PinnedBuffer::release() noexcept {
#if INTELLECT_ENABLE_CUDA
  if (!value) return;
  try {
    ContextOperation operation(owner, true);
    clear(operation);
  } catch (...) {
    value = nullptr;
    bytes_capacity = 0;
  }
#endif
}
#if INTELLECT_ENABLE_CUDA
char *PinnedBuffer::data() const noexcept { return static_cast<char *>(value); }
size_t PinnedBuffer::capacity() const noexcept { return bytes_capacity; }
void PinnedBuffer::ensure(ContextOperation &operation, size_t bytes) {
  if (&operation.state() != owner.get())
    throw std::logic_error("cuda device: invalid pinned buffer owner");
  if (bytes <= bytes_capacity) return;
  const size_t previous = bytes_capacity;
  if (value) {
    auto freed = clear(operation);
    check(freed, "cuMemFreeHost", owner.get());
  }
  size_t target = std::max(bytes, size_t(4096));
  if (bytes <= max_pinned_staging && previous)
    target = std::min(max_pinned_staging, std::max(target, previous * 2));
  void *fresh = nullptr;
  check(cuMemAllocHost(&fresh, target), "cuMemAllocHost", owner.get());
  value = fresh;
  bytes_capacity = target;
}
CUresult PinnedBuffer::clear(ContextOperation &operation) noexcept {
  if (!value) return CUDA_SUCCESS;
  if (&operation.state() != owner.get()) {
    owner->poisoned = true;
    value = nullptr;
    bytes_capacity = 0;
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  auto result = cuMemFreeHost(value);
  cleanup_result(result, *owner);
  value = nullptr;
  bytes_capacity = 0;
  return result;
}
void PinnedBuffer::abandon() noexcept {
  value = nullptr;
  bytes_capacity = 0;
}
void cleanup_result(CUresult result, ContextState &state) noexcept {
  if (fatal(result)) state.poisoned = true;
}
CUresult unload_module(CUmodule module, ContextState &state) noexcept {
  test::record_call(test::DriverCall::ModuleUnload);
  auto release = test::release_fault(test::FaultPoint::Unload, reinterpret_cast<uint64_t>(module));
  auto result = release == test::RetainedRelease::Succeed ? cuModuleUnload(module) : injected(release);
  cleanup_result(result, state);
  return result;
}
void retain_module(ContextState &state, CUmodule module) noexcept {
  try { state.unreleased_modules.push_back(module); } catch (...) {}
}
void check(CUresult result, const char *api, ContextState *state) {
  if (result == CUDA_SUCCESS) return;
  if (state && fatal(result)) state->poisoned = true;
  const char *name = nullptr, *text = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &text);
  fail(std::string(api) + ": " + (name ? name : "unknown") + " " +
       (text ? text : ""));
}
void poison_output_if_testing(ContextState &state, CUdeviceptr pointer, size_t bytes, CUstream stream) {
  if (test::poisoning && bytes)
    check(cuMemsetD8Async(pointer, 0xde, bytes, stream), "cuMemsetD8Async poison", &state);
}
void fill_output_if_requested(ContextState &state, CUdeviceptr pointer, size_t bytes, CUstream stream) {
  if (output_fill && bytes)
    check(cuMemsetD32Async(pointer, *output_fill, bytes / sizeof(float), stream), "cuMemsetD32Async output fill",
          &state);
}
CUresult stream_sync(CUstream stream) {
  test::record_call(test::DriverCall::StreamSync);
  if (test::fault(test::FaultPoint::Drain)) return CUDA_ERROR_INVALID_VALUE;
  return cuStreamSynchronize(stream);
}
void execution_sync(ContextOperation &operation, CUevent event) {
  test::record_call(test::DriverCall::EventSync);
  auto result = cuEventSynchronize(event);
  check(result, "cuEventSynchronize", &operation.state());
  if (test::fault(test::FaultPoint::ExecutionSync))
    check(CUDA_ERROR_LAUNCH_FAILED, "cuEventSynchronize injected", &operation.state());
}
void execution_stream_sync(ContextOperation &operation, CUstream stream) {
  check(stream_sync(stream), "cuStreamSynchronize", &operation.state());
  if (test::fault(test::FaultPoint::ExecutionSync))
    check(CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize injected", &operation.state());
}
#endif

void validate_device_buffer(const BufferBinding &binding,
                            const DeviceBufferDescriptor &buffer,
                            const void *context_owner, bool require_initialized) {
  auto count = static_cast<size_t>(checked_numel(buffer.shape));
  if (count > std::numeric_limits<size_t>::max() / sizeof(float) ||
      buffer.dtype != Dtype::FLOAT || buffer.shape != binding.shape ||
      buffer.numel != count || buffer.numel != binding.numel ||
      buffer.byte_size != count * sizeof(float) || buffer.byte_size != binding.byte_size)
    reject("buffer shape, dtype, numel or capacity differs from binding");
  if (!context_owner || buffer.context_owner != context_owner)
    reject("buffer belongs to another context owner");
  if ((buffer.byte_size && (!buffer.allocation_owner || !buffer.address)) ||
      (!buffer.byte_size && buffer.address))
    reject("invalid device buffer allocation");
  if (buffer.byte_size > std::numeric_limits<uint64_t>::max() - buffer.address)
    reject("device buffer address range overflows");
  if (require_initialized && buffer.byte_size && !buffer.initialized)
    reject("input buffer is uninitialized");
}
bool device_ranges_overlap(uint64_t a, size_t an, uint64_t b, size_t bn) {
  if (an > std::numeric_limits<uint64_t>::max() - a ||
      bn > std::numeric_limits<uint64_t>::max() - b)
    reject("device buffer address range overflows");
  if (!an || !bn) return false;
  return a <= b ? b - a < an : a - b < bn;
}
}

CudaContext::Impl::Impl(std::shared_ptr<cuda_detail::ContextState> s)
    : state(std::move(s)) {}
CudaDeviceBuffer::Impl::Impl(std::shared_ptr<cuda_detail::ContextState> s,
                             std::vector<int> dimensions, size_t n, size_t size)
    : state(std::move(s)), shape(std::move(dimensions)), count(n), bytes(size),
      ready(!size), allocation(state) {}
cuda_detail::DeviceBufferDescriptor CudaDeviceBuffer::Impl::descriptor() const {
  uint64_t address = 0;
#if INTELLECT_ENABLE_CUDA
  address = allocation.pointer();
#endif
  return {shape, Dtype::FLOAT, count, bytes, state.get(), &allocation, address, ready};
}

CudaContext::CudaContext(std::shared_ptr<Impl> p) : impl(std::move(p)) {}
CudaContext::~CudaContext() noexcept = default;
CudaContext::CudaContext(const CudaContext &) noexcept = default;
CudaContext &CudaContext::operator=(const CudaContext &) noexcept = default;
CudaContext::CudaContext(CudaContext &&) noexcept = default;
CudaContext &CudaContext::operator=(CudaContext &&other) noexcept {
  if (this != &other) impl = std::move(other.impl);
  return *this;
}
CudaContext CudaContext::create(int device) {
  auto available = CudaJitKernel::availability(device);
  if (!available.available) fail(available.reason);
#if INTELLECT_ENABLE_CUDA
  auto state = std::make_shared<cuda_detail::ContextState>(device);
  cuda_detail::check(cuDeviceGet(&state->device, device), "cuDeviceGet", state.get());
  return CudaContext(std::make_shared<Impl>(std::move(state)));
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
int CudaContext::device() const {
  if (!impl) throw std::logic_error("cuda device: context was moved from");
  return impl->state->ordinal;
}
std::string CudaContext::device_name() const {
  if (!impl) throw std::logic_error("cuda device: context was moved from");
#if INTELLECT_ENABLE_CUDA
  char name[256]{};
  cuda_detail::check(cuDeviceGetName(name, sizeof name, impl->state->device), "cuDeviceGetName",
                     impl->state.get());
  return name;
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
CudaDeviceBuffer CudaContext::allocate(std::vector<int> shape) const {
  if (!impl) throw std::logic_error("cuda device: context was moved from");
  size_t count;
  try { count = static_cast<size_t>(checked_numel(shape)); }
  catch (const std::overflow_error &e) { reject(e.what()); }
  if (count > std::numeric_limits<size_t>::max() / sizeof(float))
    reject("buffer byte size overflows");
  auto p = std::make_unique<CudaDeviceBuffer::Impl>(impl->state, std::move(shape),
                                                   count, count * sizeof(float));
#if INTELLECT_ENABLE_CUDA
  if (!p->bytes) {
    std::lock_guard lock(impl->state->mutex);
    impl->state->healthy();
    return CudaDeviceBuffer(std::move(p));
  }
  cuda_detail::ContextOperation operation(impl->state);
  p->allocation.allocate(operation, p->bytes);
  operation.finish();
  return CudaDeviceBuffer(std::move(p));
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}

CudaDeviceBuffer::CudaDeviceBuffer(std::unique_ptr<Impl> p) : impl(std::move(p)) {}
CudaDeviceBuffer::~CudaDeviceBuffer() noexcept = default;
CudaDeviceBuffer::CudaDeviceBuffer(CudaDeviceBuffer &&) noexcept = default;
CudaDeviceBuffer &CudaDeviceBuffer::operator=(CudaDeviceBuffer &&other) noexcept {
  if (this != &other) impl = std::move(other.impl);
  return *this;
}
const CudaDeviceBuffer::Impl &CudaDeviceBuffer::checked() const {
  if (!impl) throw std::logic_error("cuda device: buffer was moved from");
  return *impl;
}
const std::vector<int> &CudaDeviceBuffer::shape() const { return checked().shape; }
Dtype CudaDeviceBuffer::dtype() const { checked(); return Dtype::FLOAT; }
size_t CudaDeviceBuffer::numel() const { return checked().count; }
size_t CudaDeviceBuffer::byte_size() const { return checked().bytes; }
bool CudaDeviceBuffer::initialized() const { return checked().ready; }
void CudaDeviceBuffer::upload(std::span<const float> input) {
  const auto &p = checked();
  if (input.size() != p.count || (!input.data() && p.count))
    reject("upload size or storage is invalid");
#if INTELLECT_ENABLE_CUDA
  if (!p.bytes) {
    std::lock_guard lock(p.state->mutex);
    p.state->healthy();
    return;
  }
  cuda_detail::ContextOperation operation(p.state);
  impl->ready = false;
  try {
    cuda_detail::test::record_call(cuda_detail::test::DriverCall::HtoD);
    auto result = cuMemcpyHtoD(p.allocation.pointer(), input.data(), p.bytes);
    if (result == CUDA_SUCCESS)
      cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::HtoD, p.bytes);
    cuda_detail::check(result, "cuMemcpyHtoD", p.state.get());
    // Pageable HtoD can return before the default-stream DMA completes.
    cuda_detail::check(cuda_detail::stream_sync(nullptr), "cuStreamSynchronize upload", p.state.get());
  } catch (...) {
    cuda_detail::cleanup_result(cuda_detail::stream_sync(nullptr), *p.state);
    throw;
  }
  operation.finish();
  impl->ready = true;
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
void CudaDeviceBuffer::download(std::span<float> output) const {
  const auto &p = checked();
  if (output.size() != p.count || (!output.data() && p.count))
    reject("download size or storage is invalid");
  if (!p.ready) throw std::logic_error("cuda device: buffer is uninitialized");
#if INTELLECT_ENABLE_CUDA
  if (!p.bytes) {
    std::lock_guard lock(p.state->mutex);
    p.state->healthy();
    return;
  }
  cuda_detail::ContextOperation operation(p.state);
  cuda_detail::test::record_call(cuda_detail::test::DriverCall::DtoH);
  auto result = cuMemcpyDtoH(output.data(), p.allocation.pointer(), p.bytes);
  if (result == CUDA_SUCCESS)
    cuda_detail::test::record_transfer(cuda_detail::test::DriverCall::DtoH, p.bytes);
  cuda_detail::check(result, "cuMemcpyDtoH", p.state.get());
  operation.finish();
#else
  fail("CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}
