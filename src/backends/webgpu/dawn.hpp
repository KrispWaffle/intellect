#ifndef WEBGPU_DAWN_HPP
#define WEBGPU_DAWN_HPP

#define WGPU_SKIP_DECLARATIONS
#include "backends/webgpu/dawn/webgpu.h"
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace webgpu_detail {

#define INTELLECT_WEBGPU_PROCS(X)                                                                  \
  X(CreateInstance) X(InstanceRequestAdapter) X(InstanceWaitAny) X(InstanceRelease)               \
  X(AdapterGetInfo) X(AdapterGetLimits) X(AdapterRequestDevice) X(AdapterInfoFreeMembers)          \
  X(AdapterRelease) X(DeviceGetQueue) X(DeviceCreateBuffer) X(DeviceCreateShaderModule)           \
  X(DeviceCreateComputePipeline) X(DeviceCreateBindGroupLayout) X(DeviceCreatePipelineLayout)      \
  X(DeviceCreateBindGroup) X(DeviceCreateCommandEncoder) X(DevicePushErrorScope)                   \
  X(DevicePopErrorScope) X(DeviceRelease) X(CommandEncoderBeginComputePass)                        \
  X(ComputePassEncoderSetPipeline) X(ComputePassEncoderSetBindGroup)                               \
  X(ComputePassEncoderDispatchWorkgroups) X(ComputePassEncoderEnd) X(ComputePassEncoderRelease)    \
  X(CommandEncoderCopyBufferToBuffer) X(CommandEncoderFinish) X(CommandEncoderRelease)             \
  X(CommandBufferRelease) X(QueueSubmit) X(QueueWriteBuffer) X(QueueRelease) X(BufferMapAsync)     \
  X(BufferGetConstMappedRange) X(BufferUnmap) X(BufferRelease) X(ShaderModuleRelease)              \
  X(ComputePipelineRelease) X(BindGroupLayoutRelease) X(PipelineLayoutRelease) X(BindGroupRelease)

struct Procs {
#define INTELLECT_WEBGPU_FIELD(name) WGPUProc##name name = nullptr;
  INTELLECT_WEBGPU_PROCS(INTELLECT_WEBGPU_FIELD)
#undef INTELLECT_WEBGPU_FIELD
};

const Procs &procs();
WGPUInstance instance();

std::string text(WGPUStringView view);
std::string nonempty_failure(WGPUStringView message, const char *kind, int code);
inline WGPUStringView view(const std::string &s) { return {s.data(), s.size()}; }
void wait(WGPUFuture future);

template <class T> class Ref {
public:
  using Release = void (*)(T);
  Ref() = default;
  Ref(T handle, Release release) : handle(handle), release(release) {}
  ~Ref() {
    if (handle) release(handle);
  }
  Ref(Ref &&other) noexcept
      : handle(std::exchange(other.handle, nullptr)), release(other.release) {}
  Ref &operator=(Ref &&other) noexcept {
    if (this != &other) {
      if (handle) release(handle);
      handle = std::exchange(other.handle, nullptr);
      release = other.release;
    }
    return *this;
  }
  T get() const { return handle; }

private:
  T handle = nullptr;
  Release release = nullptr;
};

struct DeviceState {
  int ordinal = 0;
  std::string name;
  WGPULimits limits = WGPU_LIMITS_INIT;
  Ref<WGPUDevice> device;
  Ref<WGPUQueue> queue;
  // Dawn's C API is not documented as thread-safe; one call sequence at a time.
  std::mutex mutex;
  std::string lost;
};

std::shared_ptr<DeviceState> device(int ordinal);

void push_scopes(DeviceState &state);
std::string pop_scopes(DeviceState &state);

template <class F>
auto scoped(const std::lock_guard<std::mutex> &, DeviceState &state, const std::string &what, F &&body) {
  push_scopes(state);
  auto fail = [&](const std::string &error) {
    throw std::runtime_error("webgpu: " + what + " failed: " + error);
  };
  if constexpr (std::is_void_v<decltype(body())>) {
    try {
      body();
    } catch (...) {
      pop_scopes(state);
      throw;
    }
    if (auto error = pop_scopes(state); !error.empty()) fail(error);
  } else {
    auto result = [&] {
      try {
        return body();
      } catch (...) {
        pop_scopes(state);
        throw;
      }
    }();
    if (auto error = pop_scopes(state); !error.empty()) fail(error);
    return result;
  }
}

}

#endif
