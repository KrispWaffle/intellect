#include "backends/webgpu/device.hpp"
#include "backends/webgpu/dawn.hpp"
#include "support/json.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace webgpu_detail {
namespace {

#ifdef _WIN32
constexpr const char *library_name = "webgpu_dawn.dll";
constexpr WGPUBackendType native_backend = WGPUBackendType_D3D12;
#elif defined(__APPLE__)
constexpr const char *library_name = "libwebgpu_dawn.dylib";
constexpr WGPUBackendType native_backend = WGPUBackendType_Metal;
#else
constexpr const char *library_name = "libwebgpu_dawn.so";
constexpr WGPUBackendType native_backend = WGPUBackendType_Vulkan;
#endif

struct Loaded {
  WebGpuLibrary library;
  Procs procs;
  WGPUInstance instance = nullptr;
};

#ifdef _WIN32
std::wstring widen(const std::string &utf8) {
  int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
  std::wstring wide(n > 0 ? n - 1 : 0, L'\0');
  if (n > 1) MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, wide.data(), n);
  return wide;
}
std::string narrow(const std::wstring &wide) {
  int n = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
  std::string utf8(n > 0 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, utf8.data(), n, nullptr, nullptr);
  return utf8;
}
#endif

// scripts/fetch_dawn.py writes dawn-release.json beside the library. A
// library from another release can lay out structs such as WGPULimits
// differently, so it is refused before any call writes one.
std::string other_release(const std::string &library) {
  const std::filesystem::path path(std::u8string(library.begin(), library.end()));
  std::ifstream file(path.parent_path() / "dawn-release.json", std::ios::binary);
  if (!file) return {};
  std::ostringstream text;
  text << file.rdbuf();
  std::string release;
  try {
    const json::Value value = json::parse(text.str());
    if (const json::Value *found = value.find("release"); found && found->is(json::Value::Kind::String))
      release = found->text;
  } catch (const std::exception &) {
  }
  if (release == webgpu_dawn_release) return {};
  return "dawn-release.json beside " + library + " names " +
         (release.empty() ? std::string("no release") : "Dawn " + release) + ", but intellect needs " +
         webgpu_dawn_release + "; run scripts/fetch_dawn.py";
}

Loaded load() {
  Loaded loaded;
  WebGpuLibrary &library = loaded.library;
  const char *configured = std::getenv("INTELLECT_DAWN");
  const std::string request = configured && *configured ? configured : library_name;
  library.path = request;
#ifdef _WIN32
  HMODULE handle = LoadLibraryExW(widen(request).c_str(), nullptr, 0);
  if (!handle) {
    library.error = "cannot load " + request + " (Windows error " +
                    std::to_string(GetLastError()) + ")";
    return loaded;
  }
  std::wstring path(32768, L'\0');
  path.resize(GetModuleFileNameW(handle, path.data(), static_cast<DWORD>(path.size())));
  library.path = narrow(path);
  auto symbol = [&](const char *name) {
    return reinterpret_cast<void *>(GetProcAddress(handle, name));
  };
#else
  void *handle = dlopen(request.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    const char *error = dlerror();
    library.error = "cannot load " + request + (error ? std::string(": ") + error : "");
    return loaded;
  }
  auto symbol = [&](const char *name) { return dlsym(handle, name); };
  Dl_info info{};
  if (void *create = symbol("wgpuCreateInstance"); create && dladdr(create, &info) && info.dli_fname)
    library.path = info.dli_fname;
#endif
  if (std::string other = other_release(library.path); !other.empty()) {
    library.error = other;
    return loaded;
  }
  std::string missing;
#define INTELLECT_WEBGPU_LOAD(name)                                                                \
  loaded.procs.name = reinterpret_cast<WGPUProc##name>(symbol("wgpu" #name));                      \
  if (!loaded.procs.name) missing += std::string(missing.empty() ? "" : ", ") + "wgpu" #name;
  INTELLECT_WEBGPU_PROCS(INTELLECT_WEBGPU_LOAD)
#undef INTELLECT_WEBGPU_LOAD
  if (!missing.empty()) {
    library.error = library.path + " lacks " + missing + "; build it from Dawn " +
                    webgpu_dawn_release;
    return loaded;
  }
  WGPUInstanceFeatureName features[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
  descriptor.requiredFeatureCount = 1;
  descriptor.requiredFeatures = features;
  loaded.instance = loaded.procs.CreateInstance(&descriptor);
  if (!loaded.instance) {
    library.error = library.path + " could not create a WebGPU instance";
    return loaded;
  }
  library.loaded = true;
  return loaded;
}

const Loaded &loaded() {
  static const Loaded value = load();
  return value;
}

std::string backend_name(WGPUBackendType type) {
  switch (type) {
  case WGPUBackendType_D3D11: return "D3D11";
  case WGPUBackendType_D3D12: return "D3D12";
  case WGPUBackendType_Metal: return "Metal";
  case WGPUBackendType_Vulkan: return "Vulkan";
  case WGPUBackendType_OpenGL: return "OpenGL";
  case WGPUBackendType_OpenGLES: return "OpenGLES";
  case WGPUBackendType_Null: return "Null";
  default: return "unknown";
  }
}

std::string adapter_type(WGPUAdapterType type) {
  switch (type) {
  case WGPUAdapterType_DiscreteGPU: return "discrete GPU";
  case WGPUAdapterType_IntegratedGPU: return "integrated GPU";
  case WGPUAdapterType_CPU: return "CPU";
  default: return "unknown";
  }
}

struct Adapter {
  Ref<WGPUAdapter> handle;
  WebGpuAdapter info;
  std::uint32_t vendor_id = 0, device_id = 0;
};

Adapter request_adapter(WGPUPowerPreference preference) {
  const Procs &p = procs();
  WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.powerPreference = preference;
  options.backendType = native_backend;
  struct Result {
    WGPUAdapter adapter = nullptr;
    std::string message;
  } result;
  WGPURequestAdapterCallbackInfo callback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_WaitAnyOnly;
  callback.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message,
                         void *userdata, void *) {
    auto *r = static_cast<Result *>(userdata);
    if (status == WGPURequestAdapterStatus_Success) r->adapter = adapter;
    else r->message = text(message);
  };
  callback.userdata1 = &result;
  wait(p.InstanceRequestAdapter(instance(), &options, callback));
  Adapter adapter;
  if (!result.adapter) return adapter;
  adapter.handle = Ref<WGPUAdapter>(result.adapter, p.AdapterRelease);
  WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
  if (p.AdapterGetInfo(result.adapter, &info) == WGPUStatus_Success) {
    adapter.info.name = text(info.device);
    adapter.info.vendor = text(info.vendor);
    adapter.info.driver = text(info.description);
    adapter.info.backend = backend_name(info.backendType);
    adapter.info.type = adapter_type(info.adapterType);
    adapter.vendor_id = info.vendorID;
    adapter.device_id = info.deviceID;
    p.AdapterInfoFreeMembers(info);
  }
  WGPULimits limits = WGPU_LIMITS_INIT;
  if (p.AdapterGetLimits(result.adapter, &limits) == WGPUStatus_Success) {
    adapter.info.max_buffer_size = limits.maxBufferSize;
    adapter.info.max_storage_buffer_binding_size = limits.maxStorageBufferBindingSize;
    adapter.info.max_storage_buffers_per_shader_stage = limits.maxStorageBuffersPerShaderStage;
  }
  return adapter;
}

std::vector<Adapter> request_adapters() {
  std::vector<Adapter> adapters;
  for (auto preference : {WGPUPowerPreference_HighPerformance, WGPUPowerPreference_LowPower}) {
    Adapter adapter = request_adapter(preference);
    if (!adapter.handle.get()) continue;
    bool seen = false;
    for (const auto &a : adapters)
      seen = seen || (a.vendor_id == adapter.vendor_id && a.device_id == adapter.device_id &&
                      a.info.backend == adapter.info.backend);
    if (!seen) adapters.push_back(std::move(adapter));
  }
  return adapters;
}

}

const Procs &procs() {
  const Loaded &l = loaded();
  if (!l.library.loaded)
    throw std::runtime_error("webgpu: Dawn is not available: " + l.library.error);
  return l.procs;
}

WGPUInstance instance() {
  procs();
  return loaded().instance;
}

std::string text(WGPUStringView view) {
  if (!view.data) return {};
  return std::string(view.data, view.length == WGPU_STRLEN ? std::strlen(view.data) : view.length);
}

std::string nonempty_failure(WGPUStringView message, const char *kind, int code) {
  std::string why = text(message);
  return why.empty() ? std::string(kind) + " " + std::to_string(code) : why;
}

void wait(WGPUFuture future) {
  WGPUFutureWaitInfo info{future, WGPU_FALSE};
  const WGPUWaitStatus status = procs().InstanceWaitAny(instance(), 1, &info, UINT64_MAX);
  if (status != WGPUWaitStatus_Success)
    throw std::runtime_error("webgpu: waiting for Dawn failed with status " +
                             std::to_string(static_cast<int>(status)));
}

void push_scopes(DeviceState &state) {
  const Procs &p = procs();
  for (auto filter : {WGPUErrorFilter_Internal, WGPUErrorFilter_OutOfMemory, WGPUErrorFilter_Validation})
    p.DevicePushErrorScope(state.device.get(), filter);
}

std::string pop_scopes(DeviceState &state) {
  const Procs &p = procs();
  std::string first;
  for (int i = 0; i < 3; i++) {
    WGPUPopErrorScopeCallbackInfo callback = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    callback.mode = WGPUCallbackMode_WaitAnyOnly;
    callback.callback = [](WGPUPopErrorScopeStatus status, WGPUErrorType type, WGPUStringView message,
                           void *userdata, void *) {
      auto *error = static_cast<std::string *>(userdata);
      if (!error->empty()) return;
      if (status != WGPUPopErrorScopeStatus_Success)
        *error = "the error scope could not be popped";
      else if (type != WGPUErrorType_NoError)
        *error = nonempty_failure(message, "error type", type);
    };
    callback.userdata1 = &first;
    wait(p.DevicePopErrorScope(state.device.get(), callback));
  }
  if (first.empty() && !state.lost.empty()) first = "device lost: " + state.lost;
  return first;
}

std::shared_ptr<DeviceState> device(int ordinal) {
  static std::mutex mutex;
  static auto *devices = new std::map<int, std::shared_ptr<DeviceState>>;
  std::lock_guard lock(mutex);
  if (auto it = devices->find(ordinal); it != devices->end()) return it->second;
  const Procs &p = procs();
  auto adapters = request_adapters();
  if (ordinal < 0 || static_cast<size_t>(ordinal) >= adapters.size())
    throw std::runtime_error("webgpu: no adapter with ordinal " + std::to_string(ordinal) + " (found " +
                             std::to_string(adapters.size()) + ")");
  Adapter &adapter = adapters[ordinal];
  auto state = std::make_shared<DeviceState>();
  state->ordinal = ordinal;
  state->name = adapter.info.name;
  // Without requiredLimits a device gets WebGPU's default limits, such as
  // 128 MiB per storage binding.
  p.AdapterGetLimits(adapter.handle.get(), &state->limits);
  state->limits.nextInChain = nullptr;
  WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
  descriptor.requiredLimits = &state->limits;
  descriptor.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  descriptor.deviceLostCallbackInfo.callback = [](WGPUDevice const *, WGPUDeviceLostReason reason,
                                                  WGPUStringView message, void *userdata, void *) {
    if (reason == WGPUDeviceLostReason_Destroyed || reason == WGPUDeviceLostReason_CallbackCancelled)
      return;
    static_cast<DeviceState *>(userdata)->lost = nonempty_failure(message, "reason", reason);
  };
  descriptor.deviceLostCallbackInfo.userdata1 = state.get();
  struct Result {
    WGPUDevice device = nullptr;
    std::string message;
  } result;
  WGPURequestDeviceCallbackInfo callback = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_WaitAnyOnly;
  callback.callback = [](WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message,
                         void *userdata, void *) {
    auto *r = static_cast<Result *>(userdata);
    if (status == WGPURequestDeviceStatus_Success) r->device = device;
    else r->message = text(message);
  };
  callback.userdata1 = &result;
  wait(p.AdapterRequestDevice(adapter.handle.get(), &descriptor, callback));
  if (!result.device)
    throw std::runtime_error("webgpu: " + adapter.info.name + " refused a device: " + result.message);
  state->device = Ref<WGPUDevice>(result.device, p.DeviceRelease);
  state->queue = Ref<WGPUQueue>(p.DeviceGetQueue(result.device), p.QueueRelease);
  (*devices)[ordinal] = state;
  return state;
}

}

WebGpuLibrary webgpu_library() { return webgpu_detail::loaded().library; }

std::vector<WebGpuAdapter> webgpu_adapters() {
  std::vector<WebGpuAdapter> result;
  for (auto &adapter : webgpu_detail::request_adapters())
    result.push_back(adapter.info);
  return result;
}

WebGpuAvailability webgpu_availability(int ordinal) {
  const WebGpuLibrary library = webgpu_library();
  if (!library.loaded) return {false, library.error};
  try {
    const auto adapters = webgpu_adapters();
    if (ordinal < 0 || static_cast<size_t>(ordinal) >= adapters.size())
      return {false, "no WebGPU adapter with ordinal " + std::to_string(ordinal) + " (found " +
                         std::to_string(adapters.size()) + ")"};
    return {true, adapters[ordinal].name};
  } catch (const std::exception &error) {
    return {false, error.what()};
  }
}
