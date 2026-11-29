// Which thread runs a device-lost callback registered with
// WGPUCallbackMode_AllowSpontaneous, and inside which call. It talks to Dawn
// directly, with the callback mode, instance feature and adapter options that
// src/backends/webgpu/device.cpp uses.
//
// clang++ -std=c++20 -O1 -I src lost_thread.cpp -ldl -o lost_thread
// INTELLECT_DAWN=.../libwebgpu_dawn.so ./lost_thread
#define WGPU_SKIP_DECLARATIONS
#include "backends/webgpu/dawn/webgpu.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <string>
#include <thread>
#include <unistd.h>

namespace {
#define PROCS(X)                                                                                   \
  X(CreateInstance) X(InstanceRequestAdapter) X(InstanceWaitAny) X(AdapterRequestDevice)          \
  X(DeviceGetQueue) X(DeviceForceLoss) X(DeviceCreateBuffer) X(DeviceCreateShaderModule)          \
  X(DeviceCreateComputePipeline) X(DeviceCreateBindGroup) X(ComputePipelineGetBindGroupLayout)     \
  X(DeviceCreateCommandEncoder) X(CommandEncoderBeginComputePass) X(ComputePassEncoderSetPipeline) \
  X(ComputePassEncoderSetBindGroup) X(ComputePassEncoderDispatchWorkgroups) X(ComputePassEncoderEnd) \
  X(CommandEncoderFinish) X(QueueSubmit) X(QueueOnSubmittedWorkDone) X(BufferRelease)              \
  X(DevicePushErrorScope) X(DevicePopErrorScope) X(DeviceRelease) X(InstanceProcessEvents)
#define FIELD(name) WGPUProc##name name;
struct {
  PROCS(FIELD)
} p;

WGPUInstance instance;
std::atomic<int> lost_tid{0};
std::atomic<const char *> lost_during{nullptr};
thread_local const char *in_call = nullptr;

int tid() { return static_cast<int>(gettid()); }

int threads() {
  int n = 0;
  if (DIR *d = opendir("/proc/self/task")) {
    while (dirent *e = readdir(d)) n += e->d_name[0] != '.';
    closedir(d);
  }
  return n;
}

template <class F> auto call(const char *what, F f) {
  in_call = what;
  struct Reset {
    ~Reset() { in_call = nullptr; }
  } reset;
  return f();
}

void wait(WGPUFuture future) {
  WGPUFutureWaitInfo info{future, WGPU_FALSE};
  p.InstanceWaitAny(instance, 1, &info, UINT64_MAX);
}

WGPUStringView view(const char *s) { return {s, std::strlen(s)}; }

WGPUDevice make_device() {
  WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.powerPreference = WGPUPowerPreference_HighPerformance;
  options.backendType = WGPUBackendType_Vulkan;
  WGPUAdapter adapter = nullptr;
  WGPURequestAdapterCallbackInfo a = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  a.mode = WGPUCallbackMode_WaitAnyOnly;
  a.callback = [](WGPURequestAdapterStatus, WGPUAdapter got, WGPUStringView, void *u, void *) {
    *static_cast<WGPUAdapter *>(u) = got;
  };
  a.userdata1 = &adapter;
  wait(p.InstanceRequestAdapter(instance, &options, a));
  if (!adapter) {
    std::puts("no adapter");
    std::exit(77);
  }
  WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
  descriptor.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  descriptor.deviceLostCallbackInfo.callback = [](WGPUDevice const *, WGPUDeviceLostReason reason,
                                                  WGPUStringView, void *, void *) {
    if (reason != WGPUDeviceLostReason_Unknown) return;
    lost_tid = tid();
    lost_during = in_call ? in_call : "(no call of ours on this thread)";
  };
  WGPUDevice device = nullptr;
  WGPURequestDeviceCallbackInfo d = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  d.mode = WGPUCallbackMode_WaitAnyOnly;
  d.callback = [](WGPURequestDeviceStatus, WGPUDevice got, WGPUStringView, void *u, void *) {
    *static_cast<WGPUDevice *>(u) = got;
  };
  d.userdata1 = &device;
  wait(p.AdapterRequestDevice(adapter, &descriptor, d));
  return device;
}

// A dispatch that keeps the GPU busy for tens of milliseconds.
void submit_busy(WGPUDevice device) {
  const char *wgsl = "@group(0) @binding(0) var<storage, read_write> o: array<f32>;\n"
                     "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {\n"
                     "  var x = f32(g.x);\n"
                     "  for (var i = 0u; i < 200000u; i++) { x = x * 1.0000001 + 0.5; }\n"
                     "  o[g.x] = x;\n}\n";
  WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
  source.code = view(wgsl);
  WGPUShaderModuleDescriptor module_descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  module_descriptor.nextInChain = &source.chain;
  WGPUShaderModule module = p.DeviceCreateShaderModule(device, &module_descriptor);
  WGPUComputePipelineDescriptor pipeline_descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pipeline_descriptor.compute.module = module;
  pipeline_descriptor.compute.entryPoint = view("main");
  WGPUComputePipeline pipeline = p.DeviceCreateComputePipeline(device, &pipeline_descriptor);
  WGPUBufferDescriptor buffer_descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
  buffer_descriptor.size = 4 * 64 * 1024;
  buffer_descriptor.usage = WGPUBufferUsage_Storage;
  WGPUBuffer buffer = p.DeviceCreateBuffer(device, &buffer_descriptor);
  WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
  entry.buffer = buffer;
  entry.size = buffer_descriptor.size;
  WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  group_descriptor.layout = p.ComputePipelineGetBindGroupLayout(pipeline, 0);
  group_descriptor.entryCount = 1;
  group_descriptor.entries = &entry;
  WGPUBindGroup group = p.DeviceCreateBindGroup(device, &group_descriptor);
  WGPUCommandEncoder encoder = p.DeviceCreateCommandEncoder(device, nullptr);
  WGPUComputePassEncoder pass = p.CommandEncoderBeginComputePass(encoder, nullptr);
  p.ComputePassEncoderSetPipeline(pass, pipeline);
  p.ComputePassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
  p.ComputePassEncoderDispatchWorkgroups(pass, 1024, 1, 1);
  p.ComputePassEncoderEnd(pass);
  WGPUCommandBuffer commands = p.CommandEncoderFinish(encoder, nullptr);
  p.QueueSubmit(p.DeviceGetQueue(device), 1, &commands);
}

void report(const char *scenario, int expected_tid) {
  std::printf("%s: callback on %s thread %d, during %s\n", scenario,
              lost_tid == expected_tid ? "the calling" : "ANOTHER", lost_tid.load(),
              lost_during.load() ? lost_during.load() : "(callback never ran)");
  lost_tid = 0;
  lost_during = nullptr;
}

void wait_done(WGPUDevice device, const char *what) {
  WGPUQueueWorkDoneCallbackInfo done = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  done.mode = WGPUCallbackMode_WaitAnyOnly;
  done.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void *, void *) {};
  call(what, [&] {
    wait(p.QueueOnSubmittedWorkDone(p.DeviceGetQueue(device), done));
    return 0;
  });
}
}

int main() {
  const char *path = std::getenv("INTELLECT_DAWN");
  void *library = dlopen(path ? path : "libwebgpu_dawn.so", RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    std::puts(dlerror());
    return 77;
  }
#define LOAD(name) p.name = reinterpret_cast<WGPUProc##name>(dlsym(library, "wgpu" #name));
  PROCS(LOAD)
  WGPUInstanceFeatureName features[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor instance_descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
  instance_descriptor.requiredFeatureCount = 1;
  instance_descriptor.requiredFeatures = features;
  instance = p.CreateInstance(&instance_descriptor);
  const int main_tid = tid();
  const int before = threads();
  WGPUDevice a = make_device();
  std::printf("threads: %d before the device, %d after\n", before, threads());

  call("wgpuDeviceForceLoss", [&] {
    p.DeviceForceLoss(a, WGPUDeviceLostReason_Unknown, view("probe"));
    return 0;
  });
  report("A. main thread forces the loss", main_tid);

  WGPUDevice b = make_device();
  submit_busy(b);
  std::atomic<int> other_tid{0};
  std::thread other([&] {
    other_tid = tid();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    call("wgpuDeviceForceLoss on the other thread", [&] {
      p.DeviceForceLoss(b, WGPUDeviceLostReason_Unknown, view("probe"));
      return 0;
    });
  });
  wait_done(b, "the main thread's wgpuInstanceWaitAny for queue work");
  other.join();
  report("B. another thread forces the loss while the main thread waits on the GPU", other_tid);

  WGPUDevice c = make_device();
  for (int i = 0; i < 20; i++) {
    submit_busy(c);
    wait_done(c, "wgpuInstanceWaitAny");
  }
  std::printf("C. 20 busy submissions with no forced loss: %s\n",
              lost_during.load() ? "callback ran" : "no callback");
  std::printf("threads at exit: %d\n", threads());
  return 0;
}
