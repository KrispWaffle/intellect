// Several threads request adapters at once, as webgpu_adapters() does from
// two user threads: wgpuInstanceRequestAdapter for the high-performance and
// low-power adapters, each waited on with wgpuInstanceWaitAny. With "warm",
// the main thread requests them once first, so the threads' requests are not
// the instance's first. Prints how many adapters each thread saw.
//
// clang++ -std=c++20 -O1 -fsanitize=address -I src adapters_race.cpp -ldl -o adapters_race
// INTELLECT_DAWN=.../libwebgpu_dawn.so ./adapters_race 8 [warm]
#define WGPU_SKIP_DECLARATIONS
#include "backends/webgpu/dawn/webgpu.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <vector>

namespace {
WGPUProcInstanceRequestAdapter request;
WGPUProcInstanceWaitAny wait_any;
WGPUProcAdapterRelease release;
WGPUInstance instance;

int adapters() {
  int found = 0;
  for (auto preference : {WGPUPowerPreference_HighPerformance, WGPUPowerPreference_LowPower}) {
    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = preference;
    options.backendType = WGPUBackendType_Vulkan;
    WGPUAdapter adapter = nullptr;
    WGPURequestAdapterCallbackInfo callback = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    callback.mode = WGPUCallbackMode_WaitAnyOnly;
    callback.callback = [](WGPURequestAdapterStatus, WGPUAdapter got, WGPUStringView, void *u, void *) {
      *static_cast<WGPUAdapter *>(u) = got;
    };
    callback.userdata1 = &adapter;
    WGPUFutureWaitInfo info{request(instance, &options, callback), WGPU_FALSE};
    wait_any(instance, 1, &info, UINT64_MAX);
    if (adapter) {
      ++found;
      release(adapter);
    }
  }
  return found;
}
}

int main(int argc, char **argv) {
  const int count = argc > 1 ? std::atoi(argv[1]) : 8;
  const char *path = std::getenv("INTELLECT_DAWN");
  void *library = dlopen(path ? path : "libwebgpu_dawn.so", RTLD_NOW | RTLD_LOCAL);
  if (!library) return 77;
  auto create = reinterpret_cast<WGPUProcCreateInstance>(dlsym(library, "wgpuCreateInstance"));
  request = reinterpret_cast<WGPUProcInstanceRequestAdapter>(dlsym(library, "wgpuInstanceRequestAdapter"));
  wait_any = reinterpret_cast<WGPUProcInstanceWaitAny>(dlsym(library, "wgpuInstanceWaitAny"));
  release = reinterpret_cast<WGPUProcAdapterRelease>(dlsym(library, "wgpuAdapterRelease"));
  WGPUInstanceFeatureName features[] = {WGPUInstanceFeatureName_TimedWaitAny};
  WGPUInstanceDescriptor descriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
  descriptor.requiredFeatureCount = 1;
  descriptor.requiredFeatures = features;
  instance = create(&descriptor);
  if (argc > 2 && std::strcmp(argv[2], "warm") == 0) adapters();
  std::atomic<int> ready{0};
  std::vector<int> seen(count);
  std::vector<std::thread> threads;
  for (int t = 0; t < count; ++t)
    threads.emplace_back([&, t] {
      ++ready;
      while (ready < count) {
      }
      seen[t] = adapters();
    });
  for (auto &thread : threads) thread.join();
  for (int n : seen) std::printf("%d ", n);
  std::printf("\n");
  return 0;
}
