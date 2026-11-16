#include "viz/system.hpp"
#include <fstream>
#include <type_traits>

#ifdef __linux__
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace viz {

// The few NVML calls a sample needs, declared here so the build needs no
// NVIDIA header. They follow nvml.h: every call returns 0 on success.
struct SystemSampler::Nvml {
  struct Memory {
    unsigned long long total, free, used;
  };
  struct Utilization {
    unsigned gpu, memory;
  };
  void *library = nullptr;
  int (*shutdown)() = nullptr;
  int (*count)(unsigned *) = nullptr;
  int (*handle)(unsigned, void **) = nullptr;
  int (*memory)(void *, Memory *) = nullptr;
  int (*utilization)(void *, Utilization *) = nullptr;
  struct Device {
    unsigned index;
    void *handle;
  };
  std::vector<Device> devices;

  ~Nvml() {
#ifdef __linux__
    if (shutdown)
      shutdown();
    if (library)
      dlclose(library);
#endif
  }
};

SystemSampler::SystemSampler() = default;
SystemSampler::~SystemSampler() = default;

SystemSample SystemSampler::sample(bool gpus) {
  SystemSample out;
#ifdef __linux__
  // statm counts pages: total program size, then resident set size.
  if (std::ifstream statm("/proc/self/statm"); statm) {
    unsigned long long size = 0, resident = 0;
    if (statm >> size >> resident)
      out.host_mib = static_cast<double>(resident) * static_cast<double>(sysconf(_SC_PAGESIZE)) / (1 << 20);
  }
  if (gpus && !looked) {
    looked = true;
    auto loaded = std::make_unique<Nvml>();
    loaded->library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    auto find = [&loaded](auto &function, const char *symbol) {
      using Function = std::remove_reference_t<decltype(function)>;
      function = loaded->library ? reinterpret_cast<Function>(dlsym(loaded->library, symbol)) : nullptr;
      return function != nullptr;
    };
    int (*init)() = nullptr;
    unsigned found = 0;
    if (find(init, "nvmlInit_v2") && find(loaded->count, "nvmlDeviceGetCount_v2") &&
        find(loaded->handle, "nvmlDeviceGetHandleByIndex_v2") && find(loaded->memory, "nvmlDeviceGetMemoryInfo") &&
        find(loaded->utilization, "nvmlDeviceGetUtilizationRates") && init() == 0 &&
        find(loaded->shutdown, "nvmlShutdown") && loaded->count(&found) == 0) {
      for (unsigned i = 0; i < found && i < 16; i++) {
        void *device = nullptr;
        if (loaded->handle(i, &device) == 0)
          loaded->devices.push_back({i, device});
      }
      nvml = std::move(loaded);
    }
  }
  if (gpus && nvml) {
    for (const Nvml::Device &device : nvml->devices) {
      Nvml::Memory memory{};
      Nvml::Utilization busy{};
      if (nvml->memory(device.handle, &memory) != 0 || nvml->utilization(device.handle, &busy) != 0)
        continue;
      out.gpus.push_back({device.index, static_cast<double>(memory.used) / (1 << 20), static_cast<double>(busy.gpu)});
    }
  }
#else
  (void)gpus;
#endif
  return out;
}

}
