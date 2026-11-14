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
  int (*name)(void *, char *, unsigned) = nullptr;
  int (*memory)(void *, Memory *) = nullptr;
  int (*utilization)(void *, Utilization *) = nullptr;
  std::vector<void *> devices;
  std::vector<std::string> names;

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
    // shutdown is looked up last: it stays null, and is not called, unless
    // init succeeded.
    if (find(init, "nvmlInit_v2") && find(loaded->count, "nvmlDeviceGetCount_v2") &&
        find(loaded->handle, "nvmlDeviceGetHandleByIndex_v2") && find(loaded->name, "nvmlDeviceGetName") &&
        find(loaded->memory, "nvmlDeviceGetMemoryInfo") &&
        find(loaded->utilization, "nvmlDeviceGetUtilizationRates") && init() == 0 &&
        find(loaded->shutdown, "nvmlShutdown") && loaded->count(&found) == 0) {
      for (unsigned i = 0; i < found && i < 16; i++) {
        void *device = nullptr;
        char text[96]{};
        if (loaded->handle(i, &device) != 0)
          continue;
        loaded->name(device, text, sizeof text - 1);
        loaded->devices.push_back(device);
        loaded->names.emplace_back(text);
      }
      nvml = std::move(loaded);
    }
  }
  if (gpus && nvml) {
    for (size_t i = 0; i < nvml->devices.size(); i++) {
      Nvml::Memory memory{};
      Nvml::Utilization busy{};
      if (nvml->memory(nvml->devices[i], &memory) != 0 || nvml->utilization(nvml->devices[i], &busy) != 0)
        continue;
      out.gpus.push_back({nvml->names[i], static_cast<double>(memory.used) / (1 << 20), static_cast<double>(busy.gpu)});
    }
  }
#else
  (void)gpus;
#endif
  return out;
}

} // namespace viz
