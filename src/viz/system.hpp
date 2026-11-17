#ifndef VIZ_SYSTEM_HPP
#define VIZ_SYSTEM_HPP

#include <memory>
#include <vector>

namespace viz {

struct GpuSample {
  unsigned nvml_index = 0;
  double memory_mib = 0;
  double utilization = 0;
};

struct SystemSample {
  double host_mib = -1;
  std::vector<GpuSample> gpus;
};

class SystemSampler {
public:
  SystemSampler();
  ~SystemSampler();
  SystemSampler(const SystemSampler &) = delete;
  SystemSampler &operator=(const SystemSampler &) = delete;

  SystemSample sample(bool gpus);

private:
  struct Nvml;
  std::unique_ptr<Nvml> nvml;
  [[maybe_unused]] bool looked = false;
};

}

#endif
