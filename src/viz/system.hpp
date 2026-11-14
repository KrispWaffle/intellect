#ifndef VIZ_SYSTEM_HPP
#define VIZ_SYSTEM_HPP

#include <memory>
#include <string>
#include <vector>

namespace viz {

struct GpuSample {
  std::string name;
  double memory_mib = 0;  // in use on the device, by every process
  double utilization = 0; // percent of the last sample period it was busy
};

struct SystemSample {
  double host_mib = -1; // this process's resident memory; negative if unknown
  std::vector<GpuSample> gpus;
};

// Reads what a run's memory and GPU charts are made of. GPUs are read through
// NVML, the library NVIDIA's driver installs, loaded on first use; without it
// there are none. Linux only: elsewhere a sample is empty.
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
  bool looked = false;
};

} // namespace viz

#endif
