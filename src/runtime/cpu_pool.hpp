#ifndef INTELLECT_CPU_POOL_HPP
#define INTELLECT_CPU_POOL_HPP

#include <cstddef>

namespace cpu_detail {
using RangeEntry = void (*)(float **arguments, int begin, int end);

struct LoadedStage {
  RangeEntry entry;
  size_t iterations;
  double work;
};

void run(const LoadedStage &, float **arguments);

// The CPUs the process may run on: on Linux its main thread's affinity mask,
// capped by a cgroup v2 CPU quota.
unsigned available_cpus();
}

#endif
