#ifndef INTELLECT_CPU_POOL_HPP
#define INTELLECT_CPU_POOL_HPP

#include <cstddef>

// Runs loaded CPU stages on the process's worker threads. Internal to the
// native runtime; set_cpu_threads in runtime/jit.hpp is the public control.
namespace cpu_detail {
// A JIT module's exported adapter for one stage: it passes the bindings in
// arguments to the stage's range function.
using RangeEntry = void (*)(float **arguments, int begin, int end);

struct LoadedStage {
  RangeEntry entry;
  size_t iterations; // at most INT_MAX
  double work;    // CpuStage::work
};

// Runs the stage over [0, iterations) and returns once every range is done.
// Only one stage at a time uses the workers. A caller that finds them busy
// runs its stage alone instead of waiting.
void run(const LoadedStage &, float **arguments);
} // namespace cpu_detail

#endif
