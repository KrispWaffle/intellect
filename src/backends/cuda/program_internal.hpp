#ifndef CUDA_PROGRAM_INTERNAL_HPP
#define CUDA_PROGRAM_INTERNAL_HPP

#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "backends/cuda/scratch_plan.hpp"

namespace cuda_detail {
// Private bridge: module compilation/ownership stays with CudaJitKernel, while
// the program supplies all execution resources. No public raw-pointer API.
struct ProgramAccess {
  static CudaJitKernel compile_stage(GeneratedKernel, const CudaJitOptions &);
  static std::shared_ptr<ContextState> state(const CudaContext &);
#if INTELLECT_ENABLE_CUDA
  static const ScratchAllocationPlan &scratch(const CudaJitKernel &);
  // A failed shared-stream drain gives no proof that its functions are idle.
  // Leave such stage modules to context destruction, without unload retries.
  static void abandon(CudaJitKernel &) noexcept;
  static void enqueue(const CudaJitKernel &, ContextOperation &, CUstream,
                      std::span<void *>, std::span<const CUevent>, bool capturing);
#endif
};
}

#endif
