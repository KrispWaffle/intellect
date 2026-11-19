#ifndef CUDA_PROGRAM_INTERNAL_HPP
#define CUDA_PROGRAM_INTERNAL_HPP

#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "backends/cuda/scratch_plan.hpp"

namespace cuda_detail {
struct ProgramAccess {
  static CudaJitKernel compile_stage(GeneratedKernel, const CudaJitOptions &);
  static std::shared_ptr<ContextState> state(const CudaContext &);
#if INTELLECT_ENABLE_CUDA
  static const ScratchAllocationPlan &scratch(const CudaJitKernel &);
  static std::uint64_t capture_id(const CudaJitKernel &);
  static void abandon(CudaJitKernel &) noexcept;
  static void enqueue(const CudaJitKernel &, ContextOperation &, CUstream,
                      std::span<void *>, std::span<const CUevent>, bool capturing);
#endif
};
}

#endif
