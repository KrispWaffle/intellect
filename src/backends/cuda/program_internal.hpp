#ifndef CUDA_PROGRAM_INTERNAL_HPP
#define CUDA_PROGRAM_INTERNAL_HPP

#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "backends/cuda/scratch_plan.hpp"

namespace cuda_detail {
struct MergedProgramSource {
  std::string source;
  // For each stage: exported symbol name per launch when merged into source,
  // or empty when the stage keeps its own module (CudaOp) or has no launches.
  std::vector<std::vector<std::string>> stage_entries;
  size_t unique_kernels = 0;
};

MergedProgramSource merge_program_sources(std::span<const GeneratedKernel> kernels);

struct ProgramModule {
  std::vector<CudaJitKernel> stages;
  CudaTimings times;
#if INTELLECT_ENABLE_CUDA
  CUmodule module = nullptr;
#endif
};

struct ProgramAccess {
  static ProgramModule compile_program(std::vector<GeneratedKernel>, const CudaJitOptions &);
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
