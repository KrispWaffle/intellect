#ifndef CUDA_ACCESS_HPP
#define CUDA_ACCESS_HPP

#include "backends/cuda/scratch_plan.hpp"
#include "compiler/kernel.hpp"
#include <memory>

namespace cuda_detail {
struct CudaAccessRequest {
  bool reuse_scratch = false;
};
class CudaAccessPlan {
public:
  ~CudaAccessPlan();
  bool verified_access() const noexcept;
  size_t logical_bytes() const noexcept;
  size_t physical_bytes() const noexcept;
  const ScratchAllocationPlan &allocation() const noexcept;

private:
  struct Impl;
  std::unique_ptr<const Impl> impl;
  explicit CudaAccessPlan(std::unique_ptr<const Impl>);
  friend std::shared_ptr<const CudaAccessPlan>
  prepare_cuda_access(const GeneratedKernel &, CudaAccessRequest);
};

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &, CudaAccessRequest);

GeneratedKernel source_kernel(CudaSourceKernel, const std::string &who);
}

#endif
