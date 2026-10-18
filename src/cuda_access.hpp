#ifndef CUDA_ACCESS_HPP
#define CUDA_ACCESS_HPP

#include "scratch_plan.hpp"
#include <memory>

namespace cuda_detail {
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
  prepare_cuda_access(const GeneratedKernel &, bool);
};

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &, bool reuse_scratch);
}

#endif
