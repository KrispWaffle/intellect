#ifndef CUDA_ACCESS_HPP
#define CUDA_ACCESS_HPP

#include "backends/cuda/scratch_plan.hpp"
#include "backends/cuda/semantic_key.hpp"
#include <memory>

namespace cuda_detail {
struct CudaAccessRequest {
  bool reuse_scratch = false;
  bool tuning = false;
};
struct CudaCandidateCode;
class CudaAccessPlan {
public:
  ~CudaAccessPlan();
  bool verified_access() const noexcept;
  bool tuning_eligible() const noexcept;
  std::optional<CudaSemanticKey> tuning_key(const CudaTuneIdentity &) const;
  CudaCandidateCode candidate(CudaTuneCandidate, const std::string &name,
                              bool reuse_scratch) const;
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

struct CudaCandidateCode {
  GeneratedKernel generated;
  std::shared_ptr<const CudaAccessPlan> access;
  bool matches_requested = false;
};

std::shared_ptr<const CudaAccessPlan>
prepare_cuda_access(const GeneratedKernel &, CudaAccessRequest);

// Throws std::invalid_argument("<who>: ...") for an invalid description. The
// source is followed by a static_assert that the entry takes one float pointer
// per binding.
GeneratedKernel source_kernel(CudaSourceKernel, const std::string &who);
}

#endif
