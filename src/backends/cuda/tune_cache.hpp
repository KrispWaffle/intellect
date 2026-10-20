#ifndef CUDA_TUNE_CACHE_HPP
#define CUDA_TUNE_CACHE_HPP

#include "backends/cuda/semantic_key.hpp"
#include <memory>
#include <optional>

namespace cuda_detail {
struct CudaTuneDecision {
  CudaTuneCandidate candidate;
  StageSchedule eligible_schedule;
  uint32_t numerical_version;
  double scalar_ms, tile16_ms;
};

class CudaTuneCache;
class CudaTuneLease {
public:
  ~CudaTuneLease() noexcept;
  CudaTuneLease(CudaTuneLease &&) noexcept;
  CudaTuneLease &operator=(CudaTuneLease &&) noexcept;
  CudaTuneLease(const CudaTuneLease &) = delete;
  CudaTuneLease &operator=(const CudaTuneLease &) = delete;
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit CudaTuneLease(std::unique_ptr<Impl>);
  friend class CudaTuneCache;
};
class CudaTuneCache {
public:
  CudaTuneCache();
#ifdef INTELLECT_CUDA_TEST_HOOKS
  explicit CudaTuneCache(bool constant_hash);
#endif
  ~CudaTuneCache();
  CudaTuneCache(const CudaTuneCache &) = delete;
  CudaTuneCache &operator=(const CudaTuneCache &) = delete;
  std::optional<CudaTuneDecision> find(const CudaSemanticKey &);
  void erase(const CudaSemanticKey &);
  std::optional<CudaTuneLease> try_begin(
      const CudaSemanticKey &, const CudaDeviceIdentity &);
  void publish(CudaTuneLease &, const CudaTuneDecision &);
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  friend struct CudaTuneLease::Impl;
};
CudaTuneCache &cuda_tune_cache();
}

#endif
