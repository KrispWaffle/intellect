#ifndef SEMANTIC_KEY_HPP
#define SEMANTIC_KEY_HPP

#include "compiler/kernel.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cuda_detail {
enum class CudaTuneCandidate : uint8_t { Scalar, Tiled };
using CudaDeviceIdentity = std::array<uint8_t, 16>;

struct CudaTuneIdentity {
  int compute_target, compute_major, compute_minor;
  int max_grid_x, max_block_x, max_threads_per_block;
  int max_shared_bytes_per_block;
  CudaDeviceIdentity device_uuid;
  std::vector<std::string> nvrtc_options;
  bool reuse_scratch;
};
struct CudaSemanticKey {
  std::vector<uint8_t> bytes;
};

std::optional<CudaSemanticKey> make_cuda_semantic_key(
    const KernelPlan &frozen_plan, std::span<const BufferBinding> bindings,
    const CudaTuneIdentity &);
}

#endif
