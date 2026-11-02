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
enum class CudaTuneCandidate : uint8_t { Scalar, Tile16 };
using CudaDeviceIdentity = std::array<uint8_t, 16>;

inline constexpr uint32_t cuda_key_serializer_version = 1;
inline constexpr uint32_t cuda_key_numerical_version = 1;
inline constexpr uint32_t cuda_key_planner_version = 1;
inline constexpr uint32_t cuda_key_passes_version = 1;
inline constexpr uint32_t cuda_key_codegen_version = 1;
inline constexpr uint32_t cuda_key_candidates_version = 1;
inline constexpr uint32_t cuda_key_allocator_version = 1;

struct CudaTuneVersions {
  uint32_t serializer, numerical, planner, passes;
  uint32_t codegen, candidates, allocator;
  std::string host_build;
};
struct CudaTuneIdentity {
  CudaTuneVersions versions;
  int nvrtc_major, nvrtc_minor, driver_version;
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

// nullopt is an admission limit, not an invalid semantic record.
std::optional<CudaSemanticKey> make_cuda_semantic_key(
    const KernelPlan &frozen_plan, std::span<const BufferBinding> bindings,
    const CudaTuneIdentity &);
}

#endif
