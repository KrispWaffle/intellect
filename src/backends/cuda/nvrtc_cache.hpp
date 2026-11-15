#ifndef CUDA_NVRTC_CACHE_HPP
#define CUDA_NVRTC_CACHE_HPP

#include "support/sha256.hpp"
#include <span>
#include <string>
#include <string_view>

namespace cuda_detail {
// The module_cache key for PTX: a digest of every input to one NVRTC compile.
inline std::string ptx_cache_key(std::string_view source, std::span<const std::string> options,
                                 int major, int minor, std::string_view build) {
  sha256::Sha256 digest;
  auto field = [&](std::string_view text) {
    digest.update(std::to_string(text.size()) + ':');
    digest.update(text);
  };
  field("intellect-nvrtc-2");
  field(std::to_string(major));
  field(std::to_string(minor));
  field(build);
  field(std::to_string(options.size()));
  for (const auto &option : options) field(option);
  field(source);
  return digest.hex();
}
}

#endif
