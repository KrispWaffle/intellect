#ifndef NERVE_CUBIN_HPP
#define NERVE_CUBIN_HPP

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nerve_detail {
inline constexpr std::uint32_t shared_reserved_bytes = 0x400;
struct CubinConstants {
  unsigned index;
  std::uint64_t offset, bytes;
};
struct CubinKernel {
  std::uint64_t text_offset = 0, text_bytes = 0;
  std::uint32_t registers = 0;
  std::uint32_t stack_bytes = 0;
  std::uint32_t static_shared_bytes = 0;
  std::uint64_t max_threads = 0; // 0 without __launch_bounds__
  std::vector<std::uint8_t> constant0;
  std::uint32_t argument_base = 0;
  std::vector<std::uint32_t> argument_offsets;
  std::vector<CubinConstants> constants;
};
struct CubinRelocation {
  std::uint64_t offset;
  std::uint64_t target;
  unsigned bytes;
  unsigned shift;
};
struct Cubin {
  std::vector<std::uint8_t> image;
  std::vector<CubinRelocation> relocations;
  std::vector<CubinConstants> constants;
  std::map<std::string, CubinKernel> kernels;

  void relocate(std::uint8_t *loaded, std::uint64_t address) const;
};

Cubin read_cubin(std::span<const std::uint8_t>);
std::string cubin_cache_key(std::string_view source, std::string_view target);
}

#endif
