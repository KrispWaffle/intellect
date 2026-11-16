#ifndef NERVE_CUBIN_HPP
#define NERVE_CUBIN_HPP

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace nerve_detail {
// A constant buffer the launch descriptor points at: its index and where it
// sits in the image.
struct CubinConstants {
  unsigned index;
  std::uint64_t offset, bytes;
};
struct CubinKernel {
  std::uint64_t text_offset = 0, text_bytes = 0; // in Cubin::image
  std::uint32_t registers = 0;
  std::uint32_t stack_bytes = 0;                 // per thread
  std::uint32_t static_shared_bytes = 0;
  // Constant buffer 0 holds the driver's parameters and then the kernel's
  // arguments; each launch gets its own copy.
  std::vector<std::uint8_t> constant0;
  std::uint32_t argument_base = 0;               // offset of the arguments in constant0
  std::vector<std::uint32_t> argument_offsets;   // by position, from argument_base
  // Its other constant buffers, such as the 64 bit literals code for sm_86
  // keeps in buffer 2.
  std::vector<CubinConstants> constants;
};
// An address the image holds of something else in the image.
struct CubinRelocation {
  std::uint64_t offset;      // where in the image
  std::uint64_t target;      // image offset of what it points at
  unsigned bytes;            // 8, or 4 for one half
  unsigned shift;            // 32 for the high half
};
struct Cubin {
  // Code, constants and global variables, laid out with every section 256
  // aligned and room after the last one for instruction prefetch.
  std::vector<std::uint8_t> image;
  std::vector<CubinRelocation> relocations;
  std::vector<CubinConstants> constants;         // shared by every kernel, such as tables
  std::map<std::string, CubinKernel> kernels;

  // Writes the image's addresses for an image loaded at `address`.
  void relocate(std::uint8_t *loaded, std::uint64_t address) const;
};

// Reads the ELF NVRTC emits for --gpu-architecture=sm_N. Throws
// std::runtime_error for anything it does not understand.
Cubin read_cubin(std::span<const std::uint8_t>);
}

#endif
