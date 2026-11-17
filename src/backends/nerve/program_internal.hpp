#ifndef NERVE_PROGRAM_INTERNAL_HPP
#define NERVE_PROGRAM_INTERNAL_HPP

#include "backends/nerve/jit.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace nerve_detail {
struct ProgramAccess {
  static std::shared_ptr<Device> state(const NerveContext &);
  static bool has_launches(const NerveKernel &);
  static void chain(NerveKernel &from, const NerveKernel &to);
  static bool rewrite(NerveKernel &, size_t argument, std::uint64_t address);
  static void run(const NerveKernel &first, bool invalidate, const std::string &what);
};
}

#endif
