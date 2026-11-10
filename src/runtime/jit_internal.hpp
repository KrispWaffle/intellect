#ifndef INTELLECT_JIT_INTERNAL_HPP
#define INTELLECT_JIT_INTERNAL_HPP

#include "runtime/jit.hpp"

namespace jit_detail {
std::filesystem::path compiler_path(const JitOptions &, genType);
std::string random_hex();

// Internal C program compiler. The caller validates the program and supplies
// every binding's storage; the module never reads a Tensor's storage itself.
// All stages share one translation unit, compiler process and loaded module.
class ProgramModule {
public:
  ProgramModule(std::span<const GeneratedKernel *const>, const JitOptions &);
  ~ProgramModule() noexcept;
  ProgramModule(const ProgramModule &) = delete;
  ProgramModule &operator=(const ProgramModule &) = delete;
  void run(size_t stage, float **arguments) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace jit_detail

#endif
