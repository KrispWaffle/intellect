#ifndef INTELLECT_JIT_INTERNAL_HPP
#define INTELLECT_JIT_INTERNAL_HPP

#include "runtime/jit.hpp"

namespace jit_detail {
std::filesystem::path compiler_path(const JitOptions &, genType);
std::string random_hex();
// Modules the in-memory loader refused, so that the system loader loaded a
// shared library instead. A trace's "loaders" names the reason.
size_t loader_fallbacks();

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
}

#endif
