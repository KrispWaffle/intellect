#ifndef INTELLECT_JIT_INTERNAL_HPP
#define INTELLECT_JIT_INTERNAL_HPP

#include "runtime/jit.hpp"
#include <array>
#include <cstdint>
#include <functional>
#include <optional>

namespace jit_detail {
std::filesystem::path compiler_path(const JitOptions &, genType);
std::string random_hex();
size_t loader_fallbacks();
// One CPUID query: EAX, EBX, ECX and EDX of a leaf and subleaf.
using Cpuid = std::function<std::array<unsigned, 4>(unsigned leaf, unsigned subleaf)>;
// The CPUID and XCR0 bits clang's -march=native reads, as text: what code it
// compiles for this CPU may use.
std::string cpu_key(const Cpuid &, std::uint64_t xcr0);
// cpu_key on the CPU the calling thread runs on. Empty off x86-64.
std::string this_cpu_key();
// cpu_key on every CPU the process may use; nullopt when two differ. Empty
// off x86-64.
std::optional<std::string> host_cpu();
// The target flags for a C source: -march=native on x86-64 only when every
// core agrees, tuned generically without 32 vector registers (AVX-512).
std::vector<std::filesystem::path> c_target_args(bool cores_agree, bool vector_registers_32);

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
