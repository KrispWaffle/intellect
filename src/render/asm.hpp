#ifndef CODEGEN_ASM_HPP
#define CODEGEN_ASM_HPP

#include "../linearize.hpp"
#include "codegen.hpp"
#include <string>
#include <unordered_map>
#include <vector>

enum class X86ABI { SystemV, Windows };
#ifdef _WIN32
inline constexpr X86ABI native_x86_abi = X86ABI::Windows;
#else
inline constexpr X86ABI native_x86_abi = X86ABI::SystemV;
#endif

// Generates AT&T syntax x86-64 GNU assembly exporting kernel_name. Every
// value, loop counter and accumulator lives in its own stack slot (8 bytes for
// ints, 4 for floats); only rax, rcx, rdx and xmm0 are used as scratch, so no
// callee-saved register other than rbp is touched.
// Windows output carries COFF/SEH directives; SystemV output uses only
// format-neutral directives (no ELF .type/.size/.note.GNU-stack).
class CodegenX86 : public Codegen {
public:
  explicit CodegenX86(X86ABI abi = native_x86_abi);
  std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel") override;

private:
  X86ABI abi;
  std::unordered_map<int, long long> slots; // IOp id -> rbp offset
  std::vector<long long> buffer_slots;      // global index -> rbp offset

  void emit(const std::string &instr);
  void emit_label(const std::string &label);
  std::string int_operand(const IOp &u);
  std::string element(const IOp &buffer, const IOp &index);
};

#endif
