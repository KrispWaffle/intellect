#ifndef CODEGEN_LLVM_HPP
#define CODEGEN_LLVM_HPP

#include "../linearize.hpp"
#include "codegen.hpp"
#include <string>


// Generates textual LLVM IR (.ll, opaque pointers, no target triple) which
// can be compiled by clang/llvm


class CodegenLLVM : public Codegen {
public:
  std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel") override;

  // Exact LLVM IR spelling of a float constant.
  static std::string float_constant(float f);

private:
  void emit_label(const std::string &label);
  std::string get_val(const IOp &u);
};

#endif
