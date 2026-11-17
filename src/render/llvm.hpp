#ifndef CODEGEN_LLVM_HPP
#define CODEGEN_LLVM_HPP

#include "compiler/linearize.hpp"
#include "render/codegen.hpp"
#include <string>

// LLVM IR of a plan; same plan rules as generate_c.
std::string generate_llvm(const KernelPlan &plan,
                          const std::string &kernel_name = "kernel");

// Generates textual LLVM IR (opaque pointers, no target triple).
class CodegenLLVM : public Codegen {
public:
  std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel");

  // Exact LLVM IR spelling of a float constant.
  static std::string float_constant(float f);

private:
  std::string block;
  std::vector<std::string> loops;

  void emit_label(const std::string &label);
  std::string get_val(const IOp &u);
  std::string render(const Linearizer &lin, const KernelInfo &info,
                     const std::string &kernel_name);
  void emit_op(const KernelInfo &info, const IOp &u);
  void emit_narrow_load(const std::string &res, const std::string &ptr, const std::string &buffer,
                        const std::string &index, StorageType storage);

  friend std::string generate_llvm(const KernelPlan &, const std::string &);
};

#endif
