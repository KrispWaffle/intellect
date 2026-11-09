#ifndef CODEGEN_LLVM_HPP
#define CODEGEN_LLVM_HPP

#include "compiler/linearize.hpp"
#include "render/codegen.hpp"
#include <string>

// Plan-aware LLVM IR; same plan rules as generate_c.
std::string generate_llvm(const KernelPlan &plan,
                          const std::string &kernel_name = "kernel");

// Generates textual LLVM IR (opaque pointers, no target triple).
class CodegenLLVM : public Codegen {
public:
  std::string generate(const Linearizer &lin, const std::string &kernel_name = "kernel") override;

  // Exact LLVM IR spelling of a float constant.
  static std::string float_constant(float f);

private:
  std::string block;              // the block being emitted into
  std::vector<std::string> loops; // ids of the open LOOPs
  std::string lane_suffix;

  void emit_label(const std::string &label);
  std::string get_val(const IOp &u);
  // stages holds the plan stage of each Linearizer stage, or is empty.
  std::string render(const Linearizer &lin, const KernelInfo &info,
                     const std::string &kernel_name,
                     const std::vector<const StagePlan *> &stages);
  void emit_op(const KernelInfo &info, const IOp &u, int loop_start);
  void emit_blocks(const Linearizer &lin, const KernelInfo &info,
                   const StagePlan &stage, const StageDescriptor &spec,
                   int full);

  friend std::string generate_llvm(const KernelPlan &, const std::string &);
};

#endif
