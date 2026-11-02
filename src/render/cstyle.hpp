#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "compiler/linearize.hpp"
#include "render/codegen.hpp"
#include <string>

// Plan-aware C source: validates the plan and its scalar lowering, then emits
// CpuOutputBlock stages as independent output blocks with a scalar tail.
std::string generate_c(const KernelPlan &plan,
                       const std::string &kernel_name = "kernel");

// Generates a standalone C function with no includes:
// void name(float *buf0, ..., float *scratchK, ..., float *output).
class CodegenC : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;

  // Exact C literal for a finite float.
  static std::string float_literal(float val);

private:
  int next_tmp = 0;

  static std::string int_literal(int val);
  std::string alloc_tmp();
  void emit_float_const(const std::string &name, float val);
  // stages holds the plan stage of each Linearizer stage, or is empty.
  std::string render(const Linearizer &lin, const KernelInfo &info,
                     const std::string &kernel_name,
                     const std::vector<const StagePlan *> &stages);
  void emit_op(const KernelInfo &info, const IOp &u, int loop_start);
  void emit_blocks(const Linearizer &lin, const KernelInfo &info,
                   const StagePlan &stage, int full);

  friend std::string generate_c(const KernelPlan &, const std::string &);
};

#endif
