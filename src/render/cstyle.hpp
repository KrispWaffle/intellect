#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "compiler/kernel.hpp"
#include "compiler/linearize.hpp"
#include "render/codegen.hpp"
#include <string>
#include <vector>

struct CCode {
  std::string source;
  std::vector<CpuStage> stages;
};

// Plan-aware C source: validates the plan and its scalar lowering, then emits
// CpuOutputBlock matmuls as independent output blocks with a scalar tail.
CCode generate_c(const KernelPlan &plan,
                 const std::string &kernel_name = "kernel");

// The entry the C renderer emits after the stage functions, for parameters
// with these roles: void kernel_name(float *buf0, ..., float *output), which
// calls stage k over [0, stage_iterations[k]), in order. With no stages it only
// casts each parameter to void. The JIT calls a kernel's stage functions
// itself, so it requires this exact text in C source that lists cpu_stages.
std::string c_entry_source(const std::string &kernel_name, const std::vector<BufferRole> &roles,
                           const std::vector<size_t> &stage_iterations);

// Generates standalone C with no includes: one range function per stage,
// stage_name(name, k)(float *buf0, ..., float *output, int begin, int end),
// then void name(float *buf0, ..., float *scratchK, ..., float *output), which
// calls every stage over its full range. Like CUDA, it renders per stage, so it
// rejects IR whose stage_specs, which Linearizer::linearize always fills, are
// missing or do not match the instructions.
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
  void emit_stage(const Linearizer &lin, const KernelInfo &info, const std::string &name,
                  const StageDescriptor &spec, const StagePlan *plan);
  void emit_op(const KernelInfo &info, const IOp &u);
  void emit_blocks(const Linearizer &lin, const KernelInfo &info,
                   const StagePlan &stage, const StageDescriptor &spec);

  friend CCode generate_c(const KernelPlan &, const std::string &);
};

#endif
