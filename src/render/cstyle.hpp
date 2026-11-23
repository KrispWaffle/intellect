#ifndef CODEGEN_C_HPP
#define CODEGEN_C_HPP

#include "compiler/kernel.hpp"
#include "compiler/linearize.hpp"
#include "render/codegen.hpp"
#include <string>
#include <unordered_set>
#include <vector>

struct CCode {
  std::string source;
  std::vector<CpuStage> stages;
};

// C source of a plan: validates it and renders its lowering.
CCode generate_c(const KernelPlan &plan,
                 const std::string &kernel_name = "kernel");

// The C type of a pointer to a buffer of this storage: "float *", or
// "const unsigned short *" for F16 and BF16 inputs.
std::string c_pointer_type(StorageType storage);

// The entry the C renderer emits after the stage functions, for parameters
// with these roles and storage: void kernel_name(float *buf0, ..., float
// *output), which calls stage k with its buffers over [0,
// stages[k].iterations), in order, and casts each parameter no stage takes to
// void. The JIT calls a kernel's stage functions itself, so it requires this
// exact text in C source that lists cpu_stages.
std::string c_entry_source(const std::string &kernel_name, const std::vector<BufferRole> &roles,
                           const std::vector<StorageType> &storage,
                           const std::vector<CpuStage> &stages);

// Generates standalone C with no includes: one range function per stage,
// stage_name(name, k)(float *restrict buf2, float *restrict scratch5, int begin,
// int end), taking only the buffers the stage reads and writes, so the source
// grows with the stages and not with stages times buffers. restrict lets GCC
// vectorize an elementwise stage at -O2, whose cost model adds no runtime
// alias checks; a stage that calls powf omits it. Then
// void name(float *buf0, ..., float *scratchK, ..., float *output), which
// calls every stage over its full range. Like CUDA, it renders per stage, so it
// rejects IR whose stage_specs, which Linearizer::linearize always fills, are
// missing or do not match the instructions.
class CodegenC : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel");

  // Exact C literal for a finite float.
  static std::string float_literal(float val);

private:
  int next_tmp = 0;
  std::unordered_set<const IOp *> read_by_name, arms;

  static std::string int_literal(int val);
  std::string alloc_tmp();
  void emit_float_const(const std::string &name, float val);
  CCode render(const Linearizer &lin, const KernelInfo &info, const std::string &kernel_name);
  void emit_stage(const Linearizer &lin, const KernelInfo &info, const std::string &name,
                  const StageDescriptor &spec, const std::vector<size_t> &buffers);
  void emit_op(const KernelInfo &info, const IOp &u);
  std::string exact_power(const IOp &u);

  friend CCode generate_c(const KernelPlan &, const std::string &);
};

#endif
