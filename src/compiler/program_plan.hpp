#ifndef INTELLECT_PROGRAM_PLAN_HPP
#define INTELLECT_PROGRAM_PLAN_HPP

#include "compiler/kernel.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace viz {
struct KernelRecord;
}

namespace program_detail {
using ValueId = size_t;
inline constexpr ValueId no_value = static_cast<ValueId>(-1);

struct ProgramValue {
  std::vector<int> shape;
  std::shared_ptr<const Tensor> input;
};

struct ProgramStage {
  GeneratedKernel kernel;
  std::vector<ValueId> binding_values;
};

struct ProgramPlan {
  std::vector<ProgramValue> values;
  std::vector<ProgramStage> stages;
  std::vector<ValueId> results;
  std::shared_ptr<const viz::KernelRecord> recorded;
};

ProgramPlan plan_program(const std::vector<std::shared_ptr<Tensor>> &outputs,
                         const GenerateOptions &options = {});
// The stages of one kernel as a program of one-stage kernels, each keeping
// its schedule and reading the stages before it as program values. Throws
// when a stage planned on its own is another stage than in the kernel.
ProgramPlan kernel_program(const KernelPlan &kernel, const GenerateOptions &options);
void validate_program(const ProgramPlan &plan);
ValueId append_program_copy(ProgramPlan &plan, ValueId source,
                            const GenerateOptions &options = {});
std::string stage_summary(const StagePlan &stage);
}

#endif
