#ifndef INTELLECT_PROGRAM_PLAN_HPP
#define INTELLECT_PROGRAM_PLAN_HPP

#include "compiler/kernel.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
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

size_t value_bytes(const ProgramValue &value);

struct ProgramStage {
  GeneratedKernel kernel;
  std::vector<ValueId> binding_values;
  // The external value a ScatterInPlace stage scatters into, whose storage
  // its output takes over; no_value for any other stage.
  ValueId updates = no_value;
  // Stage-indexed diagnostic label for tracing, visualization, and fault
  // reporting, kept separate from kernel.kernel_name so identical CUDA stages
  // can share compiled code.
  std::string label;
};

struct ProgramPlan {
  std::vector<ProgramValue> values;
  std::vector<ProgramStage> stages;
  std::vector<ValueId> results;
  std::shared_ptr<const viz::KernelRecord> recorded;
};

ProgramPlan plan_program(const std::vector<std::shared_ptr<Tensor>> &outputs,
                         const GenerateOptions &options = {});
ProgramPlan kernel_program(const KernelPlan &kernel, const GenerateOptions &options);
void validate_program(const ProgramPlan &plan);
ValueId append_program_copy(ProgramPlan &plan, ValueId source,
                            const GenerateOptions &options = {});
// Each pair is a state value and the value a run replaces it with. Where the
// second is an unfused scatter into the first, the stage that computes it
// becomes a ScatterInPlace stage of the state's storage, when all of these
// hold:
//  - the state is a float32 external value, and the stage's ids and values
//    do not read it;
//  - no later stage reads the state, and neither value is a result;
//  - the ids name at least one position and at most as many as the table has
//    rows along the scatter axis, so the stage writes no more than a copy.
// Any other pair keeps its stage, which copies the table.
void scatter_states_in_place(ProgramPlan &plan,
                             std::span<const std::pair<ValueId, ValueId>> states);
std::string stage_summary(const StagePlan &stage);
}

#endif
