#ifndef INTELLECT_PROGRAM_PLAN_HPP
#define INTELLECT_PROGRAM_PLAN_HPP

#include "compiler/kernel.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

// Internal representation for an ordered forest of outputs. Each stage is an
// ordinary single-output kernel; this map connects its bindings to persistent
// program values without changing GeneratedKernel's public pointer ABI.
namespace viz {
struct KernelRecord;
}

namespace program_detail {
using ValueId = size_t;
inline constexpr ValueId no_value = static_cast<ValueId>(-1);

struct ProgramValue {
  std::vector<int> shape;
  // Only external ARRAY values retain a caller Tensor. Intermediate values
  // and constant results have null input and exactly one preceding producer.
  std::shared_ptr<const Tensor> input;
};

struct ProgramStage {
  GeneratedKernel kernel;
  // Indexed by argument_index. Scratch bindings use no_value; input/output
  // bindings refer to a compatible global value. Outputs never overwrite.
  std::vector<ValueId> binding_values;
};

struct ProgramPlan {
  std::vector<ProgramValue> values;
  std::vector<ProgramStage> stages;
  // Caller order, including repeated roots and direct external ARRAY results.
  std::vector<ValueId> results;
  // What a traced plan_program recorded of its passes, for the entry
  // viz::program gives the plan; null when it was not traced.
  std::shared_ptr<const viz::KernelRecord> recorded;
};

// C, CUDA and WGSL. Shared lowering/optimization retains the selected schedule's
// numerical semantics; requested expressions stay materialization boundaries.
// No caller Tensor graph or storage is modified. An empty forest is valid.
// Executors validate the completed program once, after all copies/results have
// been appended; callers editing a plan may also explicitly validate_program.
ProgramPlan plan_program(const std::vector<std::shared_ptr<Tensor>> &outputs,
                         const GenerateOptions &options = {});
void validate_program(const ProgramPlan &plan);
// Appends an ordinary copy stage with a distinct produced value. Useful when
// simultaneous state assignments share a result, or simplify to an input.
// Returns the new value; the caller controls whether it becomes a result.
// Checks the new copy only; validate the completed program before execution.
ValueId append_program_copy(ProgramPlan &plan, ValueId source,
                            const GenerateOptions &options = {});
// What a stage computes, such as "matmul_16x32", as program stage names and
// VIZ spell it.
std::string stage_summary(const StagePlan &stage);
} // namespace program_detail

#endif
