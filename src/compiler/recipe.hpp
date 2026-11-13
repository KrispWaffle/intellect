#ifndef RECIPE_HPP
#define RECIPE_HPP

#include "compiler/schedule.hpp"
#include <string>
#include <unordered_set>

// The schedule ScheduleMode::Default gives a stage on a backend: the
// transformations it applies to the stage's loop nest (see loop_nest.hpp),
// or one of the kinds that is no transformation, a row group's block or a
// scatter's lowering. recipe.cpp tries its rules in order, and the first that
// applies decides; docs/performance.md lists them under "The default recipe".
//
// A rule reads only the stage, its value and compute, and `stored`, the
// values the plan's stages store, which is where the stage's own expression
// ends. So the recipe also answers what a stage would get before the plan
// exists: fusion and view selection ask it about the stages they consider.
// reason receives the planner's reason for the choice.
StageSchedule default_recipe(const StagePlan &stage, genType backend,
                             const std::unordered_set<const IOp *> &stored,
                             std::string &reason);

// ScheduleMode::Baseline applies no transformation. It keeps the lowerings of
// scatters, which match the scalar stage bit for bit.
StageSchedule baseline_recipe(const StagePlan &stage, genType backend, std::string &reason);

// A CUDA sum or mean that keeps the scalar path runs this many neighbouring
// outputs to a block where the recipe says so.
inline constexpr int cuda_sum_block_threads = 32;

#endif
