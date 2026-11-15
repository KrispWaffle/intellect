#ifndef RECIPE_HPP
#define RECIPE_HPP

#include "compiler/schedule.hpp"
#include <string>
#include <unordered_set>

StageSchedule default_recipe(const StagePlan &stage, genType backend,
                             const std::unordered_set<const IOp *> &stored,
                             std::string &reason);

StageSchedule baseline_recipe(const StagePlan &stage, genType backend, std::string &reason);

StageSchedule cuda_row_group(int columns, std::string &reason);

inline constexpr int cuda_sum_block_threads = 32;

#endif
