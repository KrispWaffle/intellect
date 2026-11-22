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

// Whether Default gives a C matmul two rows of lanes: not on x86-64 without
// AVX-512, whose 16 vector registers do not hold two rows of accumulators.
bool cpu_two_matmul_rows();

inline constexpr int cuda_sum_block_threads = 32;

#endif
