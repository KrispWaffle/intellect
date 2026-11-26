#ifndef RECIPE_HPP
#define RECIPE_HPP

#include "compiler/schedule.hpp"
#include <cstdint>
#include <string>
#include <unordered_set>

// copied_views: the matmul operands view selection would have read in place
// and copied because Default would not tile them in place; the plan stores
// them, and they are also in stored.
StageSchedule default_recipe(const StagePlan &stage, genType backend,
                             const std::unordered_set<const IOp *> &stored,
                             std::string &reason,
                             const std::unordered_set<const IOp *> &copied_views = {});

StageSchedule baseline_recipe(const StagePlan &stage, genType backend, std::string &reason);

StageSchedule cuda_row_group(int columns, std::string &reason);

// Whether the two-row rule counts this host as 32 vector registers: x86-64
// with AVX-512, and every target but x86-64 (AArch64 has 32). x86-64 without
// AVX-512 has 16.
bool cpu_32_vector_registers();

// Whether Default gives a C matmul whose lanes are fewer than N and whose rows
// are even a second row of lanes, by each matrix's K and N: always with 32
// vector registers, and with 16 from cpu_two_rows_min_right_elements elements
// of the right operand.
inline constexpr std::uint64_t cpu_two_rows_min_right_elements = 65536;
constexpr bool cpu_two_matmul_rows(std::uint64_t k, std::uint64_t n, bool vector_registers_32) {
  return vector_registers_32 || k * n >= cpu_two_rows_min_right_elements;
}

inline constexpr int cuda_sum_block_threads = 32;

#endif
