#ifndef INTELLECT_SCHEDULE_INTERNAL_HPP
#define INTELLECT_SCHEDULE_INTERNAL_HPP

#include "compiler/schedule.hpp"
#include <optional>
#include <span>
#include <unordered_set>

namespace schedule_detail {
bool is_leaf(const IOp &node);
bool is_elementwise(const IOp &node);
bool calls_math_function(const IOp &node);
bool calls_math_function(const IOp &value, const std::unordered_set<const IOp *> &stored);
bool contiguous_reduction(const IOp &reduce);
bool transposed_view(const IOpPtr &operand);
bool is_scatter_stage(const StagePlan &stage);
StageSchedule thread_blocks(int threads);
StageSchedule rectangular_shared_tile(const StagePlan &stage, int block_m, int block_n, int steps = 16);
std::optional<RowGroup> row_group(const IOpPtr &value,
                                  const std::unordered_set<const IOp *> &materialized);

KernelPlan one_stage_plan(StagePlan stage, genType backend, SumOrder order);

std::vector<IOpPtr> validate_forest(std::span<const IOpPtr> roots);
std::vector<StagePlan> partition_forest(std::span<const IOpPtr> roots,
                                       const std::vector<IOpPtr> &order,
                                       genType backend, ScheduleMode mode,
                                       const PartitionObserver &observer = {});
}

#endif
