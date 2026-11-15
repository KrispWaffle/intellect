#ifndef INTELLECT_SCHEDULE_INTERNAL_HPP
#define INTELLECT_SCHEDULE_INTERNAL_HPP

#include "compiler/schedule.hpp"
#include <optional>
#include <span>
#include <unordered_set>

namespace schedule_detail {
bool is_leaf(const IOp &node);
bool is_elementwise(const IOp &node);
bool contiguous_reduction(const IOp &reduce);
bool transposed_view(const IOpPtr &operand);
bool is_scatter_stage(const StagePlan &stage);
StageSchedule thread_blocks(int threads);
// nullopt unless value's expression, down to the materialized nodes, is a row
// group with at least one reduction whose value writes the full row shape, or
// one element per row when the group holds two reductions or more.
std::optional<RowGroup> row_group(const IOpPtr &value,
                                  const std::unordered_set<const IOp *> &materialized);

std::vector<IOpPtr> validate_forest(std::span<const IOpPtr> roots);
std::vector<IOpPtr> partition_forest(std::span<const IOpPtr> roots,
                                    const std::vector<IOpPtr> &order,
                                    genType backend, ScheduleMode mode,
                                    const PartitionObserver &observer = {});
}

#endif
