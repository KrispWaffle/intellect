#ifndef INTELLECT_SCHEDULE_INTERNAL_HPP
#define INTELLECT_SCHEDULE_INTERNAL_HPP

#include "compiler/schedule.hpp"
#include <span>

namespace schedule_detail {
bool is_leaf(const IOp &node);
bool is_elementwise(const IOp &node);
// A reduction over adjacent axes followed only by dimensions of 1.
bool contiguous_reduction(const IOp &reduce);
// True when operand is a view (see strided_view) that does not walk its
// source in row-major order, such as `k` in matmul(q, transpose(k)).
bool transposed_view(const IOpPtr &operand);
// An unfused scatter with a nonempty result.
bool is_scatter_stage(const StagePlan &stage);
// The scalar path with `threads` neighbouring outputs to a CUDA block.
StageSchedule thread_blocks(int threads);

// Validates the complete forest once, in root/source order. Shared nodes are
// checked once and returned in dependency order, without building stage plans.
std::vector<IOpPtr> validate_forest(std::span<const IOpPtr> roots);
// Shares ordinary kernel partitioning/fusion across program outputs. The order
// must come from validate_forest; all requested roots remain available results.
// observer sees the first partition as plan_stages' does, without the roots
// that are inputs, which get no stage here.
std::vector<IOpPtr> partition_forest(std::span<const IOpPtr> roots,
                                    const std::vector<IOpPtr> &order,
                                    genType backend, ScheduleMode mode,
                                    const PartitionObserver &observer = {});
} // namespace schedule_detail

#endif
