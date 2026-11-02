#ifndef INTELLECT_SCHEDULE_INTERNAL_HPP
#define INTELLECT_SCHEDULE_INTERNAL_HPP

#include "compiler/schedule.hpp"
#include <span>

namespace schedule_detail {
// Validates the complete forest once, in root/source order. Shared nodes are
// checked once and returned in dependency order, without building stage plans.
std::vector<IOpPtr> validate_forest(std::span<const IOpPtr> roots);
// Shares ordinary kernel partitioning/fusion across program outputs. The order
// must come from validate_forest; all requested roots remain available results.
std::vector<IOpPtr> partition_forest(std::span<const IOpPtr> roots,
                                    const std::vector<IOpPtr> &order,
                                    genType backend, ScheduleMode mode);
} // namespace schedule_detail

#endif
