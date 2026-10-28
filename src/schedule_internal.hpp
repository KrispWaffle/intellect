#ifndef INTELLECT_SCHEDULE_INTERNAL_HPP
#define INTELLECT_SCHEDULE_INTERNAL_HPP

#include "schedule.hpp"
#include <span>

namespace schedule_detail {
// Validates the complete forest once, in root/source order. Shared nodes are
// checked once and returned in dependency order, without building stage plans.
std::vector<IOpPtr> validate_forest(std::span<const IOpPtr> roots);
} // namespace schedule_detail

#endif
