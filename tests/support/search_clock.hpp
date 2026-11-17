#ifndef INTELLECT_TESTS_SEARCH_CLOCK_HPP
#define INTELLECT_TESTS_SEARCH_CLOCK_HPP

#include "compiler/schedule.hpp"
#include "runtime/schedule_search_internal.hpp"

inline double lanes_clock(const KernelPlan &plan) {
  double ms = 0;
  for (const auto &stage : plan.stages)
    ms += 1.0 / loop_nest(stage).lanes();
  return ms;
}

#endif
