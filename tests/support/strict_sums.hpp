#ifndef INTELLECT_TESTS_STRICT_SUMS_HPP
#define INTELLECT_TESTS_STRICT_SUMS_HPP

#include "compiler/kernel_internal.hpp"

inline GeneratedKernel strict_sums(const GeneratedKernel &g, size_t *changed = nullptr) {
  KernelPlan plan = g.plan;
  size_t count = 0;
  for (auto &stage : plan.stages) {
    if (!reassociates(stage) || stage.schedule.kind == ScheduleKind::CudaTreeRow)
      continue;
    stage.schedule = {};
    ++count;
  }
  if (changed)
    *changed = count;
  GenerateOptions options{g.backend};
  options.kernel_name = g.kernel_name;
  options.x86_abi = g.x86_abi;
  options.schedule = g.schedule;
  return kernel_detail::render_plan(std::move(plan), options);
}

#endif
