#ifndef INTELLECT_TESTS_STRICT_SUMS_HPP
#define INTELLECT_TESTS_STRICT_SUMS_HPP

#include "compiler/kernel_internal.hpp"

inline GeneratedKernel render_like(KernelPlan plan, const GeneratedKernel &g) {
  GenerateOptions options{g.backend};
  options.kernel_name = g.kernel_name;
  options.x86_abi = g.x86_abi;
  options.schedule = g.schedule;
  return kernel_detail::render_plan(std::move(plan), options);
}

inline GeneratedKernel strict_sums(const GeneratedKernel &g) {
  KernelPlan plan = g.plan;
  for (auto &stage : plan.stages)
    if (reassociates(stage) && stage.schedule.kind != ScheduleKind::CudaTreeRow)
      stage.schedule = {};
  return render_like(std::move(plan), g);
}

#endif
