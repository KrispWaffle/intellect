#ifndef INTELLECT_KERNEL_INTERNAL_HPP
#define INTELLECT_KERNEL_INTERNAL_HPP

#include "compiler/kernel.hpp"

namespace kernel_detail {
// Internal bridge for planners that already validated their options and
// obtained an ordinary plan from plan_stages. Public rendering APIs retain
// their own validation for caller-provided plans.
GeneratedKernel render_plan(KernelPlan plan, const GenerateOptions &options);
} // namespace kernel_detail

#endif
