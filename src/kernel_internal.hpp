#ifndef INTELLECT_KERNEL_INTERNAL_HPP
#define INTELLECT_KERNEL_INTERNAL_HPP

#include "kernel.hpp"

namespace kernel_detail {
// Internal bridge for planners that already own lowered IR. The ordinary
// single-output plan and binding invariants still apply.
GeneratedKernel render_plan(KernelPlan plan, const GenerateOptions &options);
} // namespace kernel_detail

#endif
