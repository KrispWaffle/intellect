#ifndef INTELLECT_KERNEL_INTERNAL_HPP
#define INTELLECT_KERNEL_INTERNAL_HPP

#include "compiler/kernel.hpp"

namespace kernel_detail {
GeneratedKernel render_plan(KernelPlan plan, const GenerateOptions &options);
}

#endif
