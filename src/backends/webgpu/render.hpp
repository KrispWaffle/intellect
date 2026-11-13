#ifndef WEBGPU_RENDER_HPP
#define WEBGPU_RENDER_HPP

#include "compiler/kernel.hpp"
#include <string>
#include <vector>

inline constexpr std::uint32_t wgsl_workgroup_size = 256;

struct WgslCode {
  std::string source;
  std::vector<KernelLaunch> launches;
};

// One WGSL module holding an entry point per stage, named stage_name(kernel_name,
// k); each launch's source holds that stage alone. Each entry point declares only the buffers its launch binds, in group 0
// at bindings 0, 1, ...: wgsl_stage_bindings(launch) lists them. A launch
// dispatches grid_x workgroups of block_x invocations, one invocation per
// iteration of the stage, which writes one output per lane of its Unroll axes,
// or one workgroup per output of a stage whose nest has a Group axis; a runtime may spread
// them over the x and y dimensions, since the entry point reads its linear
// workgroup index from workgroup_id and num_workgroups.
WgslCode generate_wgsl(const KernelPlan &plan, const std::string &kernel_name = "kernel");

std::vector<size_t> wgsl_stage_bindings(const KernelLaunch &launch);

#endif
