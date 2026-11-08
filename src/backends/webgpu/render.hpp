#ifndef WEBGPU_RENDER_HPP
#define WEBGPU_RENDER_HPP

#include "compiler/kernel.hpp"
#include <string>
#include <vector>

// Workgroup size of a WGSL scalar stage: one invocation per output.
inline constexpr std::uint32_t wgsl_workgroup_size = 256;

struct WgslCode {
  std::string source;
  std::vector<KernelLaunch> launches;
};

// One WGSL module holding an entry point per stage, named stage_name(kernel_name,
// k). Each entry point declares only the buffers its launch binds, in group 0
// at bindings 0, 1, ...: wgsl_stage_bindings(launch) lists them. A launch
// dispatches grid_x workgroups of block_x invocations; a runtime may spread
// them over the x and y dimensions, since the entry point reads its linear
// workgroup index from workgroup_id and num_workgroups.
WgslCode generate_wgsl(const KernelPlan &plan, const std::string &kernel_name = "kernel");

// The kernel arguments a stage binds, in binding order: its reads, then its
// destination.
std::vector<size_t> wgsl_stage_bindings(const KernelLaunch &launch);

#endif
