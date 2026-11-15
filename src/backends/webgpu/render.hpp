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

WgslCode generate_wgsl(const KernelPlan &plan, const std::string &kernel_name = "kernel");

std::vector<size_t> wgsl_stage_bindings(const KernelLaunch &launch);

#endif
