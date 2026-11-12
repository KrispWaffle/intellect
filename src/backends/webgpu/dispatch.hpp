#ifndef WEBGPU_DISPATCH_HPP
#define WEBGPU_DISPATCH_HPP

#include "backends/webgpu/dawn.hpp"
#include "compiler/kernel.hpp"
#include <cstdint>
#include <span>
#include <string>

// Buffers and dispatches shared by WebGpuKernel and the WebGPU program
// executor. Callers hold the device's mutex.
namespace webgpu_detail {

// WebGPU rejects zero-sized storage bindings and needs 4-byte multiples.
inline std::uint64_t buffer_bytes(size_t bytes) {
  return bytes < 4 ? 4 : (static_cast<std::uint64_t>(bytes) + 3) / 4 * 4;
}

Ref<WGPUBuffer> create_buffer(DeviceState &state, size_t bytes, WGPUBufferUsage usage);

// A launch's pipeline with buffers bound in wgsl_stage_bindings(launch) order,
// the last one writable. A launch without workgroups dispatches nothing.
struct Dispatch {
  Ref<WGPUComputePipeline> pipeline;
  Ref<WGPUBindGroup> bind_group;
  std::uint32_t groups_x = 0, groups_y = 0;
};
Dispatch create_dispatch(DeviceState &state, const KernelLaunch &launch,
                         std::span<const WGPUBuffer> buffers, std::span<const size_t> bytes);
void encode(WGPUComputePassEncoder pass, std::span<const Dispatch> dispatches);

// Throws std::invalid_argument when the device cannot bind a buffer of these
// bytes, or cannot run the launch.
void check_binding(const DeviceState &state, size_t bytes, const std::string &what);
void check_launch(const DeviceState &state, const KernelLaunch &launch);

// Waits for a submitted copy into readback, a MapRead buffer, and copies its
// first bytes into out. Throws std::runtime_error naming what on failure.
void read_back(DeviceState &state, WGPUBuffer readback, size_t bytes, void *out,
               const std::string &what);

} // namespace webgpu_detail

#endif
