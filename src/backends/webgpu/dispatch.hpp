#ifndef WEBGPU_DISPATCH_HPP
#define WEBGPU_DISPATCH_HPP

#include "backends/webgpu/dawn.hpp"
#include "compiler/kernel.hpp"
#include <cstdint>
#include <span>
#include <string>

namespace webgpu_detail {

// WebGPU rejects zero-sized storage bindings and needs 4-byte multiples.
inline std::uint64_t buffer_bytes(size_t bytes) {
  return bytes < 4 ? 4 : (static_cast<std::uint64_t>(bytes) + 3) / 4 * 4;
}

Ref<WGPUBuffer> create_buffer(DeviceState &state, size_t bytes, WGPUBufferUsage usage);
// Queues bytes for the start of buffer. writeBuffer takes whole 4-byte words,
// so a partial last word, as an odd-length f16 or bf16 input has, is padded
// with zeros.
void write_buffer(DeviceState &state, WGPUBuffer buffer, std::span<const std::byte> bytes);

struct Dispatch {
  Ref<WGPUComputePipeline> pipeline;
  Ref<WGPUBindGroup> bind_group;
  std::uint32_t groups_x = 0, groups_y = 0;
};
Dispatch create_dispatch(DeviceState &state, const KernelLaunch &launch,
                         std::span<const WGPUBuffer> buffers, std::span<const size_t> bytes);
void encode(WGPUComputePassEncoder pass, std::span<const Dispatch> dispatches);

void check_binding(const DeviceState &state, size_t bytes, const std::string &what);
void check_launch(const DeviceState &state, const KernelLaunch &launch);

void read_back(DeviceState &state, WGPUBuffer readback, size_t bytes, void *out,
               const std::string &what);

}

#endif
