#include "backends/webgpu/dispatch.hpp"
#include "backends/webgpu/render.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace webgpu_detail {
namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("webgpu: " + message);
}

// Dawn holds a staging copy of each QueueWriteBuffer until the GPU has run it.
constexpr size_t upload_budget = size_t(64) << 20;

void drain_uploads(DeviceState &state) {
  procs().QueueSubmit(state.queue.get(), 0, nullptr);
  std::string error;
  WGPUQueueWorkDoneCallbackInfo callback = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_WaitAnyOnly;
  callback.callback = [](WGPUQueueWorkDoneStatus status, WGPUStringView message, void *userdata, void *) {
    if (status != WGPUQueueWorkDoneStatus_Success)
      *static_cast<std::string *>(userdata) = nonempty_failure(message, "queue status", status);
  };
  callback.userdata1 = &error;
  wait(procs().QueueOnSubmittedWorkDone(state.queue.get(), callback));
  if (!error.empty()) throw std::runtime_error("webgpu: uploading inputs failed: " + error);
  state.queued_upload_bytes = 0;
}
}

Ref<WGPUBuffer> create_buffer(DeviceState &state, size_t bytes, WGPUBufferUsage usage) {
  const Procs &p = procs();
  WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
  descriptor.size = buffer_bytes(bytes);
  descriptor.usage = usage;
  return Ref<WGPUBuffer>(p.DeviceCreateBuffer(state.device.get(), &descriptor), p.BufferRelease);
}

void write_buffer(DeviceState &state, WGPUBuffer buffer, std::span<const std::byte> bytes) {
  const Procs &p = procs();
  const size_t whole = bytes.size() / 4 * 4;
  for (size_t at = 0; at < whole;) {
    const size_t piece = std::min(whole - at, upload_budget);
    if (state.queued_upload_bytes + piece > upload_budget) drain_uploads(state);
    p.QueueWriteBuffer(state.queue.get(), buffer, at, bytes.data() + at, piece);
    state.queued_upload_bytes += piece;
    at += piece;
  }
  if (whole == bytes.size()) return;
  std::byte last[4] = {};
  std::memcpy(last, bytes.data() + whole, bytes.size() - whole);
  p.QueueWriteBuffer(state.queue.get(), buffer, whole, last, sizeof last);
}

Dispatch create_dispatch(DeviceState &state, const KernelLaunch &launch,
                         std::span<const WGPUBuffer> buffers, std::span<const size_t> bytes) {
  Dispatch dispatch;
  if (!launch.grid_x) return dispatch;
  const Procs &p = procs();
  const WGPUDevice device = state.device.get();
  std::vector<WGPUBindGroupLayoutEntry> layout_entries;
  std::vector<WGPUBindGroupEntry> group_entries;
  for (size_t b = 0; b < buffers.size(); b++) {
    WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    entry.binding = static_cast<std::uint32_t>(b);
    entry.visibility = WGPUShaderStage_Compute;
    entry.buffer.type = b + 1 == buffers.size() ? WGPUBufferBindingType_Storage
                                                : WGPUBufferBindingType_ReadOnlyStorage;
    layout_entries.push_back(entry);
    WGPUBindGroupEntry group = WGPU_BIND_GROUP_ENTRY_INIT;
    group.binding = entry.binding;
    group.buffer = buffers[b];
    group.size = buffer_bytes(bytes[b]);
    group_entries.push_back(group);
  }
  WGPUBindGroupLayoutDescriptor layout_descriptor = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
  layout_descriptor.entryCount = layout_entries.size();
  layout_descriptor.entries = layout_entries.data();
  Ref<WGPUBindGroupLayout> layout(p.DeviceCreateBindGroupLayout(device, &layout_descriptor),
                                  p.BindGroupLayoutRelease);
  WGPUBindGroupLayout layouts[] = {layout.get()};
  WGPUPipelineLayoutDescriptor pipeline_layout_descriptor = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  pipeline_layout_descriptor.bindGroupLayoutCount = 1;
  pipeline_layout_descriptor.bindGroupLayouts = layouts;
  Ref<WGPUPipelineLayout> pipeline_layout(p.DeviceCreatePipelineLayout(device, &pipeline_layout_descriptor),
                                          p.PipelineLayoutRelease);
  WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
  wgsl.code = view(launch.source);
  WGPUShaderModuleDescriptor module_descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  module_descriptor.nextInChain = &wgsl.chain;
  Ref<WGPUShaderModule> module(p.DeviceCreateShaderModule(device, &module_descriptor), p.ShaderModuleRelease);
  WGPUComputePipelineDescriptor pipeline_descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
  pipeline_descriptor.layout = pipeline_layout.get();
  pipeline_descriptor.compute.module = module.get();
  pipeline_descriptor.compute.entryPoint = view(launch.entry_name);
  dispatch.pipeline = Ref<WGPUComputePipeline>(p.DeviceCreateComputePipeline(device, &pipeline_descriptor),
                                               p.ComputePipelineRelease);
  WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  group_descriptor.layout = layout.get();
  group_descriptor.entryCount = group_entries.size();
  group_descriptor.entries = group_entries.data();
  dispatch.bind_group = Ref<WGPUBindGroup>(p.DeviceCreateBindGroup(device, &group_descriptor), p.BindGroupRelease);
  dispatch.groups_x = std::min(launch.grid_x, state.limits.maxComputeWorkgroupsPerDimension);
  dispatch.groups_y = (launch.grid_x + dispatch.groups_x - 1) / dispatch.groups_x;
  return dispatch;
}

void encode(WGPUComputePassEncoder pass, std::span<const Dispatch> dispatches) {
  const Procs &p = procs();
  for (const auto &dispatch : dispatches) {
    if (!dispatch.groups_x) continue;
    p.ComputePassEncoderSetPipeline(pass, dispatch.pipeline.get());
    p.ComputePassEncoderSetBindGroup(pass, 0, dispatch.bind_group.get(), 0, nullptr);
    p.ComputePassEncoderDispatchWorkgroups(pass, dispatch.groups_x, dispatch.groups_y, 1);
  }
}

void check_binding(const DeviceState &state, size_t bytes, const std::string &what) {
  const WGPULimits &limits = state.limits;
  if (bytes > limits.maxStorageBufferBindingSize || bytes > limits.maxBufferSize)
    reject(what + " holds " + std::to_string(bytes) + " bytes; " + state.name + " binds at most " +
           std::to_string(std::min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)));
}

void check_launch(const DeviceState &state, const KernelLaunch &launch) {
  const WGPULimits &limits = state.limits;
  if (launch.read_buffers.size() + 1 > limits.maxStorageBuffersPerShaderStage)
    reject(launch.entry_name + " binds " + std::to_string(launch.read_buffers.size() + 1) + " buffers; " +
           state.name + " allows " + std::to_string(limits.maxStorageBuffersPerShaderStage) + " per stage");
  const std::uint64_t x = std::min(launch.grid_x, limits.maxComputeWorkgroupsPerDimension);
  if (x && (launch.grid_x + x - 1) / x > limits.maxComputeWorkgroupsPerDimension)
    reject(launch.entry_name + " needs " + std::to_string(launch.grid_x) + " workgroups");
}

void read_back(DeviceState &state, WGPUBuffer readback, size_t bytes, void *out, const std::string &what) {
  const Procs &p = procs();
  std::string error;
  WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_WaitAnyOnly;
  callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void *userdata, void *) {
    if (status != WGPUMapAsyncStatus_Success)
      *static_cast<std::string *>(userdata) = nonempty_failure(message, "mapping status", status);
  };
  callback.userdata1 = &error;
  wait(p.BufferMapAsync(readback, WGPUMapMode_Read, 0, buffer_bytes(bytes), callback));
  if (!error.empty() || !state.lost.empty())
    throw std::runtime_error("webgpu: reading " + what + " failed: " +
                             (error.empty() ? "device lost: " + state.lost : error));
  const void *mapped = p.BufferGetConstMappedRange(readback, 0, buffer_bytes(bytes));
  if (!mapped) {
    p.BufferUnmap(readback);
    throw std::runtime_error("webgpu: reading " + what + " failed: Dawn mapped no memory");
  }
  std::memcpy(out, mapped, bytes);
  p.BufferUnmap(readback);
}

}
