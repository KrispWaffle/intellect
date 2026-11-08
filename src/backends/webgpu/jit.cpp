#include "backends/webgpu/jit.hpp"
#include "backends/cuda/scratch_plan.hpp"
#include "backends/webgpu/dawn.hpp"
#include "backends/webgpu/render.hpp"
#include "cli/source_capture.hpp"
#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

using namespace webgpu_detail;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("webgpu: " + message);
}

const BufferBinding &input_binding(const GeneratedKernel &kernel, size_t index) {
  if (index >= kernel.bindings.size() || kernel.bindings[index].role != BufferRole::Input)
    reject("argument " + std::to_string(index) + " is not an input binding");
  return kernel.bindings[index];
}

const float *storage(const BufferBinding &b, const std::shared_ptr<const Tensor> &t) {
  if (!t || !std::holds_alternative<float *>(t->data))
    reject("input " + std::to_string(b.argument_index) + " must have array storage");
  if (t->shape != b.shape || t->numel < 0 || static_cast<size_t>(t->numel) != b.numel ||
      t->strides != contiguous_strides(b.shape))
    reject("input " + std::to_string(b.argument_index) +
           " changed its shape, numel or contiguous strides");
  const float *data = std::get<float *>(t->data);
  if (!data && b.numel)
    reject("input " + std::to_string(b.argument_index) + " has no storage");
  return data;
}

// WebGPU rejects zero-sized storage bindings and needs 4-byte multiples.
std::uint64_t buffer_bytes(size_t bytes) { return std::max<std::uint64_t>(4, (bytes + 3) / 4 * 4); }

struct Stage {
  Ref<WGPUComputePipeline> pipeline;
  Ref<WGPUBindGroup> bind_group;
  std::uint32_t groups_x = 0, groups_y = 0;
};
} // namespace

struct WebGpuKernel::Impl {
  GeneratedKernel kernel;
  std::shared_ptr<DeviceState> state;
  std::vector<Ref<WGPUBuffer>> owned;
  std::vector<WGPUBuffer> binding_buffers;
  Ref<WGPUBuffer> readback;
  std::vector<Stage> stages;
  using Replacement = std::variant<std::span<const float>, std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  mutable source_capture::Token capture;
  // What each input buffer last received: its tensor and that tensor's
  // version. Borrowed spans have no version, so they upload on every run.
  struct Upload {
    const Tensor *tensor = nullptr;
    const float *data = nullptr;
    std::uint64_t version = 0;
  };
  mutable std::vector<Upload> uploads;

  // The input's tensor when it is a tensor, else null.
  const Tensor *input_tensor(size_t i) const {
    const auto &r = replacements[i];
    if (!r) return kernel.bindings[i].input.get();
    if (auto *t = std::get_if<std::shared_ptr<const Tensor>>(&*r)) return t->get();
    return nullptr;
  }

  const float *input_data(size_t i) const {
    const BufferBinding &b = kernel.bindings[i];
    const auto &r = replacements[i];
    if (!r) return storage(b, b.input);
    if (auto *span = std::get_if<std::span<const float>>(&*r)) return span->data();
    return storage(b, std::get<std::shared_ptr<const Tensor>>(*r));
  }

  Ref<WGPUBuffer> create_buffer(size_t bytes, WGPUBufferUsage usage) {
    const Procs &p = procs();
    WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    descriptor.size = buffer_bytes(bytes);
    descriptor.usage = usage;
    return Ref<WGPUBuffer>(p.DeviceCreateBuffer(state->device.get(), &descriptor), p.BufferRelease);
  }

  void allocate() {
    const auto &bindings = kernel.bindings;
    std::vector<cuda_detail::ScratchAccess> accesses;
    for (const auto &launch : kernel.launches)
      if (launch.output_numel)
        accesses.push_back({launch.destination_buffer, launch.output_numel, launch.read_buffers});
    const auto plan = cuda_detail::plan_scratch(bindings, std::span<const cuda_detail::ScratchAccess>(accesses));
    std::vector<WGPUBuffer> slots;
    for (size_t bytes : plan.slot_bytes) {
      owned.push_back(create_buffer(bytes, WGPUBufferUsage_Storage));
      slots.push_back(owned.back().get());
    }
    binding_buffers.resize(bindings.size());
    for (const auto &b : bindings) {
      const auto &slot = plan.binding_slots[b.argument_index];
      if (slot) {
        binding_buffers[b.argument_index] = slots[*slot];
        continue;
      }
      const WGPUBufferUsage usage = b.role == BufferRole::Input  ? WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst
                                    : b.role == BufferRole::Output ? WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc
                                                                   : WGPUBufferUsage_Storage;
      owned.push_back(create_buffer(b.byte_size, usage));
      binding_buffers[b.argument_index] = owned.back().get();
    }
    readback = create_buffer(bindings.back().byte_size, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  }

  void build_pipelines() {
    const Procs &p = procs();
    const WGPUDevice device = state->device.get();
    const std::uint32_t max_x = state->limits.maxComputeWorkgroupsPerDimension;
    for (const auto &launch : kernel.launches) {
      Stage stage;
      if (launch.grid_x) {
        const auto bindings = wgsl_stage_bindings(launch);
        std::vector<WGPUBindGroupLayoutEntry> layout_entries;
        std::vector<WGPUBindGroupEntry> group_entries;
        for (size_t b = 0; b < bindings.size(); b++) {
          WGPUBindGroupLayoutEntry entry = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
          entry.binding = static_cast<std::uint32_t>(b);
          entry.visibility = WGPUShaderStage_Compute;
          entry.buffer.type = b + 1 == bindings.size() ? WGPUBufferBindingType_Storage
                                                       : WGPUBufferBindingType_ReadOnlyStorage;
          layout_entries.push_back(entry);
          WGPUBindGroupEntry group = WGPU_BIND_GROUP_ENTRY_INIT;
          group.binding = entry.binding;
          group.buffer = binding_buffers[bindings[b]];
          group.size = buffer_bytes(kernel.bindings[bindings[b]].byte_size);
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
        Ref<WGPUPipelineLayout> pipeline_layout(
            p.DeviceCreatePipelineLayout(device, &pipeline_layout_descriptor), p.PipelineLayoutRelease);
        WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
        wgsl.code = view(launch.source);
        WGPUShaderModuleDescriptor module_descriptor = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        module_descriptor.nextInChain = &wgsl.chain;
        Ref<WGPUShaderModule> module(p.DeviceCreateShaderModule(device, &module_descriptor),
                                     p.ShaderModuleRelease);
        WGPUComputePipelineDescriptor pipeline_descriptor = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        pipeline_descriptor.layout = pipeline_layout.get();
        pipeline_descriptor.compute.module = module.get();
        pipeline_descriptor.compute.entryPoint = view(launch.entry_name);
        stage.pipeline = Ref<WGPUComputePipeline>(
            p.DeviceCreateComputePipeline(device, &pipeline_descriptor), p.ComputePipelineRelease);
        WGPUBindGroupDescriptor group_descriptor = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        group_descriptor.layout = layout.get();
        group_descriptor.entryCount = group_entries.size();
        group_descriptor.entries = group_entries.data();
        stage.bind_group =
            Ref<WGPUBindGroup>(p.DeviceCreateBindGroup(device, &group_descriptor), p.BindGroupRelease);
        stage.groups_x = std::min(launch.grid_x, max_x);
        stage.groups_y = (launch.grid_x + stage.groups_x - 1) / stage.groups_x;
      }
      stages.push_back(std::move(stage));
    }
  }

  void check_limits() const {
    const WGPULimits &limits = state->limits;
    for (const auto &b : kernel.bindings)
      if (b.byte_size > limits.maxStorageBufferBindingSize || b.byte_size > limits.maxBufferSize)
        reject("binding " + std::to_string(b.argument_index) + " holds " + std::to_string(b.byte_size) +
               " bytes; " + state->name + " binds at most " +
               std::to_string(std::min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)));
    for (const auto &launch : kernel.launches) {
      if (launch.read_buffers.size() + 1 > limits.maxStorageBuffersPerShaderStage)
        reject(launch.entry_name + " binds " + std::to_string(launch.read_buffers.size() + 1) +
               " buffers; " + state->name + " allows " +
               std::to_string(limits.maxStorageBuffersPerShaderStage) + " per stage");
      const std::uint64_t x = std::min(launch.grid_x, limits.maxComputeWorkgroupsPerDimension);
      if (x && (launch.grid_x + x - 1) / x > limits.maxComputeWorkgroupsPerDimension)
        reject(launch.entry_name + " needs " + std::to_string(launch.grid_x) + " workgroups");
    }
  }
};

WebGpuKernel::WebGpuKernel(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
WebGpuKernel::~WebGpuKernel() noexcept = default;
WebGpuKernel::WebGpuKernel(WebGpuKernel &&) noexcept = default;
WebGpuKernel &WebGpuKernel::operator=(WebGpuKernel &&) noexcept = default;

const WebGpuKernel::Impl &WebGpuKernel::checked() const {
  if (!impl) throw std::logic_error("webgpu: WebGpuKernel was moved from");
  return *impl;
}

WebGpuKernel WebGpuKernel::compile(GeneratedKernel kernel, const WebGpuOptions &options,
                                   std::source_location where) {
  source_capture::Site site(where);
  if (kernel.backend != genType::WGSL)
    reject("WebGpuKernel needs a WGSL kernel");
  if (kernel.bindings.empty() || kernel.bindings.back().role != BufferRole::Output)
    reject("kernel has no output binding");
  auto impl = std::make_unique<Impl>();
  impl->state = device(options.device);
  impl->kernel = std::move(kernel);
  impl->replacements.resize(impl->kernel.bindings.size());
  impl->uploads.resize(impl->kernel.bindings.size());
  impl->check_limits();
  {
    std::lock_guard lock(impl->state->mutex);
    scoped(lock, *impl->state, "compiling " + impl->kernel.kernel_name, [&] {
      impl->allocate();
      impl->build_pipelines();
    });
  }
  impl->capture.id = source_capture::compiled(impl->kernel);
  return WebGpuKernel(std::move(impl));
}

const GeneratedKernel &WebGpuKernel::generated() const { return checked().kernel; }

void WebGpuKernel::bind_input(size_t argument_index, std::span<const float> values) {
  const BufferBinding &b = input_binding(checked().kernel, argument_index);
  if (values.size() != b.numel || (!values.data() && b.numel))
    reject("replacement for input " + std::to_string(argument_index) + " has " +
           std::to_string(values.size()) + " elements, expected " + std::to_string(b.numel));
  impl->replacements[argument_index] = values;
  impl->uploads[argument_index] = {};
}

void WebGpuKernel::bind_input(size_t argument_index, std::shared_ptr<const Tensor> input) {
  storage(input_binding(checked().kernel, argument_index), input);
  impl->replacements[argument_index] = std::move(input);
  impl->uploads[argument_index] = {};
}

void WebGpuKernel::reset_inputs() {
  checked();
  for (auto &r : impl->replacements) r.reset();
  for (auto &u : impl->uploads) u = {};
}

void WebGpuKernel::run_into(std::span<float> output) const {
  const Impl &k = checked();
  if (source_capture::on_run && !k.capture.sampled) {
    source_capture::on_run(k.capture, this,
                           [](const void *object, std::span<float> values) {
                             static_cast<const WebGpuKernel *>(object)->run_into(values);
                           },
                           output);
    return;
  }
  source_capture::Profile profile(source_capture::Kind::Kernel, k.capture.id, k.capture.id);
  const auto &bindings = k.kernel.bindings;
  const BufferBinding &out = bindings.back();
  if (output.size() != out.numel)
    reject("output span has " + std::to_string(output.size()) + " elements, expected " +
           std::to_string(out.numel));
  const Procs &p = procs();
  DeviceState &state = *k.state;
  std::lock_guard lock(state.mutex);
  scoped(lock, state, "running " + k.kernel.kernel_name, [&] {
    for (const auto &b : bindings) {
      if (b.role != BufferRole::Input || !b.numel) continue;
      const size_t i = b.argument_index;
      const Tensor *tensor = k.input_tensor(i);
      const float *data = k.input_data(i);
      const auto &last = k.uploads[i];
      if (tensor && last.tensor == tensor && last.data == data && last.version == tensor->version) continue;
      p.QueueWriteBuffer(state.queue.get(), k.binding_buffers[i], 0, data, b.byte_size);
      k.uploads[i] = {tensor, data, tensor ? tensor->version : 0};
    }
    Ref<WGPUCommandEncoder> encoder(p.DeviceCreateCommandEncoder(state.device.get(), nullptr),
                                    p.CommandEncoderRelease);
    {
      Ref<WGPUComputePassEncoder> pass(p.CommandEncoderBeginComputePass(encoder.get(), nullptr),
                                       p.ComputePassEncoderRelease);
      for (const auto &stage : k.stages) {
        if (!stage.groups_x) continue;
        p.ComputePassEncoderSetPipeline(pass.get(), stage.pipeline.get());
        p.ComputePassEncoderSetBindGroup(pass.get(), 0, stage.bind_group.get(), 0, nullptr);
        p.ComputePassEncoderDispatchWorkgroups(pass.get(), stage.groups_x, stage.groups_y, 1);
      }
      p.ComputePassEncoderEnd(pass.get());
    }
    if (out.byte_size)
      p.CommandEncoderCopyBufferToBuffer(encoder.get(), k.binding_buffers.back(), 0, k.readback.get(), 0,
                                         buffer_bytes(out.byte_size));
    Ref<WGPUCommandBuffer> commands(p.CommandEncoderFinish(encoder.get(), nullptr), p.CommandBufferRelease);
    WGPUCommandBuffer submitted = commands.get();
    p.QueueSubmit(state.queue.get(), 1, &submitted);
  });
  if (!out.byte_size) return;
  std::string error;
  WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
  callback.mode = WGPUCallbackMode_WaitAnyOnly;
  callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView message, void *userdata, void *) {
    if (status != WGPUMapAsyncStatus_Success) *static_cast<std::string *>(userdata) = text(message);
  };
  callback.userdata1 = &error;
  wait(p.BufferMapAsync(k.readback.get(), WGPUMapMode_Read, 0, buffer_bytes(out.byte_size), callback));
  if (!error.empty() || !state.lost.empty())
    throw std::runtime_error("webgpu: reading " + k.kernel.kernel_name + "'s output failed: " +
                             (error.empty() ? "device lost: " + state.lost : error));
  const void *mapped = p.BufferGetConstMappedRange(k.readback.get(), 0, buffer_bytes(out.byte_size));
  std::memcpy(output.data(), mapped, out.byte_size);
  p.BufferUnmap(k.readback.get());
}

std::vector<float> WebGpuKernel::run() const {
  std::vector<float> output(checked().kernel.bindings.back().numel);
  run_into(output);
  return output;
}
