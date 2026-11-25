#include "backends/webgpu/jit.hpp"
#include "backends/cuda/scratch_plan.hpp"
#include "backends/webgpu/dispatch.hpp"
#include "backends/webgpu/render.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "compiler/kernel_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include <atomic>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

using namespace webgpu_detail;

namespace {
std::atomic<bool> upload_output{false};

[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("webgpu: " + message);
}

const BufferBinding &input_binding(const GeneratedKernel &kernel, size_t index) {
  if (index >= kernel.bindings.size() || kernel.bindings[index].role != BufferRole::Input)
    reject("argument " + std::to_string(index) + " is not an input binding");
  return kernel.bindings[index];
}

std::span<const std::byte> storage(const BufferBinding &b, const std::shared_ptr<const Tensor> &t) {
  return kernel_detail::input_bytes(b, t, "webgpu", "input");
}

}

void webgpu_detail::test::upload_output_before_run(bool on) noexcept { upload_output = on; }

struct WebGpuKernel::Impl {
  GeneratedKernel kernel;
  std::shared_ptr<DeviceState> state;
  std::vector<Ref<WGPUBuffer>> owned;
  std::vector<WGPUBuffer> binding_buffers;
  Ref<WGPUBuffer> readback;
  std::vector<Dispatch> dispatches;
  using Replacement = std::variant<std::span<const float>, std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  mutable source_capture::Token capture;
  struct Upload {
    const Tensor *tensor = nullptr;
    std::uint64_t version = 0;
  };
  mutable std::vector<Upload> uploads;

  const Tensor *input_tensor(size_t i) const {
    const auto &r = replacements[i];
    if (!r) return kernel.bindings[i].input.get();
    if (auto *t = std::get_if<std::shared_ptr<const Tensor>>(&*r)) return t->get();
    return nullptr;
  }

  std::span<const std::byte> input_data(size_t i) const {
    const BufferBinding &b = kernel.bindings[i];
    const auto &r = replacements[i];
    if (!r) return storage(b, b.input);
    if (auto *span = std::get_if<std::span<const float>>(&*r)) return std::as_bytes(*span);
    return storage(b, std::get<std::shared_ptr<const Tensor>>(*r));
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
      owned.push_back(create_buffer(*state, bytes, WGPUBufferUsage_Storage));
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
                                    : b.role == BufferRole::Output ? WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc |
                                                                         WGPUBufferUsage_CopyDst
                                                                   : WGPUBufferUsage_Storage;
      owned.push_back(create_buffer(*state, b.byte_size, usage));
      binding_buffers[b.argument_index] = owned.back().get();
    }
    readback = create_buffer(*state, bindings.back().byte_size, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  }

  void build_pipelines() {
    for (const auto &launch : kernel.launches) {
      std::vector<WGPUBuffer> buffers;
      std::vector<size_t> bytes;
      for (size_t b : wgsl_stage_bindings(launch)) {
        buffers.push_back(binding_buffers[b]);
        bytes.push_back(kernel.bindings[b].byte_size);
      }
      dispatches.push_back(create_dispatch(*state, launch, buffers, bytes));
    }
  }

  void check_limits() const {
    for (const auto &b : kernel.bindings)
      check_binding(*state, b.byte_size, "binding " + std::to_string(b.argument_index));
    for (const auto &launch : kernel.launches)
      check_launch(*state, launch);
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
  if (b.storage != StorageType::F32)
    reject("input " + std::to_string(argument_index) + " is stored as " + storage_name(b.storage) +
           ", so it takes a Tensor of that storage, not float values");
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
      const auto data = k.input_data(i);
      const auto &last = k.uploads[i];
      if (tensor && last.tensor == tensor && last.version == tensor->version) continue;
      write_buffer(state, k.binding_buffers[i], data);
      if (tensor) tensor_detail::drop_host_pages(*tensor);
      k.uploads[i] = {tensor, tensor ? tensor->version : 0};
    }
    if (upload_output && out.byte_size)
      p.QueueWriteBuffer(state.queue.get(), k.binding_buffers.back(), 0, output.data(), out.byte_size);
    Ref<WGPUCommandEncoder> encoder(p.DeviceCreateCommandEncoder(state.device.get(), nullptr),
                                    p.CommandEncoderRelease);
    {
      Ref<WGPUComputePassEncoder> pass(p.CommandEncoderBeginComputePass(encoder.get(), nullptr),
                                       p.ComputePassEncoderRelease);
      encode(pass.get(), k.dispatches);
      p.ComputePassEncoderEnd(pass.get());
    }
    if (out.byte_size)
      p.CommandEncoderCopyBufferToBuffer(encoder.get(), k.binding_buffers.back(), 0, k.readback.get(), 0,
                                         buffer_bytes(out.byte_size));
    Ref<WGPUCommandBuffer> commands(p.CommandEncoderFinish(encoder.get(), nullptr), p.CommandBufferRelease);
    WGPUCommandBuffer submitted = commands.get();
    p.QueueSubmit(state.queue.get(), 1, &submitted);
  });
  if (out.byte_size)
    read_back(state, k.readback.get(), out.byte_size, output.data(), k.kernel.kernel_name + "'s output");
}

std::vector<float> WebGpuKernel::run() const {
  std::vector<float> output(checked().kernel.bindings.back().numel);
  run_into(output);
  return output;
}
