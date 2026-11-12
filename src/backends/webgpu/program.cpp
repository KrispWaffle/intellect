#include "backends/webgpu/program.hpp"
#include "backends/webgpu/dispatch.hpp"
#include "backends/webgpu/render.hpp"
#include "cli/source_capture.hpp"
#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace webgpu_detail {
namespace {
using program_detail::ValueId;
[[noreturn]] void reject(const std::string &what) {
  throw std::invalid_argument("webgpu program: " + what);
}
} // namespace

ProgramLayout lay_out(const program_detail::ProgramPlan &plan,
                      std::span<const std::pair<ValueId, ValueId>> swaps) {
  const auto &values = plan.values;
  std::vector<bool> paired(values.size(), false);
  for (auto [current, next] : swaps) {
    if (current >= values.size() || next >= values.size() || current == next || !values[current].input ||
        values[next].input || values[current].shape != values[next].shape || paired[current] || paired[next])
      reject("state swaps require distinct, same-shape input/output pairs");
    paired[current] = paired[next] = true;
  }
  ProgramLayout layout;
  // Logical buffers: the values, then each stage's scratch bindings.
  std::vector<size_t> bytes;
  for (const auto &value : values)
    bytes.push_back(static_cast<size_t>(checked_numel(value.shape)) * sizeof(float));
  auto &own = layout.owns_buffer;
  own.assign(values.size(), false);
  for (ValueId id = 0; id < values.size(); ++id) own[id] = values[id].input != nullptr;
  for (ValueId id : plan.results) own[id] = true;
  for (auto [current, next] : swaps) own[next] = true;
  std::vector<std::vector<size_t>> logical(plan.stages.size());
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    const auto &stage = plan.stages[s];
    for (const auto &b : stage.kernel.bindings) {
      if (b.role != BufferRole::Scratch) {
        logical[s].push_back(stage.binding_values[b.argument_index]);
        continue;
      }
      logical[s].push_back(bytes.size());
      bytes.push_back(b.byte_size);
    }
  }
  std::vector<std::vector<size_t>> uses; // per launch, its logical buffers
  std::vector<std::optional<size_t>> first(bytes.size());
  std::vector<size_t> last(bytes.size(), 0);
  for (size_t s = 0; s < plan.stages.size(); ++s)
    for (const auto &launch : plan.stages[s].kernel.launches) {
      const size_t at = uses.size();
      auto &used = uses.emplace_back();
      for (size_t b : wgsl_stage_bindings(launch)) used.push_back(logical[s][b]);
      if (!first[used.back()]) first[used.back()] = at;
      for (size_t id : used) last[id] = at;
    }
  std::vector<std::optional<size_t>> physical(bytes.size());
  auto add = [&](size_t id) {
    physical[id] = layout.buffer_bytes.size();
    layout.buffer_bytes.push_back(bytes[id]);
  };
  std::vector<std::pair<size_t, size_t>> shared; // (first write, logical buffer)
  for (size_t id = 0; id < bytes.size(); ++id) {
    if (id < values.size() && own[id]) add(id);
    else if (first[id]) shared.emplace_back(*first[id], id);
  }
  // Best fit: the smallest free buffer that holds this one, else the
  // largest free one, which grows least.
  std::sort(shared.begin(), shared.end());
  std::vector<std::pair<size_t, size_t>> free_after; // (buffer, its last use)
  for (auto [write, id] : shared) {
    std::optional<size_t> pick;
    const size_t need = bytes[id];
    for (size_t f = 0; f < free_after.size(); ++f) {
      if (free_after[f].second >= write) continue;
      if (!pick) {
        pick = f;
        continue;
      }
      const size_t have = layout.buffer_bytes[free_after[f].first],
                   best = layout.buffer_bytes[free_after[*pick].first];
      if (have >= need ? best < need || have < best : best < need && have > best) pick = f;
    }
    if (!pick) {
      add(id);
      free_after.emplace_back(*physical[id], last[id]);
      continue;
    }
    auto &[buffer, until] = free_after[*pick];
    physical[id] = buffer;
    layout.buffer_bytes[buffer] = std::max(layout.buffer_bytes[buffer], need);
    until = last[id];
  }
  layout.value_buffers.assign(physical.begin(), physical.begin() + static_cast<std::ptrdiff_t>(values.size()));
  size_t at = 0;
  for (const auto &stage : plan.stages)
    for (const auto &launch : stage.kernel.launches) {
      ProgramLayout::Launch bound{&launch, {}, {}};
      for (size_t id : uses[at]) {
        bound.buffers.push_back(*physical[id]);
        bound.bytes.push_back(bytes[id]);
      }
      layout.launches.push_back(std::move(bound));
      ++at;
    }
  return layout;
}

struct ProgramExecutor::Impl {
  const program_detail::ProgramPlan &plan;
  std::shared_ptr<DeviceState> state;
  std::vector<std::pair<ValueId, ValueId>> swaps;
  ProgramLayout layout;
  std::vector<size_t> bytes; // per value
  std::vector<Ref<WGPUBuffer>> buffers;
  std::vector<Dispatch> dispatches;
  mutable Ref<WGPUBuffer> readback;
  mutable size_t readback_bytes = 0;
  // Per input: whether it holds an upload and, when that upload was its
  // captured tensor's own storage, that tensor's version then.
  std::vector<bool> uploaded;
  std::vector<std::optional<std::uint64_t>> versions;
  bool ran = false, committable = false;

  explicit Impl(const program_detail::ProgramPlan &plan) : plan(plan) {}

  void allocate() {
    for (const auto &value : plan.values)
      bytes.push_back(static_cast<size_t>(checked_numel(value.shape)) * sizeof(float));
    for (size_t b = 0; b < layout.buffer_bytes.size(); ++b) {
      check_binding(*state, layout.buffer_bytes[b], "program buffer " + std::to_string(b));
      buffers.push_back(create_buffer(*state, layout.buffer_bytes[b],
                                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst));
    }
    for (const auto &launch : layout.launches) {
      check_launch(*state, *launch.launch);
      std::vector<WGPUBuffer> bound;
      for (size_t b : launch.buffers) bound.push_back(buffers[b].get());
      dispatches.push_back(create_dispatch(*state, *launch.launch, bound, launch.bytes));
    }
  }

  WGPUBuffer buffer(ValueId id) const { return buffers[*layout.value_buffers[id]].get(); }

  void submit(WGPUCommandEncoder encoder) const {
    const Procs &p = procs();
    Ref<WGPUCommandBuffer> commands(p.CommandEncoderFinish(encoder, nullptr), p.CommandBufferRelease);
    WGPUCommandBuffer submitted = commands.get();
    p.QueueSubmit(state->queue.get(), 1, &submitted);
  }

  Ref<WGPUCommandEncoder> encoder() const {
    const Procs &p = procs();
    return Ref<WGPUCommandEncoder>(p.DeviceCreateCommandEncoder(state->device.get(), nullptr),
                                   p.CommandEncoderRelease);
  }
};

ProgramExecutor::ProgramExecutor(const program_detail::ProgramPlan &plan, int adapter,
                                 std::vector<std::pair<ValueId, ValueId>> swaps)
    : impl(std::make_unique<Impl>(plan)) {
  if (source_capture::on_unsupported) source_capture::on_unsupported("WebGPU Program execution");
  program_detail::validate_program(plan);
  for (const auto &stage : plan.stages)
    if (stage.kernel.backend != genType::WGSL) reject("every stage must be WGSL");
  impl->layout = lay_out(plan, swaps);
  impl->swaps = std::move(swaps);
  impl->state = device(adapter);
  impl->uploaded.assign(plan.values.size(), false);
  impl->versions.resize(plan.values.size());
  std::lock_guard lock(impl->state->mutex);
  scoped(lock, *impl->state, "compiling a program", [&] { impl->allocate(); });
}

ProgramExecutor::~ProgramExecutor() noexcept = default;
ProgramExecutor::ProgramExecutor(ProgramExecutor &&) noexcept = default;
ProgramExecutor &ProgramExecutor::operator=(ProgramExecutor &&) noexcept = default;

ProgramExecutor::Impl &ProgramExecutor::checked() const {
  if (!impl) throw std::logic_error("webgpu program: executor was moved from");
  return *impl;
}

void ProgramExecutor::upload_inputs(std::span<const program_detail::ProgramUpload> inputs,
                                    bool skip_unchanged) {
  Impl &self = checked();
  const auto &values = self.plan.values;
  self.committable = false;
  std::vector<bool> seen(values.size(), false);
  for (const auto &[id, data] : inputs) {
    if (id >= values.size() || !values[id].input) reject("upload requires an external input value");
    if (data.size() * sizeof(float) != self.bytes[id] || (!data.empty() && !data.data()))
      reject("upload size differs from value shape");
    if (seen[id]) reject("upload batch contains a duplicate input");
    seen[id] = true;
  }
  const Procs &p = procs();
  std::lock_guard lock(self.state->mutex);
  scoped(lock, *self.state, "uploading program inputs", [&] {
    for (const auto &[id, data] : inputs) {
      const Tensor &tensor = *values[id].input;
      const bool captured = tensor.has_storage() && tensor.values().data() == data.data();
      if (skip_unchanged && captured && self.uploaded[id] && self.versions[id] == tensor.version) continue;
      self.uploaded[id] = false;
      if (!data.empty())
        p.QueueWriteBuffer(self.state->queue.get(), self.buffer(id), 0, data.data(), self.bytes[id]);
      self.versions[id] = captured ? std::optional(tensor.version) : std::nullopt;
    }
  });
  for (const auto &upload : inputs) self.uploaded[upload.value] = true;
}

void ProgramExecutor::download(std::span<const program_detail::ProgramDownload> outputs) const {
  const Impl &self = checked();
  const auto &values = self.plan.values;
  size_t total = 0;
  std::vector<size_t> offsets;
  for (const auto &[id, data] : outputs) {
    if (id >= values.size() || data.size() * sizeof(float) != self.bytes[id] || (!data.empty() && !data.data()))
      reject("download size differs from value shape");
    if (!self.layout.owns_buffer[id])
      throw std::logic_error("webgpu program: intermediate storage was recycled; request it as a result");
    if (values[id].input ? !self.uploaded[id] : !self.ran)
      throw std::logic_error("webgpu program: cannot download an uninitialized value");
    offsets.push_back(total);
    total += buffer_bytes(self.bytes[id]);
  }
  if (!total) return;
  const Procs &p = procs();
  DeviceState &state = *self.state;
  std::vector<char> staged(total);
  std::lock_guard lock(state.mutex);
  scoped(lock, state, "downloading program values", [&] {
    if (self.readback_bytes < total) {
      self.readback = create_buffer(state, total, WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
      self.readback_bytes = total;
    }
    auto encoder = self.encoder();
    for (size_t i = 0; i < outputs.size(); ++i)
      if (const size_t bytes = self.bytes[outputs[i].value])
        p.CommandEncoderCopyBufferToBuffer(encoder.get(), self.buffer(outputs[i].value), 0, self.readback.get(),
                                           offsets[i], buffer_bytes(bytes));
    self.submit(encoder.get());
  });
  read_back(state, self.readback.get(), total, staged.data(), "program values");
  for (size_t i = 0; i < outputs.size(); ++i)
    std::memcpy(outputs[i].data.data(), staged.data() + offsets[i], self.bytes[outputs[i].value]);
}

void ProgramExecutor::run() {
  Impl &self = checked();
  const auto &values = self.plan.values;
  for (ValueId id = 0; id < values.size(); ++id)
    if (values[id].input && !self.uploaded[id]) throw std::logic_error("webgpu program: input was not uploaded");
  self.ran = self.committable = false;
  const Procs &p = procs();
  std::lock_guard lock(self.state->mutex);
  scoped(lock, *self.state, "running a program", [&] {
    auto encoder = self.encoder();
    Ref<WGPUComputePassEncoder> pass(p.CommandEncoderBeginComputePass(encoder.get(), nullptr),
                                     p.ComputePassEncoderRelease);
    encode(pass.get(), self.dispatches);
    p.ComputePassEncoderEnd(pass.get());
    self.submit(encoder.get());
  });
  self.ran = self.committable = true;
}

void ProgramExecutor::commit() noexcept {
  if (!impl || !impl->committable) return;
  Impl &self = *impl;
  self.committable = false;
  const Procs &p = procs();
  std::lock_guard lock(self.state->mutex);
  auto encoder = self.encoder();
  for (auto [current, next] : self.swaps)
    if (self.bytes[current])
      p.CommandEncoderCopyBufferToBuffer(encoder.get(), self.buffer(next), 0, self.buffer(current), 0,
                                         buffer_bytes(self.bytes[current]));
  self.submit(encoder.get());
}

} // namespace webgpu_detail
