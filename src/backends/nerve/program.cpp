#include "backends/nerve/program.hpp"
#include "runtime/capture_hooks.hpp"
#include <stdexcept>
#include <string>

#if INTELLECT_ENABLE_NERVE
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/program_internal.hpp"
#include "runtime/program_storage.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string_view>
#include <unordered_map>

namespace nerve_detail {
namespace {
using program_detail::ValueId;
[[noreturn]] void reject(const std::string &what) { throw std::invalid_argument("nerve program: " + what); }

constexpr size_t host_visible_bytes = 4096;

struct Slot {
  Memory memory;
  Control control;
  std::uint64_t address() const { return control.host ? control.address : memory.address; }
};
}

struct ProgramExecutor::Impl {
  program_detail::ProgramPlan plan;
  std::shared_ptr<Gpu> device;
  std::vector<NerveKernel> stages;
  std::vector<size_t> chain;
  std::shared_ptr<const Work> work;
  std::vector<Slot> slots;
  std::array<std::vector<size_t>, 2> mapping;
  std::vector<size_t> bytes;
  std::vector<bool> ready, readable, uploaded;
  std::vector<std::optional<std::uint64_t>> versions;
  std::vector<ValueId> state_inputs;
  NerveTimings times;
  unsigned parity = 0;
  bool has_swaps = false, committable = false;
  bool timed = false;

  explicit Impl(program_detail::ProgramPlan plan) : plan(std::move(plan)) {}
  ~Impl() noexcept {
    if (!device) return;
    std::lock_guard lock(device->mutex);
    for (Slot &s : slots) {
      device->give_control(s.control);
      device->release(s.memory);
    }
  }

  size_t slot(ValueId id) const {
    if (id >= bytes.size()) reject("value id out of range");
    return mapping[parity][id];
  }
  size_t download_slot(ValueId id, std::span<float> output) const {
    const size_t s = slot(id), size = bytes[id];
    if (const auto &input = plan.values[id].input; input && input->storage_type() != StorageType::F32)
      reject(std::string("downloads are float32, so a ") + storage_name(input->storage_type()) +
             " input needs a copy stage");
    if (output.size() != size / sizeof(float) || (size && !output.data()))
      reject("download size or storage is invalid");
    if (!ready[s]) throw std::logic_error("nerve program: value is uninitialized");
    if (!readable[id])
      throw std::logic_error("nerve program: intermediate storage was recycled; request it as a result");
    return s;
  }
};

ProgramExecutor::ProgramExecutor(program_detail::ProgramPlan program, NerveOptions options,
                                 std::vector<std::pair<ValueId, ValueId>> swaps)
    : impl(std::make_unique<Impl>(std::move(program))) {
  const auto &plan = impl->plan;
  if (source_capture::on_unsupported) source_capture::on_unsupported("Nerve Program execution");
  program_detail::validate_program(plan);
  std::vector<bool> produced(plan.values.size(), false), swapped(plan.values.size(), false);
  for (const auto &stage : plan.stages) {
    for (const auto &b : stage.kernel.bindings)
      if (b.role == BufferRole::Output) produced[stage.binding_values[b.argument_index]] = true;
  }
  Impl &p = *impl;
  p.has_swaps = !swaps.empty();
  for (auto [before, after] : swaps) {
    if (before >= plan.values.size() || after >= plan.values.size() || before == after ||
        swapped[before] || swapped[after]) reject("state swap ids must be distinct and disjoint");
    if (!plan.values[before].input || produced[before] || !produced[after] ||
        plan.values[after].input || plan.values[before].shape != plan.values[after].shape)
      reject("state swaps require matching input and produced values");
    swapped[before] = swapped[after] = true;
    p.state_inputs.push_back(before);
  }
  for (const auto &value : plan.values) p.bytes.push_back(program_detail::value_bytes(value));
  const auto storage = program_detail::plan_program_storage(plan, swaps);
  p.mapping[0] = p.mapping[1] = storage.value_slots;
  for (auto [before, after] : swaps) std::swap(p.mapping[1][before], p.mapping[1][after]);
  p.ready.assign(storage.slot_bytes.size(), false);
  p.readable = storage.readable;
  p.uploaded.assign(plan.values.size(), false);
  p.versions.resize(plan.values.size());

  const NerveContext context = options.context ? *options.context : NerveContext::create(options.device);
  p.device = ProgramAccess::state(context);
  p.timed = options.stage_timing;
  p.stages.reserve(plan.stages.size());
  std::unordered_map<std::string_view, std::shared_ptr<const LoadedCubin>> cubins;
  const NerveOptions stage_options{options.device, context, options.compile_cache_directory, options.stage_timing};
  for (const auto &stage : plan.stages) {
    const bool has_active = std::any_of(stage.kernel.launches.begin(), stage.kernel.launches.end(),
                                        [](const KernelLaunch &l) { return l.grid_x != 0; });
    std::shared_ptr<const LoadedCubin> loaded;
    if (has_active) {
      auto &entry = cubins[stage.kernel.source];
      if (!entry) entry = ProgramAccess::load_cubin(p.device, stage.kernel.source, options.compile_cache_directory);
      loaded = entry;
    }
    p.stages.push_back(ProgramAccess::instantiate(stage.kernel, loaded, stage_options, stage.label));
    if (ProgramAccess::has_launches(p.stages.back())) p.chain.push_back(p.stages.size() - 1);
  }
  Work runs{"running a program of " + std::to_string(plan.stages.size()) + " stages", {}};

  std::lock_guard lock(p.device->mutex);
  p.device->throw_if_poisoned();
  for (size_t i = 0; i < p.chain.size(); ++i) {
    NerveKernel &kernel = p.stages[p.chain[i]];
    ProgramAccess::link(kernel, static_cast<std::uint32_t>(runs.stages.size()),
                        i + 1 < p.chain.size() ? &p.stages[p.chain[i + 1]] : nullptr);
    const auto &names = ProgramAccess::stages(kernel);
    runs.stages.insert(runs.stages.end(), names.begin(), names.end());
  }
  p.work = std::make_shared<const Work>(std::move(runs));
  std::vector<bool> written(storage.slot_bytes.size()), read(storage.slot_bytes.size()), swapped_slot(storage.slot_bytes.size());
  for (ValueId id = 0; id < plan.values.size(); ++id) {
    const size_t s = storage.value_slots[id];
    if (swapped[id]) swapped_slot[s] = true;
    else if (plan.values[id].input) written[s] = true;
  }
  for (ValueId id : plan.results) read[storage.value_slots[id]] = true;
  p.slots.resize(storage.slot_bytes.size());
  for (size_t s = 0; s < storage.slot_bytes.size(); ++s) {
    const size_t bytes = storage.slot_bytes[s];
    Slot &slot = p.slots[s];
    if (!bytes) continue;
    const bool small = bytes <= host_visible_bytes && !swapped_slot[s];
    if (small && read[s]) slot.memory = p.device->allocate_pinned(bytes);
    else if (small && written[s]) slot.control = p.device->take_control(bytes, 64);
    else slot.memory = p.device->allocate(bytes);
  }
}

ProgramExecutor::~ProgramExecutor() noexcept = default;
ProgramExecutor::ProgramExecutor(ProgramExecutor &&) noexcept = default;
ProgramExecutor &ProgramExecutor::operator=(ProgramExecutor &&) noexcept = default;

ProgramExecutor::Impl &ProgramExecutor::checked() const {
  if (!impl) throw std::logic_error("nerve program: executor was moved from");
  return *impl;
}

void ProgramExecutor::upload_inputs(std::span<const program_detail::ProgramUpload> inputs, bool skip_unchanged) {
  Impl &p = checked();
  const auto &values = p.plan.values;
  p.committable = false;
  std::vector<bool> seen(values.size(), false);
  for (const auto &[id, input] : inputs) {
    (void)p.slot(id);
    if (!values[id].input) reject("upload requires an external input value");
    const size_t bytes = p.bytes[id];
    if (input.size() != bytes || (bytes && !input.data()))
      reject("upload size or storage is invalid");
    if (seen[id]) reject("upload batch contains a duplicate input");
    seen[id] = true;
  }
  std::lock_guard lock(p.device->mutex);
  p.device->throw_if_poisoned();
  for (const auto &[id, input] : inputs) {
    const Tensor &tensor = *values[id].input;
    const bool captured = tensor.has_storage() && tensor.bytes().data() == input.data();
    const size_t s = p.slot(id);
    if (skip_unchanged && captured && p.uploaded[id] && p.ready[s] && p.versions[id] == tensor.version) continue;
    p.uploaded[id] = p.ready[s] = false;
    if (Slot &slot = p.slots[s]; slot.control.host) {
      p.device->drain();
      std::memcpy(slot.control.host, input.data(), p.bytes[id]);
      _mm_sfence();
    } else if (slot.memory.pinned) {
      p.device->drain();
      std::memcpy(slot.memory.host, input.data(), p.bytes[id]);
    } else if (p.bytes[id]) {
      p.device->upload(p.slots[s].address(), input.data(), p.bytes[id]);
    }
    tensor_detail::drop_host_pages(tensor);
    p.uploaded[id] = p.ready[s] = true;
    p.versions[id] = captured ? std::optional(tensor.version) : std::nullopt;
  }
}

void ProgramExecutor::download(std::span<const program_detail::ProgramDownload> outputs) const {
  Impl &p = checked();
  std::vector<size_t> offsets;
  size_t total = 0;
  for (const auto &[id, output] : outputs) {
    (void)p.download_slot(id, output);
    offsets.push_back(total);
    if (p.bytes[id] > std::numeric_limits<size_t>::max() - total) reject("download staging size overflows");
    total += p.bytes[id];
  }
  std::vector<char> staged(total);
  try {
    std::lock_guard lock(p.device->mutex);
    p.device->throw_if_poisoned();
    for (size_t i = 0; i < outputs.size(); ++i) {
      const Slot &slot = p.slots[p.slot(outputs[i].value)];
      if (const size_t bytes = p.bytes[outputs[i].value]; slot.memory.pinned) {
        p.device->drain();
        std::memcpy(staged.data() + offsets[i], slot.memory.host, bytes);
      } else if (bytes) {
        p.device->download(staged.data() + offsets[i], slot.address(), bytes);
      }
    }
  } catch (...) {
    p.committable = false;
    throw;
  }
  for (size_t i = 0; i < outputs.size(); ++i)
    if (const size_t bytes = p.bytes[outputs[i].value])
      std::memcpy(outputs[i].data.data(), staged.data() + offsets[i], bytes);
}

void ProgramExecutor::run() {
  Impl &p = checked();
  p.times.stage_ms.clear();
  const auto &values = p.plan.values;
  p.committable = false;
  // An in-place stage's output shares the slot of the state it updates, which stays ready.
  for (const auto &stage : p.plan.stages)
    if (stage.updates == program_detail::no_value) p.ready[p.slot(program_detail::stage_output(stage))] = false;
  for (ValueId id = 0; id < values.size(); ++id)
    if (values[id].input && !p.ready[p.slot(id)])
      throw std::logic_error("nerve program: external input is uninitialized");
  auto ready = p.ready;
  for (const auto &stage : p.plan.stages) {
    for (const auto &b : stage.kernel.bindings)
      if (b.role == BufferRole::Input && !ready[p.slot(stage.binding_values[b.argument_index])])
        throw std::logic_error("nerve program: stage input is uninitialized");
    for (const auto &b : stage.kernel.bindings)
      if (b.role == BufferRole::Output) ready[p.slot(stage.binding_values[b.argument_index])] = true;
  }
  for (ValueId id : p.plan.results)
    if (!ready[p.slot(id)]) throw std::logic_error("nerve program: result is uninitialized");

  std::lock_guard lock(p.device->mutex);
  p.device->throw_if_poisoned();
  for (size_t i : p.chain) {
    const auto &stage = p.plan.stages[i];
    for (const auto &b : stage.kernel.bindings)
      if (b.role != BufferRole::Scratch)
        ProgramAccess::rewrite(p.stages[i], b.argument_index, p.slots[p.slot(stage.binding_values[b.argument_index])].address());
  }
  if (p.timed)
    for (size_t i : p.chain) ProgramAccess::clear_stamps(p.stages[i]);
  if (!p.chain.empty()) ProgramAccess::run(p.stages[p.chain.front()], p.work);
  p.device->drain();
  std::vector<double> ms, stage_totals;
  if (p.timed && !p.chain.empty()) {
    std::uint64_t since = ProgramAccess::start_ns(p.stages[p.chain.front()]);
    for (size_t i : p.chain) {
      const size_t before = ms.size();
      since = ProgramAccess::append_times(p.stages[i], since, ms);
      stage_totals.push_back(std::accumulate(ms.begin() + before, ms.end(), 0.0));
    }
  }
  p.ready = std::move(ready);
  p.committable = true;
  p.times.stage_ms = std::move(ms);
  for (size_t c = 0; c < stage_totals.size(); ++c)
    source_capture::stage_time(ProgramAccess::capture_id(p.stages[p.chain[c]]), stage_totals[c]);
}

const NerveTimings &ProgramExecutor::timings() const { return checked().times; }

void ProgramExecutor::commit() noexcept {
  if (!impl || !impl->committable) return;
  if (impl->has_swaps) {
    impl->parity ^= 1;
    for (auto id : impl->state_inputs) impl->uploaded[id] = false;
  }
  impl->committable = false;
}
}
#else
namespace nerve_detail {
namespace {
[[noreturn]] void disabled() { throw std::runtime_error("nerve: built without Nerve support (INTELLECT_ENABLE_NERVE=0)"); }
}
struct ProgramExecutor::Impl {};
ProgramExecutor::ProgramExecutor(program_detail::ProgramPlan, NerveOptions,
                                 std::vector<std::pair<program_detail::ValueId, program_detail::ValueId>>) {
  if (source_capture::on_unsupported) source_capture::on_unsupported("Nerve Program execution");
  disabled();
}
ProgramExecutor::~ProgramExecutor() noexcept = default;
ProgramExecutor::ProgramExecutor(ProgramExecutor &&) noexcept = default;
ProgramExecutor &ProgramExecutor::operator=(ProgramExecutor &&) noexcept = default;
ProgramExecutor::Impl &ProgramExecutor::checked() const { disabled(); }
void ProgramExecutor::upload_inputs(std::span<const program_detail::ProgramUpload>, bool) { disabled(); }
void ProgramExecutor::download(std::span<const program_detail::ProgramDownload>) const { disabled(); }
void ProgramExecutor::run() { disabled(); }
void ProgramExecutor::commit() noexcept {}
const NerveTimings &ProgramExecutor::timings() const { disabled(); }
}
#endif
