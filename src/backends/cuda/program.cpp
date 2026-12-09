#include "backends/cuda/program.hpp"
#include "backends/cuda/program_internal.hpp"
#include "runtime/program_storage.hpp"
#include "runtime/capture_hooks.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

namespace cuda_detail {
namespace {
using program_detail::ValueId;
using Clock = std::chrono::steady_clock;
[[noreturn]] void reject(const std::string &what) {
  throw std::invalid_argument("cuda program: " + what);
}
#if INTELLECT_ENABLE_CUDA
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
#endif
}

#if INTELLECT_ENABLE_CUDA
struct CapturedCopy {
  DeviceAllocation memory;
  size_t bytes;
  std::optional<std::uint64_t> uploaded_version;
  // Set when a program that read it could not drain: never free it.
  bool abandoned = false;
  ~CapturedCopy() { if (abandoned) memory.abandon(); }
};
#endif

struct ProgramExecutor::Impl {
  program_detail::ProgramPlan plan;
  CudaJitOptions options;
  CudaTimings times;
  CudaGraphInfo graph_info;
  std::array<std::vector<ValueId>, 2> mapping;
  std::vector<size_t> bytes;
  std::vector<bool> ready;
  std::vector<bool> readable;
  std::vector<std::optional<std::uint64_t>> uploaded_versions;
  std::vector<ValueId> state_inputs;
  unsigned parity = 0;
  bool committable = false;
  bool usable = true;
  bool has_swaps = false;
  bool uploads_pending = false;
  bool work_pending = false;
#if INTELLECT_ENABLE_CUDA
  std::shared_ptr<ContextState> state;
  std::vector<CudaJitKernel> modules;
  CUmodule module = nullptr;
  std::vector<DeviceAllocation> values;
  std::vector<std::shared_ptr<CapturedCopy>> copies;
  std::vector<std::vector<DeviceAllocation>> scratch;
  struct Arguments {
    std::vector<CUdeviceptr> pointers;
    std::vector<void *> addresses;
  };
  std::array<std::vector<Arguments>, 2> arguments;
  CUstream stream = nullptr;
  CUevent start = nullptr, stop = nullptr;
  std::vector<CUevent> stage_events;
  std::vector<CUevent> launch_ends;
  std::array<CUgraphExec, 2> graph{};
  size_t launch_count = 0;
  std::vector<char> download_staging;

  ~Impl() noexcept {
    if (!state) return;
    try {
      ContextOperation op(state, true);
      const auto drained = stream ? stream_sync(stream) : CUDA_SUCCESS;
      cleanup_result(drained, op.state());
      if (drained != CUDA_SUCCESS)
        for (auto &module : modules) ProgramAccess::abandon(module);
      if (module && drained == CUDA_SUCCESS && unload_module(module, op.state()) != CUDA_SUCCESS)
        retain_module(op.state(), module);
      module = nullptr;
      for (auto &g : graph) if (g) {
        cleanup_result(cuGraphExecDestroy(g), op.state()); g = nullptr;
      }
      for (auto &v : values) {
        if (drained == CUDA_SUCCESS) v.clear(op); else v.abandon();
      }
      if (drained != CUDA_SUCCESS) abandon_copies();
      for (auto &slots : scratch) for (auto &s : slots) {
        if (drained == CUDA_SUCCESS) s.clear(op); else s.abandon();
      }
      for (auto e : stage_events) cleanup_result(cuEventDestroy(e), op.state());
      if (start) cleanup_result(cuEventDestroy(start), op.state());
      if (stop) cleanup_result(cuEventDestroy(stop), op.state());
      if (stream) cleanup_result(cuStreamDestroy(stream), op.state());
    } catch (...) {
      for (auto &module : modules) ProgramAccess::abandon(module);
      module = nullptr;
      for (auto &v : values) v.abandon();
      abandon_copies();
      for (auto &slots : scratch) for (auto &s : slots) s.abandon();
    }
  }

  void abandon_copies() noexcept {
    for (auto &copy : copies)
      if (copy) copy->abandoned = true;
  }

  CUdeviceptr pointer(ValueId id, unsigned side) const {
    return copies[id] ? copies[id]->memory.pointer() : values[mapping[side][id]].pointer();
  }

  void failed(ContextOperation &op) noexcept {
    committable = false;
    work_pending = false;
    const auto drained = stream_sync(stream);
    cleanup_result(drained, op.state());
    if (drained == CUDA_SUCCESS) return;
    usable = false;
    // Its undrained uploads may still write copies that other programs read.
    if (std::any_of(copies.begin(), copies.end(), [](const auto &copy) { return bool(copy); }))
      op.state().poisoned = true;
  }

  void enqueue(ContextOperation &op, bool capture, bool timed) {
    size_t first = 0;
    for (size_t i = 0; i < modules.size(); ++i) {
      const size_t count = modules[i].generated().launches.size();
      auto events = timed ? std::span<const CUevent>(launch_ends).subspan(first, count)
                          : std::span<const CUevent>{};
      ProgramAccess::enqueue(modules[i], op, stream, arguments[parity][i].addresses,
                             events, capture);
      first += count;
    }
  }

  void capture(ContextOperation &op) {
    if (graph[parity] || !launch_count) return;
    CUgraph captured = nullptr;
    check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
          "cuStreamBeginCapture program", &op.state());
    test::record_call(test::DriverCall::GraphCapture);
    try { enqueue(op, true, false); }
    catch (...) {
      cleanup_result(cuStreamEndCapture(stream, &captured), op.state());
      if (captured) cleanup_result(cuGraphDestroy(captured), op.state());
      throw;
    }
    const auto ended = cuStreamEndCapture(stream, &captured);
    CUgraphExec fresh = nullptr;
    try {
      check(ended, "cuStreamEndCapture program", &op.state());
      check(cuGraphInstantiateWithFlags(&fresh, captured, 0),
            "cuGraphInstantiateWithFlags program", &op.state());
      graph[parity] = fresh;
      ++graph_info.captures;
    } catch (...) {
      if (fresh) cleanup_result(cuGraphExecDestroy(fresh), op.state());
      if (captured) cleanup_result(cuGraphDestroy(captured), op.state());
      throw;
    }
    cleanup_result(cuGraphDestroy(captured), op.state());
  }
#endif

  size_t slot(ValueId id) const {
    if (id >= bytes.size()) reject("value id out of range");
    return mapping[parity][id];
  }
  void healthy() const {
    if (!usable) throw std::runtime_error("cuda program: earlier work could not be drained");
  }
  size_t download_slot(ValueId id, std::span<float> output) const {
    const size_t s = slot(id), size = bytes[id];
    if (const auto &input = plan.values[id].input; input && input->storage_type() != StorageType::F32)
      reject(std::string("downloads are float32, so a ") + storage_name(input->storage_type()) +
             " input needs a copy stage");
    if (output.size() != size / sizeof(float) || (size && !output.data()))
      reject("download size or storage is invalid");
    if (!ready[s]) throw std::logic_error("cuda program: value is uninitialized");
    if (!readable[id])
      throw std::logic_error("cuda program: intermediate storage was recycled; request it as a result");
    return s;
  }
};

ProgramExecutor::ProgramExecutor(program_detail::ProgramPlan plan, CudaJitOptions options,
    std::vector<std::pair<ValueId, ValueId>> swaps, std::shared_ptr<CapturedCopies> captured,
    std::span<const ValueId> captured_values) : impl(std::make_unique<Impl>()) {
  if (source_capture::on_unsupported) source_capture::on_unsupported("CUDA Program execution");
  program_detail::validate_program(plan);
  if (options.device < 0) reject("device index must be nonnegative");
  if (options.context && options.context->device() != options.device)
    reject("context belongs to another device");
  if (!options.reuse_device_buffers) reject("persistent device buffers are required");
  if (!captured_values.empty() && !captured) reject("captured values require captured copies");
  if (captured && options.context &&
      ProgramAccess::state(*options.context) != ProgramAccess::state(captured->context))
    reject("captured copies belong to another context");
  if (captured && captured->context.device() != options.device)
    reject("captured copies belong to another device");
  if (options.graphs == true && options.stage_timing)
    reject("stage timing requires direct launches; disable graphs");
  std::vector<bool> produced(plan.values.size(), false), swapped(plan.values.size(), false);
  for (const auto &stage : plan.stages) {
    if (stage.kernel.backend != Backend::CUDA) reject("stage backend must be CUDA");
    for (const auto &b : stage.kernel.bindings)
      if (b.role == BufferRole::Output) produced[stage.binding_values[b.argument_index]] = true;
  }
  auto &p = *impl;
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
  std::vector<bool> sharing(plan.values.size(), false);
  for (ValueId id : captured_values) {
    if (id >= plan.values.size() || !plan.values[id].input || swapped[id] || sharing[id])
      reject("captured values must be distinct external inputs outside state swaps");
    sharing[id] = true;
  }
  p.plan = std::move(plan);
  p.options = std::move(options);
  for (const auto &value : p.plan.values) p.bytes.push_back(program_detail::value_bytes(value));
  const auto storage = plan_program_storage(p.plan, swaps);
  p.mapping[0] = storage.value_slots;
  p.mapping[1] = p.mapping[0];
  for (auto [before, after] : swaps)
    std::swap(p.mapping[1][before], p.mapping[1][after]);
  p.ready.resize(storage.slot_bytes.size(), false);
  p.readable = storage.readable;
  p.uploaded_versions.resize(p.plan.values.size());
#if INTELLECT_ENABLE_CUDA
  auto context = captured ? captured->context
                          : p.options.context ? *p.options.context : CudaContext::create(p.options.device);
  p.state = ProgramAccess::state(context);
  auto module_options = p.options;
  module_options.context = context;
  module_options.graphs = false;
  module_options.timing = module_options.stage_timing = module_options.reuse_scratch = false;
  std::vector<GeneratedKernel> kernels;
  kernels.reserve(p.plan.stages.size());
  for (const auto &stage : p.plan.stages) kernels.push_back(stage.kernel);
  auto compiled = ProgramAccess::compile_program(std::move(kernels), module_options);
  p.modules = std::move(compiled.stages);
  p.module = compiled.module;
  p.times.nvrtc_ms = compiled.times.nvrtc_ms;
  p.times.module_load_ms = compiled.times.module_load_ms;
  p.times.nvrtc_cache_hit = compiled.times.nvrtc_cache_hit;
  for (const auto &module : p.modules) p.launch_count += module.generated().launches.size();
  const auto allocation_start = Clock::now();
  ContextOperation op(p.state);
  check(cuStreamCreate(&p.stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate program", &op.state());
  check(cuEventCreate(&p.start, CU_EVENT_DEFAULT), "cuEventCreate program", &op.state());
  check(cuEventCreate(&p.stop, CU_EVENT_DEFAULT), "cuEventCreate program", &op.state());
  std::vector<bool> borrowed(storage.slot_bytes.size(), false);
  for (ValueId id : captured_values) borrowed[p.mapping[0][id]] = true;
  p.values.reserve(storage.slot_bytes.size());
  for (size_t slot = 0; slot < storage.slot_bytes.size(); ++slot) {
    p.values.emplace_back(p.state);
    if (!borrowed[slot]) p.values.back().allocate(op, storage.slot_bytes[slot]);
  }
  p.copies.resize(p.plan.values.size());
  for (ValueId id : captured_values) {
    auto &entry = captured->copies[p.plan.values[id].input.get()];
    auto &copy = p.copies[id];
    copy = entry.lock();
    if (!copy || copy->bytes != p.bytes[id]) {
      copy = std::make_shared<CapturedCopy>(DeviceAllocation(p.state), p.bytes[id]);
      copy->memory.allocate(op, p.bytes[id]);
      entry = copy;
    }
  }
  if (captured)
    std::erase_if(captured->copies, [](const auto &entry) { return entry.second.expired(); });
  p.scratch.resize(p.modules.size());
  for (size_t i = 0; i < p.modules.size(); ++i) {
    const auto &sizes = ProgramAccess::scratch(p.modules[i]).slot_bytes;
    p.scratch[i].reserve(sizes.size());
    for (size_t bytes : sizes) {
      p.scratch[i].emplace_back(p.state); p.scratch[i].back().allocate(op, bytes);
    }
  }
  if (p.options.stage_timing) {
    p.stage_events.reserve(p.launch_count);
    for (size_t i = 0; i + 1 < p.launch_count; ++i) {
      CUevent event = nullptr;
      check(cuEventCreate(&event, CU_EVENT_DEFAULT), "cuEventCreate program stage", &op.state());
      p.stage_events.push_back(event);
    }
    p.launch_ends = p.stage_events;
    if (p.launch_count) p.launch_ends.push_back(p.stop);
  }
  for (unsigned parity = 0; parity != 2; ++parity) {
    p.arguments[parity].resize(p.modules.size());
    for (size_t i = 0; i < p.modules.size(); ++i) {
      auto &a = p.arguments[parity][i];
      const auto &stage = p.plan.stages[i];
      const auto &scratch = ProgramAccess::scratch(p.modules[i]);
      a.pointers.resize(stage.kernel.bindings.size());
      a.addresses.resize(a.pointers.size());
      for (const auto &b : stage.kernel.bindings) {
        if (b.role == BufferRole::Scratch) {
          if (const auto slot = scratch.binding_slots[b.argument_index])
            a.pointers[b.argument_index] = p.scratch[i][*slot].pointer();
        }
        else
          a.pointers[b.argument_index] = p.pointer(stage.binding_values[b.argument_index], parity);
      }
      for (size_t j = 0; j < a.pointers.size(); ++j) a.addresses[j] = &a.pointers[j];
    }
  }
  p.times.allocation_ms = elapsed(allocation_start);
  op.finish();
#else
  throw std::runtime_error("cuda program: CUDA runtime disabled (INTELLECT_ENABLE_CUDA=0)");
#endif
}

ProgramExecutor::~ProgramExecutor() noexcept = default;
ProgramExecutor::ProgramExecutor(ProgramExecutor &&) noexcept = default;
ProgramExecutor &ProgramExecutor::operator=(ProgramExecutor &&other) noexcept {
  if (this != &other) impl = std::move(other.impl);
  return *this;
}
ProgramExecutor::Impl &ProgramExecutor::checked() const {
  if (!impl) throw std::logic_error("cuda program: executor was moved from");
  return *impl;
}
const CudaTimings &ProgramExecutor::timings() const { return checked().times; }
const CudaGraphInfo &ProgramExecutor::graphs() const { return checked().graph_info; }

void ProgramExecutor::upload_inputs(std::span<const program_detail::ProgramUpload> inputs,
                                  bool skip_unchanged) {
  auto &p = checked();
  p.committable = false;
  p.healthy();
  std::vector<bool> seen(p.plan.values.size(), false);
  for (const auto &[id, input] : inputs) {
    (void)p.slot(id);
    if (!p.plan.values[id].input) reject("upload requires an external input value");
    const size_t bytes = p.bytes[id];
    if (input.size() != bytes || (bytes && !input.data()))
      reject("upload size or storage is invalid");
    if (seen[id]) reject("upload batch contains a duplicate input");
    seen[id] = true;
  }
#if INTELLECT_ENABLE_CUDA
  const auto started = Clock::now();
  ContextOperation op(p.state);
  std::vector<program_detail::ProgramUpload> changed;
  std::vector<std::optional<std::uint64_t>> versions;
  changed.reserve(inputs.size());
  for (const auto &entry : inputs) {
    const auto id = entry.value;
    const Tensor &tensor = *p.plan.values[id].input;
    const bool captured = tensor.has_storage() && tensor.bytes().data() == entry.data.data();
    const auto &copy = p.copies[id];
    const bool current = copy ? copy->uploaded_version == tensor.version
                              : p.ready[p.slot(id)] && p.uploaded_versions[id] == tensor.version;
    if (skip_unchanged && captured && current) {
      p.ready[p.slot(id)] = true;
      continue;
    }
    changed.push_back(entry);
    versions.push_back(skip_unchanged && captured ? std::optional(tensor.version) : std::nullopt);
  }
  if (!changed.empty()) {
    for (const auto &[id, input] : changed) {
      p.uploaded_versions[id].reset();
      if (p.copies[id]) p.copies[id]->uploaded_version.reset();
      p.ready[p.slot(id)] = false;
    }
    try {
      // The driver may read a pageable source until the stream syncs, so host
      // pages go back after a sync, and a sync for every 64 MiB of them keeps
      // a model's weights from all being paged in at once.
      bool enqueued = false;
      std::vector<const Tensor *> dropped;
      size_t dropped_bytes = 0;
      const auto sync = [&] {
        check(stream_sync(p.stream), "cuStreamSynchronize program uploads", &op.state());
        p.work_pending = false;
        for (const Tensor *tensor : dropped) tensor_detail::drop_host_pages(*tensor);
        dropped.clear();
        dropped_bytes = 0;
        enqueued = false;
      };
      for (const auto &[id, input] : changed) {
        const size_t bytes = p.bytes[id];
        if (!bytes) continue;
        // The driver stages a pageable async source before the call returns.
        test::record_call(test::DriverCall::HtoD);
        check(cuMemcpyHtoDAsync(p.pointer(id, p.parity), input.data(), bytes, p.stream),
              "cuMemcpyHtoDAsync program", &op.state());
        enqueued = true;
        test::record_transfer(test::DriverCall::HtoD, bytes);
        if (const Tensor *tensor = p.plan.values[id].input.get(); tensor_detail::drops_host_pages(*tensor)) {
          dropped.push_back(tensor);
          if ((dropped_bytes += bytes) >= (size_t(64) << 20)) sync();
        }
      }
      if (enqueued) sync();
    } catch (...) { p.failed(op); throw; }
  }
  op.finish();
  for (size_t i = 0; i < changed.size(); ++i) {
    const auto id = changed[i].value;
    p.ready[p.slot(id)] = true;
    (p.copies[id] ? p.copies[id]->uploaded_version : p.uploaded_versions[id]) = versions[i];
  }
  if (!p.uploads_pending) p.times.upload_ms = 0;
  if (!inputs.empty()) {
    p.uploads_pending = true;
    p.times.upload_ms += elapsed(started);
  }
#else
  (void)skip_unchanged;
#endif
}

void ProgramExecutor::download(std::span<const program_detail::ProgramDownload> outputs) const {
  auto &p = checked();
  p.healthy();
  std::vector<size_t> offsets;
  offsets.reserve(outputs.size());
  size_t total = 0;
  for (const auto &[id, output] : outputs) {
    (void)p.download_slot(id, output);
    offsets.push_back(total);
    if (p.bytes[id] > std::numeric_limits<size_t>::max() - total)
      reject("download staging size overflows");
    total += p.bytes[id];
  }
#if INTELLECT_ENABLE_CUDA
  try {
    if (p.download_staging.size() < total) p.download_staging.resize(total);
    ContextOperation op(p.state);
    const auto started = Clock::now();
    if (total || p.work_pending) {
      try {
        if (total) {
          for (size_t i = 0; i < outputs.size(); ++i) {
            const auto id = outputs[i].value;
            const size_t bytes = p.bytes[id];
            if (!bytes) continue;
            test::record_call(test::DriverCall::DtoH);
            check(cuMemcpyDtoHAsync(p.download_staging.data() + offsets[i],
                                    p.pointer(id, p.parity), bytes, p.stream),
                  "cuMemcpyDtoHAsync program", &op.state());
            test::record_transfer(test::DriverCall::DtoH, bytes);
            if (test::fault(test::FaultPoint::ProgramDownload))
              check(CUDA_ERROR_INVALID_VALUE, "cuMemcpyDtoHAsync program injected", &op.state());
          }
        }
        check(stream_sync(p.stream), "cuStreamSynchronize program download", &op.state());
        p.work_pending = false;
      } catch (...) { p.failed(op); throw; }
    }
    op.finish();
    for (size_t i = 0; i < outputs.size(); ++i)
      if (const size_t bytes = p.bytes[outputs[i].value])
        std::memcpy(outputs[i].data.data(), p.download_staging.data() + offsets[i], bytes);
    p.times.download_ms += elapsed(started);
  } catch (...) {
    p.committable = false;
    throw;
  }
#endif
}

void ProgramExecutor::run() {
  auto &p = checked();
  p.committable = false;
  p.healthy();
  if (!p.uploads_pending) p.times.upload_ms = 0;
  p.uploads_pending = false;
  p.times.allocation_ms = p.times.execution_ms = p.times.download_ms = 0;
  p.times.stage_ms.clear();
  // An in-place stage's output shares the slot of the state it updates, which stays ready.
  for (const auto &stage : p.plan.stages)
    if (stage.updates == program_detail::no_value) p.ready[p.slot(program_detail::stage_output(stage))] = false;
  for (ValueId id = 0; id < p.plan.values.size(); ++id)
    if (p.plan.values[id].input && !p.ready[p.slot(id)])
      throw std::logic_error("cuda program: external input is uninitialized");
  auto ready = p.ready;
  for (const auto &stage : p.plan.stages) {
    for (const auto &b : stage.kernel.bindings)
      if (b.role == BufferRole::Input && !ready[p.slot(stage.binding_values[b.argument_index])])
        throw std::logic_error("cuda program: stage input is uninitialized");
    for (const auto &b : stage.kernel.bindings)
      if (b.role == BufferRole::Output) ready[p.slot(stage.binding_values[b.argument_index])] = true;
  }
  for (ValueId id : p.plan.results)
    if (!ready[p.slot(id)]) throw std::logic_error("cuda program: result is uninitialized");
#if INTELLECT_ENABLE_CUDA
  const bool use_graphs =
      p.options.graphs.value_or(p.options.reuse_device_buffers && !p.options.stage_timing);
  const bool measure_timing =
      p.options.timing || p.options.stage_timing || viz::enabled() ||
      source_capture::on_profile != nullptr;
  ContextOperation op(p.state);
  try {
    if (use_graphs) p.capture(op);
    for (ValueId id : p.plan.results)
      if (!p.plan.values[id].input) poison_output_if_testing(op.state(), p.values[p.slot(id)].pointer(), p.bytes[id], p.stream);
    if (p.launch_count) {
      if (measure_timing)
        check(cuEventRecord(p.start, p.stream), "cuEventRecord program start", &op.state());
      if (use_graphs) {
        if (test::fault(test::FaultPoint::Launch))
          check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuGraphLaunch program injected", &op.state());
        test::record_call(test::DriverCall::GraphLaunch);
        check(cuGraphLaunch(p.graph[p.parity], p.stream), "cuGraphLaunch program", &op.state());
        ++p.graph_info.replays;
      } else p.enqueue(op, false, p.options.stage_timing);
      if (measure_timing) {
        if (!p.options.stage_timing)
          check(cuEventRecord(p.stop, p.stream), "cuEventRecord program stop", &op.state());
        execution_sync(op, p.stop);
        p.work_pending = false;
        float ms;
        check(cuEventElapsedTime(&ms, p.start, p.stop), "cuEventElapsedTime program", &op.state());
        p.times.execution_ms = ms;
        if (p.options.stage_timing) {
          CUevent previous = p.start;
          for (auto event : p.launch_ends) {
            check(cuEventElapsedTime(&ms, previous, event), "cuEventElapsedTime program stage", &op.state());
            p.times.stage_ms.push_back(ms);
            previous = event;
          }
        }
      } else {
        p.work_pending = true;
      }
    }
  } catch (...) {
    p.times.stage_ms.clear();
    p.failed(op);
    throw;
  }
  op.finish();
  p.ready = std::move(ready);
  p.committable = true;
  if (p.options.stage_timing) {
    auto times = p.times.stage_ms.cbegin();
    for (const auto &module : p.modules) {
      const auto count = static_cast<std::ptrdiff_t>(module.generated().launches.size());
      if (count)
        source_capture::stage_time(ProgramAccess::capture_id(module),
                                   std::accumulate(times, times + count, 0.0));
      times += count;
    }
  }
#endif
}

void ProgramExecutor::commit() noexcept {
  if (impl && impl->committable) {
    if (impl->has_swaps) {
      impl->parity ^= 1;
      for (auto id : impl->state_inputs) impl->uploaded_versions[id].reset();
    }
    impl->committable = false;
  }
}
}
