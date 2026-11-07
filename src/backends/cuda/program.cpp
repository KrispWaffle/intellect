#include "backends/cuda/program.hpp"
#include "backends/cuda/program_internal.hpp"
#include "backends/cuda/program_storage.hpp"
#include "cli/source_capture.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace cuda_detail {
namespace {
using program_detail::ValueId;
using Clock = std::chrono::steady_clock;
[[noreturn]] void reject(const std::string &what) {
  throw std::invalid_argument("cuda program: " + what);
}
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
// A skip-checked upload copies through its pinned snapshot above this size and
// straight from the caller at or below it. Direct pageable copies reproducibly
// won up to 64 KiB on a Windows driver (96 KiB lost) and up to 256 KiB on a
// Linux driver (from 1 MiB, losses or run-to-run disagreement).
#ifdef _WIN32
constexpr size_t direct_copy_bytes = 64 * 1024;
#else
constexpr size_t direct_copy_bytes = 256 * 1024;
#endif
}

struct ProgramExecutor::Impl {
  program_detail::ProgramPlan plan;
  CudaJitOptions options;
  CudaTimings times;
  CudaGraphInfo graph_info;
  std::array<std::vector<ValueId>, 2> mapping;
  std::vector<size_t> bytes;
  std::vector<bool> ready;
  std::vector<bool> readable;
  std::vector<size_t> upload_offsets;
  size_t upload_bytes = 0;
  std::vector<bool> uploaded;
  std::vector<ValueId> state_inputs;
  unsigned parity = 0;
  bool committable = false;
  bool usable = true;
  bool has_swaps = false;
  bool uploads_pending = false;
#if INTELLECT_ENABLE_CUDA
  std::shared_ptr<ContextState> state;
  std::vector<CudaJitKernel> modules;
  std::vector<DeviceAllocation> values;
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
  // Pinned snapshots of skip-checked inputs, allocated by the first such upload.
  void *upload_staging = nullptr;
  // Pageable: a batch download lands here so a failure modifies no destination.
  std::vector<char> download_staging;

  void abandon_staging() noexcept {
    // cuCtxDestroy reclaims cuMemAllocHost allocations as well as device
    // allocations. Do not free pages while DMA completion is uncertain, or
    // call any API on their addresses after their context has been destroyed.
    upload_staging = nullptr;
  }
  ~Impl() noexcept {
    if (!state) return;
    try {
      ContextOperation op(state, true);
      const auto drained = stream ? stream_sync(stream) : CUDA_SUCCESS;
      cleanup_result(drained, op.state());
      if (drained != CUDA_SUCCESS)
        for (auto &module : modules) ProgramAccess::abandon(module);
      for (auto &g : graph) if (g) {
        cleanup_result(cuGraphExecDestroy(g), op.state()); g = nullptr;
      }
      for (auto &v : values) {
        if (drained == CUDA_SUCCESS) v.clear(op); else v.abandon();
      }
      for (auto &slots : scratch) for (auto &s : slots) {
        if (drained == CUDA_SUCCESS) s.clear(op); else s.abandon();
      }
      if (upload_staging && drained == CUDA_SUCCESS)
        cleanup_result(cuMemFreeHost(upload_staging), op.state());
      upload_staging = nullptr;
      for (auto e : stage_events) cleanup_result(cuEventDestroy(e), op.state());
      if (start) cleanup_result(cuEventDestroy(start), op.state());
      if (stop) cleanup_result(cuEventDestroy(stop), op.state());
      if (stream) cleanup_result(cuStreamDestroy(stream), op.state());
    } catch (...) {
      for (auto &module : modules) ProgramAccess::abandon(module);
      for (auto &v : values) v.abandon();
      for (auto &slots : scratch) for (auto &s : slots) s.abandon();
      abandon_staging();
    }
    // Module owners destruct after this body, outside ContextOperation's lock.
  }

  void failed(ContextOperation &op) noexcept {
    committable = false;
    const auto drained = stream_sync(stream);
    cleanup_result(drained, op.state());
    if (drained != CUDA_SUCCESS) { usable = false; abandon_staging(); }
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
#ifdef INTELLECT_CUDA_TEST_HOOKS
    test::record_call(test::DriverCall::GraphCapture);
#endif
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
    if (output.size() != size / sizeof(float) || (size && !output.data()))
      reject("download size or storage is invalid");
    if (!ready[s]) throw std::logic_error("cuda program: value is uninitialized");
    if (!readable[id])
      throw std::logic_error("cuda program: intermediate storage was recycled; request it as a result");
    return s;
  }
};

ProgramExecutor::ProgramExecutor(program_detail::ProgramPlan plan, CudaJitOptions options,
    std::vector<std::pair<ValueId, ValueId>> swaps) : impl(std::make_unique<Impl>()) {
  if (source_capture::on_unsupported) source_capture::on_unsupported("CUDA Program execution");
  program_detail::validate_program(plan);
  if (options.device < 0) reject("device index must be nonnegative");
  if (options.context && options.context->device() != options.device)
    reject("context belongs to another device");
  if (!options.reuse_device_buffers) reject("persistent device buffers are required");
  if (options.tune.enabled) reject("program tuning is not supported");
  if (options.tune.budget.count() < 0 || options.tune.budget.count() > 5000)
    reject("tuning budget must be between 0 and 5000 milliseconds");
  if (options.graphs && options.stage_timing)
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
  p.plan = std::move(plan);
  p.options = std::move(options);
  for (const auto &value : p.plan.values) {
    const auto count = static_cast<size_t>(checked_numel(value.shape));
    if (count > std::numeric_limits<size_t>::max() / sizeof(float)) reject("value size overflows");
    p.bytes.push_back(count * sizeof(float));
  }
  const auto storage = plan_program_storage(p.plan, swaps);
  p.mapping[0] = storage.value_slots;
  p.mapping[1] = p.mapping[0];
  for (auto [before, after] : swaps)
    std::swap(p.mapping[1][before], p.mapping[1][after]);
  p.ready.resize(storage.slot_bytes.size(), false);
  p.readable = storage.readable;
  p.uploaded.resize(p.plan.values.size(), false);
  p.upload_offsets.resize(p.plan.values.size());
  for (ValueId id = 0; id < p.plan.values.size(); ++id) {
    if (!p.plan.values[id].input) continue;
    p.upload_offsets[id] = p.upload_bytes;
    if (p.bytes[id] > std::numeric_limits<size_t>::max() - p.upload_bytes)
      reject("upload staging size overflows");
    p.upload_bytes += p.bytes[id];
  }
#if INTELLECT_ENABLE_CUDA
  auto context = p.options.context ? *p.options.context : CudaContext::create(p.options.device);
  p.state = ProgramAccess::state(context);
  auto module_options = p.options;
  module_options.context = context;
  module_options.graphs = module_options.stage_timing = false;
  p.modules.reserve(p.plan.stages.size());
  for (const auto &stage : p.plan.stages) {
    p.modules.push_back(ProgramAccess::compile_stage(stage.kernel, module_options));
    p.times.nvrtc_ms += p.modules.back().timings().nvrtc_ms;
    p.times.module_load_ms += p.modules.back().timings().module_load_ms;
    p.launch_count += p.modules.back().generated().launches.size();
  }
  const auto allocation_start = Clock::now();
  ContextOperation op(p.state);
  check(cuStreamCreate(&p.stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate program", &op.state());
  check(cuEventCreate(&p.start, CU_EVENT_DEFAULT), "cuEventCreate program", &op.state());
  check(cuEventCreate(&p.stop, CU_EVENT_DEFAULT), "cuEventCreate program", &op.state());
  p.values.reserve(storage.slot_bytes.size());
  for (auto bytes : storage.slot_bytes) {
    p.values.emplace_back(p.state); p.values.back().allocate(op, bytes);
  }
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
          a.pointers[b.argument_index] = p.values[p.mapping[parity][stage.binding_values[b.argument_index]]].pointer();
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

void ProgramExecutor::upload(ValueId id, std::span<const float> input) {
  const program_detail::ProgramUpload entry{id, input};
  upload_inputs(std::span(&entry, 1));
}

void ProgramExecutor::upload_inputs(std::span<const program_detail::ProgramUpload> inputs,
                                  bool skip_unchanged) {
  auto &p = checked();
  p.committable = false;
  p.healthy();
  std::vector<bool> seen(p.plan.values.size(), false);
  // Reject the whole batch before touching storage or queuing DMA. In
  // particular, duplicate IDs must not overwrite staging still being read.
  for (const auto &[id, input] : inputs) {
    (void)p.slot(id);
    if (!p.plan.values[id].input) reject("upload requires an external input value");
    const size_t bytes = p.bytes[id];
    if (input.size() != bytes / sizeof(float) || (bytes && !input.data()))
      reject("upload size or storage is invalid");
    if (seen[id]) reject("upload batch contains a duplicate input");
    seen[id] = true;
  }
#if INTELLECT_ENABLE_CUDA
  const auto started = Clock::now();
  ContextOperation op(p.state);
  if (skip_unchanged && !p.upload_staging && p.upload_bytes) {
    void *staging = nullptr;
    check(cuMemAllocHost(&staging, p.upload_bytes), "cuMemAllocHost program inputs", &op.state());
    p.upload_staging = staging;
  }
  std::vector<program_detail::ProgramUpload> changed;
  changed.reserve(inputs.size());
  for (const auto &entry : inputs) {
    const auto id = entry.value;
    const size_t bytes = p.bytes[id];
    if (skip_unchanged && p.uploaded[id] && p.ready[p.slot(id)] &&
        (!bytes || std::memcmp(static_cast<const char *>(p.upload_staging) + p.upload_offsets[id],
                               entry.data.data(), bytes) == 0)) continue;
    changed.push_back(entry);
  }
  if (!changed.empty()) {
    // A failed copy or context pop leaves every selected snapshot invalid.
    for (const auto &[id, input] : changed) {
      p.uploaded[id] = false;
      p.ready[p.slot(id)] = false;
    }
    try {
      bool enqueued = false;
      for (const auto &[id, input] : changed) {
        const size_t bytes = p.bytes[id];
        if (!bytes) continue;
        // The driver stages a pageable async source before the call returns.
        const void *source = input.data();
        if (skip_unchanged) {
          auto *snapshot = static_cast<char *>(p.upload_staging) + p.upload_offsets[id];
          std::memcpy(snapshot, input.data(), bytes);
          if (bytes > direct_copy_bytes) source = snapshot;
        }
#ifdef INTELLECT_CUDA_TEST_HOOKS
        test::record_call(test::DriverCall::HtoD);
#endif
        check(cuMemcpyHtoDAsync(p.values[p.slot(id)].pointer(), source, bytes, p.stream),
              "cuMemcpyHtoDAsync program", &op.state());
        enqueued = true;
#ifdef INTELLECT_CUDA_TEST_HOOKS
        test::record_transfer(test::DriverCall::HtoD, bytes);
#endif
      }
      if (enqueued)
        check(stream_sync(p.stream), "cuStreamSynchronize program uploads", &op.state());
    } catch (...) { p.failed(op); throw; }
  }
  op.finish();
  for (const auto &[id, input] : changed) {
    p.ready[p.slot(id)] = true;
    p.uploaded[id] = skip_unchanged;
  }
  if (!p.uploads_pending) p.times.upload_ms = 0;
  if (!inputs.empty()) {
    p.uploads_pending = true;
    p.times.upload_ms += elapsed(started);
  }
#endif
}

void ProgramExecutor::download(ValueId id, std::span<float> output) const {
  auto &p = checked();
  p.healthy();
  const size_t slot = p.download_slot(id, output), bytes = p.bytes[id];
#if INTELLECT_ENABLE_CUDA
  try {
    ContextOperation op(p.state);
    const auto started = Clock::now();
    if (bytes) {
      try {
#ifdef INTELLECT_CUDA_TEST_HOOKS
        test::record_call(test::DriverCall::DtoH);
#endif
        check(cuMemcpyDtoHAsync(output.data(), p.values[slot].pointer(), bytes, p.stream),
              "cuMemcpyDtoHAsync program", &op.state());
#ifdef INTELLECT_CUDA_TEST_HOOKS
        test::record_transfer(test::DriverCall::DtoH, bytes);
#endif
        check(stream_sync(p.stream), "cuStreamSynchronize program download", &op.state());
      } catch (...) { p.failed(op); throw; }
    }
    op.finish();
    p.times.download_ms += elapsed(started);
  } catch (...) {
    // Context push/pop failures also disarm commit. Do not attempt another
    // stream operation here: a failed finish may have popped the context.
    p.committable = false;
    throw;
  }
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
    if (total) {
      try {
        for (size_t i = 0; i < outputs.size(); ++i) {
          const auto id = outputs[i].value;
          const size_t bytes = p.bytes[id];
          if (!bytes) continue;
#ifdef INTELLECT_CUDA_TEST_HOOKS
          test::record_call(test::DriverCall::DtoH);
#endif
          check(cuMemcpyDtoHAsync(p.download_staging.data() + offsets[i],
                                  p.values[p.slot(id)].pointer(), bytes, p.stream),
                "cuMemcpyDtoHAsync program", &op.state());
#ifdef INTELLECT_CUDA_TEST_HOOKS
          test::record_transfer(test::DriverCall::DtoH, bytes);
          if (test::fault(test::FaultPoint::ProgramDownload))
            check(CUDA_ERROR_INVALID_VALUE, "cuMemcpyDtoHAsync program injected", &op.state());
#endif
        }
        check(stream_sync(p.stream), "cuStreamSynchronize program download", &op.state());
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
  for (ValueId id = 0; id < p.plan.values.size(); ++id)
    if (!p.plan.values[id].input) p.ready[p.slot(id)] = false;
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
  ContextOperation op(p.state);
  try {
    if (p.options.graphs) p.capture(op);
    if (p.launch_count) {
      check(cuEventRecord(p.start, p.stream), "cuEventRecord program start", &op.state());
      if (p.options.graphs) {
#ifdef INTELLECT_CUDA_TEST_HOOKS
        if (test::fault(test::FaultPoint::Launch))
          check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuGraphLaunch program injected", &op.state());
        test::record_call(test::DriverCall::GraphLaunch);
#endif
        check(cuGraphLaunch(p.graph[p.parity], p.stream), "cuGraphLaunch program", &op.state());
        ++p.graph_info.replays;
      } else p.enqueue(op, false, p.options.stage_timing);
      if (!p.options.stage_timing)
        check(cuEventRecord(p.stop, p.stream), "cuEventRecord program stop", &op.state());
      execution_sync(op, p.stop);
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
    }
  } catch (...) {
    p.times.stage_ms.clear();
    p.failed(op);
    throw;
  }
  op.finish();
  p.ready = std::move(ready);
  p.committable = true;
#endif
}

void ProgramExecutor::commit() noexcept {
  if (impl && impl->committable) {
    if (impl->has_swaps) {
      impl->parity ^= 1;
      for (auto id : impl->state_inputs) impl->uploaded[id] = false;
    }
    impl->committable = false;
  }
}
}
