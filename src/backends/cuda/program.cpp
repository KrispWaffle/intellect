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
  std::vector<ValueId> external_inputs;
  std::array<std::vector<size_t>, 2> non_inplace_output_slots;
  std::array<std::vector<size_t>, 2> produced_slots;
  std::vector<ValueId> result_poison_ids;
  std::vector<std::uint32_t> seen_stamp;
  std::uint32_t stamp = 0;
  std::vector<const std::byte *> cached_captured_ptr;
  std::vector<program_detail::ProgramUpload> changed_scratch;
  std::vector<std::optional<std::uint64_t>> versions_scratch;
  std::vector<const Tensor *> dropped_scratch;
  std::vector<size_t> offsets_scratch;
  unsigned parity = 0;
  bool committable = false;
  bool usable = true;
  bool has_swaps = false;
  bool uploads_pending = false;
  bool work_pending = false;
  bool has_copies = false;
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
  std::optional<PinnedBuffer> upload_staging;
  std::optional<PinnedBuffer> download_staging;
  std::unique_ptr<char[]> fallback_download_staging;
  size_t fallback_download_capacity = 0;
  size_t upload_staging_used = 0;

  ~Impl() noexcept {
    if (!state) return;
    try {
      ContextOperation op(state, true);
      const auto drained = stream ? stream_sync(stream) : CUDA_SUCCESS;
      cleanup_result(drained, op.state());
      const bool was_async_owner = op.state().last_async_stream == stream;
      if (was_async_owner) op.state().last_async_stream = nullptr;
      if (drained != CUDA_SUCCESS && has_copies && was_async_owner)
        op.state().poisoned = true;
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
      const bool host_safe = drained == CUDA_SUCCESS && usable;
      if (upload_staging) { if (host_safe) upload_staging->clear(op); else upload_staging->abandon(); }
      if (download_staging) { if (host_safe) download_staging->clear(op); else download_staging->abandon(); }
      if (!host_safe) {
        fallback_download_staging.release();
        fallback_download_capacity = 0;
      }
      for (auto e : stage_events) cleanup_result(cuEventDestroy(e), op.state());
      if (start) cleanup_result(cuEventDestroy(start), op.state());
      if (stop) cleanup_result(cuEventDestroy(stop), op.state());
      if (stream) cleanup_result(cuStreamDestroy(stream), op.state());
    } catch (...) {
      if (state && state->last_async_stream == stream) {
        state->last_async_stream = nullptr;
        if (has_copies) state->poisoned = true;
      }
      for (auto &module : modules) ProgramAccess::abandon(module);
      module = nullptr;
      for (auto &v : values) v.abandon();
      abandon_copies();
      for (auto &slots : scratch) for (auto &s : slots) s.abandon();
      if (upload_staging) upload_staging->abandon();
      if (download_staging) download_staging->abandon();
      fallback_download_staging.release();
      fallback_download_capacity = 0;
    }
  }

  void abandon_copies() noexcept {
    for (auto &copy : copies)
      if (copy) copy->abandoned = true;
  }

  CUdeviceptr pointer(ValueId id, unsigned side) const {
    return copies[id] ? copies[id]->memory.pointer() : values[mapping[side][id]].pointer();
  }

  void wait_other_stream(ContextOperation &op) const {
    if (has_copies && op.state().last_async_stream && op.state().last_async_stream != stream) {
      check(stream_sync(op.state().last_async_stream), "cuStreamSynchronize shared copy", &op.state());
      op.state().last_async_stream = nullptr;
    }
  }

  void mark_stream_synced(ContextOperation &op) noexcept {
    work_pending = false;
    upload_staging_used = 0;
    if (op.state().last_async_stream == stream) op.state().last_async_stream = nullptr;
  }

  void ensure_timing_events(ContextOperation &op) {
    if (!start) check(cuEventCreate(&start, CU_EVENT_DEFAULT), "cuEventCreate program", &op.state());
    if (!stop) check(cuEventCreate(&stop, CU_EVENT_DEFAULT), "cuEventCreate program", &op.state());
  }

  void failed(ContextOperation &op) noexcept {
    committable = false;
    const auto drained = stream_sync(stream);
    cleanup_result(drained, op.state());
    mark_stream_synced(op);
    if (drained == CUDA_SUCCESS) return;
    usable = false;
    if (upload_staging) upload_staging->abandon();
    if (download_staging) download_staging->abandon();
    fallback_download_staging.release();
    fallback_download_capacity = 0;
    // Its undrained uploads may still write copies that other programs read.
    if (has_copies)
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

  void validate_uploads(std::span<const program_detail::ProgramUpload> inputs) {
    if (++stamp == 0) {
      std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
      stamp = 1;
    }
    for (const auto &[id, input] : inputs) {
      (void)slot(id);
      if (!plan.values[id].input) reject("upload requires an external input value");
      const size_t expected = bytes[id];
      if (input.size() != expected || (expected && !input.data()))
        reject("upload size or storage is invalid");
      if (seen_stamp[id] == stamp) reject("upload batch contains a duplicate input");
      seen_stamp[id] = stamp;
    }
  }

  size_t validate_downloads(std::span<const program_detail::ProgramDownload> outputs,
                            bool check_ready) {
    offsets_scratch.clear();
    offsets_scratch.reserve(outputs.size());
    size_t total = 0;
    for (const auto &[id, output] : outputs) {
      const size_t s = slot(id), size = bytes[id];
      if (const auto &input = plan.values[id].input; input && input->storage_type() != StorageType::F32)
        reject(std::string("downloads are float32, so a ") + storage_name(input->storage_type()) +
               " input needs a copy stage");
      if (output.size() != size / sizeof(float) || (size && !output.data()))
        reject("download size or storage is invalid");
      if (check_ready && !ready[s]) throw std::logic_error("cuda program: value is uninitialized");
      if (!readable[id])
        throw std::logic_error("cuda program: intermediate storage was recycled; request it as a result");
      offsets_scratch.push_back(total);
      if (size > std::numeric_limits<size_t>::max() - total)
        reject("download staging size overflows");
      total += size;
    }
    return total;
  }

  void prepare_run() {
    committable = false;
    if (!uploads_pending) times.upload_ms = 0;
    uploads_pending = false;
    times.allocation_ms = times.execution_ms = times.download_ms = 0;
    times.stage_ms.clear();
    // An in-place stage's output shares the slot of the state it updates, which stays ready.
    for (size_t s : non_inplace_output_slots[parity]) ready[s] = false;
    for (ValueId id : external_inputs)
      if (!ready[slot(id)])
        throw std::logic_error("cuda program: external input is uninitialized");
  }

#if INTELLECT_ENABLE_CUDA
  void upload_inputs_locked(ContextOperation &op,
                            std::span<const program_detail::ProgramUpload> inputs,
                            bool skip_unchanged) {
    const auto started = Clock::now();
    changed_scratch.clear();
    versions_scratch.clear();
    for (const auto &entry : inputs) {
      const auto id = entry.value;
      const Tensor &tensor = *plan.values[id].input;
      bool captured = false;
      if (const std::byte *cached = cached_captured_ptr[id];
          cached && cached == entry.data.data() && tensor.op == Op::ARRAY &&
          !tensor_detail::storage_released(tensor) &&
          tensor.shape == plan.values[id].shape) {
        captured = true;
      } else if (tensor.has_storage() && tensor.bytes().data() == entry.data.data()) {
        captured = true;
        if (bytes[id]) cached_captured_ptr[id] = entry.data.data();
      }
      const auto &copy = copies[id];
      const bool current = copy ? copy->uploaded_version == tensor.version
                                : ready[slot(id)] && uploaded_versions[id] == tensor.version;
      if (skip_unchanged && captured && current) {
        ready[slot(id)] = true;
        continue;
      }
      changed_scratch.push_back(entry);
      versions_scratch.push_back(skip_unchanged && captured ? std::optional(tensor.version) : std::nullopt);
    }
    if (!changed_scratch.empty()) {
      wait_other_stream(op);
      for (const auto &[id, input] : changed_scratch) {
        uploaded_versions[id].reset();
        if (copies[id]) copies[id]->uploaded_version.reset();
        ready[slot(id)] = false;
      }
      try {
        // Stage small uploads up to max_pinned_upload through reusable pinned host
        // memory so scalars and small batches stay async without caller-lifetime waits.
        // Larger tensors stream directly so the driver pipelines host copies with DMA.
        size_t pinned_needed = 0;
        for (const auto &[id, input] : changed_scratch) {
          const size_t size = bytes[id];
          if (!size || size > max_pinned_upload) continue;
          const size_t aligned = (size + 63u) & ~size_t(63);
          pinned_needed = aligned <= max_pinned_upload_buffer - pinned_needed
                              ? pinned_needed + aligned
                              : max_pinned_upload_buffer;
        }
        bool enqueued_pageable = false;
        dropped_scratch.clear();
        size_t dropped_bytes = 0;
        const auto sync = [&] {
          const bool was_pending = work_pending;
          check(stream_sync(stream), "cuStreamSynchronize program uploads", &op.state());
          mark_stream_synced(op);
          for (const Tensor *tensor : dropped_scratch) tensor_detail::drop_host_pages(*tensor);
          dropped_scratch.clear();
          dropped_bytes = 0;
          enqueued_pageable = false;
          if (was_pending && test::fault(test::FaultPoint::ExecutionSync))
            check(CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize program injected", &op.state());
        };
        for (const auto &[id, input] : changed_scratch) {
          const size_t size = bytes[id];
          if (!size) continue;
          if (size <= max_pinned_upload) {
            const size_t aligned = (size + 63u) & ~size_t(63);
            if (upload_staging_used + aligned > upload_staging->capacity()) {
              const size_t desired = std::min(
                  max_pinned_upload_buffer,
                  std::max(aligned, upload_staging_used + pinned_needed));
              if (upload_staging_used) sync();
              if (desired > upload_staging->capacity())
                upload_staging->ensure(op, desired, max_pinned_upload_buffer);
            }
            char *staged = upload_staging->data() + upload_staging_used;
            std::memcpy(staged, input.data(), size);
            test::record_call(test::DriverCall::HtoD);
            check(cuMemcpyHtoDAsync(pointer(id, parity), staged, size, stream),
                  "cuMemcpyHtoDAsync program", &op.state());
            test::record_transfer(test::DriverCall::HtoD, size);
            upload_staging_used += aligned;
            if (has_copies) op.state().last_async_stream = stream;
            if (const Tensor *tensor = plan.values[id].input.get(); tensor_detail::drops_host_pages(*tensor))
              tensor_detail::drop_host_pages(*tensor);
          } else {
            test::record_call(test::DriverCall::HtoD);
            check(cuMemcpyHtoDAsync(pointer(id, parity), input.data(), size, stream),
                  "cuMemcpyHtoDAsync program", &op.state());
            enqueued_pageable = true;
            test::record_transfer(test::DriverCall::HtoD, size);
            if (const Tensor *tensor = plan.values[id].input.get(); tensor_detail::drops_host_pages(*tensor)) {
              dropped_scratch.push_back(tensor);
              if ((dropped_bytes += size) >= (size_t(64) << 20)) sync();
            }
          }
        }
        if (enqueued_pageable) sync();
      } catch (...) { failed(op); throw; }
    }
    for (size_t i = 0; i < changed_scratch.size(); ++i) {
      const auto id = changed_scratch[i].value;
      ready[slot(id)] = true;
      (copies[id] ? copies[id]->uploaded_version : uploaded_versions[id]) = versions_scratch[i];
    }
    if (!uploads_pending) times.upload_ms = 0;
    if (!inputs.empty()) {
      uploads_pending = true;
      times.upload_ms += elapsed(started);
    }
  }

  void run_locked(ContextOperation &op) {
    const bool use_graphs = use_cuda_graphs(options, launch_count);
    const bool measure_timing =
        options.timing || options.stage_timing || viz::enabled() ||
        source_capture::on_profile != nullptr;
    try {
      wait_other_stream(op);
      if (use_graphs) capture(op);
      for (ValueId id : result_poison_ids)
        poison_output_if_testing(op.state(), values[slot(id)].pointer(), bytes[id], stream);
      if (launch_count) {
        if (measure_timing) {
          ensure_timing_events(op);
          check(cuEventRecord(start, stream), "cuEventRecord program start", &op.state());
        }
        if (use_graphs) {
          if (test::fault(test::FaultPoint::Launch))
            check(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES, "cuGraphLaunch program injected", &op.state());
          test::record_call(test::DriverCall::GraphLaunch);
          check(cuGraphLaunch(graph[parity], stream), "cuGraphLaunch program", &op.state());
          ++graph_info.replays;
        } else enqueue(op, false, options.stage_timing);
        if (measure_timing) {
          if (!options.stage_timing)
            check(cuEventRecord(stop, stream), "cuEventRecord program stop", &op.state());
          execution_sync(op, stop);
          mark_stream_synced(op);
          float ms;
          check(cuEventElapsedTime(&ms, start, stop), "cuEventElapsedTime program", &op.state());
          times.execution_ms = ms;
          if (options.stage_timing) {
            CUevent previous = start;
            for (auto event : launch_ends) {
              check(cuEventElapsedTime(&ms, previous, event), "cuEventElapsedTime program stage", &op.state());
              times.stage_ms.push_back(ms);
              previous = event;
            }
          }
        } else {
          work_pending = true;
          if (has_copies) op.state().last_async_stream = stream;
        }
      }
    } catch (...) {
      times.stage_ms.clear();
      failed(op);
      throw;
    }
    for (size_t s : produced_slots[parity]) ready[s] = true;
    committable = true;
  }

  void report_stage_timings() const {
    if (!options.stage_timing) return;
    auto stage_times = times.stage_ms.cbegin();
    for (const auto &module : modules) {
      const auto count = static_cast<std::ptrdiff_t>(module.generated().launches.size());
      if (count)
        source_capture::stage_time(ProgramAccess::capture_id(module),
                                   std::accumulate(stage_times, stage_times + count, 0.0));
      stage_times += count;
    }
  }

  struct StagedDownload {
    char *staging = nullptr;
    Clock::time_point started;
  };

  StagedDownload download_locked(ContextOperation &op,
                                 std::span<const program_detail::ProgramDownload> outputs,
                                 size_t total) {
    StagedDownload result;
    result.started = Clock::now();
    // Small readbacks sync first and use synchronous cuMemcpyDtoH to avoid the
    // compute-to-copy-engine semaphore wait on queued async DtoH transfers.
    if (total && total <= min_pinned_download) {
      if (total > fallback_download_capacity) {
        fallback_download_staging = std::make_unique_for_overwrite<char[]>(total);
        fallback_download_capacity = total;
      }
      result.staging = fallback_download_staging.get();
      try {
        wait_other_stream(op);
        if (work_pending || upload_staging_used) {
          const bool was_pending = work_pending;
          check(stream_sync(stream), "cuStreamSynchronize program download", &op.state());
          mark_stream_synced(op);
          if (was_pending && test::fault(test::FaultPoint::ExecutionSync))
            check(CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize program injected", &op.state());
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
          const auto id = outputs[i].value;
          const size_t size = bytes[id];
          if (!size) continue;
          test::record_call(test::DriverCall::DtoH);
          check(cuMemcpyDtoH(result.staging + offsets_scratch[i], pointer(id, parity), size),
                "cuMemcpyDtoH program", &op.state());
          test::record_transfer(test::DriverCall::DtoH, size);
          if (test::fault(test::FaultPoint::ProgramDownload))
            check(CUDA_ERROR_INVALID_VALUE, "cuMemcpyDtoH program injected", &op.state());
        }
      } catch (...) {
        failed(op);
        throw;
      }
      return result;
    }
    if (total) {
      if (total <= max_pinned_download) {
        download_staging->ensure(op, total, max_pinned_download);
        result.staging = download_staging->data();
      } else {
        if (total > fallback_download_capacity) {
          fallback_download_staging = std::make_unique_for_overwrite<char[]>(total);
          fallback_download_capacity = total;
        }
        result.staging = fallback_download_staging.get();
      }
    }
    if (total || work_pending) {
      try {
        if (total) {
          wait_other_stream(op);
          for (size_t i = 0; i < outputs.size(); ++i) {
            const auto id = outputs[i].value;
            const size_t size = bytes[id];
            if (!size) continue;
            test::record_call(test::DriverCall::DtoH);
            check(cuMemcpyDtoHAsync(result.staging + offsets_scratch[i],
                                    pointer(id, parity), size, stream),
                  "cuMemcpyDtoHAsync program", &op.state());
            test::record_transfer(test::DriverCall::DtoH, size);
            if (test::fault(test::FaultPoint::ProgramDownload))
              check(CUDA_ERROR_INVALID_VALUE, "cuMemcpyDtoHAsync program injected", &op.state());
          }
        }
        const bool was_pending = work_pending;
        check(stream_sync(stream), "cuStreamSynchronize program download", &op.state());
        mark_stream_synced(op);
        if (was_pending && test::fault(test::FaultPoint::ExecutionSync))
          check(CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize program injected", &op.state());
      } catch (...) {
        failed(op);
        throw;
      }
    }
    return result;
  }

  void finish_download(const StagedDownload &staged,
                       std::span<const program_detail::ProgramDownload> outputs) {
    for (size_t i = 0; i < outputs.size(); ++i)
      if (const size_t size = bytes[outputs[i].value])
        std::memcpy(outputs[i].data.data(), staged.staging + offsets_scratch[i], size);
    times.download_ms += elapsed(staged.started);
  }
#endif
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
  p.seen_stamp.resize(p.plan.values.size(), 0);
  p.cached_captured_ptr.resize(p.plan.values.size(), nullptr);
  for (ValueId id = 0; id < p.plan.values.size(); ++id)
    if (p.plan.values[id].input) p.external_inputs.push_back(id);
  for (ValueId id : p.plan.results)
    if (!p.plan.values[id].input) p.result_poison_ids.push_back(id);
  for (unsigned side = 0; side != 2; ++side) {
    for (const auto &stage : p.plan.stages) {
      const size_t out_slot = p.mapping[side][program_detail::stage_output(stage)];
      p.produced_slots[side].push_back(out_slot);
      if (stage.updates == program_detail::no_value)
        p.non_inplace_output_slots[side].push_back(out_slot);
    }
    for (auto *slots : {&p.produced_slots[side], &p.non_inplace_output_slots[side]}) {
      std::sort(slots->begin(), slots->end());
      slots->erase(std::unique(slots->begin(), slots->end()), slots->end());
    }
  }
#if INTELLECT_ENABLE_CUDA
  auto context = captured ? captured->context
                          : p.options.context ? *p.options.context : CudaContext::create(p.options.device);
  p.state = ProgramAccess::state(context);
  p.upload_staging.emplace(p.state);
  p.download_staging.emplace(p.state);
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
  if (p.options.timing || p.options.stage_timing) {
    p.ensure_timing_events(op);
  }
  std::vector<bool> borrowed(storage.slot_bytes.size(), false);
  for (ValueId id : captured_values) borrowed[p.mapping[0][id]] = true;
  p.values.reserve(storage.slot_bytes.size());
  for (size_t slot = 0; slot < storage.slot_bytes.size(); ++slot) {
    p.values.emplace_back(p.state);
    if (!borrowed[slot]) p.values.back().allocate(op, storage.slot_bytes[slot]);
  }
  p.copies.resize(p.plan.values.size());
  p.has_copies = !captured_values.empty();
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
  p.validate_uploads(inputs);
#if INTELLECT_ENABLE_CUDA
  ContextOperation op(p.state);
  p.upload_inputs_locked(op, inputs, skip_unchanged);
  op.finish();
#else
  (void)skip_unchanged;
#endif
}

void ProgramExecutor::download(std::span<const program_detail::ProgramDownload> outputs) const {
  auto &p = checked();
  p.healthy();
  const size_t total = p.validate_downloads(outputs, true);
#if INTELLECT_ENABLE_CUDA
  try {
    ContextOperation op(p.state);
    auto staged = p.download_locked(op, outputs, total);
    op.finish();
    p.finish_download(staged, outputs);
  } catch (...) {
    p.committable = false;
    throw;
  }
#else
  (void)total;
#endif
}

void ProgramExecutor::run() {
  auto &p = checked();
  p.healthy();
  p.prepare_run();
#if INTELLECT_ENABLE_CUDA
  ContextOperation op(p.state);
  p.run_locked(op);
  op.finish();
  p.report_stage_timings();
#endif
}

void ProgramExecutor::execute(std::span<const program_detail::ProgramUpload> forced_uploads,
                              std::span<const program_detail::ProgramUpload> cached_uploads,
                              std::span<const program_detail::ProgramDownload> outputs) {
  auto &p = checked();
  p.committable = false;
  p.healthy();
  if (!forced_uploads.empty()) p.validate_uploads(forced_uploads);
  p.validate_uploads(cached_uploads);
  const size_t total = p.validate_downloads(outputs, false);
#if INTELLECT_ENABLE_CUDA
  ContextOperation op(p.state);
  if (!forced_uploads.empty()) p.upload_inputs_locked(op, forced_uploads, false);
  p.upload_inputs_locked(op, cached_uploads, true);
  p.prepare_run();
  p.run_locked(op);
  Impl::StagedDownload staged;
  try {
    for (const auto &[id, output] : outputs)
      if (!p.ready[p.slot(id)]) throw std::logic_error("cuda program: value is uninitialized");
    staged = p.download_locked(op, outputs, total);
  } catch (...) {
    p.committable = false;
    throw;
  }
  op.finish();
  p.report_stage_timings();
  p.finish_download(staged, outputs);
#else
  (void)total;
#endif
}

void ProgramExecutor::sync() const {
  auto &p = checked();
  p.healthy();
#if INTELLECT_ENABLE_CUDA
  ContextOperation op(p.state);
  try {
    const bool was_pending = p.work_pending;
    check(stream_sync(p.stream), "cuStreamSynchronize program", &op.state());
    p.mark_stream_synced(op);
    if (was_pending && test::fault(test::FaultPoint::ExecutionSync))
      check(CUDA_ERROR_LAUNCH_FAILED, "cuStreamSynchronize program injected", &op.state());
  } catch (...) { p.failed(op); throw; }
  op.finish();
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
