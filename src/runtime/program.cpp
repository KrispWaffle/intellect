#include "runtime/program.hpp"
#include "backends/cuda/program.hpp"
#include "backends/nerve/program.hpp"
#include "backends/webgpu/program.hpp"
#include "runtime/jit_internal.hpp"
#include "runtime/program_storage.hpp"
#include "runtime/capture_hooks.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

namespace program_detail {
namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("program: " + message);
}

struct NativeProgram {
  const ProgramPlan &plan;
  ProgramStoragePlan storage_plan;
  std::vector<std::vector<float>> slots;
  std::vector<bool> initialized;
  std::unique_ptr<jit_detail::ProgramModule> module;
  std::vector<std::vector<float *>> arguments;
  std::vector<std::vector<std::vector<float>>> scratch;
  std::vector<std::pair<ValueId, ValueId>> swaps;
  bool ready = false;
  bool borrowed;
  std::vector<float *> borrowed_data;
  std::vector<bool> owned;

  NativeProgram(const ProgramPlan &plan, const CompileOptions &options,
                std::vector<std::pair<ValueId, ValueId>> swaps, InputStorage inputs,
                std::span<const ValueId> owned_inputs, std::uint64_t viz_id)
      : plan(plan), initialized(plan.values.size(), false), swaps(std::move(swaps)),
        borrowed(inputs == InputStorage::Borrowed), borrowed_data(plan.values.size(), nullptr),
        owned(plan.values.size(), false) {
    for (ValueId id : owned_inputs) {
      if (id >= plan.values.size() || !plan.values[id].input)
        reject("owned inputs must be external input values");
      owned[id] = true;
    }
    std::unordered_set<ValueId> used;
    for (auto [current, next] : this->swaps) {
      if (current >= plan.values.size() || next >= plan.values.size() ||
          current == next || !plan.values[current].input || plan.values[next].input ||
          plan.values[current].shape != plan.values[next].shape ||
          !used.insert(current).second || !used.insert(next).second)
        reject("state swaps require distinct, same-shape input/output pairs");
      owned[current] = true;
    }
    storage_plan = plan_program_storage(plan, this->swaps);
    slots.resize(storage_plan.slot_bytes.size());
    std::vector<const GeneratedKernel *> kernels;
    kernels.reserve(plan.stages.size());
    arguments.resize(plan.stages.size());
    scratch.resize(plan.stages.size());
    for (size_t i = 0; i < plan.stages.size(); ++i) {
      const auto &kernel = plan.stages[i].kernel;
      kernels.push_back(&kernel);
      arguments[i].resize(kernel.bindings.size());
      scratch[i].resize(kernel.bindings.size());
      for (const auto &binding : kernel.bindings)
        if (binding.role == BufferRole::Scratch) {
          auto &buffer = scratch[i][binding.argument_index];
          buffer.resize(binding.numel);
          arguments[i][binding.argument_index] = buffer.empty() ? nullptr : buffer.data();
        }
    }
    viz::Span span("compile", viz_id, "CPU");
    module = std::make_unique<jit_detail::ProgramModule>(kernels, options.native);
  }

  size_t numel(ValueId id) const {
    return static_cast<size_t>(checked_numel(plan.values[id].shape));
  }
  bool borrows(ValueId id) const {
    return borrowed && plan.values[id].input && !owned[id];
  }
  void validate_upload(ValueId id, std::span<const std::byte> data) const {
    if (id >= plan.values.size() || !plan.values[id].input)
      reject("upload requires an external input value");
    if (data.size() != value_bytes(plan.values[id]) || (!data.empty() && !data.data()))
      reject("upload size differs from value shape");
  }
  void upload(ValueId id, std::span<const std::byte> data) {
    ready = false;
    validate_upload(id, data);
    if (!data.empty())
      std::memcpy(storage(id), data.data(), data.size());
    initialized[id] = true;
  }
  void validate_download(ValueId id, std::span<float> data) const {
    if (id < plan.values.size() && borrows(id))
      reject("borrowed inputs cannot be downloaded");
    if (id < plan.values.size() && plan.values[id].input &&
        plan.values[id].input->storage_type() != StorageType::F32)
      reject(std::string("downloads are float32, so a ") + storage_name(plan.values[id].input->storage_type()) +
             " input needs a copy stage");
    if (id >= plan.values.size() || data.size() != numel(id) ||
        (!data.empty() && !data.data()))
      reject("download size differs from value shape");
    if (!initialized[id])
      throw std::logic_error("program: cannot download an uninitialized value");
    if (!storage_plan.readable[id])
      throw std::logic_error("program: intermediate storage was recycled; request it as a result");
  }
  void download(ValueId id, std::span<float> data) const {
    validate_download(id, data);
    const auto &slot = slots[storage_plan.value_slots[id]];
    std::copy_n(slot.begin(), data.size(), data.begin());
  }
  float *storage(ValueId id) {
    if (borrowed_data[id] || borrows(id))
      return borrowed_data[id];
    const size_t index = storage_plan.value_slots[id];
    auto &slot = slots[index];
    if (slot.empty())
      slot.resize((storage_plan.slot_bytes[index] + sizeof(float) - 1) / sizeof(float));
    return slot.empty() ? nullptr : slot.data();
  }
  void run(std::span<const ProgramUpload> inputs, std::span<const ProgramDownload> results) {
    ready = false;
    if (!borrowed)
      reject("only a program with borrowed inputs runs on caller spans");
    for (ValueId id = 0; id < plan.values.size(); ++id)
      if (borrows(id)) initialized[id] = false;
    for (const auto &input : inputs) {
      validate_upload(input.value, input.data);
      if (!borrows(input.value)) reject("state inputs are uploaded, not passed to run");
      if (initialized[input.value]) reject("run inputs contain a duplicate input");
      borrowed_data[input.value] = reinterpret_cast<float *>(const_cast<std::byte *>(input.data.data()));
      initialized[input.value] = true;
    }
    for (size_t i = 0; i < results.size(); ++i) {
      const auto [id, data] = results[i];
      if (id >= plan.values.size() || plan.values[id].input)
        reject("run results must be produced values");
      for (auto [current, next] : swaps)
        if (next == id) reject("a swapped state value stays in the program");
      if (data.size() != numel(id) || (!data.empty() && !data.data()))
        reject("result size differs from value shape");
      for (size_t j = 0; j < i; ++j)
        if (results[j].value == id) reject("run results contain a duplicate value");
    }
    for (const auto &[id, data] : results)
      borrowed_data[id] = data.data();
    try {
      execute();
    } catch (...) {
      unbind(results);
      throw;
    }
    unbind(results);
  }
  void unbind(std::span<const ProgramDownload> results) noexcept {
    for (const auto &result : results) {
      borrowed_data[result.value] = nullptr;
      initialized[result.value] = false;
    }
  }
  void run() {
    if (borrowed)
      reject("a program with borrowed inputs runs on caller spans");
    execute();
  }
  void execute() {
    ready = false;
    for (ValueId id = 0; id < plan.values.size(); ++id) {
      if (plan.values[id].input && !initialized[id])
        throw std::logic_error("program: input was not uploaded");
      if (!plan.values[id].input)
        initialized[id] = false;
    }
    try {
      for (size_t index = 0; index < plan.stages.size(); ++index) {
        const auto &stage = plan.stages[index];
        ValueId output = no_value;
        for (const auto &binding : stage.kernel.bindings) {
          const auto id = stage.binding_values[binding.argument_index];
          if (binding.role == BufferRole::Input) {
            if (!initialized[id])
              throw std::logic_error("program: stage reads an uninitialized value");
          } else if (binding.role == BufferRole::Output) {
            output = id;
          }
          if (binding.role != BufferRole::Scratch)
            arguments[index][binding.argument_index] = storage(id);
        }
        {
          viz::Span span("run", stage.kernel.viz_id, "CPU");
          module->run(index, arguments[index].data());
        }
        if (viz::checking() && output != no_value && storage(output))
          viz::check_output(stage.kernel.viz_id,
                            {storage(output), numel(output)});
        initialized[output] = true;
      }
      ready = true;
    } catch (...) {
      for (ValueId id = 0; id < plan.values.size(); ++id)
        if (!plan.values[id].input)
          initialized[id] = false;
      throw;
    }
  }
  void commit() noexcept {
    if (!ready)
      return;
    for (auto [current, next] : swaps) {
      slots[storage_plan.value_slots[current]].swap(slots[storage_plan.value_slots[next]]);
      const bool was_current = initialized[current];
      initialized[current] = initialized[next];
      initialized[next] = was_current;
    }
    ready = false;
  }
};
}

GenerateOptions generate_options(const CompileOptions &options) {
  const Device device = options.device.value_or(Device::cpu());
  const Backend backend = options.backend.value_or(default_backend(device));
  if (backend != default_backend(device) && !(device.kind() == Device::Kind::CPU && backend == Backend::LLVM))
    reject("shared programs support C and LLVM on the CPU, CUDA, Nerve and WebGPU only");
  if (device.kind() != Device::Kind::CUDA) {
    const CudaExecutionOptions defaults;
    const auto &cuda = options.cuda;
    if (cuda.context || cuda.reuse_device_buffers != defaults.reuse_device_buffers ||
        cuda.reuse_scratch != defaults.reuse_scratch || cuda.graphs != defaults.graphs ||
        cuda.timing != defaults.timing || cuda.stage_timing != defaults.stage_timing ||
        !cuda.compile_cache_directory.empty() || cuda.compile_timeout)
      reject("CUDA options require a CUDA device");
  }
  if (device.kind() != Device::Kind::CPU) {
    const JitOptions defaults;
    const auto &native = options.native;
    if (native.compiler != defaults.compiler || native.work_root != defaults.work_root ||
        native.compile_timeout != defaults.compile_timeout ||
        native.compile_memory_limit != defaults.compile_memory_limit ||
        native.keep_artifacts != defaults.keep_artifacts ||
        native.compile_cache_directory != defaults.compile_cache_directory ||
        native.shared_library != defaults.shared_library)
      reject("native options require the CPU device");
  }
  if (device.kind() != Device::Kind::Nerve && !options.nerve.compile_cache_directory.empty())
    reject("options.nerve.compile_cache_directory requires a Nerve device");
  if (device.kind() != Device::Kind::Nerve && options.nerve.stage_timing)
    reject("options.nerve.stage_timing requires a Nerve device");
  if (options.nerve.context && (device.kind() != Device::Kind::Nerve ||
                                options.nerve.context->device() != device.ordinal()))
    reject("Nerve context belongs to another device");
  if (device.kind() == Device::Kind::CUDA) {
    if (options.cuda.context && options.cuda.context->device() != device.ordinal())
      reject("CUDA context belongs to another device");
    if (!options.cuda.reuse_device_buffers)
      reject("shared programs require persistent CUDA buffers");
    if (options.cuda.graphs == true && options.cuda.stage_timing)
      reject("CUDA stage timing cannot be combined with graphs");
  }
  const auto graph = options.graph.value_or(GraphCompileOptions{});
  if (graph.schedule != ScheduleMode::Baseline &&
      graph.schedule != ScheduleMode::Default)
    reject("unsupported schedule");
  return {backend, graph.kernel_name, graph.optimize, graph.x86_abi, graph.schedule};
}

struct ProgramExecutor::Impl {
  ProgramPlan plan;
  std::unique_ptr<NativeProgram> native;
  std::unique_ptr<cuda_detail::ProgramExecutor> cuda;
  std::unique_ptr<webgpu_detail::ProgramExecutor> webgpu;
  std::unique_ptr<nerve_detail::ProgramExecutor> nerve;
  std::uint64_t first_id = 0, last_id = 0;
  std::uint64_t viz_id = 0;
  std::string lane;
};
ProgramExecutor::ProgramExecutor(ProgramPlan plan, const CompileOptions &options,
                               std::vector<std::pair<ValueId, ValueId>> swaps, InputStorage inputs,
                               std::span<const ValueId> owned_inputs,
                               std::shared_ptr<cuda_detail::CapturedCopies> captured,
                               std::span<const ValueId> captured_values)
    : impl(std::make_unique<Impl>()) {
  const auto generated = generate_options(options);
  for (const auto &stage : plan.stages)
    if (stage.kernel.backend != generated.backend)
      reject("stage backend differs from selected device");
  const bool native = generated.backend == genType::C || generated.backend == genType::LLVM;
  if (inputs == InputStorage::Borrowed && !native)
    reject("borrowed inputs require the CPU");
  if (inputs != InputStorage::Borrowed && !owned_inputs.empty())
    reject("owned inputs require borrowed inputs");
  if ((captured || !captured_values.empty()) &&
      options.device.value_or(Device::cpu()).kind() != Device::Kind::CUDA)
    reject("captured copies require a CUDA device");
  impl->plan = std::move(plan);
  impl->viz_id = viz::program(impl->plan, generated);
  const auto before = source_capture::last_id;
  if (native) {
    validate_program(impl->plan);
    impl->native = std::make_unique<NativeProgram>(impl->plan, options, std::move(swaps),
                                                   inputs, owned_inputs, impl->viz_id);
  } else if (generated.backend == genType::WGSL) {
    const int adapter = options.device.value_or(Device::cpu()).ordinal();
    impl->lane = "WebGPU adapter " + std::to_string(adapter);
    viz::Span span("compile", impl->viz_id, impl->lane);
    impl->webgpu = std::make_unique<webgpu_detail::ProgramExecutor>(impl->plan, adapter, std::move(swaps));
  } else if (const Device device = options.device.value_or(Device::cpu()); device.kind() == Device::Kind::Nerve) {
    impl->lane = "Nerve device " + std::to_string(device.ordinal());
    viz::Span span("compile", impl->viz_id, impl->lane);
    impl->nerve = std::make_unique<nerve_detail::ProgramExecutor>(
        impl->plan,
        NerveOptions{device.ordinal(), options.nerve.context, options.nerve.compile_cache_directory, options.nerve.stage_timing},
        std::move(swaps));
  } else {
    CudaJitOptions cuda;
    cuda.device = options.device.value_or(Device::cpu()).ordinal();
    cuda.context = options.cuda.context;
    cuda.reuse_device_buffers = options.cuda.reuse_device_buffers;
    cuda.graphs = options.cuda.graphs;
    cuda.timing = options.cuda.timing;
    cuda.stage_timing = options.cuda.stage_timing;
    cuda.compile_cache_directory = options.cuda.compile_cache_directory;
    cuda.compile_timeout = options.cuda.compile_timeout;
    impl->lane = "CUDA device " + std::to_string(cuda.device);
    viz::Span span("compile", impl->viz_id, impl->lane);
    impl->cuda = std::make_unique<cuda_detail::ProgramExecutor>(
        impl->plan, cuda, std::move(swaps), std::move(captured), captured_values);
  }
  impl->first_id = before + 1;
  impl->last_id = source_capture::last_id;
}
ProgramExecutor::~ProgramExecutor() noexcept = default;
ProgramExecutor::ProgramExecutor(ProgramExecutor &&) noexcept = default;
ProgramExecutor &ProgramExecutor::operator=(ProgramExecutor &&) noexcept = default;
ProgramExecutor::Impl &ProgramExecutor::checked() {
  if (!impl)
    throw std::logic_error("program: executor was moved from");
  return *impl;
}
const ProgramExecutor::Impl &ProgramExecutor::checked() const {
  if (!impl)
    throw std::logic_error("program: executor was moved from");
  return *impl;
}
const ProgramPlan &ProgramExecutor::plan() const { return checked().plan; }
void ProgramExecutor::upload_inputs(std::span<const ProgramUpload> inputs, bool skip_unchanged) {
  auto &self = checked();
  if (self.native) {
    self.native->ready = false;
    std::vector<bool> seen(self.plan.values.size(), false);
    for (const auto &input : inputs) {
      self.native->validate_upload(input.value, input.data);
      if (self.native->borrows(input.value)) reject("borrowed inputs are passed to run, not uploaded");
      if (seen[input.value]) reject("upload batch contains a duplicate input");
      seen[input.value] = true;
    }
    for (const auto &input : inputs)
      self.native->upload(input.value, input.data);
  } else if (self.webgpu) self.webgpu->upload_inputs(inputs, skip_unchanged);
  else if (self.nerve) self.nerve->upload_inputs(inputs, skip_unchanged);
  else self.cuda->upload_inputs(inputs, skip_unchanged);
}
void ProgramExecutor::download(std::span<const ProgramDownload> outputs) const {
  const auto &self = checked();
  if (self.webgpu) return self.webgpu->download(outputs);
  if (self.nerve) return self.nerve->download(outputs);
  if (!self.native) return self.cuda->download(outputs);
  for (const auto &[id, data] : outputs) self.native->validate_download(id, data);
  for (const auto &[id, data] : outputs) self.native->download(id, data);
}
void ProgramExecutor::run() {
  auto &self = checked();
  source_capture::Profile profile(source_capture::Kind::Program, self.first_id, self.last_id);
  if (self.native) return self.native->run();
  viz::Span span("run", self.viz_id, self.lane);
  if (self.webgpu) return self.webgpu->run();
  if (self.nerve) return self.nerve->run();
  self.cuda->run();
  if (span.active()) span.detail("execution", self.cuda->timings().execution_ms);
}
void ProgramExecutor::execute(std::span<const ProgramUpload> forced_uploads,
                              std::span<const ProgramUpload> cached_uploads,
                              std::span<const ProgramDownload> outputs) {
  auto &self = checked();
  if (self.cuda && !source_capture::on_profile && !viz::enabled()) {
    self.cuda->execute(forced_uploads, cached_uploads, outputs);
    return;
  }
  if (!forced_uploads.empty()) upload_inputs(forced_uploads, false);
  upload_inputs(cached_uploads, true);
  run();
  download(outputs);
}
void ProgramExecutor::sync() const {
  const auto &self = checked();
  if (self.cuda) self.cuda->sync();
}
void ProgramExecutor::run(std::span<const ProgramUpload> inputs,
                          std::span<const ProgramDownload> results) {
  auto &self = checked();
  if (!self.native || !self.native->borrowed)
    reject("only a program with borrowed inputs writes results to caller spans");
  source_capture::Profile profile(source_capture::Kind::Program, self.first_id, self.last_id);
  self.native->run(inputs, results);
}
void ProgramExecutor::commit() noexcept {
  if (!impl) return;
  if (impl->native) impl->native->commit();
  else if (impl->webgpu) impl->webgpu->commit();
  else if (impl->nerve) impl->nerve->commit();
  else impl->cuda->commit();
}
const CudaTimings &ProgramExecutor::cuda_timings() const {
  const auto &self = checked();
  if (!self.cuda) throw std::logic_error("program: only a CUDA program has CUDA timings");
  return self.cuda->timings();
}
const CudaGraphInfo &ProgramExecutor::cuda_graphs() const {
  const auto &self = checked();
  if (!self.cuda) throw std::logic_error("program: only a CUDA program has CUDA graphs");
  return self.cuda->graphs();
}
const NerveTimings &ProgramExecutor::nerve_timings() const {
  const auto &self = checked();
  if (!self.nerve) throw std::logic_error("program: only a Nerve program has Nerve timings");
  return self.nerve->timings();
}
}
