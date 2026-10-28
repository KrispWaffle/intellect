#include "program.hpp"
#include "backends/cuda/program.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace program_detail {
namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("program: " + message);
}

struct NativeProgram {
  const ProgramPlan &plan;
  std::vector<std::vector<float>> values;
  std::vector<bool> initialized;
  std::vector<Kernel> kernels;
  std::vector<std::pair<ValueId, ValueId>> swaps;
  bool ready = false;

  NativeProgram(const ProgramPlan &plan, const CompileOptions &options,
                std::vector<std::pair<ValueId, ValueId>> swaps)
      : plan(plan), initialized(plan.values.size(), false), swaps(std::move(swaps)) {
    std::unordered_set<ValueId> used;
    for (auto [current, next] : this->swaps) {
      if (current >= plan.values.size() || next >= plan.values.size() ||
          current == next || !plan.values[current].input || plan.values[next].input ||
          plan.values[current].shape != plan.values[next].shape ||
          !used.insert(current).second || !used.insert(next).second)
        reject("state swaps require distinct, same-shape input/output pairs");
    }
    for (const auto &value : plan.values)
      values.emplace_back(static_cast<size_t>(checked_numel(value.shape)));
    auto compiled_options = options;
    compiled_options.graph.reset();
    for (const auto &stage : plan.stages)
      kernels.push_back(Kernel::compile(stage.kernel, compiled_options));
  }

  void upload(ValueId id, std::span<const float> data) {
    ready = false;
    if (id >= values.size() || !plan.values[id].input)
      reject("upload requires an external input value");
    if (data.size() != values[id].size() || (!data.empty() && !data.data()))
      reject("upload size differs from value shape");
    std::copy(data.begin(), data.end(), values[id].begin());
    initialized[id] = true;
  }
  void download(ValueId id, std::span<float> data) const {
    if (id >= values.size() || data.size() != values[id].size() ||
        (!data.empty() && !data.data()))
      reject("download size differs from value shape");
    if (!initialized[id])
      throw std::logic_error("program: cannot download an uninitialized value");
    std::copy(values[id].begin(), values[id].end(), data.begin());
  }
  void run() {
    ready = false;
    for (ValueId id = 0; id < values.size(); ++id) {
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
            kernels[index].bind_input(binding.argument_index,
                                     std::span<const float>(values[id]));
          } else if (binding.role == BufferRole::Output) {
            output = id;
          }
        }
        kernels[index].run_into(values[output]);
        initialized[output] = true;
      }
      ready = true;
    } catch (...) {
      for (ValueId id = 0; id < values.size(); ++id)
        if (!plan.values[id].input)
          initialized[id] = false;
      throw;
    }
  }
  void commit() noexcept {
    if (!ready)
      return;
    for (auto [current, next] : swaps) {
      values[current].swap(values[next]);
      const bool was_current = initialized[current];
      initialized[current] = initialized[next];
      initialized[next] = was_current;
    }
    ready = false;
  }
};
} // namespace

GenerateOptions generate_options(const CompileOptions &options) {
  const Device device = options.device.value_or(Device::cpu());
  const Backend backend = options.backend.value_or(
      device.kind() == Device::Kind::CPU ? Backend::C : Backend::CUDA);
  if ((device.kind() == Device::Kind::CPU && backend != Backend::C) ||
      (device.kind() == Device::Kind::CUDA && backend != Backend::CUDA))
    reject("shared programs support CPU/C and CUDA only");
  if (device.kind() == Device::Kind::CPU) {
    const CudaExecutionOptions defaults;
    const auto &cuda = options.cuda;
    if (cuda.context || cuda.reuse_device_buffers != defaults.reuse_device_buffers ||
        cuda.reuse_scratch != defaults.reuse_scratch ||
        cuda.tune.enabled != defaults.tune.enabled ||
        cuda.tune.budget != defaults.tune.budget || cuda.graphs || cuda.stage_timing)
      reject("CUDA options require a CUDA device");
  } else {
    const JitOptions defaults;
    const auto &native = options.native;
    if (native.compiler != defaults.compiler || native.work_root != defaults.work_root ||
        native.compile_timeout != defaults.compile_timeout ||
        native.keep_artifacts != defaults.keep_artifacts)
      reject("native options require the CPU device");
    if (options.cuda.context && options.cuda.context->device() != device.ordinal())
      reject("CUDA context belongs to another device");
    if (!options.cuda.reuse_device_buffers)
      reject("shared programs require persistent CUDA buffers");
    if (options.cuda.tune.enabled)
      reject("shared programs do not yet support CUDA tuning");
    if (options.cuda.graphs && options.cuda.stage_timing)
      reject("CUDA stage timing cannot be combined with graphs");
  }
  const auto graph = options.graph.value_or(GraphCompileOptions{});
  if (graph.schedule != ScheduleMode::Baseline)
    reject("shared programs require the Baseline schedule");
  return {backend, graph.kernel_name, graph.optimize, graph.x86_abi, graph.schedule};
}

struct ProgramExecutor::Impl {
  ProgramPlan plan;
  std::unique_ptr<NativeProgram> native;
  std::unique_ptr<cuda_detail::ProgramExecutor> cuda;
};
ProgramExecutor::ProgramExecutor(ProgramPlan plan, const CompileOptions &options,
                               std::vector<std::pair<ValueId, ValueId>> swaps)
    : impl(std::make_unique<Impl>()) {
  const auto generated = generate_options(options);
  validate_program(plan);
  for (const auto &stage : plan.stages)
    if (stage.kernel.backend != generated.backend)
      reject("stage backend differs from selected device");
  impl->plan = std::move(plan);
  if (generated.backend == genType::C) {
    impl->native = std::make_unique<NativeProgram>(impl->plan, options, std::move(swaps));
  } else {
    CudaJitOptions cuda;
    cuda.device = options.device.value_or(Device::cpu()).ordinal();
    cuda.context = options.cuda.context;
    cuda.reuse_device_buffers = options.cuda.reuse_device_buffers;
    cuda.reuse_scratch = options.cuda.reuse_scratch;
    cuda.tune = options.cuda.tune;
    cuda.graphs = options.cuda.graphs;
    cuda.stage_timing = options.cuda.stage_timing;
    impl->cuda = std::make_unique<cuda_detail::ProgramExecutor>(
        impl->plan, cuda, std::move(swaps));
  }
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
void ProgramExecutor::upload(ValueId id, std::span<const float> data) {
  auto &self = checked();
  if (self.native) self.native->upload(id, data);
  else self.cuda->upload(id, data);
}
void ProgramExecutor::download(ValueId id, std::span<float> data) const {
  const auto &self = checked();
  if (self.native) self.native->download(id, data);
  else self.cuda->download(id, data);
}
void ProgramExecutor::run() {
  auto &self = checked();
  if (self.native) self.native->run();
  else self.cuda->run();
}
void ProgramExecutor::commit() noexcept {
  if (!impl) return;
  if (impl->native) impl->native->commit();
  else impl->cuda->commit();
}
const CudaTimings &ProgramExecutor::cuda_timings() const {
  const auto &self = checked();
  if (!self.cuda) throw std::logic_error("program: CPU has no CUDA timings");
  return self.cuda->timings();
}
const CudaGraphInfo &ProgramExecutor::cuda_graphs() const {
  const auto &self = checked();
  if (!self.cuda) throw std::logic_error("program: CPU has no CUDA graphs");
  return self.cuda->graphs();
}
} // namespace program_detail
