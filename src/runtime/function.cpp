#include "runtime/function.hpp"
#include "cli/source_capture.hpp"
#include "runtime/program.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>

[[noreturn]] static void reject(const std::string &msg) {
  throw std::invalid_argument("function jit: " + msg);
}

namespace {
using program_detail::no_value;
using program_detail::ValueId;

struct Storage {
  float *data;
  size_t bytes;
};

Storage storage(const Tensor &t, const std::string &what) {
  if (t.op != Op::ARRAY || !std::holds_alternative<float *>(t.data))
    reject(what + " must be an ARRAY tensor, not a lazy " + op_to_str(t.op) +
           " expression; compile it first");
  float *data = std::get<float *>(t.data);
  if (t.numel < 0 || t.strides != contiguous_strides(t.shape) ||
      (!data && t.numel))
    reject(what + " must have contiguous storage");
  return {data, static_cast<size_t>(t.numel) * sizeof(float)};
}

bool overlaps(Storage a, Storage b) {
  if (!a.bytes || !b.bytes)
    return false;
  auto x = reinterpret_cast<std::uintptr_t>(a.data);
  auto y = reinterpret_cast<std::uintptr_t>(b.data);
  return x <= y ? y - x < a.bytes : x - y < b.bytes;
}

struct Kernels {
  // Each output's kernel, then each write_back tensor's.
  std::vector<Kernel> kernels;
  // Per kernel: (function input, binding argument_index) for each input
  // placeholder it reads. Other input bindings are tensors fn closed over.
  std::vector<std::vector<std::pair<size_t, size_t>>> arguments;
  // Each write_back tensor's new value, held until every kernel has read the
  // old state.
  std::vector<std::vector<float>> next;
};

struct Program {
  program_detail::ProgramExecutor executor;
  // Indexed by ValueId: the function input a placeholder value reads. Other
  // external values are ARRAY tensors fn closed over.
  std::vector<std::optional<size_t>> inputs;
  // Per write_back tensor: the value holding its new value, or no_value when
  // fn returned the tensor itself. A resident program swaps it with state on
  // commit; otherwise each call downloads it into the tensor.
  std::vector<ValueId> writes;
  // Per write_back tensor: the input value holding its current value, or
  // no_value when a host program does not read it. Calls of a resident
  // program do not upload these.
  std::vector<ValueId> state;
  // Resident only: false until state holds a complete upload.
  bool uploaded = false;
  // Capture IDs of the program's stages, for the profile of a whole call.
  std::uint64_t first_id = 0, last_id = 0;
};

struct Plan {
  std::vector<std::vector<int>> input_shapes;
  std::vector<std::vector<int>> output_shapes;
  // Each write_back tensor's shape when fn was traced.
  std::vector<std::vector<int>> write_shapes;
  std::variant<Kernels, Program> execution;
  std::uint64_t last_used = 0;
};

// Restores a kernel's traced bindings so it does not keep the caller's
// inputs alive between calls.
struct Unbind {
  Kernel &kernel;
  ~Unbind() {
    try {
      kernel.reset_inputs();
    } catch (...) {
    }
  }
};
} // namespace

struct CompiledFunction::Impl {
  Function fn;
  FunctionOptions options;
  // Set for CPU/C and CUDA: each plan is then one Program for every output.
  std::optional<GenerateOptions> program;
  std::vector<Plan> plans;
  size_t traces = 0;
  std::uint64_t clock = 0;

  Plan trace(std::vector<std::vector<int>> shapes) {
    viz::Scope scope("jit trace");
    TensorList placeholders;
    for (const auto &shape : shapes)
      placeholders.push_back(zeros(shape));
    ++traces;
    TensorList results = fn(placeholders);
    const auto &targets = options.write_back;
    if (results.empty())
      reject("the function returned no tensors");
    if (results.size() < targets.size())
      reject("the function returned " + std::to_string(results.size()) +
             " tensors, fewer than its " + std::to_string(targets.size()) +
             " write_back tensors");
    const size_t count = results.size() - targets.size();
    Plan plan;
    plan.input_shapes = std::move(shapes);
    for (size_t i = 0; i < results.size(); i++) {
      const std::string what = i < count ? "output " + std::to_string(i)
                                         : "the new value of write_back tensor " +
                                               std::to_string(i - count);
      if (!results[i])
        reject(what + " is null");
      if (i < count) {
        plan.output_shapes.push_back(results[i]->shape);
        continue;
      }
      const auto &shape = targets[i - count]->shape;
      if (results[i]->shape != shape)
        reject(what + " has shape " + shape_to_str(results[i]->shape) + ", expected " +
               shape_to_str(shape));
      plan.write_shapes.push_back(shape);
    }
    if (program)
      plan.execution = trace_program(placeholders, results, count);
    else
      plan.execution = trace_kernels(placeholders, results, count);
    if (options.resident)
      upload_state(plan);
    return plan;
  }

  Program trace_program(const TensorList &placeholders, const TensorList &results,
                        size_t count) const {
    auto planned = program_detail::plan_program(results, *program);
    const auto &targets = options.write_back;
    const bool cpu = program->backend == genType::C, resident = options.resident;
    auto copy = [&](ValueId id) {
      return program_detail::append_program_copy(planned, id, *program);
    };
    // Produced values a result already owns.
    std::unordered_set<ValueId> taken;
    // The CPU reads inputs in place and writes each output straight into its
    // tensor, so every output needs a distinct produced value: an input, a
    // captured tensor or a repeated result gets a copy stage.
    if (cpu && !resident)
      for (size_t i = 0; i < count; ++i) {
        auto &result = planned.results[i];
        if (planned.values[result].input || !taken.insert(result).second) {
          result = copy(result);
          taken.insert(result);
        }
      }
    std::vector<ValueId> writes(targets.size(), no_value), state;
    std::vector<std::pair<ValueId, ValueId>> swaps;
    for (size_t j = 0; j < targets.size(); ++j) {
      ValueId current = no_value, next = planned.results[count + j];
      for (ValueId id = 0; id < planned.values.size(); ++id)
        if (planned.values[id].input == targets[j])
          current = id;
      // Resident state needs storage even when the program does not read it.
      if (resident && current == no_value) {
        current = planned.values.size();
        planned.values.push_back({targets[j]->shape, targets[j]});
      }
      state.push_back(current);
      if (next == current)
        continue;
      // A swap needs a produced destination of its own. The CPU downloads the
      // new value from executor storage, which holds neither the inputs it
      // reads in place nor the outputs it wrote to the caller.
      if ((resident || cpu) && (planned.values[next].input || taken.contains(next)))
        next = copy(next);
      if (resident) {
        taken.insert(next);
        swaps.emplace_back(current, next);
      } else {
        planned.results[count + j] = next;
      }
      writes[j] = next;
    }
    // A resident program reads back only the outputs. Swap destinations keep
    // their own storage; other values can be recycled.
    if (resident)
      planned.results.resize(count);
    std::vector<std::optional<size_t>> inputs(planned.values.size());
    for (ValueId id = 0; id < planned.values.size(); ++id)
      for (size_t j = 0; j < placeholders.size(); j++)
        if (planned.values[id].input == placeholders[j])
          inputs[id] = j;
    const auto before = source_capture::last_id;
    program_detail::ProgramExecutor executor(
        std::move(planned), options.compile, std::move(swaps),
        cpu && !resident ? program_detail::InputStorage::Borrowed
                         : program_detail::InputStorage::Owned);
    return {std::move(executor), std::move(inputs), std::move(writes), std::move(state),
            false, before + 1, source_capture::last_id};
  }

  Kernels trace_kernels(const TensorList &placeholders, const TensorList &results,
                        size_t count) const {
    Kernels plan;
    for (size_t i = 0; i < results.size(); i++) {
      viz::Scope output(i < count ? "output " + std::to_string(i)
                                  : "write_back " + std::to_string(i - count));
      Kernel kernel = Kernel::compile(results[i], options.compile);
      std::vector<std::pair<size_t, size_t>> arguments;
      for (const auto &b : kernel.generated().bindings)
        for (size_t j = 0; b.role == BufferRole::Input && j < placeholders.size(); j++)
          if (b.input == placeholders[j])
            arguments.emplace_back(j, b.argument_index);
      plan.kernels.push_back(std::move(kernel));
      plan.arguments.push_back(std::move(arguments));
      if (i >= count)
        plan.next.emplace_back(static_cast<size_t>(results[i]->numel));
    }
    return plan;
  }

  Plan &plan_for(std::vector<std::vector<int>> shapes) {
    auto found = std::find_if(plans.begin(), plans.end(), [&](const Plan &p) {
      return p.input_shapes == shapes;
    });
    if (found == plans.end()) {
      if (options.resident && !plans.empty())
        reject("a resident function keeps its state in one plan, traced for other input "
               "shapes");
      Plan plan = trace(std::move(shapes));
      if (plans.size() >= options.max_specializations)
        plans.erase(std::min_element(
            plans.begin(), plans.end(), [](const Plan &a, const Plan &b) {
              return a.last_used < b.last_used;
            }));
      plans.push_back(std::move(plan));
      found = plans.end() - 1;
    }
    found->last_used = ++clock;
    return *found;
  }

  Plan &plan_for(const TensorList &inputs) {
    std::vector<std::vector<int>> shapes;
    for (size_t i = 0; i < inputs.size(); i++) {
      std::string what = "input " + std::to_string(i);
      if (!inputs[i])
        reject(what + " is null");
      storage(*inputs[i], what);
      shapes.push_back(inputs[i]->shape);
    }
    return plan_for(std::move(shapes));
  }

  // Every tensor the plan reads on this call, so outputs can be checked
  // against all kernels before any writes. Output/output overlap is checked
  // separately.
  static std::vector<Storage> reads(const Kernels &plan, const TensorList &inputs) {
    std::vector<Storage> result;
    for (size_t k = 0; k < plan.kernels.size(); k++) {
      const auto &bindings = plan.kernels[k].generated().bindings;
      for (const auto &b : bindings) {
        if (b.role != BufferRole::Input)
          continue;
        const Tensor *t = b.input.get();
        for (auto [input, index] : plan.arguments[k])
          if (index == b.argument_index)
            t = inputs[input].get();
        result.push_back(storage(*t, "input"));
      }
    }
    return result;
  }

  // One upload per external value: the caller's input for a placeholder, or
  // the current values of a captured tensor, so live parameters are re-read.
  static std::vector<program_detail::ProgramUpload> uploads(const Program &program,
                                                            const TensorList &inputs) {
    const auto &values = program.executor.plan().values;
    std::vector<program_detail::ProgramUpload> result;
    for (ValueId id = 0; id < values.size(); ++id) {
      if (!values[id].input)
        continue;
      const auto input = program.inputs[id];
      const Tensor &t = input ? *inputs[*input] : *values[id].input;
      Storage s = storage(t, "input");
      // The plan matched the inputs' shapes; a captured tensor can change.
      if (t.shape != values[id].shape)
        reject("a captured tensor has shape " + shape_to_str(t.shape) + ", expected " +
               shape_to_str(values[id].shape));
      result.push_back({id, {s.data, s.bytes / sizeof(float)}});
    }
    return result;
  }

  static void unread(const std::vector<Storage> &reads, const std::vector<Storage> &written) {
    for (Storage read : reads)
      for (size_t i = 0; i < written.size(); i++)
        if (overlaps(read, written[i]))
          reject("output " + std::to_string(i) +
                 " overlaps a tensor the function reads");
  }

  // Each write_back tensor's storage, checked against its traced shape. The
  // tensors must not overlap one another.
  std::vector<Storage> targets(const Plan &plan) const {
    std::vector<Storage> result;
    for (size_t j = 0; j < options.write_back.size(); ++j) {
      const Tensor &t = *options.write_back[j];
      const std::string what = "write_back tensor " + std::to_string(j);
      Storage s = storage(t, what);
      const auto &shape = plan.write_shapes[j];
      if (t.shape != shape ||
          s.bytes != static_cast<size_t>(checked_numel(shape)) * sizeof(float))
        reject(what + " has shape " + shape_to_str(t.shape) + ", expected " +
               shape_to_str(shape));
      for (Storage other : result)
        if (overlaps(s, other))
          reject(what + " overlaps another write_back tensor");
      result.push_back(s);
    }
    return result;
  }

  // A validated write_back tensor's storage, marked as changed.
  std::span<float> writable(size_t j, Storage s) const {
    ++options.write_back[j]->version;
    return {s.data, s.bytes / sizeof(float)};
  }

  void run(Plan &plan, const TensorList &inputs, const TensorList &outputs) {
    if (outputs.size() != plan.output_shapes.size())
      reject("expected " + std::to_string(plan.output_shapes.size()) +
             " outputs, got " + std::to_string(outputs.size()));
    std::vector<Storage> written;
    for (size_t i = 0; i < outputs.size(); i++) {
      std::string what = "output " + std::to_string(i);
      if (!outputs[i])
        reject(what + " is null");
      if (outputs[i]->shape != plan.output_shapes[i])
        reject(what + " has shape " + shape_to_str(outputs[i]->shape) +
               ", expected " + shape_to_str(plan.output_shapes[i]));
      Storage s = storage(*outputs[i], what);
      for (Storage other : written)
        if (overlaps(s, other))
          reject(what + " overlaps another output");
      written.push_back(s);
    }
    const auto targets = this->targets(plan);
    for (size_t i = 0; i < written.size(); i++)
      for (Storage target : targets)
        if (overlaps(written[i], target))
          reject("output " + std::to_string(i) + " overlaps a write_back tensor");
    const auto &write_back = options.write_back;
    if (auto *program = std::get_if<Program>(&plan.execution)) {
      if (options.resident && !program->uploaded)
        throw std::logic_error("function jit: retry upload_state() before calling");
      const auto uploaded = uploads(*program, inputs);
      std::vector<Storage> read;
      for (const auto &u : uploaded)
        read.push_back({const_cast<float *>(u.data.data()), u.data.size_bytes()});
      unread(read, written);
      auto &executor = program->executor;
      std::vector<program_detail::ProgramDownload> downloads, writes;
      for (size_t i = 0; i < outputs.size(); i++)
        downloads.push_back({executor.plan().results[i], outputs[i]->values()});
      if (!options.resident)
        for (size_t j = 0; j < write_back.size(); j++)
          if (program->writes[j] != no_value)
            writes.push_back({program->writes[j], writable(j, targets[j])});
      source_capture::Profile profile(source_capture::Kind::Function, program->first_id,
                                      program->last_id);
      if (this->program->backend == genType::C && !options.resident) {
        executor.run(uploaded, downloads);
        // The run succeeded, so copying from executor storage cannot fail.
        return executor.download(writes);
      }
      // Byte comparison, not tensor identity, decides what changed, so every
      // host edit is seen and unchanged parameters stay on the device. The
      // write_back tensors are not compared: a resident program keeps them,
      // and a host call rewrites them, so their comparison would always fail
      // and only add a copy.
      std::vector<program_detail::ProgramUpload> compared, rewritten;
      for (const auto &upload : uploaded)
        (std::find(program->state.begin(), program->state.end(), upload.value) ==
                 program->state.end()
             ? compared
             : rewritten)
            .push_back(upload);
      if (!options.resident)
        executor.upload_inputs(rewritten);
      executor.upload_inputs(compared, true);
      executor.run();
      downloads.insert(downloads.end(), writes.begin(), writes.end());
      // All or nothing: a failed download writes no output or tensor.
      executor.download(downloads);
      executor.commit();
      return;
    }
    auto &kernels = std::get<Kernels>(plan.execution);
    unread(reads(kernels, inputs), written);
    for (size_t k = 0; k < kernels.kernels.size(); k++) {
      Kernel &kernel = kernels.kernels[k];
      Unbind unbind{kernel};
      for (auto [input, index] : kernels.arguments[k])
        kernel.bind_input(index, std::shared_ptr<const Tensor>(inputs[input]));
      if (k < outputs.size())
        kernel.run_into(outputs[k]->values());
      else
        kernel.run_into(kernels.next[k - outputs.size()]);
    }
    for (size_t j = 0; j < write_back.size(); j++)
      std::copy(kernels.next[j].begin(), kernels.next[j].end(),
                writable(j, targets[j]).begin());
  }

  void upload_state(Plan &plan) {
    auto &program = std::get<Program>(plan.execution);
    const auto targets = this->targets(plan);
    std::vector<program_detail::ProgramUpload> uploads;
    for (size_t j = 0; j < targets.size(); ++j)
      uploads.push_back(
          {program.state[j], {targets[j].data, targets[j].bytes / sizeof(float)}});
    program.uploaded = false;
    program.executor.upload_inputs(uploads);
    program.uploaded = true;
  }

  void download_state(Plan &plan) {
    auto &program = std::get<Program>(plan.execution);
    if (!program.uploaded)
      throw std::logic_error("function jit: retry upload_state() before downloading");
    const auto targets = this->targets(plan);
    std::vector<program_detail::ProgramDownload> downloads;
    for (size_t j = 0; j < targets.size(); ++j)
      downloads.push_back({program.state[j], writable(j, targets[j])});
    // All or nothing: a failed download writes no tensor.
    program.executor.download(downloads);
  }

  void require_resident() const {
    if (!options.resident)
      throw std::logic_error("function jit: only a resident function keeps state");
  }

  // Inspection by shape; it does not count as a call for eviction.
  const Plan *find(const std::vector<std::vector<int>> &shapes) const {
    for (const auto &plan : plans)
      if (plan.input_shapes == shapes)
        return &plan;
    return nullptr;
  }

  const Program *inspect_cuda(const std::vector<std::vector<int>> &shapes) const {
    if (!program || program->backend != genType::CUDA)
      throw std::logic_error("function jit: only CUDA functions have CUDA graphs and timings");
    const Plan *plan = find(shapes);
    return plan ? &std::get<Program>(plan->execution) : nullptr;
  }
};

CompiledFunction::CompiledFunction(Function fn, FunctionOptions options)
    : impl(std::make_unique<Impl>()) {
  if (!fn)
    reject("the function is empty");
  if (!options.max_specializations)
    reject("max_specializations must be nonzero");
  const auto &targets = options.write_back;
  for (size_t j = 0; j < targets.size(); ++j) {
    if (!targets[j] || targets[j]->op != Op::ARRAY)
      reject("write_back tensor " + std::to_string(j) + " must be an ARRAY tensor");
    if (std::find(targets.begin(), targets.begin() + j, targets[j]) != targets.begin() + j)
      reject("write_back lists a tensor twice");
  }
  // C on the CPU, and CUDA, run as one program. Reject options it cannot
  // honor here, not at the first call.
  const Device device = options.compile.device.value_or(Device::cpu());
  if (device.kind() == Device::Kind::CUDA ||
      (device.kind() == Device::Kind::CPU &&
       options.compile.backend.value_or(default_backend(device)) == Backend::C)) {
    try {
      impl->program = program_detail::generate_options(options.compile);
    } catch (const std::invalid_argument &e) {
      reject(e.what());
    }
  }
  if (options.resident && !impl->program)
    reject("a resident function needs C on the CPU or CUDA");
  impl->fn = std::move(fn);
  impl->options = std::move(options);
}

CompiledFunction::~CompiledFunction() noexcept = default;
CompiledFunction::CompiledFunction(CompiledFunction &&) noexcept = default;
CompiledFunction &
CompiledFunction::operator=(CompiledFunction &&) noexcept = default;

CompiledFunction::Impl &CompiledFunction::checked() const {
  if (!impl)
    throw std::logic_error("function jit: CompiledFunction was moved from");
  return *impl;
}

TensorList CompiledFunction::operator()(const TensorList &inputs,
                                        std::source_location where) {
  source_capture::Site site(where);
  Impl &self = checked();
  viz::Scope scope("jit call");
  Plan &plan = self.plan_for(inputs);
  TensorList outputs;
  for (const auto &shape : plan.output_shapes)
    outputs.push_back(zeros(shape));
  self.run(plan, inputs, outputs);
  return outputs;
}

void CompiledFunction::call_into(const TensorList &inputs,
                                 const TensorList &outputs, std::source_location where) {
  source_capture::Site site(where);
  Impl &self = checked();
  viz::Scope scope("jit call");
  self.run(self.plan_for(inputs), inputs, outputs);
}

void CompiledFunction::compile(const std::vector<std::vector<int>> &input_shapes,
                               std::source_location where) {
  source_capture::Site site(where);
  checked().plan_for(input_shapes);
}

void CompiledFunction::download_state() {
  Impl &self = checked();
  self.require_resident();
  for (auto &plan : self.plans)
    self.download_state(plan);
}

void CompiledFunction::upload_state() {
  Impl &self = checked();
  self.require_resident();
  for (auto &plan : self.plans)
    self.upload_state(plan);
}

size_t CompiledFunction::traces() const { return checked().traces; }

size_t CompiledFunction::specializations() const {
  return checked().plans.size();
}

const std::vector<Kernel> *CompiledFunction::kernels(
    const std::vector<std::vector<int>> &input_shapes) const {
  const Impl &self = checked();
  if (self.program)
    throw std::logic_error("function jit: C and CUDA functions run as one program, not kernels");
  const Plan *plan = self.find(input_shapes);
  return plan ? &std::get<Kernels>(plan->execution).kernels : nullptr;
}

const CudaTimings *CompiledFunction::cuda_timings(
    const std::vector<std::vector<int>> &input_shapes) const {
  const Program *program = checked().inspect_cuda(input_shapes);
  return program ? &program->executor.cuda_timings() : nullptr;
}

const CudaGraphInfo *CompiledFunction::cuda_graphs(
    const std::vector<std::vector<int>> &input_shapes) const {
  const Program *program = checked().inspect_cuda(input_shapes);
  return program ? &program->executor.cuda_graphs() : nullptr;
}

void CompiledFunction::clear() { checked().plans.clear(); }

const program_detail::ProgramPlan *
FunctionAccess::plan(const CompiledFunction &function,
                     const std::vector<std::vector<int>> &shapes) {
  const Plan *plan = function.checked().find(shapes);
  const Program *program = plan ? std::get_if<Program>(&plan->execution) : nullptr;
  return program ? &program->executor.plan() : nullptr;
}
