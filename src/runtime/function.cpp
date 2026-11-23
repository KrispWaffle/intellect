#include "runtime/function.hpp"
#include "backends/cuda/program.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/program.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "support/memory.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>

struct TensorAccess {
  static void release_storage(Tensor &t) {
    std::vector<float>().swap(t.storage);
    std::vector<std::uint8_t>().swap(t.narrow);
  }
};

[[noreturn]] static void reject(const std::string &msg) {
  throw std::invalid_argument("function jit: " + msg);
}

namespace {
std::vector<StorageType> float32(size_t inputs) { return std::vector<StorageType>(inputs, StorageType::F32); }

using program_detail::no_value;
using program_detail::ValueId;

using Storage = std::span<const std::byte>;

std::string described(std::string_view kind, std::optional<size_t> index) {
  return std::string(kind) + (index ? " " + std::to_string(*index) : std::string());
}

Storage storage(const Tensor &t, std::string_view kind, std::optional<size_t> index = {}) {
  if (t.op != Op::ARRAY)
    reject(described(kind, index) + " must be an ARRAY tensor, not a lazy " + op_to_str(t.op) +
           " expression; compile it first");
  if (!t.has_storage())
    reject(described(kind, index) + " has no storage");
  return t.bytes();
}

void require_float(const Tensor &t, std::string_view kind, std::optional<size_t> index = {}) {
  if (t.storage_type() != StorageType::F32)
    reject(described(kind, index) + " is stored as " + storage_name(t.storage_type()) +
           "; a function writes float32 values, which no operation narrows, so pass a float32 tensor");
}

Storage float_storage(const Tensor &t, std::string_view kind, std::optional<size_t> index = {}) {
  require_float(t, kind, index);
  return storage(t, kind, index);
}

bool overlaps(Storage a, Storage b) { return bytes_overlap(a.data(), a.size(), b.data(), b.size()); }

std::optional<size_t> overlapping_index(const std::vector<Storage> &list) {
  std::vector<size_t> order;
  for (size_t i = 0; i < list.size(); ++i)
    if (!list[i].empty())
      order.push_back(i);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return std::less<const std::byte *>()(list[a].data(), list[b].data());
  });
  for (size_t k = 1; k < order.size(); ++k)
    if (overlaps(list[order[k - 1]], list[order[k]]))
      return std::max(order[k - 1], order[k]);
  return std::nullopt;
}

struct Kernels {
  std::vector<Kernel> kernels;
  std::vector<std::vector<std::pair<size_t, size_t>>> arguments;
  std::vector<std::vector<float>> next;
};

struct Program {
  program_detail::ProgramExecutor executor;
  std::vector<std::optional<size_t>> inputs;
  std::vector<ValueId> writes;
  std::vector<ValueId> state;
  std::vector<bool> is_state;
  bool uploaded = false;
  std::uint64_t first_id = 0, last_id = 0;
};

struct Plan {
  std::vector<std::vector<int>> input_shapes;
  std::vector<StorageType> input_storage;
  std::vector<std::vector<int>> output_shapes;
  std::vector<std::vector<int>> write_shapes;
  std::variant<Kernels, Program> execution;
  std::uint64_t last_used = 0;
};

struct Unbind {
  Kernel &kernel;
  ~Unbind() {
    try {
      kernel.reset_inputs();
    } catch (...) {
    }
  }
};
}

struct CompiledFunction::Impl {
  Function fn;
  FunctionOptions options;
  std::optional<GenerateOptions> program;
  std::shared_ptr<cuda_detail::CapturedCopies> captured;
  std::list<Plan> plans;
  size_t traces = 0;
  std::uint64_t clock = 0;

  // WGSL kernels have no moves, so a WebGPU function is never searched.
  bool searched() const {
    const Device device = options.compile.device.value_or(Device::cpu());
    return options.compile.backend.value_or(default_backend(device)) != Backend::WGSL &&
           compile_search();
  }

  // With the compile search on, a trace for a call fills the placeholders with
  // that call's inputs: the search checks and times each plan on them.
  Plan trace(std::vector<std::vector<int>> shapes, std::vector<StorageType> storage,
             const TensorList *call = nullptr) {
    viz::Scope scope("jit trace");
    const bool call_values = call && searched();
    TensorList placeholders;
    for (size_t i = 0; i < shapes.size(); ++i) {
      if (storage[i] != StorageType::F32) {
        const auto count = static_cast<size_t>(checked_numel(shapes[i]));
        std::vector<std::uint8_t> bytes(storage_size(storage[i], count));
        if (call_values && !bytes.empty())
          std::memcpy(bytes.data(), (*call)[i]->bytes().data(), bytes.size());
        if (storage_bits(storage[i]) <= 8) {
          placeholders.push_back(packed(shapes[i], storage[i], std::move(bytes)));
        } else {
          std::vector<std::uint16_t> bits(count);
          if (count)
            std::memcpy(bits.data(), bytes.data(), bytes.size());
          placeholders.push_back(tensor(shapes[i], storage[i], std::move(bits)));
        }
        continue;
      }
      const auto values =
          call_values ? std::as_const(*(*call)[i]).values() : std::span<const float>{};
      placeholders.push_back(call_values ? tensor(shapes[i], {values.begin(), values.end()})
                                         : zeros(shapes[i]));
    }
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
    plan.input_storage = std::move(storage);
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
    const Device device = options.compile.device.value_or(Device::cpu());
    if (program && device.kind() == Device::Kind::CUDA && !captured)
      captured = std::make_shared<cuda_detail::CapturedCopies>(
          options.compile.cuda.context ? *options.compile.cuda.context
                                       : CudaContext::create(device.ordinal()));
    if (program)
      plan.execution = trace_program(placeholders, results, count);
    else
      plan.execution = trace_kernels(placeholders, results, count);
    for (const auto &placeholder : placeholders)
      TensorAccess::release_storage(*placeholder);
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
    auto narrow = [&](ValueId id) {
      const auto &input = planned.values[id].input;
      return input && input->storage_type() != StorageType::F32;
    };
    std::unordered_set<ValueId> taken;
    for (size_t i = 0; i < count; ++i) {
      auto &result = planned.results[i];
      if (narrow(result) || (cpu && (planned.values[result].input || !taken.insert(result).second))) {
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
      if (resident && current == no_value) {
        current = planned.values.size();
        planned.values.push_back({targets[j]->shape, targets[j]});
      }
      state.push_back(current);
      if (next == current)
        continue;
      if (narrow(next) || ((resident || cpu) && (planned.values[next].input || taken.contains(next))))
        next = copy(next);
      if (resident) {
        taken.insert(next);
        swaps.emplace_back(current, next);
      } else {
        planned.results[count + j] = next;
      }
      writes[j] = next;
    }
    if (resident)
      planned.results.resize(count);
    std::vector<std::optional<size_t>> inputs(planned.values.size());
    for (ValueId id = 0; id < planned.values.size(); ++id)
      for (size_t j = 0; j < placeholders.size(); j++)
        if (planned.values[id].input == placeholders[j])
          inputs[id] = j;
    CompileOptions compile = options.compile;
    if (captured)
      compile.cuda.context = captured->context;
    if (const auto search = compile_search()) {
      compile.device = compile.device.value_or(Device::cpu());
      for (auto &stage : planned.stages)
        stage.kernel.viz_id = viz::reserve_kernel_id();
      schedule_search_detail::search_program(planned, compile, *search);
    }
    std::vector<bool> is_state(planned.values.size(), false);
    for (ValueId id : state)
      if (id != no_value)
        is_state[id] = true;
    std::vector<ValueId> owned;
    if (cpu && resident)
      owned = state;
    std::vector<ValueId> captured_values;
    if (captured) {
      for (ValueId id = 0; id < planned.values.size(); ++id)
        if (planned.values[id].input && !inputs[id] && !(resident && is_state[id]))
          captured_values.push_back(id);
    }
    const auto before = source_capture::last_id;
    program_detail::ProgramExecutor executor(
        std::move(planned), compile, std::move(swaps),
        cpu ? program_detail::InputStorage::Borrowed : program_detail::InputStorage::Owned, owned,
        captured, captured_values);
    return {std::move(executor), std::move(inputs), std::move(writes), std::move(state),
            std::move(is_state), false, before + 1, source_capture::last_id};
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
        plan.next.emplace_back(static_cast<size_t>(results[i]->numel()));
    }
    return plan;
  }

  Plan &plan_for(std::vector<std::vector<int>> shapes, std::vector<StorageType> storage,
                 const TensorList *call = nullptr) {
    auto found = std::find_if(plans.begin(), plans.end(), [&](const Plan &p) {
      return p.input_shapes == shapes && p.input_storage == storage;
    });
    if (found == plans.end()) {
      if (options.resident && !plans.empty())
        reject("a resident function keeps its state in one plan, traced for other input "
               "shapes or storage types");
      Plan plan = trace(std::move(shapes), std::move(storage), call);
      if (plans.size() >= options.max_specializations)
        plans.erase(std::min_element(
            plans.begin(), plans.end(), [](const Plan &a, const Plan &b) {
              return a.last_used < b.last_used;
            }));
      plans.push_back(std::move(plan));
      found = std::prev(plans.end());
    }
    found->last_used = ++clock;
    return *found;
  }

  Plan &plan_for(const TensorList &inputs) {
    std::vector<std::vector<int>> shapes;
    std::vector<StorageType> types;
    for (size_t i = 0; i < inputs.size(); i++) {
      std::string what = "input " + std::to_string(i);
      if (!inputs[i])
        reject(what + " is null");
      storage(*inputs[i], what);
      shapes.push_back(inputs[i]->shape);
      types.push_back(inputs[i]->storage_type());
    }
    return plan_for(std::move(shapes), std::move(types), &inputs);
  }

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

  static std::vector<program_detail::ProgramUpload> uploads(const Program &program,
                                                            const TensorList &inputs) {
    const auto &values = program.executor.plan().values;
    std::vector<program_detail::ProgramUpload> result;
    for (ValueId id = 0; id < values.size(); ++id) {
      if (!values[id].input)
        continue;
      const auto input = program.inputs[id];
      const Tensor &t = input ? *inputs[*input] : *values[id].input;
      if (t.shape != values[id].shape)
        reject("a captured tensor has shape " + shape_to_str(t.shape) + ", expected " +
               shape_to_str(values[id].shape));
      result.push_back({id, storage(t, "input")});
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

  std::vector<Storage> targets(const Plan &plan) const {
    std::vector<Storage> result;
    result.reserve(options.write_back.size());
    for (size_t j = 0; j < options.write_back.size(); ++j) {
      const Tensor &t = *options.write_back[j];
      const auto &shape = plan.write_shapes[j];
      if (t.shape != shape)
        reject("write_back tensor " + std::to_string(j) + " has shape " + shape_to_str(t.shape) +
               ", expected " + shape_to_str(shape));
      result.push_back(float_storage(t, "write_back tensor", j));
    }
    if (const auto j = overlapping_index(result))
      reject("write_back tensor " + std::to_string(*j) + " overlaps another write_back tensor");
    return result;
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
      Storage s = float_storage(*outputs[i], what);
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
        read.push_back(u.data);
      unread(read, written);
      auto &executor = program->executor;
      std::vector<program_detail::ProgramDownload> downloads, writes;
      for (size_t i = 0; i < outputs.size(); i++)
        downloads.push_back({executor.plan().results[i], outputs[i]->values()});
      if (!options.resident)
        for (size_t j = 0; j < write_back.size(); j++)
          if (program->writes[j] != no_value)
            writes.push_back({program->writes[j], write_back[j]->values()});
      source_capture::Profile profile(source_capture::Kind::Function, program->first_id,
                                      program->last_id);
      std::vector<program_detail::ProgramUpload> compared, rewritten;
      for (const auto &upload : uploaded)
        (program->is_state[upload.value] ? rewritten : compared).push_back(upload);
      if (this->program->backend == genType::C) {
        executor.run(options.resident ? compared : uploaded, downloads);
        executor.download(writes);
        executor.commit();
        return;
      }
      if (!options.resident)
        executor.upload_inputs(rewritten);
      executor.upload_inputs(compared, true);
      executor.run();
      downloads.insert(downloads.end(), writes.begin(), writes.end());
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
                write_back[j]->values().begin());
  }

  void upload_state(Plan &plan) {
    auto &program = std::get<Program>(plan.execution);
    const auto targets = this->targets(plan);
    std::vector<program_detail::ProgramUpload> uploads;
    for (size_t j = 0; j < targets.size(); ++j)
      uploads.push_back({program.state[j], targets[j]});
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
      downloads.push_back({program.state[j], options.write_back[j]->values()});
    program.executor.download(downloads);
  }

  void require_resident() const {
    if (!options.resident)
      throw std::logic_error("function jit: only a resident function keeps state");
  }

  const Plan *find_float32(const std::vector<std::vector<int>> &shapes) const {
    for (const auto &plan : plans)
      if (plan.input_shapes == shapes &&
          std::all_of(plan.input_storage.begin(), plan.input_storage.end(),
                      [](StorageType type) { return type == StorageType::F32; }))
        return &plan;
    return nullptr;
  }

  const Program *inspect(const std::vector<std::vector<int>> &shapes, Device::Kind kind, const char *only) const {
    if (!program || options.compile.device.value_or(Device::cpu()).kind() != kind)
      throw std::logic_error(std::string("function jit: ") + only);
    const Plan *plan = find_float32(shapes);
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
    require_float(*targets[j], "write_back tensor", j);
    if (std::find(targets.begin(), targets.begin() + j, targets[j]) != targets.begin() + j)
      reject("write_back lists a tensor twice");
  }
  const Device device = options.compile.device.value_or(Device::cpu());
  if (device.kind() == Device::Kind::CUDA || device.kind() == Device::Kind::Nerve ||
      (device.kind() == Device::Kind::WebGPU && options.resident) ||
      (device.kind() == Device::Kind::CPU &&
       options.compile.backend.value_or(default_backend(device)) == Backend::C)) {
    try {
      impl->program = program_detail::generate_options(options.compile);
    } catch (const std::invalid_argument &e) {
      reject(e.what());
    }
  }
  if (options.resident && !impl->program)
    reject("a resident function needs C on the CPU, CUDA, Nerve or WebGPU");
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
  auto &self = checked();
  // The compile search needs the values of a call to check and time plans on.
  if (!input_shapes.empty() && self.searched())
    return;
  self.plan_for(input_shapes, float32(input_shapes.size()));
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
    throw std::logic_error("function jit: C, CUDA and resident WebGPU functions run as one program, not kernels");
  const Plan *plan = self.find_float32(input_shapes);
  return plan ? &std::get<Kernels>(plan->execution).kernels : nullptr;
}

const CudaTimings *CompiledFunction::cuda_timings(
    const std::vector<std::vector<int>> &input_shapes) const {
  const Program *program =
      checked().inspect(input_shapes, Device::Kind::CUDA, "only CUDA functions have CUDA graphs and timings");
  return program ? &program->executor.cuda_timings() : nullptr;
}

const CudaGraphInfo *CompiledFunction::cuda_graphs(
    const std::vector<std::vector<int>> &input_shapes) const {
  const Program *program =
      checked().inspect(input_shapes, Device::Kind::CUDA, "only CUDA functions have CUDA graphs and timings");
  return program ? &program->executor.cuda_graphs() : nullptr;
}

const NerveTimings *CompiledFunction::nerve_timings(
    const std::vector<std::vector<int>> &input_shapes) const {
  const Program *program =
      checked().inspect(input_shapes, Device::Kind::Nerve, "only Nerve functions have Nerve timings");
  return program ? &program->executor.nerve_timings() : nullptr;
}

void CompiledFunction::clear() {
  auto &impl = checked();
  impl.plans.clear();
  impl.captured.reset();
}

const program_detail::ProgramPlan *
FunctionAccess::plan(const CompiledFunction &function,
                     const std::vector<std::vector<int>> &shapes) {
  const Plan *plan = function.checked().find_float32(shapes);
  const Program *program = plan ? std::get_if<Program>(&plan->execution) : nullptr;
  return program ? &program->executor.plan() : nullptr;
}
