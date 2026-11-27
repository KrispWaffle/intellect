#include "runtime/function.hpp"
#include "backends/cuda/program.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/placement.hpp"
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
#include <map>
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
    t.narrow = {};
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

// One write_back tensor a program updates: its index in the list, the value
// that holds it, and the value a call computes for it, if any.
struct Update {
  size_t target;
  ValueId state, next;
};

struct Program {
  program_detail::ProgramExecutor executor;
  bool cpu = false;
  std::vector<std::optional<size_t>> inputs;
  std::vector<Update> updates;
  std::vector<bool> is_state;
  bool uploaded = false;
  std::uint64_t first_id = 0, last_id = 0;
};

// A program that placed tensors move to their device. A call downloads its
// result i into handoff[i], which the programs after it read.
struct DevicePart {
  Program program;
  TensorList handoff;
};

struct Plan {
  std::vector<std::vector<int>> input_shapes;
  std::vector<StorageType> input_storage;
  std::vector<std::vector<int>> output_shapes;
  std::vector<std::vector<int>> write_shapes;
  std::vector<DevicePart> parts;
  std::variant<Kernels, Program> execution;
  std::uint64_t last_used = 0;
};

void add_arrays_read(const TensorList &roots, std::unordered_set<const Tensor *> &arrays) {
  std::unordered_set<const Tensor *> seen;
  std::vector<const Tensor *> pending;
  for (const auto &root : roots)
    pending.push_back(root.get());
  while (!pending.empty()) {
    const Tensor *t = pending.back();
    pending.pop_back();
    if (!t || !seen.insert(t).second)
      continue;
    if (t->op == Op::ARRAY)
      arrays.insert(t);
    for (const auto &source : t->src)
      pending.push_back(source.get());
  }
}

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
  std::map<int, std::shared_ptr<cuda_detail::CapturedCopies>> captured;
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
    const int traced_from = tensor_detail::next_id();
    const bool call_values = call && searched();
    TensorList placeholders;
    for (size_t i = 0; i < shapes.size(); ++i) {
      if (storage[i] != StorageType::F32) {
        const auto count = static_cast<size_t>(checked_numel(shapes[i]));
        auto filled = [&](auto codes) {
          if (call_values && !codes.empty())
            std::memcpy(codes.data(), (*call)[i]->bytes().data(), codes.size() * sizeof codes[0]);
          return codes;
        };
        placeholders.push_back(
            storage_bits(storage[i]) <= 8
                ? packed(shapes[i], storage[i], filled(std::vector<std::uint8_t>(storage_size(storage[i], count))))
                : tensor(shapes[i], storage[i], filled(std::vector<std::uint16_t>(count))));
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
    placement_detail::Updates updates;
    for (size_t j = 0; options.resident && j < targets.size(); ++j)
      updates.emplace_back(targets[j].get(), results[count + j].get());
    auto split = placement_detail::split_by_device(results, traced_from,
                                                   options.compile.device.value_or(Device::cpu()), updates);
    const TensorList outputs(split.results.begin(), split.results.begin() + count),
        next(split.results.begin() + count, split.results.end());
    if (split.placed_elsewhere && !program && options.compile.device.value_or(Device::cpu()) == Device::cpu())
      reject("tensors placed on another device need C or LLVM on the CPU: their CPU programs cannot run as "
             "assembly kernels");
    const auto owners = state_owners(split.parts, outputs, next);
    TensorList own_next;
    std::vector<size_t> own_targets;
    for (size_t j = 0; j < targets.size(); ++j)
      if (!owners[j]) {
        own_targets.push_back(j);
        own_next.push_back(next[j]);
      }
    TensorList own = outputs;
    own.insert(own.end(), own_next.begin(), own_next.end());
    auto work = part_work(split.parts, own, next, owners);
    for (size_t p = 0; p < work.size(); ++p) {
      if (work[p].outputs.empty() && work[p].targets.empty())
        continue;
      const CompileOptions where = part_options(split.parts[p].device);
      plan.parts.push_back({trace_program(where, program_detail::generate_options(where), placeholders,
                                          work[p].outputs, work[p].targets, work[p].next),
                            std::move(work[p].handoff)});
    }
    if (program)
      plan.execution = trace_program(options.compile, *program, placeholders, outputs, own_targets, own_next);
    else
      plan.execution = trace_kernels(placeholders, split.results, count);
    reject_stale_state_reads(plan);
    for (const auto &placeholder : placeholders)
      TensorAccess::release_storage(*placeholder);
    if (options.resident)
      upload_state(plan);
    return plan;
  }

  template <class P, class F> static void each_program(P &plan, F &&f) {
    for (auto &part : plan.parts)
      f(part.program);
    if (auto *own = std::get_if<Program>(&plan.execution))
      f(*own);
  }

  // For each write_back tensor of a resident function, the part that keeps
  // it on its device: the one whose handoff is the tensor's new value, or for
  // a tensor the function leaves unchanged, the one part that reads it.
  std::vector<std::optional<size_t>> state_owners(const std::vector<placement_detail::Part> &parts,
                                                  const TensorList &outputs, const TensorList &next) const {
    std::vector<std::optional<size_t>> owners(next.size());
    if (!options.resident || parts.empty())
      return owners;
    std::unordered_set<const Tensor *> own_reads;
    add_arrays_read(outputs, own_reads);
    std::vector<std::unordered_set<const Tensor *>> part_reads(parts.size());
    for (size_t p = 0; p < parts.size(); ++p)
      add_arrays_read(parts[p].values, part_reads[p]);
    for (size_t j = 0; j < next.size(); ++j) {
      const Tensor *target = options.write_back[j].get();
      const bool unchanged = next[j].get() == target && !own_reads.contains(target);
      size_t readers = 0;
      for (size_t p = 0; p < parts.size(); ++p) {
        if (std::find(parts[p].handoff.begin(), parts[p].handoff.end(), next[j]) != parts[p].handoff.end())
          owners[j] = p;
        readers += unchanged && part_reads[p].contains(target);
      }
      for (size_t p = 0; readers == 1 && p < parts.size(); ++p)
        if (part_reads[p].contains(target))
          owners[j] = p;
    }
    return owners;
  }

  struct PartWork {
    TensorList outputs, handoff, next;
    std::vector<size_t> targets;
  };

  // What each part computes: the values that a later part or the function's
  // own execution reads, then the new values of the state it owns.
  static std::vector<PartWork> part_work(const std::vector<placement_detail::Part> &parts,
                                         const TensorList &own, const TensorList &next,
                                         const std::vector<std::optional<size_t>> &owners) {
    std::vector<PartWork> work(parts.size());
    std::unordered_set<const Tensor *> read;
    if (!parts.empty())
      add_arrays_read(own, read);
    for (size_t p = parts.size(); p-- > 0;) {
      const auto &[device, values, handoff] = parts[p];
      for (size_t i = 0; i < values.size(); ++i)
        if (read.contains(handoff[i].get())) {
          work[p].outputs.push_back(values[i]);
          work[p].handoff.push_back(handoff[i]);
        }
      for (size_t j = 0; j < next.size(); ++j)
        if (owners[j] == p) {
          work[p].targets.push_back(j);
          const auto computed = std::find(handoff.begin(), handoff.end(), next[j]);
          work[p].next.push_back(computed == handoff.end() ? next[j] : values[size_t(computed - handoff.begin())]);
        }
      add_arrays_read(work[p].outputs, read);
      add_arrays_read(work[p].next, read);
    }
    return work;
  }

  CompileOptions part_options(Device device) const {
    CompileOptions where = device;
    where.graph = options.compile.graph;
    if (device == options.compile.device.value_or(Device::cpu())) {
      where.backend = options.compile.backend;
      where.native = options.compile.native;
      where.cuda = options.compile.cuda;
      where.nerve = options.compile.nerve;
    }
    return where;
  }

  void reject_stale_state_reads(const Plan &plan) const {
    const auto &targets = options.write_back;
    each_program(plan, [&](const Program &reader) {
      for (size_t j = 0; options.resident && j < targets.size(); ++j) {
        if (std::any_of(reader.updates.begin(), reader.updates.end(),
                        [&](const Update &update) { return update.target == j; }))
          continue;
        for (const auto &value : reader.executor.plan().values)
          if (value.input == targets[j])
            reject("resident write_back tensor " + std::to_string(j) +
                   " is read on another device than the one that computes its new value, where a call "
                   "would see its stale host value");
      }
    });
  }

  std::shared_ptr<cuda_detail::CapturedCopies> captured_for(const CompileOptions &where) {
    const Device device = where.device.value_or(Device::cpu());
    if (device.kind() != Device::Kind::CUDA)
      return nullptr;
    auto &copies = captured[device.ordinal()];
    if (!copies)
      copies = std::make_shared<cuda_detail::CapturedCopies>(
          where.cuda.context ? *where.cuda.context : CudaContext::create(device.ordinal()));
    return copies;
  }

  // One program on one device: its outputs, and the new value next[i] of
  // write_back tensor updated[i].
  Program trace_program(const CompileOptions &where, const GenerateOptions &generate,
                        const TensorList &placeholders, const TensorList &outputs,
                        const std::vector<size_t> &updated, const TensorList &next_values) {
    const size_t count = outputs.size();
    TensorList results = outputs;
    results.insert(results.end(), next_values.begin(), next_values.end());
    auto planned = program_detail::plan_program(results, generate);
    TensorList targets;
    for (size_t j : updated)
      targets.push_back(options.write_back[j]);
    const bool cpu = generate.backend == genType::C || generate.backend == genType::LLVM,
               resident = options.resident;
    const auto captured = captured_for(where);
    auto copy = [&](ValueId id) {
      return program_detail::append_program_copy(planned, id, generate);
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
    CompileOptions compile = where;
    if (captured)
      compile.cuda.context = captured->context;
    if (const auto search = compile_search()) {
      compile.device = compile.device.value_or(Device::cpu());
      for (auto &stage : planned.stages)
        stage.kernel.viz_id = viz::reserve_kernel_id();
      schedule_search_detail::search_program(planned, compile, *search);
    }
    // After the search, which runs each stage as a kernel with an output of its own.
    if (options.in_place_states.value_or(generate.backend != genType::CUDA))
      program_detail::scatter_states_in_place(planned, swaps);
    std::vector<bool> is_state(planned.values.size(), false);
    for (ValueId id : state)
      if (id != no_value)
        is_state[id] = true;
    std::vector<ValueId> held;
    if (cpu && resident)
      held = state;
    std::vector<ValueId> captured_values;
    if (captured) {
      for (ValueId id = 0; id < planned.values.size(); ++id)
        if (planned.values[id].input && !inputs[id] && !(resident && is_state[id]))
          captured_values.push_back(id);
    }
    const auto before = source_capture::last_id;
    program_detail::ProgramExecutor executor(
        std::move(planned), compile, std::move(swaps),
        cpu ? program_detail::InputStorage::Borrowed : program_detail::InputStorage::Owned, held,
        captured, captured_values);
    std::vector<Update> updates;
    for (size_t j = 0; j < updated.size(); ++j)
      updates.push_back({updated[j], state[j], writes[j]});
    return {std::move(executor), cpu, std::move(inputs), std::move(updates), std::move(is_state), false,
            before + 1, source_capture::last_id};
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
    each_program(plan, [&](const Program &program) {
      if (options.resident && !program.uploaded)
        throw std::logic_error("function jit: retry upload_state() before calling");
    });
    auto read = [&](const Program &program) {
      auto uploaded = uploads(program, inputs);
      std::vector<Storage> spans;
      for (const auto &u : uploaded)
        spans.push_back(u.data);
      unread(spans, written);
      return uploaded;
    };
    std::vector<std::vector<program_detail::ProgramUpload>> part_reads;
    for (const auto &part : plan.parts)
      part_reads.push_back(read(part.program));
    // Checked before a part runs: a part that updates a state in place has
    // written it by the time a later check would reject the call.
    auto *program = std::get_if<Program>(&plan.execution);
    std::vector<program_detail::ProgramUpload> uploaded;
    if (program)
      uploaded = read(*program);
    for (size_t p = 0; p < plan.parts.size(); ++p) {
      auto &[part, handoff] = plan.parts[p];
      std::vector<program_detail::ProgramDownload> handed;
      for (size_t i = 0; i < handoff.size(); ++i)
        handed.push_back({part.executor.plan().results[i], handoff[i]->values()});
      run_uncommitted(part, part_reads[p], std::move(handed), {});
    }
    if (program) {
      std::vector<program_detail::ProgramDownload> downloads, writes;
      for (size_t i = 0; i < outputs.size(); i++)
        downloads.push_back({program->executor.plan().results[i], outputs[i]->values()});
      if (!options.resident)
        for (const Update &update : program->updates)
          if (update.next != no_value)
            writes.push_back({update.next, write_back[update.target]->values()});
      run_uncommitted(*program, uploaded, std::move(downloads), writes);
      each_program(plan, [](Program &ran) { ran.executor.commit(); });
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
    for (auto &part : plan.parts)
      part.program.executor.commit();
  }

  // A call commits its programs together once all of them have run, so a
  // failure in one leaves every program's state as it was.
  void run_uncommitted(Program &program, const std::vector<program_detail::ProgramUpload> &uploaded,
                       std::vector<program_detail::ProgramDownload> downloads,
                       const std::vector<program_detail::ProgramDownload> &writes) {
    source_capture::Profile profile(source_capture::Kind::Function, program.first_id, program.last_id);
    std::vector<program_detail::ProgramUpload> compared, rewritten;
    for (const auto &upload : uploaded)
      (program.is_state[upload.value] ? rewritten : compared).push_back(upload);
    auto &executor = program.executor;
    if (program.cpu) {
      executor.run(options.resident ? compared : uploaded, downloads);
      executor.download(writes);
      return;
    }
    if (!options.resident)
      executor.upload_inputs(rewritten);
    executor.upload_inputs(compared, true);
    executor.run();
    downloads.insert(downloads.end(), writes.begin(), writes.end());
    executor.download(downloads);
  }

  void upload_state(Plan &plan) {
    const auto targets = this->targets(plan);
    each_program(plan, [&](Program &program) {
      std::vector<program_detail::ProgramUpload> uploads;
      for (const Update &update : program.updates)
        uploads.push_back({update.state, targets[update.target]});
      program.uploaded = false;
      if (!uploads.empty())
        program.executor.upload_inputs(uploads);
      program.uploaded = true;
    });
  }

  void download_state(Plan &plan) {
    each_program(plan, [](const Program &program) {
      if (!program.uploaded)
        throw std::logic_error("function jit: retry upload_state() before downloading");
    });
    this->targets(plan);
    const auto &write_back = options.write_back;
    size_t holders = 0;
    each_program(plan, [&](const Program &program) { holders += !program.updates.empty(); });
    // One program's download is all or nothing. State on several devices is
    // downloaded beside the host tensors first, so a download that fails
    // leaves all of them as they were.
    std::vector<std::vector<float>> staged(holders > 1 ? write_back.size() : 0);
    each_program(plan, [&](Program &program) {
      if (program.updates.empty())
        return;
      std::vector<program_detail::ProgramDownload> downloads;
      for (const Update &update : program.updates) {
        if (staged.empty()) {
          downloads.push_back({update.state, write_back[update.target]->values()});
          continue;
        }
        staged[update.target].resize(static_cast<size_t>(write_back[update.target]->numel()));
        downloads.push_back({update.state, staged[update.target]});
      }
      program.executor.download(downloads);
    });
    for (size_t j = 0; j < staged.size(); ++j)
      std::copy(staged[j].begin(), staged[j].end(), write_back[j]->values().begin());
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
       (options.compile.backend.value_or(default_backend(device)) == Backend::C ||
        options.compile.backend.value_or(default_backend(device)) == Backend::LLVM))) {
    try {
      impl->program = program_detail::generate_options(options.compile);
    } catch (const std::invalid_argument &e) {
      reject(e.what());
    }
  }
  if (options.resident && !impl->program)
    reject("a resident function needs C or LLVM on the CPU, CUDA, Nerve or WebGPU");
  if (options.in_place_states && !options.resident)
    reject("in_place_states needs a resident function, which keeps its state in the program");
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
    throw std::logic_error("function jit: C, LLVM, CUDA, Nerve and resident WebGPU functions run as one program, not kernels");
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
  impl.captured.clear();
}

const program_detail::ProgramPlan *
FunctionAccess::plan(const CompiledFunction &function,
                     const std::vector<std::vector<int>> &shapes) {
  const Plan *plan = function.checked().find_float32(shapes);
  const Program *program = plan ? std::get_if<Program>(&plan->execution) : nullptr;
  return program ? &program->executor.plan() : nullptr;
}

std::vector<const program_detail::ProgramPlan *>
FunctionAccess::parts(const CompiledFunction &function,
                      const std::vector<std::vector<int>> &shapes) {
  std::vector<const program_detail::ProgramPlan *> plans;
  if (const Plan *plan = function.checked().find_float32(shapes))
    for (const DevicePart &part : plan->parts)
      plans.push_back(&part.program.executor.plan());
  return plans;
}
