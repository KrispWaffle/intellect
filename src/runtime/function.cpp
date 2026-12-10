#include "runtime/function.hpp"
#include "backends/cuda/program.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/placement.hpp"
#include "runtime/program.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "support/memory.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <array>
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
    t.storage_released_ = true;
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

struct DisjointIntervals {
  struct Range {
    std::uintptr_t start;
    std::size_t len;
  };
  std::vector<Range> ranges;

  void add(Storage s) {
    if (s.empty())
      return;
    ranges.push_back({reinterpret_cast<std::uintptr_t>(s.data()), s.size()});
  }

  void finalize() {
    std::sort(ranges.begin(), ranges.end(),
              [](Range a, Range b) { return a.start < b.start; });
    size_t out = 0;
    for (const Range &r : ranges) {
      if (out > 0 && r.start - ranges[out - 1].start <= ranges[out - 1].len) {
        const std::size_t gap = r.start - ranges[out - 1].start;
        if (r.len > ranges[out - 1].len - gap)
          ranges[out - 1].len = gap + r.len;
      } else {
        ranges[out++] = r;
      }
    }
    ranges.resize(out);
  }

  bool overlaps(Storage s) const {
    if (s.empty() || ranges.empty())
      return false;
    const auto x = reinterpret_cast<std::uintptr_t>(s.data());
    const std::size_t x_len = s.size();
    auto it = std::upper_bound(ranges.begin(), ranges.end(), x,
                               [](std::uintptr_t addr, Range r) { return addr < r.start; });
    if (it != ranges.begin()) {
      const Range &prev = *(it - 1);
      if (x - prev.start < prev.len)
        return true;
    }
    if (it != ranges.end() && it->start - x < x_len)
      return true;
    return false;
  }
};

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

struct StaticInput {
  ValueId value;
  const Tensor *tensor;
  Storage span;
  bool has_span = false;
  bool is_state = false;
};

struct DynamicInput {
  ValueId value;
  size_t input_index;
  size_t compared_slot;
  size_t all_slot;
};

struct StaticTarget {
  const Tensor *tensor;
  Storage span;
  bool has_span = false;
};

struct Program {
  program_detail::ProgramExecutor executor;
  bool cpu = false;
  std::vector<std::optional<size_t>> inputs;
  std::vector<Update> updates;
  std::vector<bool> is_state;
  bool uploaded = false;
  std::uint64_t first_id = 0, last_id = 0;

  std::vector<StaticInput> static_inputs;
  std::vector<DynamicInput> dynamic_inputs;
  std::vector<program_detail::ProgramUpload> compared_scratch;
  std::vector<program_detail::ProgramUpload> rewritten_scratch;
  std::vector<program_detail::ProgramUpload> all_uploads_scratch;
  std::vector<program_detail::ProgramDownload> downloads_scratch;
  std::vector<program_detail::ProgramDownload> writes_scratch;
};

// A program that placed tensors move to their device. A call downloads its
// result i into handoff[i], which the programs after it read.
struct DevicePart {
  Program program;
  TensorList handoff;
  std::vector<program_detail::ProgramDownload> handed_scratch;
};

struct Plan {
  std::vector<std::vector<int>> input_shapes;
  std::vector<StorageType> input_storage;
  std::vector<std::vector<int>> output_shapes;
  std::vector<std::vector<int>> write_shapes;
  std::vector<DevicePart> parts;
  std::variant<Kernels, Program> execution;
  std::uint64_t last_used = 0;

  std::vector<StaticTarget> static_targets;
  bool all_targets_cached = false;
  DisjointIntervals static_target_intervals;
  DisjointIntervals static_read_intervals;
  std::vector<size_t> read_input_indices;
  std::vector<Storage> written_scratch;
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
    for (size_t i = 0; i < placeholders.size(); ++i) {
      if (placeholders[i]->op != Op::ARRAY || placeholders[i]->shape != shapes[i])
        reject("input " + std::to_string(i) + " placeholder was mutated during trace");
    }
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
      std::vector<program_detail::ProgramDownload> handed_scratch;
      handed_scratch.reserve(work[p].handoff.size());
      plan.parts.push_back({trace_program(where, program_detail::generate_options(where), placeholders,
                                          work[p].outputs, work[p].targets, work[p].next),
                            std::move(work[p].handoff), std::move(handed_scratch)});
    }
    if (program)
      plan.execution = trace_program(options.compile, *program, placeholders, outputs, own_targets, own_next);
    else
      plan.execution = trace_kernels(placeholders, split.results, count);
    reject_stale_state_reads(plan);
    for (const auto &placeholder : placeholders)
      TensorAccess::release_storage(*placeholder);
    populate_plan_cache(plan);
    if (options.resident)
      upload_state(plan);
    return plan;
  }

  void populate_plan_cache(Plan &plan) const {
    plan.written_scratch.reserve(plan.output_shapes.size());
    std::vector<Storage> target_spans;
    target_spans.reserve(options.write_back.size());
    plan.static_targets.reserve(options.write_back.size());
    bool all_have_span = true;
    for (const auto &target : options.write_back) {
      const bool has_span = target->has_storage();
      const Storage span = has_span ? target->bytes() : Storage{};
      plan.static_targets.push_back({target.get(), span, has_span});
      target_spans.push_back(span);
      if (!has_span)
        all_have_span = false;
    }
    if (all_have_span && !overlapping_index(target_spans)) {
      plan.all_targets_cached = true;
      for (Storage s : target_spans)
        plan.static_target_intervals.add(s);
      plan.static_target_intervals.finalize();
    }
    std::vector<bool> input_read(plan.input_shapes.size(), false);
    each_program(plan, [&](const Program &p) {
      for (const StaticInput &si : p.static_inputs)
        if (si.has_span)
          plan.static_read_intervals.add(si.span);
      for (const DynamicInput &di : p.dynamic_inputs)
        input_read[di.input_index] = true;
    });
    plan.static_read_intervals.finalize();
    for (size_t k = 0; k < input_read.size(); ++k)
      if (input_read[k])
        plan.read_input_indices.push_back(k);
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
    Program result{std::move(executor), cpu, std::move(inputs), std::move(updates),
                   std::move(is_state), false, before + 1, source_capture::last_id,
                   {}, {}, {}, {}, {}, {}, {}};
    const auto &values = result.executor.plan().values;
    const bool build_all = result.cpu && !options.resident;
    for (ValueId id = 0; id < values.size(); ++id) {
      if (!values[id].input)
        continue;
      if (const auto input = result.inputs[id]) {
        const size_t compared_slot = result.compared_scratch.size();
        result.compared_scratch.push_back({id, {}});
        size_t all_slot = 0;
        if (build_all) {
          all_slot = result.all_uploads_scratch.size();
          result.all_uploads_scratch.push_back({id, {}});
        }
        result.dynamic_inputs.push_back({id, *input, compared_slot, all_slot});
      } else {
        const Tensor *t = values[id].input.get();
        const bool has_span = t->has_storage();
        const Storage span = has_span ? t->bytes() : Storage{};
        const bool is_st = result.is_state[id];
        result.static_inputs.push_back({id, t, span, has_span, is_st});
        (is_st ? result.rewritten_scratch : result.compared_scratch).push_back({id, span});
        if (build_all)
          result.all_uploads_scratch.push_back({id, span});
      }
    }
    result.downloads_scratch.reserve(count + (options.resident ? 0 : result.updates.size()));
    if (build_all)
      result.writes_scratch.reserve(result.updates.size());
    return result;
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

  struct CallInputSpans {
    std::array<Storage, 8> inline_spans{};
    std::vector<Storage> heap_spans;
    size_t count = 0;

    std::span<const Storage> view() const noexcept {
      return count <= inline_spans.size() ? std::span<const Storage>(inline_spans.data(), count)
                                          : std::span<const Storage>(heap_spans.data(), count);
    }
    void clear() noexcept {
      heap_spans.clear();
      count = 0;
    }
    void push(Storage s) {
      if (count < inline_spans.size() && heap_spans.empty()) {
        inline_spans[count++] = s;
        return;
      }
      if (heap_spans.empty()) {
        heap_spans.reserve(inline_spans.size() * 2);
        heap_spans.insert(heap_spans.end(), inline_spans.begin(), inline_spans.end());
      }
      heap_spans.push_back(s);
      ++count;
    }
  };

  Plan &plan_for(const TensorList &inputs, CallInputSpans &input_spans) {
    for (size_t i = 0; i < inputs.size(); i++) {
      if (!inputs[i]) [[unlikely]]
        reject("input " + std::to_string(i) + " is null");
      input_spans.push(storage(*inputs[i], "input", i));
    }
    for (auto &p : plans) {
      if (p.input_shapes.size() != inputs.size())
        continue;
      bool match = true;
      for (size_t i = 0; i < inputs.size(); ++i) {
        if (p.input_storage[i] != inputs[i]->storage_type() ||
            p.input_shapes[i] != inputs[i]->shape) {
          match = false;
          break;
        }
      }
      if (match) {
        p.last_used = ++clock;
        return p;
      }
    }
    std::vector<std::vector<int>> shapes;
    std::vector<StorageType> types;
    shapes.reserve(inputs.size());
    types.reserve(inputs.size());
    for (const auto &input : inputs) {
      shapes.push_back(input->shape);
      types.push_back(input->storage_type());
    }
    Plan &traced = plan_for(std::move(shapes), std::move(types), &inputs);
    if (inputs.size() != traced.input_shapes.size())
      reject("expected " + std::to_string(traced.input_shapes.size()) +
             " inputs, got " + std::to_string(inputs.size()));
    input_spans.clear();
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (!inputs[i])
        reject("input " + std::to_string(i) + " is null");
      if (inputs[i]->shape != traced.input_shapes[i])
        reject("input " + std::to_string(i) + " has shape " + shape_to_str(inputs[i]->shape) +
               ", expected " + shape_to_str(traced.input_shapes[i]));
      if (inputs[i]->storage_type() != traced.input_storage[i])
        reject("input " + std::to_string(i) + " changed storage type during trace");
      input_spans.push(storage(*inputs[i], "input", i));
    }
    return traced;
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

  static void validate_static_inputs(const Program &program) {
    const auto &values = program.executor.plan().values;
    for (const StaticInput &si : program.static_inputs) {
      const Tensor &t = *si.tensor;
      if (t.shape != values[si.value].shape) [[unlikely]]
        reject("a captured tensor has shape " + shape_to_str(t.shape) + ", expected " +
               shape_to_str(values[si.value].shape));
      if (!si.has_span || t.op != Op::ARRAY || tensor_detail::storage_released(t)) [[unlikely]]
        (void)storage(t, "input");
    }
  }

  void fill_dynamic_inputs(Program &program, std::span<const Storage> input_spans) const {
    const bool fill_all = program.cpu && !options.resident;
    for (const DynamicInput &di : program.dynamic_inputs) {
      const Storage span = input_spans[di.input_index];
      program.compared_scratch[di.compared_slot].data = span;
      if (fill_all)
        program.all_uploads_scratch[di.all_slot].data = span;
    }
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

  void validate_targets(const Plan &plan, const std::vector<Storage> &written) const {
    if (plan.all_targets_cached) {
      for (size_t j = 0; j < plan.static_targets.size(); ++j) {
        const Tensor &t = *plan.static_targets[j].tensor;
        if (t.op != Op::ARRAY || t.shape != plan.write_shapes[j] ||
            tensor_detail::storage_released(t)) [[unlikely]] {
          (void)targets(plan);
          break;
        }
      }
      for (size_t i = 0; i < written.size(); ++i)
        if (plan.static_target_intervals.overlaps(written[i])) [[unlikely]]
          reject("output " + std::to_string(i) + " overlaps a write_back tensor");
      return;
    }
    const auto target_spans = targets(plan);
    for (size_t i = 0; i < written.size(); i++)
      for (Storage target : target_spans)
        if (overlaps(written[i], target))
          reject("output " + std::to_string(i) + " overlaps a write_back tensor");
  }

  void run(Plan &plan, const TensorList &inputs, std::span<const Storage> input_spans,
           const TensorList &outputs) {
    if (outputs.size() != plan.output_shapes.size()) [[unlikely]]
      reject("expected " + std::to_string(plan.output_shapes.size()) +
             " outputs, got " + std::to_string(outputs.size()));
    auto &written = plan.written_scratch;
    written.clear();
    for (size_t i = 0; i < outputs.size(); i++) {
      if (!outputs[i]) [[unlikely]]
        reject("output " + std::to_string(i) + " is null");
      if (outputs[i]->shape != plan.output_shapes[i]) [[unlikely]]
        reject("output " + std::to_string(i) + " has shape " + shape_to_str(outputs[i]->shape) +
               ", expected " + shape_to_str(plan.output_shapes[i]));
      const Storage s = float_storage(*outputs[i], "output", i);
      for (Storage other : written)
        if (overlaps(s, other)) [[unlikely]]
          reject("output " + std::to_string(i) + " overlaps another output");
      written.push_back(s);
    }
    validate_targets(plan, written);
    const auto &write_back = options.write_back;
    each_program(plan, [&](const Program &program) {
      if (options.resident && !program.uploaded)
        throw std::logic_error("function jit: retry upload_state() before calling");
    });
    for (const auto &part : plan.parts)
      validate_static_inputs(part.program);
    auto *program = std::get_if<Program>(&plan.execution);
    if (program)
      validate_static_inputs(*program);
    for (size_t i = 0; i < written.size(); ++i)
      if (plan.static_read_intervals.overlaps(written[i])) [[unlikely]]
        reject("output " + std::to_string(i) + " overlaps a tensor the function reads");
    for (size_t k : plan.read_input_indices)
      for (size_t i = 0; i < written.size(); ++i)
        if (overlaps(input_spans[k], written[i])) [[unlikely]]
          reject("output " + std::to_string(i) + " overlaps a tensor the function reads");
    if (!program)
      unread(reads(std::get<Kernels>(plan.execution), inputs), written);
    for (size_t p = 0; p < plan.parts.size(); ++p) {
      auto &[part, handoff, handed] = plan.parts[p];
      fill_dynamic_inputs(part, input_spans);
      handed.clear();
      for (size_t i = 0; i < handoff.size(); ++i)
        handed.push_back({part.executor.plan().results[i], handoff[i]->values()});
      run_uncommitted(part, handed, {});
    }
    if (program) {
      fill_dynamic_inputs(*program, input_spans);
      program->downloads_scratch.clear();
      for (size_t i = 0; i < outputs.size(); i++)
        program->downloads_scratch.push_back(
            {program->executor.plan().results[i], outputs[i]->values()});
      program->writes_scratch.clear();
      if (!options.resident) {
        auto &target_downloads =
            program->cpu ? program->writes_scratch : program->downloads_scratch;
        for (const Update &update : program->updates)
          if (update.next != no_value)
            target_downloads.push_back({update.next, write_back[update.target]->values()});
      }
      run_uncommitted(*program, program->downloads_scratch, program->writes_scratch);
      each_program(plan, [](Program &ran) { ran.executor.commit(); });
      return;
    }
    auto &kernels = std::get<Kernels>(plan.execution);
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
  void run_uncommitted(Program &program,
                       std::span<const program_detail::ProgramDownload> downloads,
                       std::span<const program_detail::ProgramDownload> writes) {
    source_capture::Profile profile(source_capture::Kind::Function, program.first_id, program.last_id);
    auto &executor = program.executor;
    if (program.cpu) {
      executor.run(options.resident ? program.compared_scratch : program.all_uploads_scratch, downloads);
      executor.download(writes);
      return;
    }
    const std::span<const program_detail::ProgramUpload> forced =
        options.resident ? std::span<const program_detail::ProgramUpload>{}
                         : std::span<const program_detail::ProgramUpload>(program.rewritten_scratch);
    executor.execute(forced, program.compared_scratch, downloads);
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
  Impl::CallInputSpans input_spans;
  Plan &plan = self.plan_for(inputs, input_spans);
  TensorList outputs;
  for (const auto &shape : plan.output_shapes)
    outputs.push_back(zeros(shape));
  self.run(plan, inputs, input_spans.view(), outputs);
  return outputs;
}

void CompiledFunction::call_into(const TensorList &inputs,
                                 const TensorList &outputs, std::source_location where) {
  source_capture::Site site(where);
  Impl &self = checked();
  viz::Scope scope("jit call");
  Impl::CallInputSpans input_spans;
  Plan &plan = self.plan_for(inputs, input_spans);
  self.run(plan, inputs, input_spans.view(), outputs);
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
