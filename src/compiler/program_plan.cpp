#include "compiler/program_plan.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/schedule_internal.hpp"
#include "render/cstyle.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace program_detail {
namespace {
[[noreturn]] void invalid(const std::string &message) {
  throw std::invalid_argument("program plan: " + message);
}

bool program_backend(genType backend) {
  return backend == genType::C || backend == genType::LLVM || backend == genType::CUDA ||
         backend == genType::WGSL;
}

bool leaf(const IOp &node) {
  return node.op == Op::ARRAY || node.op == Op::CONST;
}

IOpPtr materialization(const std::vector<int> &shape) {
  auto placeholder = std::make_shared<Tensor>(Op::ARRAY, shape);
  auto array = std::make_shared<IOp>();
  array->op = Op::ARRAY;
  array->dtype = Dtype::FLOAT;
  array->id = placeholder->id;
  array->shape = shape;
  array->tensor = std::move(placeholder);
  return array;
}

std::unordered_map<const IOp *, IOpPtr>
cut_stage(const IOpPtr &root, const std::unordered_map<const IOp *, IOpPtr> &materialized) {
  std::unordered_map<const IOp *, IOpPtr> cloned;
  std::vector<std::pair<IOpPtr, bool>> stack{{root, false}};
  while (!stack.empty()) {
    auto [node, done] = std::move(stack.back());
    stack.pop_back();
    if (cloned.count(node.get()))
      continue;
    if (leaf(*node)) {
      cloned.emplace(node.get(), node);
      continue;
    }
    if (node != root) {
      if (auto found = materialized.find(node.get()); found != materialized.end()) {
        cloned.emplace(node.get(), found->second);
        continue;
      }
    }
    if (!done) {
      stack.emplace_back(node, true);
      for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
        if (!cloned.count(it->get()))
          stack.emplace_back(*it, false);
      continue;
    }
    auto result = std::make_shared<IOp>(*node);
    result->src.clear();
    for (const auto &source : node->src)
      result->src.push_back(cloned.at(source.get()));
    cloned.emplace(node.get(), std::move(result));
  }
  return cloned;
}

ValueId append_stage(ProgramPlan &result, const StagePlan &own,
                     std::unordered_map<const Tensor *, ValueId> &inputs,
                     std::unordered_map<const IOp *, IOpPtr> &materialized,
                     const GenerateOptions &options) {
  const auto cut = cut_stage(own.value, materialized);
  StagePlan local{cut.at(own.value.get()), own.compute ? cut.at(own.compute.get()) : nullptr,
                  0, {}, own.schedule, own.reason};
  GenerateOptions stage_options = options;
  const std::string summary = stage_summary(local);
  std::string label = stage_name(options.kernel_name, result.stages.size()) + '_' + summary;
  stage_options.kernel_name =
      options.backend == genType::CUDA ? options.kernel_name + '_' + summary : label;
  auto kernel = kernel_detail::render_plan(
      schedule_detail::one_stage_plan(std::move(local), options.backend,
                                      sum_order(options.schedule, options.backend)),
      stage_options);
  const ValueId destination = result.values.size();
  result.values.push_back({own.value->shape, {}});
  ProgramStage stage{std::move(kernel), {}, no_value, std::move(label)};
  for (const auto &binding : stage.kernel.bindings) {
    if (binding.role == BufferRole::Input)
      stage.binding_values.push_back(inputs.at(binding.input.get()));
    else if (binding.role == BufferRole::Output)
      stage.binding_values.push_back(destination);
    else
      stage.binding_values.push_back(no_value);
  }
  result.stages.push_back(std::move(stage));

  auto array = materialization(own.value->shape);
  inputs.emplace(array->tensor.get(), destination);
  materialized.emplace(own.value.get(), std::move(array));
  return destination;
}
}

size_t value_bytes(const ProgramValue &value) {
  const auto elements = static_cast<size_t>(checked_numel(value.shape));
  const StorageType type = value.input ? value.input->storage_type() : StorageType::F32;
  if (elements > (static_cast<size_t>(-1) - 7) / storage_bits(type))
    throw std::invalid_argument("program: value size overflows");
  return storage_size(type, elements);
}

std::string stage_summary(const StagePlan &stage) {
  const IOp &node = stage.compute ? *stage.compute : *stage.value;
  std::string what = node.op == Op::REDUCE ? "reduce_" + reduce_kind_to_str(node.reduction.kind)
                     : node.op == Op::ARRAY ? "copy"
                                            : op_to_str(node.op);
  // std::tolower follows the C locale, which can map 'I' outside ASCII.
  for (char &c : what)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  std::string shape;
  for (int dim : stage.value->shape)
    shape += (shape.empty() ? "" : "x") + std::to_string(dim);
  return what + '_' + (shape.empty() ? "scalar" : shape);
}

ProgramPlan plan_program(const std::vector<std::shared_ptr<Tensor>> &outputs,
                         const GenerateOptions &options) {
  if (!program_backend(options.backend))
    invalid("only C, LLVM, CUDA and WGSL backends are supported");
  if (options.schedule != ScheduleMode::Baseline &&
      options.schedule != ScheduleMode::Default)
    invalid("unsupported schedule");
  if (options.x86_abi != X86ABI::SystemV && options.x86_abi != X86ABI::Windows)
    invalid("unsupported x86 ABI");
  validate_kernel_name(options.kernel_name);

  viz::KernelTrace trace(options);
  ComputationGraph graph;
  std::vector<IOpPtr> roots;
  roots.reserve(outputs.size());
  for (const auto &output : outputs) {
    if (!output)
      invalid("cannot lower a null output");
    roots.push_back(graph.lower(output));
  }
  trace.lowered(graph, outputs, roots);
  if (options.optimize) {
    graph.optimize_forest(roots, trace.rewrites());
    trace.optimized();
  }
  const auto order = schedule_detail::validate_forest(roots);
  const auto stages = schedule_detail::partition_forest(
      roots, order, options.backend, options.schedule, trace.partitions(roots));
  std::vector<IOpPtr> stored;
  for (const auto &stage : stages)
    stored.push_back(stage.value);
  trace.partitioned(roots, stored);

  ProgramPlan result;
  std::unordered_map<const IOp *, ValueId> values;
  std::unordered_map<const Tensor *, ValueId> inputs;
  for (const auto &node : order) {
    if (node->op != Op::ARRAY)
      continue;
    if (!node->tensor || node->tensor->shape != node->shape)
      invalid("external ARRAY lost its Tensor");
    auto [entry, fresh] = inputs.emplace(node->tensor.get(), result.values.size());
    if (fresh)
      result.values.push_back({node->shape, node->tensor});
    values.emplace(node.get(), entry->second);
  }

  std::unordered_map<const IOp *, IOpPtr> materialized;
  for (const auto &stage : stages)
    values.emplace(stage.value.get(), append_stage(result, stage, inputs, materialized, options));
  for (const auto &root : roots)
    result.results.push_back(values.at(root.get()));
  trace.finish(result);
  return result;
}

ProgramPlan kernel_program(const KernelPlan &kernel, const GenerateOptions &options) {
  ProgramPlan result;
  std::unordered_map<const Tensor *, ValueId> inputs;
  for (const auto &spec : kernel.buffer_specs)
    if (spec.role == BufferRole::Input) {
      auto [entry, fresh] = inputs.emplace(spec.source->tensor.get(), result.values.size());
      if (fresh)
        result.values.push_back({spec.shape, spec.source->tensor});
    }
  std::unordered_map<const IOp *, IOpPtr> materialized;
  ValueId last = no_value;
  for (const auto &stage : kernel.stages)
    last = append_stage(result, stage, inputs, materialized, options);
  result.results.push_back(last);
  return result;
}

void validate_program(const ProgramPlan &plan) {
  std::vector<bool> available(plan.values.size(), false), updated(plan.values.size(), false),
      held(plan.values.size(), false);
  std::unordered_set<const Tensor *> inputs;
  for (ValueId id = 0; id < plan.values.size(); ++id) {
    const auto &value = plan.values[id];
    checked_numel(value.shape);
    if (value.input) {
      if (value.input->op != Op::ARRAY || value.input->shape != value.shape)
        invalid("external value metadata does not match its ARRAY");
      if (!inputs.insert(value.input.get()).second)
        invalid("external ARRAY appears in more than one value");
      available[id] = true;
    }
  }
  for (size_t index = 0; index < plan.stages.size(); ++index) {
    const auto &stage = plan.stages[index];
    const auto &kernel = stage.kernel;
    if (!program_backend(kernel.backend))
      invalid("stage has an unsupported backend");
    if (kernel.x86_abi != X86ABI::SystemV && kernel.x86_abi != X86ABI::Windows)
      invalid("stage has an unsupported x86 ABI");
    if (index && kernel.backend != plan.stages[0].kernel.backend)
      invalid("stages have different backends");
    validate_kernel_name(kernel.kernel_name);
    validate_plan(kernel.plan, kernel.backend);
    if (kernel.bindings.size() != kernel.plan.buffer_specs.size() ||
        stage.binding_values.size() != kernel.bindings.size())
      invalid("stage binding coverage is incomplete");
    const bool in_place = std::any_of(kernel.plan.stages.begin(), kernel.plan.stages.end(), [](const StagePlan &s) {
      return s.schedule.kind == ScheduleKind::ScatterInPlace;
    });
    if (in_place != (stage.updates != no_value))
      invalid("exactly an in-place scatter stage updates an external value");
    if (in_place) {
      const ValueId state = stage.updates;
      const auto &table = kernel.plan.stages[0].compute->src[2];
      if (state >= plan.values.size() || !plan.values[state].input || updated[state] ||
          plan.values[state].input != table->tensor || plan.values[state].shape != table->shape)
        invalid("in-place stage does not scatter into its own external value");
      updated[state] = true;
    }
    ValueId destination = no_value;
    for (size_t argument = 0; argument < kernel.bindings.size(); ++argument) {
      const auto &binding = kernel.bindings[argument];
      const auto &spec = kernel.plan.buffer_specs[argument];
      const ValueId id = stage.binding_values[argument];
      if (binding.argument_index != argument || binding.role != spec.role ||
          binding.shape != spec.shape)
        invalid("stage binding metadata does not match its ordinary plan");
      kernel_detail::check_binding_layout(binding, "program plan: stage " + std::to_string(index));
      if (binding.role == BufferRole::Scratch) {
        if (id != no_value || binding.input)
          invalid("scratch must remain local to its stage");
        continue;
      }
      if (id >= plan.values.size() || plan.values[id].shape != binding.shape)
        invalid("stage maps to an absent or incompatible global value");
      if (binding.role == BufferRole::Input) {
        if (!binding.input || binding.input != spec.source->tensor ||
            binding.input->op != Op::ARRAY || binding.input->shape != binding.shape)
          invalid("stage input lost its ordinary ARRAY binding");
        if (!available[id])
          invalid("stage reads a value before its producer");
        if (updated[id])
          invalid("stage reads an external value that a stage updated in place");
        if (plan.values[id].input && plan.values[id].input != binding.input)
          invalid("stage input maps to a different external ARRAY");
      } else if (binding.role == BufferRole::Output) {
        if (destination != no_value || binding.input || available[id])
          invalid("stage output is duplicated or overwrites an available value");
        destination = id;
      } else {
        invalid("stage has an unknown binding role");
      }
    }
    if (destination == no_value)
      invalid("stage has no global output");
    available[destination] = true;
    held[destination] = in_place;
  }
  for (ValueId id : plan.results) {
    if (id >= available.size() || !available[id])
      invalid("result has no available value");
    if (updated[id] || held[id])
      invalid("result is a value that a stage updates in place");
  }
  for (bool ready : available)
    if (!ready)
      invalid("global value has no producer");
}

void scatter_states_in_place(ProgramPlan &plan,
                             std::span<const std::pair<ValueId, ValueId>> states) {
  auto reads = [](const IOpPtr &from, const Tensor *tensor) {
    std::unordered_set<const IOp *> seen;
    std::vector<const IOp *> pending{from.get()};
    while (!pending.empty()) {
      const IOp *node = pending.back();
      pending.pop_back();
      if (!seen.insert(node).second)
        continue;
      if (node->op == Op::ARRAY && node->tensor.get() == tensor)
        return true;
      for (const auto &source : node->src)
        pending.push_back(source.get());
    }
    return false;
  };
  auto is_result = [&](ValueId id) {
    return std::find(plan.results.begin(), plan.results.end(), id) != plan.results.end();
  };
  for (auto [state, next] : states) {
    if (state >= plan.values.size() || next >= plan.values.size() || is_result(state) || is_result(next))
      continue;
    const auto &input = plan.values[state].input;
    if (!input || input->storage_type() != StorageType::F32)
      continue;
    size_t at = plan.stages.size();
    bool read_later = false;
    for (size_t s = 0; s < plan.stages.size(); ++s)
      for (const auto &binding : plan.stages[s].kernel.bindings) {
        const ValueId id = plan.stages[s].binding_values[binding.argument_index];
        if (binding.role == BufferRole::Output && id == next)
          at = s;
        read_later = read_later || (binding.role == BufferRole::Input && id == state && s > at);
      }
    if (at == plan.stages.size() || read_later)
      continue;
    ProgramStage &stage = plan.stages[at];
    const GeneratedKernel &copying = stage.kernel;
    if (stage.updates != no_value || copying.plan.stages.size() != 1 ||
        !schedule_detail::is_scatter_stage(copying.plan.stages[0]))
      continue;
    StagePlan local = copying.plan.stages[0];
    const IOp &scatter = *local.compute;
    const int ids = checked_numel(scatter.src[0]->shape);
    if (ids == 0 || ids > scatter.shape[scatter.axis] || scatter.src[2]->op != Op::ARRAY ||
        scatter.src[2]->tensor != input || reads(scatter.src[0], input.get()) ||
        reads(scatter.src[1], input.get()))
      continue;
    local.schedule = {ScheduleKind::ScatterInPlace};
    local.reason = "in-place scatter of a resident state";
    GenerateOptions options;
    options.backend = copying.backend;
    options.kernel_name = copying.kernel_name;
    options.x86_abi = copying.x86_abi;
    options.schedule = copying.schedule;
    auto kernel = kernel_detail::render_plan(
        schedule_detail::one_stage_plan(std::move(local), options.backend,
                                        sum_order(options.schedule, options.backend)),
        options);
    kernel.viz_id = copying.viz_id;
    std::vector<ValueId> binding_values;
    for (const auto &binding : kernel.bindings) {
      ValueId id = next;
      for (const auto &old : copying.bindings)
        if (binding.role == BufferRole::Input && old.role == BufferRole::Input && old.input == binding.input)
          id = stage.binding_values[old.argument_index];
      binding_values.push_back(id);
    }
    stage = {std::move(kernel), std::move(binding_values), state, std::move(stage.label)};
  }
}

ValueId append_program_copy(ProgramPlan &plan, ValueId source,
                            const GenerateOptions &options) {
  if (source >= plan.values.size())
    invalid("copy source is absent");
  if (!program_backend(options.backend))
    invalid("copy requires a C, LLVM, CUDA or WGSL backend");
  if (options.schedule != ScheduleMode::Baseline &&
      options.schedule != ScheduleMode::Default)
    invalid("unsupported schedule");
  if (options.x86_abi != X86ABI::SystemV && options.x86_abi != X86ABI::Windows)
    invalid("unsupported x86 ABI");
  validate_kernel_name(options.kernel_name);
  if (!plan.stages.empty() && plan.stages[0].kernel.backend != options.backend)
    invalid("copy backend differs from the program");
  auto placeholder = materialization(plan.values[source].shape);
  if (plan.values[source].input)
    placeholder->tensor = plan.values[source].input;
  auto local = plan_stages(placeholder, options.backend, options.schedule);
  GenerateOptions stage_options = options;
  const std::string summary = stage_summary(local.stages.at(0));
  std::string label = stage_name(options.kernel_name, plan.stages.size()) + '_' + summary;
  stage_options.kernel_name =
      options.backend == genType::CUDA ? options.kernel_name + '_' + summary : label;
  ProgramStage stage{kernel_detail::render_plan(std::move(local), stage_options),
                     {},
                     no_value,
                     std::move(label)};
  const ValueId destination = plan.values.size();
  for (const auto &binding : stage.kernel.bindings)
    stage.binding_values.push_back(binding.role == BufferRole::Input
                                      ? source : destination);
  ProgramValue value{plan.values[source].shape, {}};
  plan.values.reserve(plan.values.size() + 1);
  plan.stages.reserve(plan.stages.size() + 1);
  plan.values.push_back(std::move(value));
  plan.stages.push_back(std::move(stage));
  return destination;
}
}
