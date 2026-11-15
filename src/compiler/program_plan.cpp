#include "compiler/program_plan.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/schedule_internal.hpp"
#include "render/cstyle.hpp"
#include "viz/trace.hpp"
#include <functional>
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
  return backend == genType::C || backend == genType::CUDA || backend == genType::WGSL;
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

IOpPtr cut_stage(const IOpPtr &root,
                 const std::unordered_map<const IOp *, IOpPtr> &materialized) {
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
  return cloned.at(root.get());
}

std::string program_stage_name(const std::string &prefix, size_t k,
                               const KernelPlan &local) {
  if (local.stages.size() != 1)
    throw std::logic_error("program partition did not produce one ordinary stage");
  return stage_name(prefix, k) + '_' + stage_summary(local.stages[0]);
}

// One stage per root, in order; each reads the earlier roots through
// placeholders. adjust may change a root's one-stage plan before it renders.
void append_stages(ProgramPlan &result, const std::vector<IOpPtr> &roots,
                   std::unordered_map<const Tensor *, ValueId> &inputs,
                   std::unordered_map<const IOp *, ValueId> &values,
                   const GenerateOptions &options,
                   const std::function<void(size_t, StagePlan &)> &adjust = {}) {
  std::unordered_map<const IOp *, IOpPtr> materialized;
  for (const auto &root : roots) {
    auto cut = cut_stage(root, materialized);
    auto local = plan_stages(cut, options.backend, options.schedule);
    GenerateOptions stage_options = options;
    stage_options.kernel_name =
        program_stage_name(options.kernel_name, result.stages.size(), local);
    if (adjust) {
      adjust(result.stages.size(), local.stages[0]);
      validate_plan(local, options.backend, sum_order(options.schedule, options.backend));
    }
    auto kernel = kernel_detail::render_plan(std::move(local), stage_options);
    const ValueId destination = result.values.size();
    result.values.push_back({root->shape, {}});
    values.emplace(root.get(), destination);
    ProgramStage stage{std::move(kernel), {}};
    for (const auto &binding : stage.kernel.bindings) {
      if (binding.role == BufferRole::Input)
        stage.binding_values.push_back(inputs.at(binding.input.get()));
      else if (binding.role == BufferRole::Output)
        stage.binding_values.push_back(destination);
      else
        stage.binding_values.push_back(no_value);
    }
    result.stages.push_back(std::move(stage));

    auto array = materialization(root->shape);
    inputs.emplace(array->tensor.get(), destination);
    materialized.emplace(root.get(), std::move(array));
  }
}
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
    invalid("only C, CUDA and WGSL backends are supported");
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
  trace.partitioned(roots, stages);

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

  append_stages(result, stages, inputs, values, options);
  for (const auto &root : roots)
    result.results.push_back(values.at(root.get()));
  trace.finish(result);
  return result;
}

ProgramPlan kernel_program(const KernelPlan &kernel, const GenerateOptions &options) {
  ProgramPlan result;
  std::unordered_map<const Tensor *, ValueId> inputs;
  std::unordered_map<const IOp *, ValueId> values;
  for (const auto &spec : kernel.buffer_specs)
    if (spec.role == BufferRole::Input) {
      auto [entry, fresh] = inputs.emplace(spec.source->tensor.get(), result.values.size());
      if (fresh)
        result.values.push_back({spec.shape, spec.source->tensor});
    }
  std::vector<IOpPtr> roots;
  for (const auto &stage : kernel.stages)
    roots.push_back(stage.value);
  append_stages(result, roots, inputs, values, options, [&](size_t s, StagePlan &local) {
    const StagePlan &own = kernel.stages[s];
    const auto same = [](const IOpPtr &a, const IOpPtr &b) {
      return !a == !b && (!a || (a->op == b->op && a->shape == b->shape));
    };
    if (!same(local.compute, own.compute) || !same(local.value, own.value))
      throw std::invalid_argument("kernel stage " + std::to_string(s) +
                                  " is another stage on its own");
    local.schedule = own.schedule;
    local.reason = own.reason;
  });
  result.results.push_back(values.at(kernel.stages.back().value.get()));
  return result;
}

void validate_program(const ProgramPlan &plan) {
  std::vector<bool> available(plan.values.size(), false);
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
    ValueId destination = no_value;
    for (size_t argument = 0; argument < kernel.bindings.size(); ++argument) {
      const auto &binding = kernel.bindings[argument];
      const auto &spec = kernel.plan.buffer_specs[argument];
      const ValueId id = stage.binding_values[argument];
      const size_t numel = static_cast<size_t>(checked_numel(spec.shape));
      if (binding.argument_index != argument || binding.role != spec.role ||
          binding.dtype != Dtype::FLOAT || binding.shape != spec.shape ||
          binding.numel != numel || binding.byte_size != numel * sizeof(float))
        invalid("stage binding metadata does not match its ordinary plan");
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
  }
  for (ValueId id : plan.results)
    if (id >= available.size() || !available[id])
      invalid("result has no available value");
  for (bool ready : available)
    if (!ready)
      invalid("global value has no producer");
}

ValueId append_program_copy(ProgramPlan &plan, ValueId source,
                            const GenerateOptions &options) {
  if (source >= plan.values.size())
    invalid("copy source is absent");
  if (!program_backend(options.backend))
    invalid("copy requires a C, CUDA or WGSL backend");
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
  stage_options.kernel_name =
      program_stage_name(options.kernel_name, plan.stages.size(), local);
  ProgramStage stage{kernel_detail::render_plan(std::move(local), stage_options), {}};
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
