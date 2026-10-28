#include "program_plan.hpp"
#include "kernel_internal.hpp"
#include "schedule_internal.hpp"
#include "render/cstyle.hpp"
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

bool leaf(const IOp &node) {
  return node.op == Op::ARRAY || node.op == Op::CONST;
}

// These operations remap indices or contain a recurrence. Their non-leaf
// operands must be materialized, as in the ordinary Baseline partitioner.
bool compute(const IOp &node) {
  return node.op == Op::MATMUL || node.op == Op::RESHAPE ||
         node.op == Op::PERMUTE ||
         (node.op == Op::REDUCE && !node.reduction.axes.empty());
}

// Ordinary input binding metadata, without allocating host array storage.
// Only program executors may use these leaves: their bindings are redirected
// to produced ValueIds rather than read through Tensor::data.
IOpPtr materialization(const std::vector<int> &shape) {
  auto placeholder = std::make_shared<Tensor>(0.0f);
  placeholder->op = Op::ARRAY;
  placeholder->shape = shape;
  placeholder->numel = checked_numel(shape);
  placeholder->strides = contiguous_strides(shape);
  placeholder->data = static_cast<float *>(nullptr);
  auto array = std::make_shared<IOp>();
  array->op = Op::ARRAY;
  array->dtype = Dtype::FLOAT;
  array->id = placeholder->id;
  array->shape = shape;
  array->tensor = std::move(placeholder);
  return array;
}

std::vector<IOpPtr> partition_forest(const std::vector<IOpPtr> &roots,
                                    const std::vector<IOpPtr> &order) {
  std::unordered_map<const IOp *, const IOp *> owner;
  for (const auto &root : roots)
    owner.emplace(root.get(), root.get());
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const IOp *node = it->get();
    if (leaf(*node))
      continue;
    const bool own = compute(*node);
    if (own)
      owner[node] = node;
    const IOp *stage = owner.at(node);
    for (const auto &source : node->src) {
      if (leaf(*source))
        continue;
      auto [entry, fresh] = owner.try_emplace(source.get(),
                                            own ? source.get() : stage);
      if (!fresh && (own || entry->second != stage))
        entry->second = source.get();
    }
  }
  std::vector<IOpPtr> stages;
  for (const auto &node : order) {
    const auto found = owner.find(node.get());
    if (node->op != Op::ARRAY && found != owner.end() &&
        found->second == node.get())
      stages.push_back(node);
  }
  return stages;
}

// A stage owns a cloned expression. Prior materializations become ordinary
// ARRAY leaves, so existing renderers and validators need no special cases.
IOpPtr cut_stage(const IOpPtr &root,
                 const std::unordered_map<const IOp *, IOpPtr> &materialized) {
  std::unordered_map<const IOp *, IOpPtr> cloned;
  std::vector<std::pair<IOpPtr, bool>> stack{{root, false}};
  while (!stack.empty()) {
    auto [node, done] = std::move(stack.back());
    stack.pop_back();
    if (cloned.count(node.get()))
      continue;
    if (node != root) {
      if (auto found = materialized.find(node.get()); found != materialized.end()) {
        cloned.emplace(node.get(), found->second);
        continue;
      }
    }
    if (leaf(*node)) {
      cloned.emplace(node.get(), node);
      continue;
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
} // namespace

ProgramPlan plan_program(const std::vector<std::shared_ptr<Tensor>> &outputs,
                         const GenerateOptions &options) {
  if (options.backend != genType::C && options.backend != genType::CUDA)
    invalid("only C and CUDA backends are supported");
  if (options.schedule != ScheduleMode::Baseline)
    invalid("only the Baseline schedule is supported");
  if (options.x86_abi != X86ABI::SystemV && options.x86_abi != X86ABI::Windows)
    invalid("unsupported x86 ABI");
  validate_kernel_name(options.kernel_name);

  ComputationGraph graph;
  std::vector<IOpPtr> roots;
  roots.reserve(outputs.size());
  for (const auto &output : outputs) {
    if (!output)
      invalid("cannot lower a null output");
    roots.push_back(graph.lower(output));
  }
  if (options.optimize)
    graph.optimize_forest(roots);
  const auto order = schedule_detail::validate_forest(roots);
  const auto stages = partition_forest(roots, order);

  ProgramPlan result;
  std::unordered_map<const IOp *, ValueId> values;
  std::unordered_map<const Tensor *, ValueId> inputs;
  std::unordered_map<const IOp *, IOpPtr> materialized;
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

  for (const auto &root : stages) {
    auto cut = cut_stage(root, materialized);
    auto local = plan_stages(cut, options.backend, ScheduleMode::Baseline);
    if (local.stages.size() != 1)
      throw std::logic_error("program partition did not produce one ordinary stage");
    GenerateOptions stage_options = options;
    stage_options.kernel_name += "_stage_" + std::to_string(result.stages.size());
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
  for (const auto &root : roots)
    result.results.push_back(values.at(root.get()));
  return result;
}

void validate_program(const ProgramPlan &plan) {
  std::vector<bool> available(plan.values.size(), false);
  std::unordered_set<const Tensor *> inputs;
  for (ValueId id = 0; id < plan.values.size(); ++id) {
    const auto &value = plan.values[id];
    const auto numel = checked_numel(value.shape);
    if (value.input) {
      if (value.input->op != Op::ARRAY || value.input->shape != value.shape ||
          value.input->numel != numel)
        invalid("external value metadata does not match its ARRAY");
      if (!inputs.insert(value.input.get()).second)
        invalid("external ARRAY appears in more than one value");
      available[id] = true;
    }
  }
  for (size_t index = 0; index < plan.stages.size(); ++index) {
    const auto &stage = plan.stages[index];
    const auto &kernel = stage.kernel;
    if (kernel.backend != genType::C && kernel.backend != genType::CUDA)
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
            binding.input->op != Op::ARRAY || binding.input->shape != binding.shape ||
            binding.input->numel != static_cast<int>(binding.numel))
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
  if (options.backend != genType::C && options.backend != genType::CUDA)
    invalid("copy requires a C or CUDA backend");
  if (options.schedule != ScheduleMode::Baseline)
    invalid("copy requires the Baseline schedule");
  if (options.x86_abi != X86ABI::SystemV && options.x86_abi != X86ABI::Windows)
    invalid("unsupported x86 ABI");
  validate_kernel_name(options.kernel_name);
  if (!plan.stages.empty() && plan.stages[0].kernel.backend != options.backend)
    invalid("copy backend differs from the program");
  auto placeholder = materialization(plan.values[source].shape);
  if (plan.values[source].input)
    placeholder->tensor = plan.values[source].input;
  GenerateOptions stage_options = options;
  stage_options.kernel_name += "_stage_" + std::to_string(plan.stages.size());
  auto local = plan_stages(placeholder, options.backend, ScheduleMode::Baseline);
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
} // namespace program_detail
