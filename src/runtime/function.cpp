#include "runtime/function.hpp"
#include "cli/source_capture.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

[[noreturn]] static void reject(const std::string &msg) {
  throw std::invalid_argument("function jit: " + msg);
}

namespace {
struct Storage {
  const float *data;
  size_t bytes;
};

Storage storage(const Tensor &t, const std::string &what) {
  if (t.op != Op::ARRAY || !std::holds_alternative<float *>(t.data))
    reject(what + " must be an ARRAY tensor, not a lazy " + op_to_str(t.op) +
           " expression; compile it first");
  const float *data = std::get<float *>(t.data);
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

struct Plan {
  std::vector<std::vector<int>> input_shapes;
  std::vector<std::vector<int>> output_shapes;
  std::vector<Kernel> kernels;
  // Per kernel: (function input, binding argument_index) for each input
  // placeholder it reads. Other input bindings are tensors fn closed over.
  std::vector<std::vector<std::pair<size_t, size_t>>> arguments;
  // Per kernel: (earlier output, binding argument_index). These are internal
  // reads, distinct from caller inputs and live captured tensors.
  std::vector<std::vector<std::pair<size_t, size_t>>> dependencies;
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
  std::vector<Plan> plans;
  size_t traces = 0;
  std::uint64_t clock = 0;

  Plan trace(std::vector<std::vector<int>> shapes) {
    viz::Scope scope("jit trace");
    TensorList placeholders;
    for (const auto &shape : shapes)
      placeholders.push_back(zeros(shape));
    ++traces;
    TensorList outputs = fn(placeholders);
    if (outputs.empty())
      reject("the function returned no tensors");
    Plan plan;
    plan.input_shapes = std::move(shapes);
    TensorList materialized(outputs.size());
    const bool reuse = options.reuse_outputs &&
        options.compile.device.value_or(Device::cpu()) == Device::cpu() &&
        options.compile.backend.value_or(Backend::C) == Backend::C;
    for (size_t i = 0; i < outputs.size(); i++) {
      if (!outputs[i])
        reject("output " + std::to_string(i) + " is null");
      viz::Scope output("output " + std::to_string(i));
      auto expression = outputs[i];
      size_t producer = i;
      // A nonempty-axis reduction already materializes its nonleaf operand
      // before consuming it. Keep that rounding boundary and reduction order;
      // do not introduce materialization into arbitrary elementwise consumers.
      if (reuse && expression->op == Op::REDUCE &&
          expression->src.size() == 1 && !expression->reduction.axes.empty()) {
        for (size_t j = 0; j < i; ++j) {
          if (expression->src[0] != outputs[j] ||
              outputs[j]->op == Op::ARRAY || outputs[j]->op == Op::CONST)
            continue;
          const auto &bindings = plan.kernels[j].generated().bindings;
          // Keep expressions without ARRAY inputs on the original folding path.
          if (std::none_of(bindings.begin(), bindings.end(), [](const auto &b) {
                return b.role == BufferRole::Input;
              }))
            continue;
          producer = j;
          if (!materialized[j])
            materialized[j] = zeros(outputs[j]->shape);
          // Clone only the reduction root; caller-owned graphs stay untouched.
          auto reduction = tensor(0.0f);
          reduction->op = expression->op;
          reduction->shape = expression->shape;
          reduction->strides = expression->strides;
          reduction->numel = expression->numel;
          reduction->reduction = expression->reduction;
          reduction->src = {materialized[j]};
          expression = std::move(reduction);
          break;
        }
      }
      Kernel kernel = Kernel::compile(expression, options.compile);
      std::vector<std::pair<size_t, size_t>> arguments;
      std::vector<std::pair<size_t, size_t>> dependencies;
      for (const auto &b : kernel.generated().bindings) {
        if (producer < i && b.role == BufferRole::Input &&
            b.input == materialized[producer])
          dependencies.emplace_back(producer, b.argument_index);
        for (size_t j = 0; b.role == BufferRole::Input && j < placeholders.size(); j++)
          if (b.input == placeholders[j])
            arguments.emplace_back(j, b.argument_index);
      }
      plan.output_shapes.push_back(outputs[i]->shape);
      plan.kernels.push_back(std::move(kernel));
      plan.arguments.push_back(std::move(arguments));
      plan.dependencies.push_back(std::move(dependencies));
    }
    return plan;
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
    auto found = std::find_if(plans.begin(), plans.end(), [&](const Plan &p) {
      return p.input_shapes == shapes;
    });
    if (found == plans.end()) {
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

  // Every tensor the plan reads on this call, so outputs can be checked
  // against all kernels before any writes. Internal dependency placeholders
  // are excluded; output/output overlap is checked separately.
  static std::vector<Storage> reads(const Plan &plan, const TensorList &inputs) {
    std::vector<Storage> result;
    for (size_t k = 0; k < plan.kernels.size(); k++) {
      const auto &bindings = plan.kernels[k].generated().bindings;
      for (const auto &b : bindings) {
        if (b.role != BufferRole::Input)
          continue;
        const auto &dependencies = plan.dependencies[k];
        if (std::any_of(dependencies.begin(), dependencies.end(), [&](auto d) {
              return d.second == b.argument_index;
            }))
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

  void run(Plan &plan, const TensorList &inputs, const TensorList &outputs) {
    if (outputs.size() != plan.kernels.size())
      reject("expected " + std::to_string(plan.kernels.size()) +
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
    for (Storage read : reads(plan, inputs))
      for (size_t i = 0; i < written.size(); i++)
        if (overlaps(read, written[i]))
          reject("output " + std::to_string(i) +
                 " overlaps a tensor the function reads");
    for (size_t k = 0; k < plan.kernels.size(); k++) {
      Kernel &kernel = plan.kernels[k];
      Unbind unbind{kernel};
      for (auto [input, index] : plan.arguments[k])
        kernel.bind_input(index, std::shared_ptr<const Tensor>(inputs[input]));
      for (auto [output, index] : plan.dependencies[k])
        kernel.bind_input(index, std::shared_ptr<const Tensor>(outputs[output]));
      kernel.run_into(outputs[k]->values());
    }
  }
};

CompiledFunction::CompiledFunction(Function fn, FunctionOptions options)
    : impl(std::make_unique<Impl>()) {
  if (!fn)
    reject("the function is empty");
  if (!options.max_specializations)
    reject("max_specializations must be nonzero");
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

size_t CompiledFunction::traces() const { return checked().traces; }

size_t CompiledFunction::specializations() const {
  return checked().plans.size();
}

const std::vector<Kernel> *CompiledFunction::kernels(
    const std::vector<std::vector<int>> &input_shapes) const {
  for (const auto &plan : checked().plans)
    if (plan.input_shapes == input_shapes)
      return &plan.kernels;
  return nullptr;
}

void CompiledFunction::clear() { checked().plans.clear(); }
