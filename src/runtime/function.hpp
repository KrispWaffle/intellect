#ifndef FUNCTION_HPP
#define FUNCTION_HPP

#include "runtime/execution.hpp"
#include <cstddef>
#include <functional>
#include <memory>
#include <source_location>
#include <utility>
#include <vector>

using TensorList = std::vector<std::shared_ptr<Tensor>>;

struct FunctionOptions {
  // Compiles every output kernel; set compile.cuda.graphs to replay each
  // kernel's launches as a CUDA graph.
  CompileOptions compile;
  // Plans kept per function, one per input-shape signature. A new signature
  // past the limit evicts the least recently called plan. Must be nonzero.
  size_t max_specializations = 16;
  // Opt in to CPU/C reuse for {y, sum(y)} and other direct, nonempty-axis
  // reductions of an exact earlier computed output. Reuses an existing
  // materialization boundary; other outputs/backends still recompute.
  bool reuse_outputs = false;

  FunctionOptions() = default;
  // Intentional implicit conversions for jit(fn, Device::cuda(0)).
  FunctionOptions(CompileOptions options) : compile(std::move(options)) {}
  FunctionOptions(Device device) : compile(device) {}
};

// Function-level JIT, like jax.jit or tinygrad's TinyJit. The first call with
// a list of input shapes traces fn on placeholder inputs of those shapes,
// compiles one Kernel per returned tensor and caches that plan. Later calls
// with the same shapes bind the new inputs and replay the plan without calling
// fn, rebuilding the graph or recompiling. Other shapes trace and compile again.
//
// Tracing only builds expressions: fn sees placeholder values, so any branch on
// input values or host state is frozen into the plan. ARRAY tensors fn closes
// over, such as parameters, stay live inputs that every call reads; tensors fn
// creates are constants of its trace. Outputs compile separately, so by default
// a subexpression shared by two outputs runs once per output. reuse_outputs
// enables the limited CPU reduction reuse described in FunctionOptions.
// Do not call one CompiledFunction concurrently.
class CompiledFunction {
public:
  using Function = std::function<TensorList(const TensorList &)>;

  explicit CompiledFunction(Function fn, FunctionOptions options = {});
  ~CompiledFunction() noexcept;
  CompiledFunction(CompiledFunction &&) noexcept;
  CompiledFunction &operator=(CompiledFunction &&) noexcept;
  CompiledFunction(const CompiledFunction &) = delete;
  CompiledFunction &operator=(const CompiledFunction &) = delete;

  // Inputs are contiguous ARRAY tensors. Returns a new ARRAY tensor per output.
  // A call that traces reports where as its kernels' source location.
  TensorList operator()(const TensorList &inputs,
                        std::source_location where = std::source_location::current());
  // Writes into existing ARRAY tensors with the output shapes. Outputs must not
  // share storage with each other or with any tensor the plan reads.
  void call_into(const TensorList &inputs, const TensorList &outputs,
                 std::source_location where = std::source_location::current());

  size_t traces() const; // calls of fn so far
  size_t specializations() const;
  // The cached plan's kernels in output order, or nullptr when these input
  // shapes have no plan. Inspection does not count as a call for eviction.
  const std::vector<Kernel> *
  kernels(const std::vector<std::vector<int>> &input_shapes) const;
  void clear();

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked() const;
};

inline CompiledFunction jit(CompiledFunction::Function fn,
                            FunctionOptions options = {}) {
  return CompiledFunction(std::move(fn), std::move(options));
}

#endif
