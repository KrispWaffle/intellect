#ifndef FUNCTION_HPP
#define FUNCTION_HPP

#include "runtime/execution.hpp"
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <source_location>
#include <utility>
#include <vector>

using TensorList = std::vector<std::shared_ptr<Tensor>>;

struct FunctionOptions {
  // Compiles one program for all outputs with C on the CPU, on CUDA or Nerve,
  // or on WebGPU when resident, and a kernel per output otherwise. On CUDA,
  // multi-launch programs replay as CUDA graphs by default when
  // compile.cuda.graphs is unset; reuse_device_buffers = false is rejected at
  // construction.
  CompileOptions compile;
  // Plans kept per function, one per input-shape signature. A new signature
  // past the limit evicts the least recently called plan. Must be nonzero.
  size_t max_specializations = 16;
  // Distinct ARRAY tensors the function updates, such as parameters and
  // optimizer state. fn returns its outputs followed by one new value per
  // tensor here, in this order. A call returns only the outputs, then writes
  // every new value into its tensor once the whole call has succeeded, so a
  // failed call changes none of them.
  TensorList write_back;
  // C on the CPU, CUDA, Nerve or WebGPU. The program keeps the write_back tensors'
  // values between calls, and calls neither read nor write their host storage:
  // download_state() and upload_state() are the only transfers. The state
  // lives in one plan, so every call must use the shapes of the first.
  bool resident = false;
  // Whether a resident function updates in place each write_back tensor whose
  // new value is a scatter into it (see scatter_states_in_place): the tensor
  // then has one buffer, and the scatter copies no table. Unset, C and WebGPU
  // programs do and CUDA and Nerve programs keep the copy, which costs them a
  // launch and leaves the table in the GPU's cache for the stages that read
  // it next. Needs resident.
  std::optional<bool> in_place_states;

  FunctionOptions() = default;
  // Intentional implicit conversions for jit(fn, Device::cuda(0)).
  FunctionOptions(CompileOptions options) : compile(std::move(options)) {}
  FunctionOptions(Device device) : compile(device) {}
};

// Function-level JIT, like jax.jit or tinygrad's TinyJit. The first call with
// a list of input shapes traces fn on placeholder inputs of those shapes,
// compiles the returned tensors and caches that plan: with C on the CPU, on
// CUDA, or on WebGPU when resident one program for all outputs, otherwise one
// Kernel per output. Later calls with the same shapes bind the new inputs and
// replay the plan without calling fn, rebuilding the graph or recompiling.
// Other shapes trace and compile again.
//
// Tracing only builds expressions: fn sees placeholder values, so any branch on
// input values or host state is frozen into the plan. ARRAY tensors fn closes
// over, such as parameters, stay live inputs that every call reads; tensors fn
// creates are constants of its trace. In a program, a subexpression shared by
// several outputs runs once per call. The CPU reads inputs and captured
// tensors in place. A CUDA, Nerve or WebGPU program uploads every input, but a
// captured tensor only after its version moved, so call values() again before
// each edit of one. Without
// a program, outputs compile separately, so a shared subexpression runs once
// per output.
//
// FunctionOptions::write_back turns fn into an update, in the spirit of
// jax.jit's donate_argnums: a training step returns {loss, new_w, ...} and
// each call assigns new_w to w. Every new value reads the old state.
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
  // share storage with each other, with any tensor the plan reads or with a
  // write_back tensor. After a failed call, output values are unspecified.
  void call_into(const TensorList &inputs, const TensorList &outputs,
                 std::source_location where = std::source_location::current());

  // Traces and compiles the plan for these input shapes now, if it has none,
  // without running it. A resident function also uploads its state.
  void compile(const std::vector<std::vector<int>> &input_shapes,
               std::source_location where = std::source_location::current());
  // Resident functions only; others throw std::logic_error. download_state()
  // copies the program's write_back values to the host tensors together.
  // upload_state() replaces them with the host tensors' current values,
  // discarding updates not yet downloaded. Before the first call both do
  // nothing, because the first call uploads. After a failed upload, calls and
  // downloads throw std::logic_error until upload_state() succeeds.
  void download_state();
  void upload_state();

  size_t traces() const; // calls of fn so far
  size_t specializations() const;
  // Inspect the cached plan for float32 inputs of these shapes, or nullptr
  // when they have none. Inspection does not count as a call for eviction. kernels() lists an
  // ASM or WebGPU plan's kernels in output order, then one per write_back
  // tensor, and throws std::logic_error for a program; the CUDA and Nerve
  // accessors throw std::logic_error for functions on another device. A returned pointer stays
  // valid while its plan is cached: calls that add plans keep it, and eviction
  // of that plan, clear() or destroying the function that holds the plans ends
  // it. Moving a function moves its plans.
  const std::vector<Kernel> *
  kernels(const std::vector<std::vector<int>> &input_shapes) const;
  const CudaTimings *
  cuda_timings(const std::vector<std::vector<int>> &input_shapes) const;
  const CudaGraphInfo *
  cuda_graphs(const std::vector<std::vector<int>> &input_shapes) const;
  const NerveTimings *
  nerve_timings(const std::vector<std::vector<int>> &input_shapes) const;
  void clear();

private:
  friend struct FunctionAccess;
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked() const;
};

inline CompiledFunction jit(CompiledFunction::Function fn,
                            FunctionOptions options = {}) {
  return CompiledFunction(std::move(fn), std::move(options));
}

#endif
