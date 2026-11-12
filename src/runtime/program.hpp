#ifndef INTELLECT_PROGRAM_HPP
#define INTELLECT_PROGRAM_HPP

#include "runtime/execution.hpp"
#include "compiler/program_plan.hpp"
#include <memory>
#include <span>
#include <utility>

// Internal execution interface shared by the CPU oracle and the resident CUDA
// and WebGPU paths.
// The executor owns storage, except for borrowed inputs; no caller Tensor
// graph or values are modified.
namespace program_detail {
GenerateOptions generate_options(const CompileOptions &);

struct ProgramUpload {
  ValueId value;
  std::span<const float> data;
};

struct ProgramDownload {
  ValueId value;
  std::span<float> data;
};

// Owned inputs are copied into executor storage by each upload. Borrowed
// inputs, CPU only, have no executor storage: run(inputs) reads the caller's
// spans in place, so each run names every input.
enum class InputStorage { Owned, Borrowed };

class ProgramExecutor {
public:
  ProgramExecutor(ProgramPlan, const CompileOptions &,
                  std::vector<std::pair<ValueId, ValueId>> state_swaps = {},
                  InputStorage = InputStorage::Owned);
  ~ProgramExecutor() noexcept;
  ProgramExecutor(ProgramExecutor &&) noexcept;
  ProgramExecutor &operator=(ProgramExecutor &&) noexcept;
  ProgramExecutor(const ProgramExecutor &) = delete;
  ProgramExecutor &operator=(const ProgramExecutor &) = delete;

  const ProgramPlan &plan() const;
  // Construction leaves inputs uninitialized. Upload only external input IDs.
  void upload(ValueId, std::span<const float>);
  // Copies a batch synchronously. CUDA waits once and may skip byte-identical
  // inputs; explicit state/checkpoint uploads use the default forced copy.
  void upload_inputs(std::span<const ProgramUpload>, bool skip_unchanged = false);
  void download(ValueId, std::span<float>) const;
  // All or nothing: validates every entry first, and on any failure leaves
  // every destination unchanged.
  void download(std::span<const ProgramDownload>) const;
  void run();
  // Borrowed inputs: names every input, read in place. Each span must hold its
  // value and stay unchanged until run returns; inputs cannot be downloaded.
  // Owned inputs: upload_inputs(inputs) with a forced copy, then run().
  void run(std::span<const ProgramUpload> inputs);
  // Borrowed inputs only: run(inputs), but each listed result is written
  // straight into its span instead of executor storage, so it cannot be
  // downloaded afterwards. Results must be distinct produced values, and no
  // span may overlap an input or another span.
  void run(std::span<const ProgramUpload> inputs, std::span<const ProgramDownload> results);
  // Publishes the fixed state swaps once, only after a successful run. No-op
  // before a run or after an upload. Readback does not invalidate readiness.
  void commit() noexcept;
  const CudaTimings &cuda_timings() const;
  const CudaGraphInfo &cuda_graphs() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked();
  const Impl &checked() const;
};
} // namespace program_detail

class CompiledFunction;
// For training steps built on jit(): the cached C, CUDA or WebGPU program for these
// input shapes, or null. The pointer lives as long as CompiledFunction::kernels() says.
struct FunctionAccess {
  static const program_detail::ProgramPlan *plan(const CompiledFunction &,
                                                 const std::vector<std::vector<int>> &shapes);
};
#endif
