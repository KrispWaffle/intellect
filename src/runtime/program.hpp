#ifndef INTELLECT_PROGRAM_HPP
#define INTELLECT_PROGRAM_HPP

#include "runtime/execution.hpp"
#include "compiler/program_plan.hpp"
#include <memory>
#include <span>
#include <utility>

// Internal execution interface shared by the CPU oracle and resident CUDA path.
// The executor owns storage; no caller Tensor graph or values are modified.
namespace program_detail {
GenerateOptions generate_options(const CompileOptions &);

struct ProgramUpload {
  ValueId value;
  std::span<const float> data;
};

class ProgramExecutor {
public:
  ProgramExecutor(ProgramPlan, const CompileOptions &,
                  std::vector<std::pair<ValueId, ValueId>> state_swaps = {});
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
  void run();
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
#endif
