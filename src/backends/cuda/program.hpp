#ifndef CUDA_PROGRAM_HPP
#define CUDA_PROGRAM_HPP

#include "backends/cuda/jit.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/program.hpp"
#include <memory>
#include <span>
#include <utility>

namespace cuda_detail {
// Internal executor for an explicitly ordered program. Construction allocates
// storage but uploads nothing. All public operations are synchronous and use
// one CUDA stream; run() synchronizes once after the entire launch sequence.
// A successful run arms commit(), which swaps the fixed state pairs once.
// Calls and rebinding must not overlap; input tensors are not refreshed implicitly.
class ProgramExecutor {
public:
  ProgramExecutor(program_detail::ProgramPlan, CudaJitOptions,
                  std::vector<std::pair<program_detail::ValueId, program_detail::ValueId>> swaps = {});
  ~ProgramExecutor() noexcept;
  ProgramExecutor(ProgramExecutor &&) noexcept;
  ProgramExecutor &operator=(ProgramExecutor &&) noexcept;
  ProgramExecutor(const ProgramExecutor &) = delete;
  ProgramExecutor &operator=(const ProgramExecutor &) = delete;

  void upload(program_detail::ValueId, std::span<const float>);
  void upload_inputs(std::span<const program_detail::ProgramUpload>,
                     bool skip_unchanged = false);
  // Inputs and requested results remain readable. An intermediate whose slot
  // is reused must be included in plan.results to preserve it for readback.
  void download(program_detail::ValueId, std::span<float>) const;
  // Copies every value through host staging with one wait, so a failure
  // leaves every destination unchanged.
  void download(std::span<const program_detail::ProgramDownload>) const;
  void run();
  void commit() noexcept;
  // upload_ms sums successful explicit uploads since the preceding run; run()
  // preserves that sum, or reports zero when no upload preceded it. Execution
  // and stage samples describe the latest run; download_ms sums successful
  // readbacks since the latest run.
  const CudaTimings &timings() const;
  const CudaGraphInfo &graphs() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked() const;
};
}

#endif
