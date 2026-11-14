#ifndef CUDA_PROGRAM_HPP
#define CUDA_PROGRAM_HPP

#include "backends/cuda/jit.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/program.hpp"
#include <memory>
#include <span>
#include <utility>

namespace cuda_detail {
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
  void download(program_detail::ValueId, std::span<float>) const;
  void download(std::span<const program_detail::ProgramDownload>) const;
  void run();
  void commit() noexcept;
  const CudaTimings &timings() const;
  const CudaGraphInfo &graphs() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked() const;
};
}

#endif
