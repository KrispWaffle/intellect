#ifndef CUDA_PROGRAM_HPP
#define CUDA_PROGRAM_HPP

#include "backends/cuda/jit.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/program.hpp"
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>

namespace cuda_detail {
struct CapturedCopy;

class CapturedCopies {
public:
  explicit CapturedCopies(CudaContext context) : context(std::move(context)) {}
  const CudaContext context;

private:
  friend class ProgramExecutor;
  std::unordered_map<const Tensor *, std::weak_ptr<CapturedCopy>> copies;
};

class ProgramExecutor {
public:
  ProgramExecutor(program_detail::ProgramPlan, CudaJitOptions,
                  std::vector<std::pair<program_detail::ValueId, program_detail::ValueId>> swaps = {},
                  std::shared_ptr<CapturedCopies> captured = {},
                  std::span<const program_detail::ValueId> captured_values = {});
  ~ProgramExecutor() noexcept;
  ProgramExecutor(ProgramExecutor &&) noexcept;
  ProgramExecutor &operator=(ProgramExecutor &&) noexcept;
  ProgramExecutor(const ProgramExecutor &) = delete;
  ProgramExecutor &operator=(const ProgramExecutor &) = delete;

  void upload_inputs(std::span<const program_detail::ProgramUpload>,
                     bool skip_unchanged = false);
  void download(std::span<const program_detail::ProgramDownload>) const;
  void run();
  void execute(std::span<const program_detail::ProgramUpload> forced_uploads,
               std::span<const program_detail::ProgramUpload> cached_uploads,
               std::span<const program_detail::ProgramDownload> outputs);
  void sync() const;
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
