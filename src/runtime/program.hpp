#ifndef INTELLECT_PROGRAM_HPP
#define INTELLECT_PROGRAM_HPP

#include "runtime/execution.hpp"
#include "compiler/program_plan.hpp"
#include <memory>
#include <span>
#include <utility>

namespace cuda_detail {
class CapturedCopies;
}

namespace program_detail {
GenerateOptions generate_options(const CompileOptions &);

struct ProgramUpload {
  ValueId value;
  std::span<const std::byte> data;
};

struct ProgramDownload {
  ValueId value;
  std::span<float> data;
};

enum class InputStorage { Owned, Borrowed };

class ProgramExecutor {
public:
  ProgramExecutor(ProgramPlan, const CompileOptions &,
                  std::vector<std::pair<ValueId, ValueId>> state_swaps = {},
                  InputStorage = InputStorage::Owned, std::span<const ValueId> owned_inputs = {},
                  std::shared_ptr<cuda_detail::CapturedCopies> captured = {},
                  std::span<const ValueId> captured_values = {});
  ~ProgramExecutor() noexcept;
  ProgramExecutor(ProgramExecutor &&) noexcept;
  ProgramExecutor &operator=(ProgramExecutor &&) noexcept;
  ProgramExecutor(const ProgramExecutor &) = delete;
  ProgramExecutor &operator=(const ProgramExecutor &) = delete;

  const ProgramPlan &plan() const;
  void upload_inputs(std::span<const ProgramUpload>, bool skip_unchanged = false);
  void download(std::span<const ProgramDownload>) const;
  void run();
  void execute(std::span<const ProgramUpload> forced_uploads,
               std::span<const ProgramUpload> cached_uploads,
               std::span<const ProgramDownload> outputs);
  void sync() const;
  void run(std::span<const ProgramUpload> inputs, std::span<const ProgramDownload> results);
  void commit() noexcept;
  const CudaTimings &cuda_timings() const;
  const CudaGraphInfo &cuda_graphs() const;
  const NerveTimings &nerve_timings() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked();
  const Impl &checked() const;
};
}

class CompiledFunction;
struct FunctionAccess {
  static const program_detail::ProgramPlan *plan(const CompiledFunction &,
                                                 const std::vector<std::vector<int>> &shapes);
  static std::vector<const program_detail::ProgramPlan *>
  parts(const CompiledFunction &, const std::vector<std::vector<int>> &shapes);
};
#endif
