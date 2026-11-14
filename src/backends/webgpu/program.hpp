#ifndef WEBGPU_PROGRAM_HPP
#define WEBGPU_PROGRAM_HPP

#include "compiler/program_plan.hpp"
#include "runtime/program.hpp"
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace webgpu_detail {
struct ProgramLayout {
  std::vector<size_t> buffer_bytes;
  std::vector<std::optional<size_t>> value_buffers;
  std::vector<bool> owns_buffer;
  struct Launch {
    const KernelLaunch *launch;
    std::vector<size_t> buffers;
    std::vector<size_t> bytes;
  };
  std::vector<Launch> launches;
};
ProgramLayout lay_out(const program_detail::ProgramPlan &plan,
                      std::span<const std::pair<program_detail::ValueId, program_detail::ValueId>> swaps);

class ProgramExecutor {
public:
  ProgramExecutor(const program_detail::ProgramPlan &plan, int adapter,
                  std::vector<std::pair<program_detail::ValueId, program_detail::ValueId>> swaps = {});
  ~ProgramExecutor() noexcept;
  ProgramExecutor(ProgramExecutor &&) noexcept;
  ProgramExecutor &operator=(ProgramExecutor &&) noexcept;
  ProgramExecutor(const ProgramExecutor &) = delete;
  ProgramExecutor &operator=(const ProgramExecutor &) = delete;

  void upload_inputs(std::span<const program_detail::ProgramUpload>, bool skip_unchanged = false);
  void download(std::span<const program_detail::ProgramDownload>) const;
  void run();
  void commit() noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked() const;
};
}

#endif
