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
// Where a program's values and its stages' scratch live. Inputs, results and
// the new values of state swaps own their buffers. Every other value and
// scratch binding is written once and shares a buffer with ones whose last
// read comes before that write, so no dispatch reads and writes one buffer.
// Needs no device.
struct ProgramLayout {
  std::vector<size_t> buffer_bytes;
  // Per value: its buffer, or none when nothing binds it and it owns none.
  std::vector<std::optional<size_t>> value_buffers;
  std::vector<bool> owns_buffer; // per value
  // Every stage's launches in order, each with the buffers it binds and
  // their sizes in wgsl_stage_bindings(launch) order.
  struct Launch {
    const KernelLaunch *launch;
    std::vector<size_t> buffers;
    std::vector<size_t> bytes;
  };
  std::vector<Launch> launches;
};
ProgramLayout lay_out(const program_detail::ProgramPlan &plan,
                      std::span<const std::pair<program_detail::ValueId, program_detail::ValueId>> swaps);

// Runs a program of WGSL stages through Dawn in the buffers lay_out gives.
// Construction builds every pipeline and allocates storage but uploads
// nothing. run() submits every dispatch in one compute pass and returns
// without waiting; download() waits for the values it reads. A successful run
// arms commit(), which copies each swap's new value into its state buffer on
// the device. Calls must not overlap.
class ProgramExecutor {
public:
  // plan must outlive the executor. adapter is a webgpu_adapters() ordinal.
  ProgramExecutor(const program_detail::ProgramPlan &plan, int adapter,
                  std::vector<std::pair<program_detail::ValueId, program_detail::ValueId>> swaps = {});
  ~ProgramExecutor() noexcept;
  ProgramExecutor(ProgramExecutor &&) noexcept;
  ProgramExecutor &operator=(ProgramExecutor &&) noexcept;
  ProgramExecutor(const ProgramExecutor &) = delete;
  ProgramExecutor &operator=(const ProgramExecutor &) = delete;

  // skip_unchanged skips an upload of a captured tensor's own storage while
  // that tensor's version matches its last upload, as WebGpuKernel does.
  void upload_inputs(std::span<const program_detail::ProgramUpload>, bool skip_unchanged = false);
  // Copies every value through one readback with one wait, so a failure
  // leaves every destination unchanged.
  void download(std::span<const program_detail::ProgramDownload>) const;
  void run();
  void commit() noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  Impl &checked() const;
};
} // namespace webgpu_detail

#endif
