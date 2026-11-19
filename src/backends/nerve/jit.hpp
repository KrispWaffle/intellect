#ifndef NERVE_JIT_HPP
#define NERVE_JIT_HPP

#include "backends/nerve/device.hpp"
#include "compiler/kernel.hpp"
#include <filesystem>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <vector>

struct NerveOptions {
  int device = 0;
  // Overrides `device`. Without one, each compile creates its own context.
  std::optional<NerveContext> context;
  // Cubins from earlier compiles, by any process. Empty disables disk caching;
  // cache errors never fail a compile.
  std::filesystem::path compile_cache_directory;
  // Each launch writes a GPU timestamp as it finishes, so timings().stage_ms
  // holds each launch's GPU time. A timed run waits for its launches.
  bool stage_timing = false;
};
struct NerveTimings {
  // With NerveOptions::stage_timing, one entry per launch of the last run, in
  // launch order; otherwise empty. Each spans the previous launch's end, or the
  // run's start, to this launch's end.
  std::vector<double> stage_ms;
};
struct NerveDeviceInput {
  size_t argument_index;
  const NerveDeviceBuffer *buffer;
};

// Tensor bindings are retained; borrowed spans must remain valid until
// reset/rebind or the last run. Operations on one context serialize. Do not
// run or rebind one kernel concurrently.
class NerveKernel {
public:
  // where names the caller in `intellect inspect`, `profile`, and `bench`.
  static NerveKernel compile(GeneratedKernel kernel, const NerveOptions & = {},
                          std::source_location where = std::source_location::current());
  // Hand-written CUDA source, checked as CudaJitKernel::compile_source checks it.
  // Inputs have no tensor: bind_input() each before run(), or use run_device().
  static NerveKernel compile_source(CudaSourceKernel source, const NerveOptions & = {},
                                    std::source_location where = std::source_location::current());
  ~NerveKernel() noexcept;
  NerveKernel(NerveKernel &&) noexcept;
  NerveKernel &operator=(NerveKernel &&) noexcept;
  NerveKernel(const NerveKernel &) = delete;
  NerveKernel &operator=(const NerveKernel &) = delete;

  const GeneratedKernel &generated() const;
  const NerveTimings &timings() const;
  NerveContext context() const;
  void bind_input(size_t argument_index, std::span<const float> values);
  void bind_input(size_t argument_index, std::shared_ptr<const Tensor> input);
  void reset_inputs();
  // Uploads the inputs that changed, runs, and downloads the output.
  void run_into(std::span<float> output) const;
  std::vector<float> run() const;
  // Runs on buffers that stay on the device. Pass exactly one NerveDeviceInput
  // per Input binding; every buffer must come from this kernel's context,
  // inputs must be initialized, and the output must not overlap an input.
  // Never reads host tensors or bind_input replacements. Returns once the
  // launches are queued, or with stage timing once they finish. Transfers,
  // run(), program calls, freeing a buffer or kernel, and a run_device that
  // changes a kernel's buffers wait for all queued launches first. All but
  // freeing throw the GPU error one of them met.
  void run_device(std::span<const NerveDeviceInput> inputs, NerveDeviceBuffer &output) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit NerveKernel(std::unique_ptr<Impl>);
  const Impl &checked() const;
  friend struct nerve_detail::ProgramAccess;
};

#endif
