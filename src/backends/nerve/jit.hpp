#ifndef NERVE_JIT_HPP
#define NERVE_JIT_HPP

#include "backends/nerve/device.hpp"
#include "compiler/kernel.hpp"
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <vector>

struct NerveOptions {
  int device = 0;
  // Overrides `device`. Without one, each compile creates its own context.
  std::optional<NerveContext> context;
};
struct NerveDeviceInput {
  size_t argument_index;
  const NerveDeviceBuffer *buffer;
};

// Runs a CUDA kernel through NVIDIA's kernel module. Compiling builds device
// code with NVRTC, loads it, and prepares one launch descriptor per stage,
// each pointing at the next, so a run is one doorbell write however many
// stages there are, and returns when the last stage has finished.
//
// Tensor bindings are retained; borrowed spans must remain valid until
// reset/rebind or the last run. Operations on one context serialize. Do not
// run or rebind one kernel concurrently.
class NerveKernel {
public:
  // where names the caller in `intellect inspect`, `profile`, and `bench`.
  static NerveKernel compile(GeneratedKernel kernel, const NerveOptions & = {},
                          std::source_location where = std::source_location::current());
  ~NerveKernel() noexcept;
  NerveKernel(NerveKernel &&) noexcept;
  NerveKernel &operator=(NerveKernel &&) noexcept;
  NerveKernel(const NerveKernel &) = delete;
  NerveKernel &operator=(const NerveKernel &) = delete;

  const GeneratedKernel &generated() const;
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
  // Never reads host tensors or bind_input replacements.
  void run_device(std::span<const NerveDeviceInput> inputs, NerveDeviceBuffer &output) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit NerveKernel(std::unique_ptr<Impl>);
  const Impl &checked() const;
};

#endif
