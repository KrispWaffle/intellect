#ifndef WEBGPU_JIT_HPP
#define WEBGPU_JIT_HPP

#include "backends/webgpu/device.hpp"
#include "compiler/kernel.hpp"
#include <memory>
#include <source_location>
#include <span>
#include <vector>

struct WebGpuOptions {
  int device = 0; // adapter ordinal, as webgpu_adapters() lists them
};

// Runs a WGSL kernel through Dawn. Compiling creates one compute pipeline per
// stage and allocates every buffer once; scratch buffers whose lifetimes do
// not overlap share storage. Each run uploads the current inputs, dispatches
// every stage in one compute pass, and reads the output back.
//
// Tensor bindings are retained; borrowed spans must remain valid until
// reset/rebind or the last run. Do not run or rebind one kernel concurrently.
class WebGpuKernel {
public:
  // where names the caller in `intellect inspect`, `profile`, and `bench`.
  static WebGpuKernel compile(GeneratedKernel kernel, const WebGpuOptions & = {},
                              std::source_location where = std::source_location::current());
  ~WebGpuKernel() noexcept;
  WebGpuKernel(WebGpuKernel &&) noexcept;
  WebGpuKernel &operator=(WebGpuKernel &&) noexcept;
  WebGpuKernel(const WebGpuKernel &) = delete;
  WebGpuKernel &operator=(const WebGpuKernel &) = delete;

  const GeneratedKernel &generated() const;
  void bind_input(size_t argument_index, std::span<const float> values);
  void bind_input(size_t argument_index, std::shared_ptr<const Tensor> input);
  void reset_inputs();
  void run_into(std::span<float> output) const;
  std::vector<float> run() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit WebGpuKernel(std::unique_ptr<Impl>);
  const Impl &checked() const;
};

#endif
