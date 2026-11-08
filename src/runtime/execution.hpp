#ifndef EXECUTION_HPP
#define EXECUTION_HPP

#include "runtime/jit.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/webgpu/jit.hpp"
#include <cstddef>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <vector>

class Device {
public:
  enum class Kind { CPU, CUDA, WebGPU };

  static constexpr Device cpu() noexcept { return Device(Kind::CPU, 0); }
  static Device cuda(int ordinal = 0);
  // Ordinal 0 is the high-performance adapter; see webgpu_adapters().
  static Device webgpu(int ordinal = 0);
  // "cpu", "cuda", "cuda:N", "webgpu" or "webgpu:N". Throws
  // std::invalid_argument for anything else.
  static Device parse(std::string_view text);

  constexpr Kind kind() const noexcept { return kind_; }
  constexpr int ordinal() const noexcept { return ordinal_; }
  bool operator==(const Device &) const noexcept = default;

private:
  constexpr Device(Kind kind, int ordinal) noexcept
      : kind_(kind), ordinal_(ordinal) {}
  Kind kind_;
  int ordinal_;
};

// The device an expression compiles for when CompileOptions::device is unset:
// the one INTELLECT_DEVICE names, in Device::parse's spelling, or the CPU.
// `intellect run --device` sets INTELLECT_DEVICE for the program it runs.
// Throws std::invalid_argument when INTELLECT_DEVICE is malformed.
Device default_device();
// The backend a device runs when CompileOptions::backend is unset: C on the
// CPU, CUDA on CUDA and WGSL on WebGPU.
Backend default_backend(Device device);

// Graph-to-source controls only. Device/backend are selected by CompileOptions.
struct GraphCompileOptions {
  std::string kernel_name = "kernel";
  bool optimize = true;
  X86ABI x86_abi = native_x86_abi;
  ScheduleMode schedule = ScheduleMode::Baseline;
};

// No ordinal here: CompileOptions::device is the only device selector.
struct CudaExecutionOptions {
  std::optional<CudaContext> context;
  bool reuse_device_buffers = true;
  bool reuse_scratch = false;
  CudaTuneOptions tune;
  bool graphs = false; // CudaJitOptions::graphs
  bool stage_timing = false; // CudaJitOptions::stage_timing
};

struct CompileOptions {
  // Unset: default_device() for expressions; for a GeneratedKernel, ordinal
  // 0 of the device its backend runs on.
  std::optional<Device> device;
  std::optional<Backend> backend;
  // Unset uses graph defaults. Any supplied graph options require an expression.
  std::optional<GraphCompileOptions> graph;
  JitOptions native;
  CudaExecutionOptions cuda;

  CompileOptions() = default;
  // Intentional implicit conversion for compile(expression, Device::cpu()).
  CompileOptions(Device selected) : device(selected) {}
};

class Kernel {
public:
  // where names the caller in `intellect inspect`, `profile`, and `bench`.
  static Kernel compile(const std::shared_ptr<Tensor> &output,
                        const CompileOptions & = {},
                        std::source_location where = std::source_location::current());
  static Kernel compile(GeneratedKernel kernel,
                        const CompileOptions & = {},
                        std::source_location where = std::source_location::current());
  ~Kernel() noexcept;
  Kernel(Kernel &&) noexcept;
  Kernel &operator=(Kernel &&) noexcept;
  Kernel(const Kernel &) = delete;
  Kernel &operator=(const Kernel &) = delete;

  Device device() const;
  Backend backend() const;
  const GeneratedKernel &generated() const;
  void bind_input(size_t argument_index, std::span<const float> values);
  void bind_input(size_t argument_index, std::shared_ptr<const Tensor> input);
  void reset_inputs();
  void run_into(std::span<float> output) const;
  std::vector<float> run() const;

  // Throws for CPU kernels. The executor cannot be replaced through this view.
  const CudaJitKernel &cuda() const;
  // Throws unless the kernel runs on WebGPU.
  const WebGpuKernel &webgpu() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit Kernel(std::unique_ptr<Impl>);
  const Impl &checked() const;
};

#endif
