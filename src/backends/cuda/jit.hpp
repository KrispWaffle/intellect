#ifndef CUDA_JIT_HPP
#define CUDA_JIT_HPP

#include "compiler/kernel.hpp"
#include "backends/cuda/device.hpp"
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <vector>

namespace cuda_detail { struct ProgramAccess; }

struct CudaTuneOptions {
  bool enabled = false;
  std::chrono::milliseconds budget{250};
};
enum class CudaTuneState {
  Disabled, Pending, Skipped, Measured, CacheHit, Fallback
};
struct CudaTuneMeasurement {
  bool tiled;
  double execution_ms;
  size_t samples;
};
struct CudaTuneInfo {
  CudaTuneState state = CudaTuneState::Disabled;
  std::vector<CudaTuneMeasurement> measurements;
  size_t extra_compiles = 0;
  size_t validation_runs = 0;
  double elapsed_ms = 0;
  bool budget_exceeded = false;
  std::string reason;
};

struct CudaJitOptions {
  int device = 0;
  bool reuse_device_buffers = true;
  std::optional<CudaContext> context;
  bool reuse_scratch = false;
  CudaTuneOptions tune;
  // Captures the launch sequence as a CUDA graph and replays it with one
  // cuGraphLaunch. A run whose device pointers changed recaptures and updates
  // the graph in place, so graphs pay off when pointers stay put: retained
  // buffers for run/run_into, the same buffers for run_device.
  bool graphs = false;
  // Records an event after every launch so CudaTimings::stage_ms holds each
  // launch's GPU time. The extra events add a little overhead per launch.
  // Requires direct launches, so it cannot be combined with graphs.
  bool stage_timing = false;
  // PTX from earlier compiles, by any process. Empty disables disk caching;
  // cache errors never fail a compile. The CUDA driver keeps its own
  // PTX-to-device-code cache via CUDA_CACHE_PATH.
  std::filesystem::path compile_cache_directory;
};
// Graph activity since compile. Direct launches leave every count at zero.
struct CudaGraphInfo {
  size_t captures = 0;  // stream captures, including the first
  size_t updates = 0;   // captures applied to the existing executable graph
  size_t replays = 0;   // cuGraphLaunch calls
};
struct CudaDeviceInput {
  size_t argument_index;
  const CudaDeviceBuffer *buffer;
};
struct CudaScratchInfo {
  size_t logical_bytes = 0;
  size_t physical_bytes = 0;
  size_t allocations = 0;
  bool verified_access = false;
};
struct CudaAvailability {
  bool available;
  std::string reason;
};
struct CudaTimings {
  double nvrtc_ms = 0, module_load_ms = 0;
  double allocation_ms = 0, upload_ms = 0, execution_ms = 0, download_ms = 0;
  // One entry per launch with CudaJitOptions::stage_timing, otherwise empty.
  // Each spans the previous event to this launch's end, so it includes any
  // idle gap while the host was still issuing the launch.
  std::vector<double> stage_ms;
  // For a program, true only when every stage's PTX came from the cache.
  bool nvrtc_cache_hit = false;
};

// source defines extern "C" __global__ void entry(const float *in0, ..., float *out):
// one pointer per input, in order, then the output; each a contiguous float32 buffer.
// Every run launches entry<<<grid, block, shared_bytes>>> once.
struct CudaSourceKernel {
  std::string source;
  std::string entry;
  std::vector<std::vector<int>> inputs;
  std::vector<int> output;
  std::uint32_t grid = 0, block = 0;  // 0 is rejected, so an unset field never runs
  std::uint32_t shared_bytes = 0;     // dynamic shared memory
};

// Borrowed spans must remain valid until reset/rebind or the last run.
// Tensor bindings are retained. Do not run or rebind one object concurrently.
// Operations preserve the caller thread's entire CUDA context stack.
// Opt-in tuning can invalidate generated()/scratch_info() references on first run.
// Fetch selected metadata, including interior references, after that run.
// Successful tuning elapsed stops at selection; whole calls also retire the old
// module and perform the final requested execution.
class CudaJitKernel {
public:
  static CudaAvailability availability(int device = 0);
  static CudaJitKernel compile(GeneratedKernel, const CudaJitOptions & = {},
                              std::source_location = std::source_location::current());
  static CudaJitKernel compile(const std::shared_ptr<Tensor> &,
                              const GenerateOptions & = {genType::CUDA},
                              const CudaJitOptions & = {},
                              std::source_location = std::source_location::current());
  // Inputs have no tensor: bind_input() each before run(), or use run_device().
  static CudaJitKernel compile_source(CudaSourceKernel, const CudaJitOptions & = {},
                                      std::source_location = std::source_location::current());
  ~CudaJitKernel() noexcept;
  CudaJitKernel(CudaJitKernel &&) noexcept;
  CudaJitKernel &operator=(CudaJitKernel &&) noexcept;
  CudaJitKernel(const CudaJitKernel &) = delete;
  CudaJitKernel &operator=(const CudaJitKernel &) = delete;
  const GeneratedKernel &generated() const;
  const CudaTimings &timings() const;
  CudaContext context() const;
  const CudaScratchInfo &scratch_info() const;
  const CudaTuneInfo &tuning() const;
  const CudaGraphInfo &graphs() const;
  void bind_input(size_t, std::span<const float>);
  void bind_input(size_t, std::shared_ptr<const Tensor>);
  void reset_inputs();
  void run_device(std::span<const CudaDeviceInput> inputs,
                  CudaDeviceBuffer &output) const;
  void run_into(std::span<float>) const;
  // Diagnostic batch: upload changed inputs once, repeat the complete direct launch
  // sequence, and download once. execution_ms is the total for one event pair
  // around the batch, with no synchronization between repetitions. Inputs stay
  // fixed throughout. Requires 1..1,000,000 repetitions and rejects graphs,
  // stage timing, and autotuning. Normal run_into measurements are unchanged.
  void run_batched_into(std::span<float>, size_t repetitions) const;
  std::vector<float> run() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit CudaJitKernel(std::unique_ptr<Impl>);
  const Impl &checked() const;
  void run_into_impl(std::span<float>, size_t repetitions) const;
  static CudaJitKernel compile_impl(GeneratedKernel, const CudaJitOptions &,
                                    bool standalone_resources);
  friend struct cuda_detail::ProgramAccess;
};

#endif
