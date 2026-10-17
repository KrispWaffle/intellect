#ifndef CUDA_JIT_HPP
#define CUDA_JIT_HPP

#include "kernel.hpp"
#include <memory>
#include <span>
#include <string>
#include <vector>

struct CudaJitOptions {
  int device = 0;
  bool reuse_device_buffers = true;
};
struct CudaAvailability {
  bool available;
  std::string reason;
};
struct CudaTimings {
  double nvrtc_ms = 0, module_load_ms = 0;
  double allocation_ms = 0, upload_ms = 0, execution_ms = 0, download_ms = 0;
};

// Borrowed spans must remain valid until reset/rebind or the last run.
// Tensor bindings are retained. Do not run or rebind one object concurrently.
// Operations preserve the caller thread's entire CUDA context stack.
class CudaJitKernel {
public:
  static CudaAvailability availability(int device = 0);
  static CudaJitKernel compile(GeneratedKernel, const CudaJitOptions & = {});
  static CudaJitKernel compile(const std::shared_ptr<Tensor> &,
                              const GenerateOptions & = {genType::CUDA},
                              const CudaJitOptions & = {});
  ~CudaJitKernel() noexcept;
  CudaJitKernel(CudaJitKernel &&) noexcept;
  CudaJitKernel &operator=(CudaJitKernel &&) noexcept;
  CudaJitKernel(const CudaJitKernel &) = delete;
  CudaJitKernel &operator=(const CudaJitKernel &) = delete;
  const GeneratedKernel &generated() const;
  const CudaTimings &timings() const;
  void bind_input(size_t, std::span<const float>);
  void bind_input(size_t, std::shared_ptr<const Tensor>);
  void reset_inputs();
  void run_into(std::span<float>) const;
  std::vector<float> run() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit CudaJitKernel(std::unique_ptr<Impl>);
  const Impl &checked() const;
};

#endif
