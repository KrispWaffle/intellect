#ifndef CUDA_DEVICE_HPP
#define CUDA_DEVICE_HPP

#include "compiler/graph.hpp"
#include <memory>
#include <span>
#include <string>
#include <vector>

class CudaDeviceBuffer;
class CudaJitKernel;
namespace cuda_detail { struct ProgramAccess; }

class CudaContext {
public:
  static CudaContext create(int device = 0);
  ~CudaContext() noexcept;
  CudaContext(const CudaContext &) noexcept;
  CudaContext &operator=(const CudaContext &) noexcept;
  CudaContext(CudaContext &&) noexcept;
  CudaContext &operator=(CudaContext &&) noexcept;

  int device() const;
  // The driver's name for the device, such as "NVIDIA GeForce RTX 5070".
  std::string device_name() const;
  CudaDeviceBuffer allocate(std::vector<int> shape) const;

private:
  struct Impl;
  std::shared_ptr<Impl> impl;
  explicit CudaContext(std::shared_ptr<Impl>);
  friend class CudaDeviceBuffer;
  friend class CudaJitKernel;
  friend struct cuda_detail::ProgramAccess;
};

class CudaDeviceBuffer {
public:
  ~CudaDeviceBuffer() noexcept;
  CudaDeviceBuffer(CudaDeviceBuffer &&) noexcept;
  CudaDeviceBuffer &operator=(CudaDeviceBuffer &&) noexcept;
  CudaDeviceBuffer(const CudaDeviceBuffer &) = delete;
  CudaDeviceBuffer &operator=(const CudaDeviceBuffer &) = delete;

  const std::vector<int> &shape() const;
  Dtype dtype() const;
  size_t numel() const;
  size_t byte_size() const;
  bool initialized() const;
  void upload(std::span<const float>);
  void download(std::span<float>) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit CudaDeviceBuffer(std::unique_ptr<Impl>);
  const Impl &checked() const;
  friend class CudaContext;
  friend class CudaJitKernel;
};

#endif
