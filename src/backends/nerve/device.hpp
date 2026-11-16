#ifndef NERVE_DEVICE_HPP
#define NERVE_DEVICE_HPP

#include "compiler/graph.hpp"
#include <memory>
#include <span>
#include <string>
#include <vector>

// Nerve runs CUDA source on an NVIDIA GPU by talking to NVIDIA's kernel module
// directly: NVRTC compiles the kernels and this backend allocates memory,
// loads the code and submits launches itself, with no CUDA driver library
// (libcuda) in the process. See docs/nerve.md.

class NerveDeviceBuffer;
class NerveKernel;
namespace nerve_detail { struct Device; }

struct NerveAvailability {
  bool available;
  std::string reason;
};
// Whether Nerve can run on this GPU: Linux, NVIDIA's kernel module loaded, and
// a driver branch and GPU generation the backend was verified on. Device
// ordinals follow the kernel module's card order. A missing prerequisite is
// reported; a kernel module that fails in another way throws.
NerveAvailability nerve_availability(int device = 0);

// A copyable handle to one client of the kernel module: its GPU address
// space, channels and memory. Kernels that exchange buffers must share one.
class NerveContext {
public:
  static NerveContext create(int device = 0);
  ~NerveContext() noexcept;
  NerveContext(const NerveContext &) noexcept;
  NerveContext &operator=(const NerveContext &) noexcept;
  NerveContext(NerveContext &&) noexcept;
  NerveContext &operator=(NerveContext &&) noexcept;

  int device() const;
  // The kernel module's name for the device, such as "NVIDIA GeForce RTX 5070".
  std::string device_name() const;
  std::string driver_version() const;
  NerveDeviceBuffer allocate(std::vector<int> shape) const;

private:
  std::shared_ptr<nerve_detail::Device> state;
  explicit NerveContext(std::shared_ptr<nerve_detail::Device>);
  const std::shared_ptr<nerve_detail::Device> &checked() const;
  friend class NerveKernel;
};

// A move-only float32 allocation in GPU memory. A nonempty buffer starts
// uninitialized; upload() or a completed NerveKernel::run_device() initializes it.
class NerveDeviceBuffer {
public:
  ~NerveDeviceBuffer() noexcept;
  NerveDeviceBuffer(NerveDeviceBuffer &&) noexcept;
  NerveDeviceBuffer &operator=(NerveDeviceBuffer &&) noexcept;
  NerveDeviceBuffer(const NerveDeviceBuffer &) = delete;
  NerveDeviceBuffer &operator=(const NerveDeviceBuffer &) = delete;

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
  explicit NerveDeviceBuffer(std::unique_ptr<Impl>);
  Impl &checked() const;
  friend class NerveContext;
  friend class NerveKernel;
};

#endif
