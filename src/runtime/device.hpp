#ifndef INTELLECT_DEVICE_HPP
#define INTELLECT_DEVICE_HPP

class Device {
public:
  enum class Kind { CPU, CUDA, WebGPU, Nerve };

  static constexpr Device cpu() noexcept { return Device(Kind::CPU, 0); }
  static Device cuda(int ordinal = 0);
  // Ordinal 0 is the high-performance adapter; see webgpu_adapters().
  static Device webgpu(int ordinal = 0);
  // An NVIDIA GPU driven through its kernel module, without calling the CUDA
  // driver library. Ordinals follow the kernel module's card order.
  static Device nerve(int ordinal = 0);

  constexpr Kind kind() const noexcept { return kind_; }
  constexpr int ordinal() const noexcept { return ordinal_; }
  bool operator==(const Device &) const noexcept = default;

private:
  constexpr Device(Kind kind, int ordinal) noexcept
      : kind_(kind), ordinal_(ordinal) {}
  Kind kind_;
  int ordinal_;
};

#endif
