#ifndef WEBGPU_DEVICE_HPP
#define WEBGPU_DEVICE_HPP

#include <cstdint>
#include <string>
#include <vector>

// The Dawn release whose webgpu.h intellect is built against. Dawn's C ABI
// changes between releases, so load a library built from this one.
inline constexpr const char *webgpu_dawn_release = "v20261016.190333";

// Where intellect looks for Dawn: the file INTELLECT_DAWN names, else
// webgpu_dawn.dll (Windows), libwebgpu_dawn.so (Linux) or
// libwebgpu_dawn.dylib (macOS) through the platform's library search.
struct WebGpuLibrary {
  bool loaded = false;
  std::string path;  // the loaded file, or what was searched for
  std::string error; // why it did not load
};
// Loads Dawn on first use. Never throws.
WebGpuLibrary webgpu_library();

struct WebGpuAdapter {
  std::string name;    // "NVIDIA GeForce RTX 5070"
  std::string vendor;
  std::string backend; // "D3D12", "Vulkan" or "Metal"
  std::string type;    // "discrete GPU", "integrated GPU", "CPU" or "unknown"
  std::string driver;
  std::uint64_t max_buffer_size = 0;
  std::uint64_t max_storage_buffer_binding_size = 0;
  std::uint32_t max_storage_buffers_per_shader_stage = 0;
};
// Device ordinals: 0 is the adapter Dawn picks for high performance and 1,
// when it differs, the one it picks for low power. Throws
// std::runtime_error when Dawn does not load.
std::vector<WebGpuAdapter> webgpu_adapters();

struct WebGpuAvailability {
  bool available;
  std::string reason;
};
// Whether Dawn loads and has an adapter with this ordinal.
WebGpuAvailability webgpu_availability(int ordinal = 0);

#endif
