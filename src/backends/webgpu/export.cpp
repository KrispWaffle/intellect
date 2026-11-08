#include "backends/webgpu/export.hpp"
#include "backends/cuda/scratch_plan.hpp"
#include "backends/webgpu/render.hpp"
#include "support/json.hpp"
#include "webgpu_runtime_js.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <span>
#include <set>
#include <sstream>
#include <stdexcept>
#include <variant>

namespace fs = std::filesystem;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("export_webgpu: " + message);
}

// Round to nearest even, with overflow to infinity and float16 subnormals.
std::uint16_t to_half(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return sign | 0x7e00u;
  if (magnitude >= 0x477ff000u) return sign | 0x7c00u; // 65520 and up round to infinity
  if (magnitude < 0x38800000u) // below 2^-14: a float16 subnormal, exact in units of 2^-24
    return sign | static_cast<std::uint16_t>(std::nearbyint(std::bit_cast<float>(magnitude) * 0x1p24f));
  const std::uint32_t rebased = magnitude - (112u << 23);
  return sign | static_cast<std::uint16_t>((rebased + 0x0fffu + ((rebased >> 13) & 1u)) >> 13);
}

float from_half(std::uint16_t half) {
  const float sign = half & 0x8000u ? -1.0f : 1.0f;
  const int exponent = (half >> 10) & 0x1f, fraction = half & 0x3ff;
  if (exponent == 0) return sign * std::ldexp(static_cast<float>(fraction), -24);
  if (exponent == 31) return fraction ? std::numeric_limits<float>::quiet_NaN() : sign * INFINITY;
  return sign * std::ldexp(static_cast<float>(fraction + 1024), exponent - 25);
}

// Float16 loses precision but must not overflow finite values or change
// integers, such as positions or ids, that the kernel may index with.
bool fits_half(std::span<const float> values) {
  for (float v : values) {
    if (!std::isfinite(v)) continue;
    if (std::fabs(v) >= 65520.0f) return false;
    if (v == std::trunc(v) && from_half(to_half(v)) != v) return false;
  }
  return true;
}

std::span<const float> values(const BufferBinding &b) {
  const auto &t = b.input;
  if (!t || !std::holds_alternative<float *>(t->data) || t->shape != b.shape ||
      static_cast<size_t>(t->numel) != b.numel)
    reject("input " + std::to_string(b.argument_index) + " has no array storage of its shape");
  return {std::get<float *>(t->data), b.numel};
}

void write(const fs::path &path, std::string_view bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.close();
  if (!file) throw std::runtime_error("export_webgpu: cannot write " + path.string());
}

std::string shape_json(const std::vector<int> &shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

std::uint64_t buffer_bytes(size_t bytes) { return std::max<std::uint64_t>(4, (bytes + 3) / 4 * 4); }
} // namespace

fs::path webgpu_export_directory() {
  const char *dir = std::getenv("INTELLECT_EXPORT_DIR");
  return dir && *dir ? fs::path(dir) : fs::path();
}

void export_webgpu(const GeneratedKernel &kernel, const fs::path &dir,
                   const std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>> &runtime_inputs) {
  if (kernel.backend != genType::WGSL) reject("the kernel must be generated for genType::WGSL");
  const auto &bindings = kernel.bindings;
  if (bindings.empty() || bindings.back().role != BufferRole::Output) reject("the kernel has no output");

  std::vector<std::string> names(bindings.size());
  std::set<std::string> seen;
  for (const auto &[name, tensor] : runtime_inputs) {
    if (name.empty() || !seen.insert(name).second) reject("runtime input names must be unique and nonempty");
    const auto match = std::find_if(bindings.begin(), bindings.end(), [&](const BufferBinding &b) {
      return b.role == BufferRole::Input && b.input == tensor;
    });
    if (!tensor || match == bindings.end()) reject("runtime input '" + name + "' is not an input of the kernel");
    names[match->argument_index] = name;
  }

  // Physical buffers: one per input, one per scratch slot, then the output.
  std::vector<cuda_detail::ScratchAccess> accesses;
  for (const auto &launch : kernel.launches)
    accesses.push_back({launch.destination_buffer, launch.output_numel, launch.read_buffers});
  const auto plan = cuda_detail::plan_scratch(bindings, std::span<const cuda_detail::ScratchAccess>(accesses));
  struct Buffer {
    std::uint64_t bytes;
    const char *role;
    std::string weight;
  };
  std::vector<Buffer> buffers;
  std::vector<size_t> physical(bindings.size());
  for (size_t bytes : plan.slot_bytes) buffers.push_back({buffer_bytes(bytes), "scratch", {}});
  std::ostringstream inputs;
  std::vector<size_t> weights;
  for (const auto &b : bindings) {
    if (const auto &slot = plan.binding_slots[b.argument_index]) {
      physical[b.argument_index] = *slot;
      continue;
    }
    physical[b.argument_index] = buffers.size();
    if (b.role != BufferRole::Input) {
      buffers.push_back({buffer_bytes(b.byte_size), b.role == BufferRole::Output ? "output" : "scratch", {}});
      continue;
    }
    if (!names[b.argument_index].empty()) {
      inputs << (inputs.tellp() ? "," : "") << "\n    " << json::quote(names[b.argument_index])
             << ": {\"buffer\": " << buffers.size() << ", \"shape\": " << shape_json(b.shape) << "}";
      buffers.push_back({buffer_bytes(b.byte_size), "input", {}});
    } else {
      weights.push_back(b.argument_index);
      buffers.push_back({buffer_bytes(b.byte_size), "input", "input_" + std::to_string(b.argument_index)});
    }
  }

  std::ostringstream meta;
  std::uint64_t largest = 0;
  size_t per_stage = 0;
  for (const auto &b : buffers) largest = std::max(largest, b.bytes);
  meta << "{\n  \"kernel\": " << json::quote(kernel.kernel_name) << ",\n  \"buffers\": [";
  for (size_t i = 0; i < buffers.size(); ++i)
    meta << (i ? "," : "") << "\n    {\"bytes\": " << buffers[i].bytes << ", \"role\": \"" << buffers[i].role << '"'
         << (buffers[i].weight.empty() ? "" : ", \"weight\": " + json::quote(buffers[i].weight)) << '}';
  meta << "\n  ],\n  \"launches\": [";
  for (size_t i = 0; i < kernel.launches.size(); ++i) {
    const auto &launch = kernel.launches[i];
    const auto stage = wgsl_stage_bindings(launch);
    per_stage = std::max(per_stage, stage.size());
    meta << (i ? "," : "") << "\n    {\"entry\": " << json::quote(launch.entry_name)
         << ", \"workgroups\": " << launch.grid_x << ", \"buffers\": [";
    for (size_t b = 0; b < stage.size(); ++b) meta << (b ? ", " : "") << physical[stage[b]];
    meta << "]}";
  }
  meta << "\n  ],\n  \"inputs\": {" << inputs.str() << (inputs.tellp() ? "\n  " : "") << "},\n"
       << "  \"output\": {\"buffer\": " << physical.back() << ", \"shape\": " << shape_json(bindings.back().shape)
       << "},\n  \"limits\": {\"maxStorageBufferBindingSize\": " << largest << ", \"maxBufferSize\": " << largest
       << ", \"maxStorageBuffersPerShaderStage\": " << per_stage << "}\n}\n";

  // Float32 tensors first, so every tensor's data stays aligned to its type.
  std::vector<std::pair<size_t, bool>> tensors; // argument index, float16
  for (size_t i : weights) tensors.push_back({i, fits_half(values(bindings[i]))});
  std::stable_partition(tensors.begin(), tensors.end(), [](const auto &t) { return !t.second; });
  std::string header = "{", data;
  for (const auto &[i, half] : tensors) {
    const auto v = values(bindings[i]);
    const size_t begin = data.size();
    if (half)
      for (float x : v) {
        const std::uint16_t h = to_half(x);
        data.append(reinterpret_cast<const char *>(&h), 2);
      }
    else
      data.append(reinterpret_cast<const char *>(v.data()), v.size_bytes());
    header += (header.size() > 1 ? "," : "") + json::quote("input_" + std::to_string(i)) + ":{\"dtype\":\"" +
              (half ? "F16" : "F32") + "\",\"shape\":" + shape_json(bindings[i].shape) +
              ",\"data_offsets\":[" + std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
  }
  header += "}";
  header.append((8 - header.size() % 8) % 8, ' ');
  std::string file(8, '\0');
  const std::uint64_t length = header.size();
  for (int byte = 0; byte < 8; ++byte) file[byte] = static_cast<char>((length >> (8 * byte)) & 0xff);
  file += header;
  file += data;

  fs::create_directories(dir);
  const fs::path base = dir / kernel.kernel_name;
  write(fs::path(base).concat(".wgsl"), kernel.source);
  write(fs::path(base).concat(".json"), meta.str());
  write(fs::path(base).concat(".safetensors"), file);
  write(dir / "intellect-webgpu.js",
        std::string_view(reinterpret_cast<const char *>(intellect_webgpu_js), sizeof intellect_webgpu_js));
}
