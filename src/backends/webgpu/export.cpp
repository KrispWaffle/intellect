#include "backends/webgpu/export.hpp"
#include "backends/cuda/scratch_plan.hpp"
#include "backends/webgpu/program.hpp"
#include "backends/webgpu/render.hpp"
#include "compiler/program_plan.hpp"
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

namespace fs = std::filesystem;

namespace {
[[noreturn]] void reject(const std::string &message) {
  throw std::invalid_argument("export_webgpu: " + message);
}

std::uint16_t to_half(float value) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return sign | 0x7e00u;
  if (magnitude >= 0x477ff000u) return sign | 0x7c00u;
  if (magnitude < 0x38800000u)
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

// float16 rounds a normal value by at most 2^-11 of itself, but a value
// below 2^-14 by up to 2^-25 absolute, so an epsilon of 1e-8 becomes 0.
constexpr float half_relative_rounding = 0x1p-11f;

bool fits_half(std::span<const float> values) {
  float largest = 0;
  for (float v : values)
    if (std::isfinite(v)) largest = std::max(largest, std::fabs(v));
  if (largest >= 65520.0f) return false;
  for (float v : values) {
    if (!std::isfinite(v)) continue;
    const float rounded = from_half(to_half(v));
    if (v == std::trunc(v) && rounded != v) return false;
    if (std::fabs(rounded - v) > largest * half_relative_rounding) return false;
  }
  return true;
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

using RuntimeInputs = std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>>;

struct Page {
  struct Buffer {
    size_t bytes;
    const char *role;
    std::string weight;
    StorageType storage = StorageType::F32;
  };
  struct Launch {
    const KernelLaunch *launch;
    std::vector<size_t> buffers;
  };
  struct Input {
    std::string name;
    size_t buffer;
    std::vector<int> shape;
  };
  std::string name;
  std::vector<Buffer> buffers;
  std::vector<Launch> launches;
  std::vector<Input> inputs;
  size_t output = 0;
  std::vector<int> output_shape;
  struct State {
    size_t buffer, next;
    std::vector<int> shape;
  };
  std::vector<State> state;
  std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>> weights;

  void add_input(size_t buffer, const std::shared_ptr<const Tensor> &tensor, const RuntimeInputs &runtime,
                 const std::string &weight, bool state = false) {
    const auto named =
        std::find_if(runtime.begin(), runtime.end(), [&](const auto &input) { return input.second == tensor; });
    if (named != runtime.end()) {
      if (tensor->storage_type() != StorageType::F32)
        reject("runtime input '" + named->first + "' is stored as " + storage_name(tensor->storage_type()) +
               ", but a page sets float32 values");
      inputs.push_back({named->first, buffer, tensor->shape});
      if (!state) return;
    }
    if (!tensor || !tensor->has_storage())
      reject(weight + " has no array storage of its shape");
    buffers[buffer].storage = tensor->storage_type();
    const auto bytes = tensor->bytes();
    if (std::all_of(bytes.begin(), bytes.end(), [](std::byte b) { return b == std::byte{0}; })) return;
    buffers[buffer].weight = weight;
    weights.emplace_back(weight, tensor);
  }
};

void check_names(const RuntimeInputs &runtime) {
  std::set<std::string> seen;
  std::set<const Tensor *> named;
  for (const auto &[name, tensor] : runtime) {
    if (name.empty() || !seen.insert(name).second) reject("runtime input names must be unique and nonempty");
    if (tensor && !named.insert(tensor.get()).second)
      reject("runtime input '" + name + "' names a tensor named already");
  }
}

void write_page(const Page &page, const fs::path &dir) {
  std::ostringstream meta;
  std::uint64_t largest = 0;
  size_t per_stage = 0;
  for (const auto &b : page.buffers) largest = std::max<std::uint64_t>(largest, b.bytes);
  meta << "{\n  \"kernel\": " << json::quote(page.name) << ",\n  \"buffers\": [";
  for (size_t i = 0; i < page.buffers.size(); ++i) {
    const auto &b = page.buffers[i];
    meta << (i ? "," : "") << "\n    {\"bytes\": " << b.bytes << ", \"role\": \"" << b.role << '"'
         << (b.weight.empty() ? "" : ", \"weight\": " + json::quote(b.weight))
         << (b.storage == StorageType::F32 ? "" : std::string(", \"storage\": \"") + storage_name(b.storage) + '"')
         << '}';
  }
  meta << "\n  ],\n  \"launches\": [";
  for (size_t i = 0; i < page.launches.size(); ++i) {
    const auto &[launch, bound] = page.launches[i];
    per_stage = std::max(per_stage, bound.size());
    meta << (i ? "," : "") << "\n    {\"entry\": " << json::quote(launch->entry_name)
         << ", \"workgroups\": " << launch->grid_x << ", \"buffers\": [";
    for (size_t b = 0; b < bound.size(); ++b) meta << (b ? ", " : "") << bound[b];
    meta << "],\n     \"wgsl\": " << json::quote(launch->source) << "}";
  }
  meta << "\n  ],\n  \"inputs\": {";
  for (size_t i = 0; i < page.inputs.size(); ++i)
    meta << (i ? "," : "") << "\n    " << json::quote(page.inputs[i].name) << ": {\"buffer\": " << page.inputs[i].buffer
         << ", \"shape\": " << shape_json(page.inputs[i].shape) << "}";
  meta << (page.inputs.empty() ? "" : "\n  ") << "},\n  \"output\": {\"buffer\": " << page.output
       << ", \"shape\": " << shape_json(page.output_shape) << "},\n";
  if (!page.state.empty()) {
    meta << "  \"state\": [";
    for (size_t i = 0; i < page.state.size(); ++i)
      meta << (i ? "," : "") << "\n    {\"buffer\": " << page.state[i].buffer << ", \"next\": " << page.state[i].next
           << ", \"shape\": " << shape_json(page.state[i].shape) << "}";
    meta << "\n  ],\n";
  }
  meta << "  \"limits\": {\"maxStorageBufferBindingSize\": " << largest << ", \"maxBufferSize\": " << largest
       << ", \"maxStorageBuffersPerShaderStage\": " << per_stage << "}\n}\n";

  std::vector<bool> half;
  std::string header = "{";
  size_t offset = 0;
  for (const auto &[name, tensor] : page.weights) {
    const StorageType storage = tensor->storage_type();
    half.push_back(storage == StorageType::F32 && fits_half(tensor->values()));
    const char *dtype = storage == StorageType::F16 || half.back() ? "F16"
                        : storage == StorageType::BF16          ? "BF16"
                                                                : "F32";
    const size_t bytes = half.back() ? static_cast<size_t>(tensor->numel()) * 2 : tensor->bytes().size();
    header += (header.size() > 1 ? "," : "") + json::quote(name) + ":{\"dtype\":\"" + dtype +
              "\",\"shape\":" + shape_json(tensor->shape) + ",\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  header.append((8 - header.size() % 8) % 8, ' ');

  fs::create_directories(dir);
  const fs::path base = dir / page.name;
  write(fs::path(base).concat(".json"), meta.str());
  const fs::path tensors_path = fs::path(base).concat(".safetensors");
  std::ofstream tensors(tensors_path, std::ios::binary | std::ios::trunc);
  char length[8];
  for (int byte = 0; byte < 8; ++byte) length[byte] = static_cast<char>((header.size() >> (8 * byte)) & 0xff);
  tensors.write(length, 8);
  tensors.write(header.data(), static_cast<std::streamsize>(header.size()));
  std::vector<std::uint16_t> halves;
  for (size_t i = 0; i < page.weights.size(); ++i) {
    const auto &tensor = *page.weights[i].second;
    if (!half[i]) {
      const auto bytes = tensor.bytes();
      tensors.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      continue;
    }
    const auto v = tensor.values();
    halves.resize(v.size());
    std::transform(v.begin(), v.end(), halves.begin(), to_half);
    tensors.write(reinterpret_cast<const char *>(halves.data()), static_cast<std::streamsize>(halves.size() * 2));
  }
  tensors.close();
  if (!tensors) throw std::runtime_error("export_webgpu: cannot write " + tensors_path.string());
  write(dir / "intellect-webgpu.js",
        std::string_view(reinterpret_cast<const char *>(intellect_webgpu_js), sizeof intellect_webgpu_js));
}
}

fs::path webgpu_export_directory() {
  const char *dir = std::getenv("INTELLECT_EXPORT_DIR");
  return dir && *dir ? fs::path(dir) : fs::path();
}

void export_webgpu(const GeneratedKernel &kernel, const fs::path &dir, const RuntimeInputs &runtime_inputs) {
  if (kernel.backend != genType::WGSL) reject("the kernel must be generated for genType::WGSL");
  const auto &bindings = kernel.bindings;
  if (bindings.empty() || bindings.back().role != BufferRole::Output) reject("the kernel has no output");
  check_names(runtime_inputs);
  for (const auto &[name, tensor] : runtime_inputs)
    if (!tensor || std::none_of(bindings.begin(), bindings.end(), [&](const BufferBinding &b) {
          return b.role == BufferRole::Input && b.input == tensor;
        }))
      reject("runtime input '" + name + "' is not an input of the kernel");

  std::vector<cuda_detail::ScratchAccess> accesses;
  for (const auto &launch : kernel.launches)
    accesses.push_back({launch.destination_buffer, launch.output_numel, launch.read_buffers});
  const auto plan = cuda_detail::plan_scratch(bindings, std::span<const cuda_detail::ScratchAccess>(accesses));
  Page page;
  page.name = kernel.kernel_name;
  std::vector<size_t> physical(bindings.size());
  for (size_t bytes : plan.slot_bytes) page.buffers.push_back({buffer_bytes(bytes), "scratch", {}});
  for (const auto &b : bindings) {
    if (const auto &slot = plan.binding_slots[b.argument_index]) {
      physical[b.argument_index] = *slot;
      continue;
    }
    physical[b.argument_index] = page.buffers.size();
    page.buffers.push_back({buffer_bytes(b.byte_size),
                            b.role == BufferRole::Input    ? "input"
                            : b.role == BufferRole::Output ? "output"
                                                           : "scratch",
                            {}});
    if (b.role != BufferRole::Input) continue;
    if (b.input && b.input->shape != b.shape)
      reject("input " + std::to_string(b.argument_index) + " has no array storage of its shape");
    page.add_input(physical[b.argument_index], b.input, runtime_inputs, "input_" + std::to_string(b.argument_index));
  }
  for (const auto &launch : kernel.launches) {
    std::vector<size_t> bound;
    for (size_t b : wgsl_stage_bindings(launch)) bound.push_back(physical[b]);
    page.launches.push_back({&launch, std::move(bound)});
  }
  page.output = physical.back();
  page.output_shape = bindings.back().shape;
  write_page(page, dir);
}

void export_webgpu(const std::string &name, const std::shared_ptr<Tensor> &output, const WebGpuState &state,
                   const fs::path &dir, const RuntimeInputs &runtime_inputs) {
  using program_detail::no_value;
  using program_detail::ValueId;
  check_names(runtime_inputs);
  GenerateOptions options{genType::WGSL, name};
  std::vector<std::shared_ptr<Tensor>> results{output};
  std::set<const Tensor *> listed;
  for (const auto &[tensor, next] : state) {
    if (!tensor || tensor->op != Op::ARRAY || !next)
      reject("each state pairs an ARRAY tensor with its new value");
    if (!listed.insert(tensor.get()).second) reject("a state tensor is listed twice");
    if (tensor->storage_type() != StorageType::F32)
      reject("a state tensor is stored as " + std::string(storage_name(tensor->storage_type())) +
             ", but a run writes float32 values over it");
    if (next->shape != tensor->shape)
      reject("a state's new value has shape " + shape_to_str(next->shape) + ", expected " +
             shape_to_str(tensor->shape));
    results.push_back(next);
  }
  if (!output) reject("the output is null");
  auto plan = program_detail::plan_program(results, options);
  if (const auto &input = plan.values[plan.results[0]].input; input && input->storage_type() != StorageType::F32)
    plan.results[0] = program_detail::append_program_copy(plan, plan.results[0], options);
  std::vector<ValueId> taken{plan.results[0]};
  std::vector<std::pair<ValueId, ValueId>> swaps;
  for (size_t j = 0; j < state.size(); ++j) {
    ValueId current = no_value, next = plan.results[1 + j];
    for (ValueId id = 0; id < plan.values.size(); ++id)
      if (plan.values[id].input == state[j].first) current = id;
    if (current == no_value) {
      current = plan.values.size();
      plan.values.push_back({state[j].first->shape, state[j].first});
    }
    if (next == current) continue;
    if (plan.values[next].input || std::find(taken.begin(), taken.end(), next) != taken.end())
      next = program_detail::append_program_copy(plan, next, options);
    taken.push_back(next);
    swaps.emplace_back(current, next);
  }
  plan.results.resize(1);
  program_detail::validate_program(plan);
  for (const auto &[input, tensor] : runtime_inputs)
    if (!tensor || std::none_of(plan.values.begin(), plan.values.end(),
                                [&](const auto &value) { return value.input == tensor; }))
      reject("runtime input '" + input + "' is not an input of the program");
  const auto layout = webgpu_detail::lay_out(plan, swaps);

  Page page;
  page.name = name;
  for (size_t bytes : layout.buffer_bytes) page.buffers.push_back({buffer_bytes(bytes), "scratch", {}});
  auto buffer = [&](ValueId id) { return *layout.value_buffers[id]; };
  for (ValueId id = 0; id < plan.values.size(); ++id)
    if (plan.values[id].input) {
      page.buffers[buffer(id)].role = "input";
      const bool state = std::any_of(swaps.begin(), swaps.end(), [&](const auto &swap) { return swap.first == id; });
      page.add_input(buffer(id), plan.values[id].input, runtime_inputs, "value_" + std::to_string(id), state);
    }
  for (const auto &[current, next] : swaps) {
    page.buffers[buffer(next)].role = "state";
    page.state.push_back({buffer(current), buffer(next), plan.values[current].shape});
  }
  page.output = buffer(plan.results[0]);
  page.output_shape = plan.values[plan.results[0]].shape;
  if (std::string(page.buffers[page.output].role) == "scratch") page.buffers[page.output].role = "output";
  for (const auto &launch : layout.launches) page.launches.push_back({launch.launch, launch.buffers});
  write_page(page, dir);
}
