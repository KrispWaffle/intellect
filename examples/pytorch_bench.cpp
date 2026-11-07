// Persistent native worker for examples/compare_pytorch.py. PyTorch is optional
// and lives only in the Python driver; this executable uses intellect alone.
#include "intellect.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#if INTELLECT_ENABLE_CUDA
#include <cuda.h>
#endif

namespace {
class PytorchBenchmark {
  using TensorPtr = std::shared_ptr<Tensor>;
  using Clock = std::chrono::steady_clock;

  struct Case {
    std::string name, kind;
    std::vector<int> shape;
  };
  struct Options {
    std::string selected, device = "cpu";
    int device_index = 0;
    std::filesystem::path directory, compiler;
    bool list = false, help = false;
  };
  struct Input {
    std::string name;
    TensorPtr tensor;
  };
  struct Output {
    std::string name, file;
    std::vector<int> shape;
  };
  struct State {
    Case selected;
    Options options;
    std::vector<Input> inputs;
    std::vector<Output> outputs;
    std::optional<CudaContext> context;
    std::optional<Kernel> kernel;
    std::vector<CudaDeviceBuffer> buffers;
    std::vector<CudaDeviceInput> device_inputs;
    std::optional<CudaDeviceBuffer> device_output;
    std::optional<nn::SGD> optimizer;
    std::optional<nn::ResidentTrainStep> training;
    std::vector<float> result;
    float loss = std::numeric_limits<float>::quiet_NaN();
    bool ran = false;
    std::string device_name;
  };

  static std::vector<Case> cases() {
    return {
        {"matmul-7x13x11", "matmul", {7, 13, 11}},
        {"matmul-9x21x13", "matmul", {9, 21, 13}},
        {"matmul-63x127x95", "matmul", {63, 127, 95}},
        {"matmul-63x257x65", "matmul", {63, 257, 65}},
        {"matmul-192x257x160", "matmul", {192, 257, 160}},
        {"matmul-127x129x65", "matmul", {127, 129, 65}},
        {"matmul-256x256x256", "matmul", {256, 256, 256}},
        {"matmul-512x512x512", "matmul", {512, 512, 512}},
        {"matmul-1024x1024x1024", "matmul", {1024, 1024, 1024}},
        {"softmax-64x256", "softmax", {64, 256}},
        {"cross-entropy-64x256", "cross_entropy", {64, 256}},
        {"layernorm-64x256", "layernorm", {64, 256}},
        {"mlp-32x64x128x10", "mlp", {32, 64, 128, 10}},
    };
  }

  static std::string quoted(const std::string &value) {
    std::string result = "\"";
    for (unsigned char c : value) {
      if (c == '"' || c == '\\') result += '\\';
      if (c < 0x20) {
        constexpr char hex[] = "0123456789abcdef";
        result += "\\u00";
        result += hex[c >> 4];
        result += hex[c & 15];
      } else result += static_cast<char>(c);
    }
    return result + '"';
  }

  static void shape(std::ostream &out, const std::vector<int> &dimensions) {
    out << '[';
    for (size_t i = 0; i < dimensions.size(); ++i)
      out << (i ? "," : "") << dimensions[i];
    out << ']';
  }

  static void identify(std::ostream &out, const Case &selected) {
    out << "\"name\":" << quoted(selected.name) << ",\"kind\":" << quoted(selected.kind)
        << ",\"shape\":";
    shape(out, selected.shape);
  }

  static int integer(const std::string &text) {
    int value = -1;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 0)
      throw std::invalid_argument("expected nonnegative device index: " + text);
    return value;
  }

  static Options arguments(int argc, char **argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (key == "--list") result.list = true;
      else if (key == "--help") result.help = true;
      else if ((key == "--case" || key == "--device" || key == "--device-index" ||
                key == "--work-dir" || key == "--compiler") && i + 1 < argc) {
        const std::string value = argv[++i];
        if (value.empty()) throw std::invalid_argument(key + " needs a nonempty value");
        if (key == "--case") result.selected = value;
        else if (key == "--device") result.device = value;
        else if (key == "--device-index") result.device_index = integer(value);
        else if (key == "--work-dir") result.directory = value;
        else result.compiler = value;
      } else throw std::invalid_argument("unknown or incomplete argument: " + key);
    }
    if (result.device != "cpu" && result.device != "cuda")
      throw std::invalid_argument("--device must be cpu or cuda");
    if (!result.list && !result.help && (result.selected.empty() || result.directory.empty()))
      throw std::invalid_argument("--case and --work-dir are required; use --help");
    return result;
  }

  static void write(const std::filesystem::path &path, std::span<const float> values) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    // The interchange format is explicitly little-endian IEEE float32.
    for (float value : values) {
      const auto bits = std::bit_cast<std::uint32_t>(value);
      const char bytes[]{static_cast<char>(bits), static_cast<char>(bits >> 8),
                         static_cast<char>(bits >> 16), static_cast<char>(bits >> 24)};
      file.write(bytes, sizeof bytes);
    }
    file.close();
  }

  static TensorPtr input(State &state, const std::string &name, std::vector<int> dimensions,
                         float scale = 0.5f, float offset = 0.0f) {
    // A separate reproducible stream per input. The driver reads the actual
    // float32 files, so cross-language PRNG differences cannot affect a match.
    std::uint32_t seed = 0x9e3779b9u;
    for (unsigned char c : name) seed = (seed ^ c) * 16777619u;
    std::vector<float> values(checked_numel(dimensions));
    for (float &value : values) {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      value = offset + scale * (static_cast<float>(seed >> 8) * 0x1p-23f - 1.0f);
    }
    auto result = tensor(std::move(dimensions), std::move(values));
    state.inputs.push_back({name, result});
    return result;
  }

  static TensorPtr labels(State &state, int rows, int classes) {
    std::vector<float> values(rows);
    for (int i = 0; i < rows; ++i) values[i] = static_cast<float>((i * 7 + 3) % classes);
    auto result = tensor({rows}, std::move(values));
    state.inputs.push_back({"labels", result});
    return result;
  }

  static std::string device_name(const Options &options) {
    if (options.device == "cpu") {
      const char *identifier = std::getenv("PROCESSOR_IDENTIFIER");
      return identifier ? identifier : "CPU (single-thread native C)";
    }
#if INTELLECT_ENABLE_CUDA
    CUdevice device;
    char name[256]{};
    if (cuDeviceGet(&device, options.device_index) != CUDA_SUCCESS ||
        cuDeviceGetName(name, sizeof name, device) != CUDA_SUCCESS)
      throw std::runtime_error("cannot query CUDA device name");
    return name;
#else
    throw std::runtime_error("CUDA support was not compiled");
#endif
  }

  static void prepare(State &state) {
    const auto &s = state.selected.shape;
    const auto &kind = state.selected.kind;
    CompileOptions options{state.options.device == "cuda"
                               ? Device::cuda(state.options.device_index) : Device::cpu()};
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;
    if (state.options.device == "cuda") {
      state.context = CudaContext::create(state.options.device_index);
      options.cuda.context = state.context;
    } else {
      options.native.compiler = state.options.compiler;
      options.native.work_root = state.options.directory / "jit";
    }
    state.device_name = device_name(state.options);
    TensorPtr expression;
    if (kind == "matmul") {
      auto a = input(state, "a", {s[0], s[1]});
      auto b = input(state, "b", {s[1], s[2]});
      expression = matmul(a, b);
    } else if (kind == "mlp") {
      auto x = input(state, "x", {s[0], s[1]});
      auto y = labels(state, s[0], s[3]);
      auto w1 = input(state, "w1", {s[1], s[2]}, 0.1f);
      auto b1 = input(state, "b1", {s[2]}, 0.02f);
      auto w2 = input(state, "w2", {s[2], s[3]}, 0.1f);
      auto b2 = input(state, "b2", {s[3]}, 0.02f);
      auto logits = matmul(relu(matmul(x, w1) + b1), w2) + b2;
      expression = nn::sparse_categorical_crossentropy(logits, y);
      state.optimizer.emplace(std::vector<TensorPtr>{w1, b1, w2, b2}, 0.01f);
      state.training.emplace(nn::compile_resident(*state.optimizer, expression, options));
      state.outputs.push_back({"loss", "output-loss.f32", {}});
      for (const auto &parameter : state.inputs)
        if (parameter.name != "x" && parameter.name != "labels")
          state.outputs.push_back({parameter.name, "output-" + parameter.name + ".f32",
                                   parameter.tensor->shape});
    } else {
      auto x = input(state, "x", s);
      if (kind == "softmax") expression = exp(nn::log_softmax(x));
      else if (kind == "cross_entropy")
        expression = nn::sparse_categorical_crossentropy(x, labels(state, s[0], s[1]));
      else if (kind == "layernorm") {
        auto gain = input(state, "gain", {s[1]}, 0.125f, 1.0f);
        auto bias = input(state, "bias", {s[1]}, 0.125f);
        auto centered = x - mean(x, {-1}, true);
        expression = centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f)) * gain + bias;
      } else throw std::invalid_argument("unknown workload kind: " + kind);
    }
    std::filesystem::create_directories(state.options.directory);
    for (const auto &item : state.inputs)
      write(state.options.directory / (item.name + ".f32"), item.tensor->values());
    if (state.training) return;
    state.outputs.push_back({"output", "output.f32", expression->shape});
    state.result.resize(expression->numel, std::numeric_limits<float>::quiet_NaN());
    state.kernel.emplace(Kernel::compile(expression, options));
    if (!state.context) return;
    // Same resident execution path as kernel_analysis: upload every binding
    // once, retain buffers, and leave readback outside measured calls.
    const auto &generated = state.kernel->generated();
    state.buffers.reserve(generated.bindings.size());
    for (const auto &binding : generated.bindings) {
      if (binding.role != BufferRole::Input) continue;
      state.buffers.push_back(state.context->allocate(binding.shape));
      state.buffers.back().upload(std::span<const float>(
          std::get<float *>(binding.input->data), binding.numel));
      state.device_inputs.push_back({binding.argument_index, &state.buffers.back()});
    }
    state.device_output = state.context->allocate(expression->shape);
  }

  static void record(std::ostream &out, const std::string &name,
                     const std::vector<int> &dimensions, const std::string &file) {
    out << "{\"name\":" << quoted(name) << ",\"shape\":";
    shape(out, dimensions);
    out << ",\"file\":" << quoted(file) << '}';
  }

  static void ready(const State &state) {
    std::cout << "{\"status\":\"ready\",\"case\":" << quoted(state.selected.name)
              << ",\"kind\":" << quoted(state.selected.kind) << ",\"shape\":";
    shape(std::cout, state.selected.shape);
    std::cout << ",\"device\":" << quoted(state.options.device)
              << ",\"device_index\":" << state.options.device_index
              << ",\"device_name\":" << quoted(state.device_name)
              << ",\"schedule\":\"default\",\"dtype\":\"float32\""
              << ",\"byte_order\":\"little\",\"inputs\":[";
    for (size_t i = 0; i < state.inputs.size(); ++i) {
      if (i) std::cout << ',';
      const auto &item = state.inputs[i];
      record(std::cout, item.name, item.tensor->shape, item.name + ".f32");
    }
    std::cout << "],\"outputs\":[";
    for (size_t i = 0; i < state.outputs.size(); ++i) {
      if (i) std::cout << ',';
      const auto &item = state.outputs[i];
      record(std::cout, item.name, item.shape, item.file);
    }
    std::cout << "]}" << std::endl;
  }

  static void run(State &state) {
    if (state.training) state.loss = (*state.training)();
    else if (state.context) state.kernel->cuda().run_device(state.device_inputs, *state.device_output);
    else state.kernel->run_into(state.result);
  }

  static int batch_calls(const std::string &text) {
    int count = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
    if (error != std::errc{} || end != text.data() + text.size() || count < 1 || count > 100000)
      throw std::invalid_argument("run count must be an integer between 1 and 100000");
    return count;
  }

  static void finite(std::span<const float> values, const std::string &name) {
    if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }))
      throw std::runtime_error("nonfinite output: " + name);
  }

  static void check(State &state) {
    if (!state.ran) throw std::logic_error("check requires at least one run");
    if (state.training) {
      state.training->download_state();
      const std::span<const float> loss(&state.loss, 1);
      finite(loss, "loss");
      write(state.options.directory / "output-loss.f32", loss);
      for (const auto &item : state.inputs)
        if (item.name != "x" && item.name != "labels") {
          finite(item.tensor->values(), item.name);
          write(state.options.directory / ("output-" + item.name + ".f32"), item.tensor->values());
        }
    } else {
      if (state.context) state.device_output->download(state.result);
      finite(state.result, "output");
      write(state.options.directory / "output.f32", state.result);
    }
  }

public:
  static int main(int argc, char **argv) {
    const auto options = arguments(argc, argv);
    if (options.help) {
      std::cout << "usage: pytorch_bench --list\n"
                << "       pytorch_bench --case NAME --device cpu|cuda --work-dir DIRECTORY\n"
                << "                     [--device-index N] [--compiler FILE]\n"
                << "Persistent worker for examples/compare_pytorch.py; stdin: run [N], check, quit.\n"
                << "run times N back-to-back calls (default 1, maximum 100000) and reports their mean.\n"
                << "All data is float32, CPU execution has one thread, CUDA uses resident buffers.\n";
      return 0;
    }
    if (options.list) {
      const auto all = cases();
      std::cout << '[';
      for (size_t i = 0; i < all.size(); ++i) {
        std::cout << (i ? ",{ " : "{ ");
        identify(std::cout, all[i]);
        std::cout << '}';
      }
      std::cout << ']' << std::endl;
      return 0;
    }
    // PyTorch runs with one intra-op thread, so intellect's CPU kernels do too.
    set_cpu_threads(1);
    State state;
    state.options = options;
    const auto all = cases();
    const auto found = std::find_if(all.begin(), all.end(), [&](const Case &item) {
      return item.name == options.selected;
    });
    if (found == all.end()) throw std::invalid_argument("unknown case: " + options.selected);
    state.selected = *found;
    if (options.device == "cuda") {
      const auto available = CudaJitKernel::availability(options.device_index);
      if (!available.available) {
        std::cerr << "pytorch_bench: CUDA unavailable: " << available.reason << '\n';
        return 77;
      }
    }
    prepare(state);
    ready(state);
    std::string command;
    while (std::getline(std::cin, command)) {
      if (!command.empty() && command.back() == '\r') command.pop_back();
      if (command == "quit") return 0;
      if (command == "run" || command.starts_with("run ")) {
        const int count = command == "run" ? 1 : batch_calls(command.substr(4));
        const auto start = Clock::now();
        for (int i = 0; i < count; ++i) run(state);
        const double batch_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        state.ran = true;
        std::cout << "{\"status\":\"ok\",\"ms\":" << std::setprecision(17) << batch_ms / count
                  << ",\"calls\":" << count << ",\"batch_ms\":" << batch_ms << '}' << std::endl;
      } else if (command == "check") {
        check(state);
        std::cout << "{\"status\":\"ok\"}" << std::endl;
      } else throw std::invalid_argument("unknown command: " + command);
    }
    return 0;
  }
};
} // namespace

int main(int argc, char **argv) try {
  return PytorchBenchmark::main(argc, argv);
} catch (const std::exception &error) {
  std::cerr << "pytorch_bench: " << error.what() << '\n';
  return 1;
}
