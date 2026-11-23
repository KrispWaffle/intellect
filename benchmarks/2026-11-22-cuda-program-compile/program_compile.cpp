//   program_compile.cpp --dump DIR --case train|forward [--layers N]
//   program_compile.cpp --time DIR --mode stages|merged --ptx-cache DIR
#include "../../examples/training/transformer.hpp"
#include "backends/cuda/nvrtc_cache.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/module_cache.hpp"
#include "support/sha256.hpp"
#include <cuda.h>
#include <nvrtc.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
struct Stage {
  std::string source;
  std::vector<std::string> entries;
};

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void cu(CUresult r, const char *what) {
  if (r == CUDA_SUCCESS) return;
  const char *text = nullptr;
  cuGetErrorString(r, &text);
  throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
}
void rtc(nvrtcResult r, const char *what) {
  if (r != NVRTC_SUCCESS) throw std::runtime_error(std::string(what) + ": " + nvrtcGetErrorString(r));
}

std::vector<Stage> *captured = nullptr;
std::uint64_t capture(const GeneratedKernel &kernel) {
  if (captured && kernel.backend == Backend::CUDA) {
    Stage stage{kernel.source, {}};
    for (const auto &launch : kernel.launches) stage.entries.push_back(launch.entry_name);
    captured->push_back(std::move(stage));
  }
  return 0;
}

int dump(const fs::path &dir, const std::string &which, int layers) {
  using namespace transformer;
  Config config;
  config.layers = layers;
  std::string chars = corpus;
  std::sort(chars.begin(), chars.end());
  chars.erase(std::unique(chars.begin(), chars.end()), chars.end());
  const int vocab = int(chars.size()), context = config.context;
  auto x = zeros({1, context}), y = zeros({1, context});
  Transformer model(vocab, config);
  auto logits = model.forward(reshape(x, {context}));
  auto loss = nn::sparse_categorical_crossentropy(logits, reshape(y, {context}));
  CompileOptions options{Device::cuda(0)};
  options.cuda.context = CudaContext::create(0);
  std::vector<Stage> stages;
  captured = &stages;
  source_capture::on_compile = capture;
  const auto start = Clock::now();
  if (which == "train") {
    nn::Adam optimizer(model.parameters(), 1e-3f);
    auto step = optimizer.compile(loss, options);
    std::cout << "library compile " << ms_since(start) << " ms (driver cache as found)\n";
    step();
  } else if (which == "forward") {
    FunctionOptions function = options;
    auto forward = jit([&](const TensorList &in) {
      return TensorList{model.forward(reshape(in[0], {context}))};
    }, function);
    forward.compile({{1, context}});
    std::cout << "library compile " << ms_since(start) << " ms (driver cache as found)\n";
  } else {
    throw std::invalid_argument("--case is train or forward");
  }
  source_capture::on_compile = nullptr;
  captured = nullptr;
  fs::create_directories(dir);
  std::ofstream index(dir / "stages.txt");
  size_t bytes = 0, launches = 0;
  for (size_t i = 0; i < stages.size(); ++i) {
    std::ofstream(dir / (std::to_string(i) + ".cu")) << stages[i].source;
    index << i;
    for (const auto &e : stages[i].entries) index << ' ' << e;
    index << '\n';
    bytes += stages[i].source.size();
    launches += stages[i].entries.size();
  }
  std::cout << which << " layers " << layers << ": " << stages.size() << " stages, " << launches
            << " launches, " << bytes << " source bytes\n";
  return stages.empty() ? 1 : 0;
}

std::vector<Stage> read_stages(const fs::path &dir) {
  std::vector<Stage> stages;
  std::ifstream index(dir / "stages.txt");
  for (std::string line; std::getline(index, line);) {
    std::istringstream words(line);
    std::string id, entry;
    words >> id;
    Stage stage;
    std::ifstream file(dir / (id + ".cu"));
    stage.source.assign(std::istreambuf_iterator<char>(file), {});
    while (words >> entry) stage.entries.push_back(entry);
    stages.push_back(std::move(stage));
  }
  if (stages.empty()) throw std::runtime_error("no stages in " + dir.string());
  return stages;
}

Stage merge(const std::vector<Stage> &stages) {
  Stage merged;
  for (size_t i = 0; i < stages.size(); ++i) {
    merged.source += "namespace intellect_stage_" + std::to_string(i) + " {\n" + stages[i].source + "\n}\n";
    merged.entries.insert(merged.entries.end(), stages[i].entries.begin(), stages[i].entries.end());
  }
  return merged;
}

std::string compile(const std::string &source, const std::vector<const char *> &options) {
  nvrtcProgram program;
  rtc(nvrtcCreateProgram(&program, source.c_str(), "kernel.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
  const auto result = nvrtcCompileProgram(program, int(options.size()), options.data());
  if (result != NVRTC_SUCCESS) {
    size_t size = 0;
    nvrtcGetProgramLogSize(program, &size);
    std::string log(size, '\0');
    nvrtcGetProgramLog(program, log.data());
    throw std::runtime_error("nvrtcCompileProgram: " + log);
  }
  size_t size = 0;
  rtc(nvrtcGetPTXSize(program, &size), "nvrtcGetPTXSize");
  std::string ptx(size, '\0');
  rtc(nvrtcGetPTX(program, ptx.data()), "nvrtcGetPTX");
  rtc(nvrtcDestroyProgram(&program), "nvrtcDestroyProgram");
  return ptx;
}

double load(const std::string &ptx, const std::vector<std::string> &entries) {
  const auto start = Clock::now();
  CUmodule module;
  cu(cuModuleLoadDataEx(&module, ptx.data(), 0, nullptr, nullptr), "cuModuleLoadDataEx");
  for (const auto &entry : entries) {
    CUfunction function;
    cu(cuModuleGetFunction(&function, module, entry.c_str()), entry.c_str());
  }
  const double elapsed = ms_since(start);
  cu(cuModuleUnload(module), "cuModuleUnload");
  return elapsed;
}

int time_stages(const fs::path &dir, const std::string &mode, const fs::path &cache) {
  auto stages = read_stages(dir);
  if (mode == "merged") stages = {merge(stages)};
  else if (mode != "stages") throw std::invalid_argument("--mode is stages or merged");
  cu(cuInit(0), "cuInit");
  CUdevice device;
  CUcontext context;
  cu(cuDeviceGet(&device, 0), "cuDeviceGet");
  cu(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
  cu(cuCtxSetCurrent(context), "cuCtxSetCurrent");
  int major = 0, minor = 0;
  cu(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "attribute");
  cu(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "attribute");
  const auto names = cuda_detail::nvrtc_options(cuda_detail::nvrtc_compute_target(major * 10 + minor));
  std::vector<const char *> options;
  for (const auto &name : names) options.push_back(name.c_str());
  int nvrtc_major = 0, nvrtc_minor = 0;
  rtc(nvrtcVersion(&nvrtc_major, &nvrtc_minor), "nvrtcVersion");
  // One compile per process. NVRTC 12.9 compiles a kernel it compiled before
  // with the same CUDA_CACHE_PATH about 3 times faster, in this process or a
  // later one, so run.sh pairs a cold process with a warm one.
  double nvrtc = 0, load_ms = 0, read = 0;
  std::vector<std::string> ptx;
  for (const auto &stage : stages) {
    const auto start = Clock::now();
    ptx.push_back(compile(stage.source, options));
    nvrtc += ms_since(start);
  }
  for (size_t i = 0; i < stages.size(); ++i) load_ms += load(ptx[i], stages[i].entries);
  bool stored = false;
  for (size_t i = 0; i < stages.size(); ++i) {
    const auto key = cuda_detail::ptx_cache_key(stages[i].source, names, nvrtc_major, nvrtc_minor, "bench");
    const auto start = Clock::now();
    auto hit = module_cache::load(cache, key);
    read += ms_since(start);
    if (!hit) {
      module_cache::store_bytes(cache, key, ptx[i]);
      stored = true;
    } else if (*hit != ptx[i]) {
      throw std::runtime_error("the PTX cache returned other PTX");
    }
  }
  std::cout << std::fixed << std::setprecision(1) << mode << " modules " << stages.size()
            << " nvrtc_ms " << nvrtc << " load_ms " << load_ms << " ptx_cache "
            << (stored ? "stored" : "read_ms " + std::to_string(read)) << '\n';
  cu(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  return 0;
}
}

int main(int argc, char **argv) try {
  std::string dump_dir, time_dir, which = "train", mode = "stages";
  std::string cache;
  int layers = 2;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
    const std::string value = argv[++i];
    if (arg == "--dump") dump_dir = value;
    else if (arg == "--time") time_dir = value;
    else if (arg == "--case") which = value;
    else if (arg == "--mode") mode = value;
    else if (arg == "--layers") layers = std::stoi(value);
    else if (arg == "--ptx-cache") cache = value;
    else throw std::invalid_argument("unknown argument " + arg);
  }
  if (!dump_dir.empty()) return dump(dump_dir, which, layers);
  if (!time_dir.empty()) {
    if (cache.empty()) throw std::invalid_argument("--time needs --ptx-cache DIR");
    return time_stages(time_dir, mode, cache);
  }
  throw std::invalid_argument("give --dump DIR or --time DIR");
} catch (const std::exception &e) {
  std::cerr << "program_compile: " << e.what() << '\n';
  return 1;
}
