//   training_step.cpp --reuse on|off [--width N] [--context N] [--layers N] [--steps N]
#include "../../examples/training/transformer.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "runtime/capture_hooks.hpp"
#include <cuda.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
std::vector<GeneratedKernel> stages;
std::uint64_t capture(const GeneratedKernel &kernel) {
  stages.push_back(kernel);
  return 0;
}
double used_mib() {
  size_t free = 0, total = 0;
  if (cuMemGetInfo(&free, &total) != CUDA_SUCCESS) throw std::runtime_error("cuMemGetInfo");
  return double(total - free) / (1 << 20);
}
}

int main(int argc, char **argv) try {
  using namespace transformer;
  Config config;
  config.width = 128;
  config.heads = 4;
  config.context = 64;
  config.layers = 2;
  bool reuse = false;
  int steps = 50;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string arg = argv[i], value = argv[i + 1];
    if (arg == "--reuse") reuse = value == "on";
    else if (arg == "--width") config.width = std::stoi(value);
    else if (arg == "--context") config.context = std::stoi(value);
    else if (arg == "--layers") config.layers = std::stoi(value);
    else if (arg == "--steps") steps = std::stoi(value);
    else throw std::invalid_argument("unknown argument " + arg);
  }
  CUdevice device;
  CUcontext primary;
  if (cuInit(0) || cuDeviceGet(&device, 0) || cuDevicePrimaryCtxRetain(&primary, device) ||
      cuCtxSetCurrent(primary))
    throw std::runtime_error("no CUDA device");
  std::string text;
  while (int(text.size()) < 4 * config.context) text += corpus;
  std::string chars = text;
  std::sort(chars.begin(), chars.end());
  chars.erase(std::unique(chars.begin(), chars.end()), chars.end());
  const int vocab = int(chars.size()), context = config.context, windows = int(text.size());
  std::vector<float> inputs, targets;
  for (int start = 0; start < windows; ++start)
    for (int t = 0; t < context; ++t) {
      inputs.push_back(float(chars.find(text[(start + t) % windows])));
      targets.push_back(float(chars.find(text[(start + t + 1) % windows])));
    }
  auto x = zeros({1, context}), y = zeros({1, context});
  nn::Batches batches({tensor({windows, context}, inputs), tensor({windows, context}, targets)}, {x, y}, false);
  Transformer model(vocab, config);
  auto loss = nn::sparse_categorical_crossentropy(model.forward(reshape(x, {context})), reshape(y, {context}));
  CompileOptions options{Device::cuda(0)};
  options.cuda.context = CudaContext::create(0);
  options.cuda.reuse_scratch = reuse;
  const auto logits = model.forward(reshape(x, {context}));
  for (const auto &[name, root] : {std::pair{"logits", logits}, std::pair{"loss", loss}}) {
    const auto kernel_start = Clock::now();
    auto kernel = Kernel::compile(root, options);
    const double kernel_compile = ms_since(kernel_start);
    batches.next();
    kernel.run();
    std::vector<double> runs;
    std::vector<float> last;
    for (int i = 0; i < steps; ++i) {
      // The runtime fills the output with 0xde bytes before the last run's launches.
      cuda_detail::test::poison_device_memory(i == steps - 1);
      const auto run_start = Clock::now();
      last = kernel.run();
      runs.push_back(ms_since(run_start));
    }
    cuda_detail::test::poison_device_memory(false);
    const auto expected = Kernel::compile(root, CompileOptions{Device::cpu()}).run();
    if (last.size() != expected.size()) throw std::runtime_error(std::string(name) + ": output size");
    for (size_t i = 0; i < last.size(); ++i)
      if (!(std::abs(last[i] - expected[i]) <= 1e-4f * (1 + std::abs(expected[i]))))
        throw std::runtime_error(std::string(name) + " differs from the CPU at " + std::to_string(i) + ": " +
                                 std::to_string(last[i]) + " against " + std::to_string(expected[i]));
    std::sort(runs.begin(), runs.end());
    const auto &info = kernel.cuda().scratch_info();
    std::cout << std::fixed << std::setprecision(3) << "kernel " << name << " reuse " << (reuse ? "on" : "off")
              << " width " << config.width << " context " << context << " layers " << config.layers
              << " launches " << kernel.generated().launches.size() << " verified " << info.verified_access
              << " scratch_logical_mib " << double(info.logical_bytes) / (1 << 20) << " scratch_physical_mib "
              << double(info.physical_bytes) / (1 << 20) << " compile_ms " << kernel_compile << " run_median_ms "
              << runs[runs.size() / 2] << '\n';
  }
  const double before = used_mib();
  nn::Adam optimizer(model.parameters(), 1e-3f);
  auto start = Clock::now();
  source_capture::on_compile = capture;
  auto step = optimizer.compile(loss, options);
  const double compile_ms = ms_since(start);
  source_capture::on_compile = nullptr;
  size_t scratch_off = 0, scratch_on = 0, verified = 0;
  for (const auto &kernel : stages) {
    scratch_off += cuda_detail::prepare_cuda_access(kernel, {false, false})->physical_bytes();
    const auto shared = cuda_detail::prepare_cuda_access(kernel, {true, false});
    scratch_on += shared->physical_bytes();
    verified += shared->verified_access();
  }
  batches.next();
  step();
  const double after = used_mib();
  std::vector<double> times;
  std::uint64_t hash = 0;
  float last = 0;
  for (int i = 0; i < steps; ++i) {
    batches.next();
    start = Clock::now();
    last = step();
    times.push_back(ms_since(start));
    if (!std::isfinite(last)) throw std::runtime_error("non-finite loss");
    hash = hash * 1000003u + std::bit_cast<std::uint32_t>(last);
  }
  std::sort(times.begin(), times.end());
  std::cout << std::fixed << std::setprecision(3) << "reuse " << (reuse ? "on" : "off") << " width "
            << config.width << " context " << context << " layers " << config.layers << " parameters "
            << nn::parameter_count(model.parameters()) << " stages " << stages.size() << " verified " << verified << " scratch_off_mib "
            << double(scratch_off) / (1 << 20) << " scratch_on_mib " << double(scratch_on) / (1 << 20)
            << " device_mib " << after - before << " compile_ms "
            << compile_ms << " step_median_ms " << times[times.size() / 2] << " step_p90_ms "
            << times[times.size() * 9 / 10] << " last_loss " << last << " loss_hash " << std::hex << hash
            << std::dec << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << "training_step: " << e.what() << '\n';
  return 1;
}
