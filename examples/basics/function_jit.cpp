// Function-level JIT: trace a function once per input-shape signature, then
// replay the compiled plan with new inputs, on the GPU when CUDA is available
// and otherwise on the CPU. With --cuda, also compares direct kernel launches
// against CUDA graph replay on device-resident buffers.
#include "intellect.hpp"
#include <charconv>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static const char *usage = "usage: function_jit [--cuda] [--device INDEX] [--iterations N] [--require]\n";

// A layer norm followed by log-softmax: several small launches per call on CUDA.
static TensorList layer(const TensorList &in, const std::shared_ptr<Tensor> &gain) {
  auto x = in.at(0);
  auto centered = x - mean(x, {-1}, true);
  auto norm = centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f));
  return {nn::log_softmax(norm * gain)};
}

static std::shared_ptr<Tensor> batch(std::vector<int> shape, float seed) {
  std::vector<float> v(static_cast<size_t>(checked_numel(shape)));
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = std::sin(seed * static_cast<float>(i + 1));
  return tensor(std::move(shape), std::move(v));
}

static void traced(Device device) {
  const char *name = device == Device::cpu() ? "cpu " : "cuda";
  auto gain = batch({16}, 0.25f);
  auto f = jit([&](const TensorList &in) { return layer(in, gain); }, device);
  for (float seed : {0.5f, 1.0f, 2.0f}) {
    auto out = f({batch({4, 16}, seed)});
    std::printf("%s [4,16] seed %.1f: out[0] = %f\n", name, seed, out[0]->values()[0]);
  }
  f({batch({8, 16}, 1.0f)});
  std::printf("%s traces %zu, specializations %zu\n", name, f.traces(), f.specializations());
}

// Microseconds per resident call, direct launches versus graph replay.
static double resident_us(int ordinal, bool graphs, int iterations, size_t &launches) {
  auto context = CudaContext::create(ordinal);
  CompileOptions o{Device::cuda(ordinal)};
  o.cuda.context = context;
  o.cuda.graphs = graphs;
  auto x = batch({64, 64}, 0.125f), gain = batch({64}, 0.25f);
  auto kernel = Kernel::compile(layer({x}, gain).at(0), o);
  launches = kernel.generated().launches.size();
  std::vector<CudaDeviceBuffer> buffers;
  std::vector<CudaDeviceInput> inputs;
  for (const auto &b : kernel.generated().bindings) {
    if (b.role != BufferRole::Input)
      continue;
    buffers.push_back(context.allocate(b.shape));
    buffers.back().upload(std::const_pointer_cast<Tensor>(b.input)->values());
  }
  size_t next = 0;
  for (const auto &b : kernel.generated().bindings)
    if (b.role == BufferRole::Input)
      inputs.push_back({b.argument_index, &buffers[next++]});
  auto out = context.allocate(kernel.generated().bindings.back().shape);
  for (int i = 0; i < 20; ++i)
    kernel.cuda().run_device(inputs, out);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i)
    kernel.cuda().run_device(inputs, out);
  std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
  return elapsed.count() / iterations;
}

int main(int argc, char **argv) {
  bool use_cuda = false, required = false;
  int ordinal = 0, iterations = 2000;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--cuda") {
      use_cuda = true;
    } else if (arg == "--require") {
      required = true;
    } else if ((arg == "--device" || arg == "--iterations") && i + 1 < argc) {
      std::string value = argv[++i];
      int &target = arg == "--device" ? ordinal : iterations;
      auto parsed = std::from_chars(value.data(), value.data() + value.size(), target);
      if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || target < 0 ||
          (arg == "--iterations" && !target)) {
        std::cerr << "function_jit: bad " << arg << '\n' << usage;
        return 2;
      }
    } else if (arg == "--help" || arg == "-h") {
      std::cout << usage;
      return 0;
    } else {
      std::cerr << "function_jit: unknown argument " << arg << '\n' << usage;
      return 2;
    }
  }
  try {
    // Use the GPU when CUDA is available, otherwise the CPU.
    traced(CudaJitKernel::availability().available ? Device::cuda() : Device::cpu());
    if (!use_cuda)
      return 0;
    if (auto available = CudaJitKernel::availability(ordinal); !available.available) {
      std::cout << "cuda skipped: " << available.reason << '\n';
      return required ? 1 : 77;
    }
    size_t launches = 0;
    double direct = resident_us(ordinal, false, iterations, launches);
    double graph = resident_us(ordinal, true, iterations, launches);
    std::printf("cuda [64,64] %zu launches per call: direct %.2f us, graph %.2f us (%.2fx)\n",
                launches, direct, graph, direct / graph);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "function_jit: " << e.what() << '\n';
    return 1;
  }
}
