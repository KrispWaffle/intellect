#include "intellect.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

// One pointer per input, in the order of CudaSourceKernel::inputs, then the output.
static const char *source = R"(
extern "C" __global__ void scaled_add(const float *x, const float *y, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 8) out[i] = 2.0f * x[i] + y[i];
}
)";

int main(int argc, char **argv) {
  bool required = argc == 2 && std::string(argv[1]) == "--require";
  if (argc != 1 && !required) {
    std::cerr << "usage: cuda_source [--require]\n";
    return 2;
  }
  try {
    auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << "CUDA unavailable: " << available.reason << "\n";
      return required ? 1 : 77;
    }
    auto context = CudaContext::create(0);
    CudaJitOptions options;
    options.context = context;
    auto kernel = CudaJitKernel::compile_source(
        {.source = source, .entry = "scaled_add", .inputs = {{2, 4}, {8}}, .output = {8},
         .grid = 2, .block = 4},
        options);

    std::vector<float> x{1, 2, 3, 4, 5, 6, 7, 8}, y{10, 20, 30, 40, 50, 60, 70, 80};
    auto dx = context.allocate({2, 4}), dy = context.allocate({8}), out = context.allocate({8});
    dx.upload(x);
    dy.upload(y);
    // NaN first, so an element the kernel skips cannot pass the check below.
    out.upload(std::vector<float>(8, std::numeric_limits<float>::quiet_NaN()));
    CudaDeviceInput inputs[] = {{0, &dx}, {1, &dy}};
    kernel.run_device(inputs, out);

    std::vector<float> result(8);
    out.download(result);
    for (size_t i = 0; i < result.size(); ++i) {
      float expected = 2.0f * x[i] + y[i];
      if (std::bit_cast<uint32_t>(result[i]) != std::bit_cast<uint32_t>(expected))
        throw std::runtime_error("unexpected result at " + std::to_string(i));
    }
    for (size_t i = 0; i < result.size(); ++i)
      std::cout << (i ? " " : "") << result[i];
    std::cout << "\n";
  } catch (const std::exception &e) {
    std::cerr << "cuda_source: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
