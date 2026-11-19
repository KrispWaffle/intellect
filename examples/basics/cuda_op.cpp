#include "intellect.hpp"
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// The function rounds as intellect's own CUDA does (__fmul_rn, __fadd_rn), so
// the same graph of ordinary ops gives the same bits.
static const char *source = R"(
__device__ void scaled_add(const float *x, const float *y, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 8) out[i] = __fadd_rn(__fmul_rn(2.0f, x[i]), y[i]);
}
)";

static void same_bits(std::span<const float> got, std::span<const float> want, const std::string &what) {
  for (size_t i = 0; i < want.size(); ++i)
    if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i]))
      throw std::runtime_error(what + " differs at " + std::to_string(i));
}

int main(int argc, char **argv) {
  bool required = argc == 2 && std::string(argv[1]) == "--require";
  if (argc != 1 && !required) {
    std::cerr << "usage: cuda_op [--require]\n";
    return 2;
  }
  try {
    auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << "CUDA unavailable: " << available.reason << "\n";
      return required ? 1 : 77;
    }
    const CudaOp scaled_add{source, "scaled_add", 2, 4};
    const std::vector<float> xs{1, 2, 3, 4, 5, 6, 7, 8}, ys{10, 20, 30, 40, 50, 60, 70, 80};
    auto x = tensor({8}, xs), y = tensor({8}, ys);

    // The operation reads x * x, which an earlier stage of the kernel computes.
    auto kernel = Kernel::compile(cuda_op(scaled_add, {x * x, y}, {8}), Device::cuda());
    auto context = kernel.cuda().context();
    auto dx = context.allocate({8}), dy = context.allocate({8}), out = context.allocate({8});
    dx.upload(xs);
    dy.upload(ys);
    out.upload(std::vector<float>(8, std::numeric_limits<float>::quiet_NaN()));
    CudaDeviceInput inputs[] = {{0, &dx}, {1, &dy}};
    kernel.cuda().run_device(inputs, out);
    std::vector<float> result(8);
    out.download(result);
    same_bits(result, Kernel::compile(x * x * tensor(2.0f) + y, Device::cuda()).run(),
              "the operation's output");

    // Its gradient, from ordinary ops: 2 for x and 1 for y. One SGD step
    // through it moves w as one through the same ordinary ops does.
    auto w = tensor({8}, std::vector<float>(8, 0.5f)), w_twin = tensor({8}, std::vector<float>(8, 0.5f));
    auto z = cuda_op(scaled_add, {w, y}, {8},
                     [](const TensorList &in, const TensorPtr &, const TensorPtr &g) -> TensorList {
                       return {g * tensor(2.0f), g};
                     });
    auto z_twin = w_twin * tensor(2.0f) + y;
    nn::SGD sgd({w}, 0.01f), sgd_twin({w_twin}, 0.01f);
    sgd.compile(sum(z * z), Device::cuda())();
    sgd_twin.compile(sum(z_twin * z_twin), Device::cuda())();
    same_bits(std::as_const(*w).values(), std::as_const(*w_twin).values(), "the trained parameter");

    for (size_t i = 0; i < result.size(); ++i)
      std::cout << (i ? " " : "") << result[i];
    std::cout << "\n";
  } catch (const std::exception &e) {
    std::cerr << "cuda_op: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
