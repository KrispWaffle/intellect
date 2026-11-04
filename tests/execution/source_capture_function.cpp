#include "intellect.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  const auto availability = CudaJitKernel::availability();
  if (!availability.available) {
    std::cerr << availability.reason << '\n';
    return 77;
  }
  auto f = jit([](const TensorList &in) -> TensorList { return {in.at(0) * tensor(2.0f)}; },
               Device::cuda(0));
  auto x = tensor({1024, 1024}, std::vector<float>(1024 * 1024, 1.5f));
  for (int call = 0; call < 5; ++call) {
    auto out = f({x});
    for (float v : out.at(0)->values())
      if (v != 3.0f) throw std::runtime_error("CUDA function output");
  }
  std::cout << "function calls verified\n";
}
