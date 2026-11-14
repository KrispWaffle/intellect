#include "intellect.hpp"
#include <iostream>

int main() {
  auto a = tensor({3}, {1, 2, 3});
  auto b = tensor({3}, {10, 20, 30});

  auto device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();
  auto kernel = Kernel::compile(a * b, device);

  for (int run = 0; run < 2; ++run) {
    auto result = kernel.run();
    for (float value : result)
      std::cout << value << ' ';
    std::cout << '\n';
  }
  return 0;
}
