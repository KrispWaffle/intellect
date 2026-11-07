#include "intellect.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  const bool cuda = argc > 1 && std::string_view(argv[1]) == "cuda";
  if (cuda) {
    const auto availability = CudaJitKernel::availability();
    if (!availability.available) {
      std::cerr << availability.reason << '\n';
      return 77;
    }
  }
  auto w = tensor({2}, {1, 2});
  auto x = tensor({2}, {2, -1});
  auto target = tensor({2}, {1, 0});
  auto residual = w * x - target;
  nn::SGD optimizer({w}, 0.1f);
  const CompileOptions options = cuda ? Device::cuda() : Device::cpu();
  auto step = optimizer.compile(sum(residual * residual), options);
  for (float expected : {5.0f, 2.6f, 1.64f}) {
    float loss = step();
    if (!(std::fabs(loss - expected) < 1e-5f))
      throw std::runtime_error("step loss");
    std::cout << loss << ' ';
  }
  if (!(std::fabs(w->values()[0] - 0.504f) < 1e-5f) ||
      !(std::fabs(w->values()[1] - 1.024f) < 1e-5f))
    throw std::runtime_error("step parameters");
  std::cout << "\nhost training ok\n";
}
