#include "intellect.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main(int argc, char **) {
  if (argc > 1) {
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
  CompileOptions options = argc > 1 ? Device::cuda() : Device::cpu();
  auto step = nn::compile_resident(optimizer, sum(residual * residual), options);
  std::cout << "planned stages " << step.info().stages << '\n';
  for (float expected : {5.0f, 2.6f, 1.64f}) {
    float loss = step();
    if (!(std::fabs(loss - expected) < 1e-5f))
      throw std::runtime_error("resident loss");
    std::cout << loss << ' ';
  }
  step.download_state();
  if (!(std::fabs(w->values()[0] - 0.504f) < 1e-5f) ||
      !(std::fabs(w->values()[1] - 1.024f) < 1e-5f))
    throw std::runtime_error("resident state");
  std::cout << "\nresident training ok\n";
}
