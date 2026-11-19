// Writes the CUDA renderer's source for maximum(relu(x), x) - y, the pattern
// that runs GCC 13 out of memory (#148), at several sizes, for nvrtc_sweep.py.
//   intellect cuda_sources.cpp OUT_DIR
#include "intellect.hpp"
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: cuda_sources OUT_DIR\n";
    return 2;
  }
  for (int n : {1, 4096, 1 << 20}) {
    auto x = tensor({n}, std::vector<float>(static_cast<size_t>(n), 0.5f));
    auto y = tensor({n}, std::vector<float>(static_cast<size_t>(n), 0.25f));
    GenerateOptions options;
    options.backend = Backend::CUDA;
    const auto path = std::string(argv[1]) + "/relu_max_n" + std::to_string(n) + ".cu";
    std::ofstream(path) << generate(maximum(relu(x), x) - y, options).source;
    std::cout << path << "\n";
  }
  return 0;
}
