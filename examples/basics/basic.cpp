// Builds out = x * w + b, then prints the generated C kernel and the order in
// which a caller must pass its buffers.
#include "intellect.hpp"
#include <iostream>
#include <string>

int main() {
  auto x = tensor({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  auto w = tensor({2, 3}, {0.5f, 0.5f, 0.5f, -1.0f, -1.0f, -1.0f});
  auto b = tensor({2, 3}, {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f});

  GenerateOptions options;
  options.kernel_name = "affine";
  GeneratedKernel kernel = generate(x * w + b, options);

  std::cout << kernel.source << "\n";
  for (const BufferBinding &binding : kernel.bindings) {
    std::string name = binding.role == BufferRole::Scratch ? "scratch" : "out";
    if (binding.input == x)
      name = "x";
    else if (binding.input == w)
      name = "w";
    else if (binding.input == b)
      name = "b";
    std::cout << "arg" << binding.argument_index << ": " << name << " ("
              << (binding.role == BufferRole::Input ? "input" :
                  binding.role == BufferRole::Scratch ? "scratch" : "output")
              << ", " << binding.numel << " floats, " << binding.byte_size
              << " bytes)\n";
  }
  return 0;
}
