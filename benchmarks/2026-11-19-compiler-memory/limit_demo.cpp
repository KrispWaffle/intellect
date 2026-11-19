// Compiles a kernel whose middle stage takes relu and then a maximum with the
// same value, the pattern that runs GCC 13's VRP pass out of memory (#148),
// with the given compiler and memory limit, and prints the JIT's error.
//   intellect limit_demo.cpp COMPILER LIMIT_MIB
#include "intellect.hpp"
#include <cstdlib>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: limit_demo COMPILER LIMIT_MIB\n";
    return 2;
  }
  auto v = tensor({64}, std::vector<float>(64, 0.5f));
  auto y = tensor({1}, {0.125f});
  auto s = reshape(sum(v), {1});
  auto out = maximum(relu(s), s) - y;
  const auto kernel = generate(out, GenerateOptions{});
  std::cout << kernel.cpu_stages.size() << " stages\n";
  CompileOptions options;
  options.native.compiler = argv[1];
  options.native.compile_memory_limit = std::strtoull(argv[2], nullptr, 10) << 20;
  try {
    Kernel::compile(out, options);
    std::cout << "compiled\n";
  } catch (const std::exception &error) {
    std::cout << error.what() << "\n";
    return 1;
  }
  return 0;
}
