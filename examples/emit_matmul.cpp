// Emit a shape-specialized C kernel for the ahead-of-time benchmark build.
#include "intellect.hpp"
#include <charconv>
#include <fstream>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("usage: emit_matmul SIZE OUTPUT.c");
    const std::string_view text = argv[1];
    int size = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), size);
    if (error != std::errc{} || end != text.data() + text.size() || size < 1 || size > 46340)
      throw std::invalid_argument("SIZE must be between 1 and 46340");
    const auto count = static_cast<size_t>(size) * size;
    auto a = std::make_shared<Tensor>(std::vector<int>{size, size}, std::vector<float>(count));
    auto b = std::make_shared<Tensor>(std::vector<int>{size, size}, std::vector<float>(count));
    GenerateOptions options;
    options.kernel_name = "matmul_aot";
    auto kernel = generate(matmul(a, b), options);
    // Reject ABI changes before the benchmark calls the function directly.
    if (kernel.bindings.size() != 3 || kernel.bindings[0].input != a ||
        kernel.bindings[1].input != b || kernel.bindings[2].role != BufferRole::Output)
      throw std::runtime_error("unexpected matmul buffer bindings");
    std::ofstream file(argv[2], std::ios::binary);
    file << kernel.source;
    file.close();
    if (!file)
      throw std::runtime_error("cannot write generated matmul source");
  } catch (const std::exception &e) {
    std::cerr << "emit_matmul: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
