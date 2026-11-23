#include "intellect.hpp"
#include <iostream>

int main() {
  const auto out = export_directory();
  if (out.empty()) {
    std::cerr << "usage: intellect export examples/codegen/emit_program.cpp -o DIR\n";
    return 2;
  }
  auto x = tensor({5}, {0.0f, 1.25f, 2.5f, 3.75f, 5.0f});
  auto gamma = tensor({5}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  auto beta = tensor({5}, {0.0f, 0.0f, 10.0f, 0.0f, 0.0f});
  auto y = (x - tensor(2.5f)) / tensor(1.25f) * gamma + beta;
  export_c("normalize", {.inputs = {{"x", x}}, .results = {{"y", y}}}, out);
  return 0;
}
