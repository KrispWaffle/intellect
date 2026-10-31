#include "intellect.hpp"
#include <iostream>

int main() {
  auto a = tensor({3}, {1, 2, 3});
  auto b = tensor({3}, {10, 20, 30});

  auto kernel = JitKernel::compile(a + b);
  auto result = kernel.run();

  for (float value : result)
    std::cout << value << ' ';
  std::cout << '\n';
  return 0;
}
