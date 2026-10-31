#include "cli_kernel.hpp"
#include <iostream>

int main(int argc, char **argv) try {
  auto output = intellect_kernel();
  if (!output) throw std::runtime_error("intellect_kernel() returned null");
  return intellect_kernel_command(argc, argv, std::move(output));
} catch (const std::exception &error) {
  std::cerr << "intellect: error: " << error.what() << '\n';
  return 1;
}
