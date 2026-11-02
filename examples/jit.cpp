// Compile matmul + broadcast bias + row sum once, then reuse its compiled code.
#include "intellect.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(const std::vector<float> &actual,
                  const std::vector<float> &expected) {
  if (actual != expected)
    throw std::runtime_error("unexpected JIT result");
  for (size_t i = 0; i < actual.size(); ++i)
    std::cout << (i ? " " : "") << actual[i];
  std::cout << "\n";
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: jit WORK_ROOT [COMPILER]\n";
    return 2;
  }
  try {
    auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
    auto bias = tensor({2}, {10, 20});
    auto rows = sum(matmul(a, b) + bias, {-1});
    // Use the GPU when CUDA is available, otherwise the CPU.
    CompileOptions options{CudaJitKernel::availability().available ? Device::cuda()
                                                                   : Device::cpu()};
    if (options.device == Device::cpu()) { // CUDA rejects native compiler settings.
      options.native.work_root = argv[1];
      if (argc == 3)
        options.native.compiler = argv[2];
    }
    auto executable = Kernel::compile(rows, options);
    check(executable.run(), {80, 143});
    check(executable.run(), {80, 143});

    size_t bias_argument = 0;
    for (const auto &binding : executable.generated().bindings)
      if (binding.role == BufferRole::Input && binding.input == bias)
        bias_argument = binding.argument_index;
    std::vector<float> replacement{0, 0};
    executable.bind_input(bias_argument, std::span<const float>(replacement));
    check(executable.run(), {50, 113});
    replacement[0] = 1; // Borrowed spans expose subsequent writes.
    check(executable.run(), {51, 114});
    executable.reset_inputs(); // End the borrow before replacement is destroyed.
    check(executable.run(), {80, 143});
    executable.bind_input(bias_argument, tensor({2}, {2, 3}));
    std::vector<float> output(2);
    executable.run_into(output);
    check(output, {55, 118});
  } catch (const std::exception &e) {
    std::cerr << "jit: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
