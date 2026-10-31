// Compile matmul + broadcast bias + row sum once, then reuse its CUDA code.
#include "intellect.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

static void check(const std::vector<float> &actual,
                  const std::vector<float> &expected) {
  if (actual.size() != expected.size())
    throw std::runtime_error("unexpected CUDA output size");
  for (size_t i = 0; i < actual.size(); ++i)
    if (!(std::isnan(actual[i]) && std::isnan(expected[i])) &&
        std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
      throw std::runtime_error("unexpected CUDA result");
  for (size_t i = 0; i < actual.size(); ++i)
    std::cout << (i ? " " : "") << actual[i];
  std::cout << "\n";
}

int main(int argc, char **argv) {
  bool required = argc == 2 && std::string(argv[1]) == "--require";
  if (argc != 1 && !required) {
    std::cerr << "usage: cuda [--require]\n";
    return 2;
  }
  try {
    auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << "CUDA unavailable: " << available.reason << "\n";
      return required ? 1 : 77;
    }
    auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
    auto bias = tensor({2}, {10, 20});
    auto rows = sum(matmul(a, b) + bias, std::vector<int>{-1});
    auto context = CudaContext::create();
    CudaJitOptions options;
    options.context = context;
    options.reuse_device_buffers = true;
    auto executable = CudaJitKernel::compile(rows, {genType::CUDA}, options);
    check(executable.run(), {80, 143});
    check(executable.run(), {80, 143});

    const auto argument = [](const CudaJitKernel &kernel, const auto &input) {
      for (const auto &binding : kernel.generated().bindings)
        if (binding.role == BufferRole::Input && binding.input == input)
          return binding.argument_index;
      throw std::runtime_error("missing CUDA input");
    };
    const size_t bias_argument = argument(executable, bias);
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

    auto row_input = tensor({2}, {0, 0});
    auto twice = CudaJitKernel::compile(row_input * tensor(2.0f), {genType::CUDA}, options);
    auto da = context.allocate(a->shape);
    auto db = context.allocate(b->shape);
    auto dbias = context.allocate(bias->shape);
    auto middle = context.allocate(rows->shape);
    auto final = context.allocate(rows->shape);
    da.upload(std::vector<float>{1, 2, 3, 4, 5, 6});
    db.upload(std::vector<float>{1, 2, 3, 4, 5, 6});
    dbias.upload(std::vector<float>{10, 20});
    CudaDeviceInput first_inputs[] = {{argument(executable, a), &da},
                                     {argument(executable, b), &db}, {bias_argument, &dbias}};
    CudaDeviceInput second_inputs[] = {{argument(twice, row_input), &middle}};
    for (int i = 0; i < 2; ++i) {
      executable.run_device(first_inputs, middle);
      twice.run_device(second_inputs, final);
    }
    final.download(output);
    check(output, {160, 286});
    check(executable.run(), {55, 118}); // Resident calls do not reset host bindings.
  } catch (const std::exception &e) {
    std::cerr << "cuda: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
