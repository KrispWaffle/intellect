#include "intellect.hpp"
#include "backends/cuda/program.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  const std::string_view mode(argv[1]);
  auto input = tensor({2}, {1, 2});
  auto kernel = CudaJitKernel::compile(input * tensor(2.0f));
  std::vector<float> output(2, std::numeric_limits<float>::quiet_NaN());
  if (mode == "batched") {
    kernel.run_batched_into(output, 2);
  } else if (mode == "device") {
    auto context = kernel.context();
    auto in = context.allocate({2}), out = context.allocate({2});
    in.upload(input->values());
    out.upload(output);
    std::vector<CudaDeviceInput> bindings;
    for (const auto &binding : kernel.generated().bindings)
      if (binding.role == BufferRole::Input && binding.input == input)
        bindings.push_back({binding.argument_index, &in});
    if (bindings.size() != 1) throw std::runtime_error("missing CUDA input");
    kernel.run_device(bindings, out);
    out.download(output);
  } else if (mode == "empty") {
    kernel.run_into(output);
    cuda_detail::ProgramExecutor empty({}, {});
    empty.run();
  } else {
    return 2;
  }
  if (output != std::vector<float>{2, 4}) throw std::runtime_error("CUDA path output");
  std::cout << mode << " output verified\n";
}
