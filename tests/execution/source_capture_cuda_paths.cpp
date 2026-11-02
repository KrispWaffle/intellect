#include "intellect.hpp"
#include "backends/cuda/program.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  const std::string_view mode(argv[1]);
  auto input = tensor({2}, {1, 2});
  CudaJitOptions options;
  options.graphs = mode == "batched-invalid-options";
  auto kernel = CudaJitKernel::compile(input * tensor(2.0f), {genType::CUDA}, options);
  std::vector<float> output(2, std::numeric_limits<float>::quiet_NaN());
  if (mode == "batched") {
    kernel.run_batched_into(output, 2);
  } else if (mode == "batched-rejected" || mode == "batched-recovered" ||
             mode == "batched-over-limit" || mode == "batched-invalid-options") {
    const size_t repetitions = mode == "batched-over-limit" ? 1000001 :
        mode == "batched-invalid-options" ? 2 : 0;
    bool rejected = false;
    try { kernel.run_batched_into(output, repetitions); }
    catch (const std::invalid_argument &) { rejected = true; }
    if (!rejected || !std::isnan(output[0]) || !std::isnan(output[1]))
      throw std::runtime_error("invalid CUDA batch must fail without writing output");
    std::cout << "batch rejection verified\n";
    if (mode != "batched-recovered") return 0;
    kernel.run_batched_into(output, 2);
  } else if (mode == "device" || mode == "device-rejected" || mode == "device-recovered") {
    auto context = kernel.context();
    auto in = context.allocate({2}), out = context.allocate({2});
    in.upload(input->values());
    out.upload(output);
    std::vector<CudaDeviceInput> bindings;
    for (const auto &binding : kernel.generated().bindings)
      if (binding.role == BufferRole::Input && binding.input == input)
        bindings.push_back({binding.argument_index, &in});
    if (bindings.size() != 1) throw std::runtime_error("missing CUDA input");
    if (mode != "device") {
      auto moved = std::move(out);
      bool rejected = false;
      try { kernel.run_device(bindings, out); }
      catch (const std::logic_error &) { rejected = true; }
      moved.download(output);
      if (!rejected || !std::isnan(output[0]) || !std::isnan(output[1]))
        throw std::runtime_error("moved CUDA output must fail without writing");
      std::cout << "device output rejection verified\n";
      if (mode == "device-rejected") return 0;
      out = std::move(moved);
    }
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
