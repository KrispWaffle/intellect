#ifndef INTELLECT_TESTS_CUDA_POISON_HPP
#define INTELLECT_TESTS_CUDA_POISON_HPP

#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "poison.hpp"
#include <span>
#include <string>
#include <variant>
#include <vector>

inline std::vector<float> run_cuda_poisoned(const CudaJitKernel &kernel, const std::string &what) {
  const auto &g = kernel.generated();
  const auto context = kernel.context();
  std::vector<CudaDeviceBuffer> buffers;
  std::vector<CudaDeviceInput> inputs;
  buffers.reserve(g.bindings.size());
  for (const auto &b : g.bindings) if (b.role == BufferRole::Input) {
    buffers.push_back(context.allocate(b.shape));
    buffers.back().upload(b.input->values());
    inputs.push_back({b.argument_index, &buffers.back()});
  }
  auto output = context.allocate(g.bindings.back().shape);
  return poisoned(g.bindings.back().numel, what, [&](std::span<float> out) {
    output.upload(out);
    kernel.run_device(inputs, output);
    output.download(out);
  });
}

#ifdef INTELLECT_CUDA_TEST_HOOKS
inline CudaContext poison_allocations_and_share_context() {
  cuda_detail::test::poison_allocations(true);
  static const CudaContext context = CudaContext::create();
  return context;
}
#endif

#endif
