// What the CUDA backend, through libcuda, reports for the kernels
// nerve.hardware's warp_faults runs on Nerve: a trap, a trap before a store,
// and a misaligned write, each in thread 0 of block 0, each in a process's
// fresh CUDA context, since libcuda keeps a launch failure for the context.
//   cuda_trap trap|trap-store|misaligned
#include "intellect.hpp"
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  const std::string kind = argc > 1 ? argv[1] : "";
  std::string statement;
  if (kind == "trap") statement = "__trap();";
  else if (kind == "trap-store") statement = "out[0] = 3.0f; asm volatile(\"trap;\"); out[0] = 5.0f;";
  else if (kind == "misaligned") statement = "*(volatile float *)((char *)out + 2) = 1.0f;";
  else {
    std::fprintf(stderr, "usage: cuda_trap trap|trap-store|misaligned\n");
    return 2;
  }
  const std::string source = "extern \"C\" __global__ void fault(const float *in, float *out) {\n"
                             "  if (threadIdx.x == 0 && blockIdx.x == 0 && in[0] > 0.0f) { " + statement + " }\n}\n";
  try {
    auto kernel = CudaJitKernel::compile_source({.source = source, .entry = "fault", .inputs = {{1}}, .output = {1}, .grid = 2, .block = 32});
    const float one[] = {1.0f};
    kernel.bind_input(0, one);
    const auto out = kernel.run();
    std::printf("cuda %s: no error; output %g\n", kind.c_str(), out[0]);
  } catch (const std::exception &e) {
    std::printf("cuda %s: %s\n", kind.c_str(), e.what());
  }
  return 0;
}
