// What the CUDA backend, through libcuda, reports for the kernels
// nerve.hardware's warp_faults runs on Nerve: a trap, a trap before a store,
// and a misaligned write, each in thread 0 of block 0 on the kernel's second
// run, each in a process's fresh CUDA context, since libcuda keeps a launch
// failure for the context. It prints how long each run took. Run under
// LD_PRELOAD=trace.so (benchmarks/2026-11-22-nerve-chain-barrier/trace.cpp)
// with TRACE_OUT set, it also records what libcuda sent for each run.
//   cuda_trap trap|trap-store|misaligned
#include "intellect.hpp"
#include <chrono>
#include <cstdio>
#include <dlfcn.h>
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
  auto mark = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "trace_mark"));
  auto dump = reinterpret_cast<void (*)(const char *)>(dlsym(RTLD_DEFAULT, "trace_dump"));
  const std::string source = "__device__ unsigned runs;\n"
                             "extern \"C\" __global__ void fault(const float *in, float *out) {\n"
                             "  if (threadIdx.x == 0 && blockIdx.x == 0 && atomicAdd(&runs, 1u) == 1u) { " + statement + " }\n}\n";
  try {
    auto kernel = CudaJitKernel::compile_source({.source = source, .entry = "fault", .inputs = {{1}}, .output = {1}, .grid = 2, .block = 32});
    const float one[] = {1.0f};
    kernel.bind_input(0, one);
    for (const char *run : {"good", "faulting"}) {
      if (mark) mark();
      const auto start = std::chrono::steady_clock::now();
      std::string outcome;
      try {
        const auto out = kernel.run();
        outcome = "no error; output " + std::to_string(out[0]);
      } catch (const std::exception &e) {
        outcome = e.what();
      }
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (dump) dump((kind + ", " + run + " run").c_str());
      std::printf("cuda %s, %s run, %.3f ms: %s\n", kind.c_str(), run, ms, outcome.c_str());
    }
  } catch (const std::exception &e) {
    std::printf("cuda %s: %s\n", kind.c_str(), e.what());
  }
  return 0;
}
