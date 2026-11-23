// Looks for stale reads between Nerve's chained launches.
//   stress <calls> [stages] [ldg]
// Each call runs `stages` launches (even, 64 by default) of 512 blocks, at
// least 10 per SM on the RTX 3060 Ti and the RTX 5070.
// Launch k first reads a ticket that another block wrote in launch k - 1
// and counts it if it is not base + k; a stale read returns base + k - 2.
// It then stores to a 32 MB buffer so that its last store, its own ticket for
// launch k + 1, joins a long queue. A last one-thread launch moves the base on
// for the next call. Prints the stale reads found. With "ldg" the tickets are
// read with __ldg, through the read-only data path, as NVRTC may compile a
// load of a const __restrict__ input.
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: stress <calls> [stages] [ldg]\n");
    return 2;
  }
  const long calls = std::atol(argv[1]);
  const int stages = argc > 2 ? std::atoi(argv[2]) : 64;
  const bool ldg = argc > 3 && std::string(argv[3]) == "ldg";
  if (stages < 2 || stages % 2) {
    std::fprintf(stderr, "stages must be even\n");
    return 2;
  }
  try {
    auto context = NerveContext::create();
    auto device = nerve_detail::ProgramAccess::state(context);
    const int block = 256, grid = 512, tickets = grid * block, junk = 8 << 20;
    const int stride = tickets / 3 + 1;
    GeneratedKernel k;
    k.backend = genType::CUDA;
    k.kernel_name = "stress";
    auto bind = [&](int numel) {
      k.bindings.push_back({k.bindings.size(), BufferRole::Input, Dtype::FLOAT, {numel}, size_t(numel), size_t(numel) * 4, nullptr});
    };
    bind(tickets), bind(tickets), bind(1), bind(1), bind(junk);
    k.bindings.push_back({k.bindings.size(), BufferRole::Output, Dtype::FLOAT, {1}, 1, 4, nullptr});
    const std::string params = "(float *t0, float *t1, float *base, float *stale, float *junk, float *unused)";
    for (int s = 0; s <= stages; ++s) {
      const std::string name = "stress_stage_" + std::to_string(s);
      std::string body;
      if (s == stages) {
        body = "  *(unsigned *)base += " + std::to_string(stages) + "u;\n";
      } else {
        const std::string from = s % 2 ? "t1" : "t0", to = s % 2 ? "t0" : "t1";
        const std::string slot = "(const unsigned *)" + from + " + (i * " + std::to_string(stride) + "u) % " +
                                 std::to_string(tickets) + "u";
        body = "  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, b = *(const unsigned *)base;\n"
               "  if (" + (ldg ? "__ldg(" + slot + ")" : "*(" + slot + ")") + " != b + " + std::to_string(s) +
               "u) atomicAdd((unsigned *)stale, 1u);\n"
               "  for (unsigned m = 0; m < 8; ++m) junk[((i * 8u + m) * 33u) % " + std::to_string(junk) + "u] = (float)(i + m);\n"
               "  ((unsigned *)" + to + ")[i] = b + " + std::to_string(s + 1) + "u;\n";
      }
      k.source += "extern \"C\" __global__ void " + name + params + " {\n" + body + "}\n";
      KernelLaunch l{};
      l.entry_name = name;
      l.grid_x = s == stages ? 1 : grid;
      l.block_x = s == stages ? 1 : block;
      k.launches.push_back(l);
    }
    NerveOptions options;
    options.context = context;
    auto kernel = NerveKernel::compile(k, options);
    std::vector<NerveDeviceBuffer> buffers;
    std::vector<NerveDeviceInput> inputs;
    for (size_t i = 0; i + 1 < k.bindings.size(); ++i) {
      buffers.push_back(context.allocate({int(k.bindings[i].numel)}));
      buffers.back().upload(std::vector<float>(k.bindings[i].numel, 0.0f));
    }
    for (size_t i = 0; i < buffers.size(); ++i) inputs.push_back({i, &buffers[i]});
    auto out = context.allocate({1});
    for (long c = 0; c < calls; ++c) kernel.run_device(inputs, out);
    {
      std::lock_guard lock(device->mutex);
      device->drain();
    }
    std::vector<float> word(1);
    buffers[2].download(word);
    const unsigned base = *reinterpret_cast<const unsigned *>(word.data());
    buffers[3].download(word);
    const unsigned stale = *reinterpret_cast<const unsigned *>(word.data());
    if (base != unsigned(calls * stages)) {
      std::fprintf(stderr, "FAILED: the base is %u after %ld calls of %d launches\n", base, calls, stages);
      return 1;
    }
    std::printf("%ld calls of %d launches of %d blocks, %s loads: %u stale reads in %lld\n", calls, stages, grid,
                ldg ? "__ldg" : "plain", stale,
                static_cast<long long>(calls) * stages * tickets);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
}
