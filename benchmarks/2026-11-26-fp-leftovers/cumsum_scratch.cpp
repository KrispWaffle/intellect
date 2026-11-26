// How much memory a cumsum's scan steps hold, per runtime. A generated kernel
// declares ceil(log2 n) - 1 input-sized scratch bindings; this prints how many
// bytes each runtime keeps for them:
//   - a C kernel (Kernel::compile on the CPU) allocates every binding;
//   - a CUDA kernel shares slots whose lifetimes do not overlap (reuse_scratch);
//   - a Program (jit() functions, training steps) recycles dead values.
// Usage: intellect benchmarks/2026-11-26-fp-leftovers/cumsum_scratch.cpp [--cuda]
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/program_storage.hpp"
#include <cstdio>
#include <string>

int main(int argc, char **argv) {
  const bool cuda = argc > 1 && std::string(argv[1]) == "--cuda";
  std::printf("shape,stages,input_bytes,kernel_scratch_bindings,kernel_scratch_bytes,"
              "cuda_physical_scratch_bytes,program_intermediate_bytes\n");
  for (auto [rows, n] : {std::pair{64, 256}, {64, 1024}, {64, 4096}, {1, 50000}}) {
    auto x = tensor({rows, n}, std::vector<float>(size_t(rows) * n, 1.0f));
    auto y = cumsum(x, -1);
    const auto generated = generate(y);
    size_t bindings = 0, bytes = 0;
    for (const auto &b : generated.bindings)
      if (b.role == BufferRole::Scratch) ++bindings, bytes += b.byte_size;
    size_t physical = 0;
    if (cuda) {
      auto kernel = Kernel::compile(y, CompileOptions{Device::cuda()});
      auto values = kernel.run();
      if (values.back() != float(n))
        throw std::runtime_error("cumsum: wrong last sum");
      physical = kernel.cuda().scratch_info().physical_bytes;
    }
    const auto program = program_detail::plan_program({y});
    const auto storage = program_detail::plan_program_storage(program);
    size_t intermediate = 0;
    for (size_t slot = 0; slot < storage.slot_bytes.size(); ++slot) {
      bool input_or_result = false;
      for (size_t id = 0; id < program.values.size(); ++id)
        if (storage.value_slots[id] == slot &&
            (program.values[id].input || id == program.results.front()))
          input_or_result = true;
      if (!input_or_result) intermediate += storage.slot_bytes[slot];
    }
    std::printf("%dx%d,%zu,%zu,%zu,%zu,%zu,%zu\n", rows, n, program.stages.size(),
                size_t(rows) * n * 4, bindings, bytes, physical, intermediate);
  }
}
