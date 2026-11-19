// Usage: bits KEY C|LLVM|ASM|CUDA|WGSL Baseline|Default
#include "cases.hpp"
#include <bit>
#include <cstdio>

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: bits KEY C|LLVM|ASM|CUDA|WGSL Baseline|Default\n");
    return 2;
  }
  const std::string key = argv[1], backend = argv[2], mode = argv[3];
  CompileOptions options;
  options.backend = backend == "LLVM" ? Backend::LLVM : backend == "ASM" ? Backend::ASM
                    : backend == "CUDA" ? Backend::CUDA : backend == "WGSL" ? Backend::WGSL : Backend::C;
  options.device = backend == "CUDA" ? Device::cuda() : backend == "WGSL" ? Device::webgpu() : Device::cpu();
  options.graph = GraphCompileOptions{};
  options.graph->schedule = mode == "Baseline" ? ScheduleMode::Baseline : ScheduleMode::Default;
  for (const auto &[name, graph] : store_or_recompute::all_graphs())
    if (name == key) {
      const auto out = Kernel::compile(graph(), options).run();
      for (size_t i = 0; i < out.size(); i++)
        std::printf("%zu %08x %.9g\n", i, std::bit_cast<std::uint32_t>(out[i]), out[i]);
      return 0;
    }
  std::fprintf(stderr, "no graph %s\n", key.c_str());
  return 1;
}
