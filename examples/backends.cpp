// Emits one expression with every backend, with and without optimization.
// The optimizer folds the scalar constants, drops the multiply by one and
// rewrites a * 2 as a + a, so the optimized kernels do less work.
#include "intellect.hpp"
#include <iostream>

int main() {
  auto a = tensor({4}, {1.0f, 2.0f, 3.0f, 4.0f});
  auto b = tensor({4}, {0.5f, 0.25f, 0.125f, 0.0625f});
  auto expr = (a - b) * (tensor(0.5f) + tensor(0.5f)) + a * tensor(2.0f);

  struct Target {
    const char *label;
    genType backend;
    X86ABI abi;
  };
  const Target targets[] = {
      {"C", genType::C, native_x86_abi},
      {"LLVM IR", genType::LLVM, native_x86_abi},
      {"x86-64 assembly (System V)", genType::ASM, X86ABI::SystemV},
      {"x86-64 assembly (Windows)", genType::ASM, X86ABI::Windows},
  };

  for (const Target &target : targets) {
    for (bool optimize : {false, true}) {
      GenerateOptions options;
      options.backend = target.backend;
      options.x86_abi = target.abi;
      options.kernel_name = "blend";
      options.optimize = optimize;
      std::cout << "==== " << target.label
                << (optimize ? ", optimized" : ", unoptimized") << " ====\n"
                << generate(expr, options).source << "\n";
    }
  }
  return 0;
}
