// This program exports functions named like a JIT kernel's entry and its
// first stage, as a host linked with -rdynamic does. On ELF, a module's calls
// between its own global functions bind to such host definitions unless the
// module is linked to prefer its own.
#include "runtime/jit.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

extern "C" {
int host_calls = 0;
void kernel() { ++host_calls; }
void kernel_stage_0() { ++host_calls; }
}

namespace {
void runs_its_own(const GeneratedKernel &generated, const JitOptions &options, const std::string &what) {
  host_calls = 0;
  const auto out = run_poisoned(JitKernel::compile(generated, options), what);
  check(host_calls == 0, what + " called the host's function");
  check(out == std::vector<float>{3, 4, 5}, what + " result");
}
}

int main(int argc, char **argv) {
  try {
    JitOptions options;
    options.compile_cache_directory.clear();
    fs::path clang;
    bool require_llvm = false;
    for (int i = 1; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--require-llvm") require_llvm = true;
      else if (i + 1 < argc && flag == "--work-root") options.work_root = argv[++i];
      else if (i + 1 < argc && flag == "--cc") options.compiler = argv[++i];
      else if (i + 1 < argc && flag == "--clang") clang = argv[++i];
      else throw std::runtime_error("unknown or incomplete argument: " + flag);
    }
    check(!options.work_root.empty() && !options.compiler.empty(), "--work-root and --cc are required");
    check(!clang.empty() || !require_llvm, "required LLVM compiler absent");
    fs::create_directories(options.work_root);

    const auto plus = tensor({3}, {1, 2, 3}) + tensor(2.0f);
    auto staged = generate(plus);
    check(!staged.cpu_stages.empty() && staged.kernel_name == "kernel", "a staged C kernel named kernel");
    runs_its_own(staged, options, "a C kernel's stage");
    auto whole = staged;
    whole.cpu_stages.clear();
    runs_its_own(whole, options, "a C kernel's entry");
    if (!clang.empty()) {
      GenerateOptions llvm;
      llvm.backend = genType::LLVM;
      auto with_clang = options;
      with_clang.compiler = clang;
      runs_its_own(generate(plus, llvm), with_clang, "an LLVM kernel");
    }
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__APPLE__)
    GenerateOptions assembly;
    assembly.backend = genType::ASM;
    runs_its_own(generate(plus, assembly), options, "an assembly kernel");
#endif
    std::cout << checks << " host symbol checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
