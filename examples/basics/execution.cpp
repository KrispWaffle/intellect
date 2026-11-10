#include "intellect.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static const char *usage =
    "usage: execution [--backend c|llvm|asm] [--compiler FILE] [--work-root DIR]\n"
    "       execution --cuda [--device INDEX] [--require]\n"
    "Without options, uses CUDA device 0 when available, otherwise the CPU.\n";

static int usage_error(const std::string &message) {
  std::cerr << "execution: " << message << '\n' << usage;
  return 2;
}

static void check(const std::vector<float> &actual,
                  const std::vector<float> &expected) {
  if (actual != expected)
    throw std::runtime_error("unexpected execution result");
  for (size_t i = 0; i < actual.size(); ++i)
    std::cout << (i ? " " : "") << actual[i];
  std::cout << '\n';
}

int main(int argc, char **argv) {
  bool use_cuda = false, required = false, has_device = false, has_native = false;
  int ordinal = 0;
  std::string backend;
  CompileOptions options;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--cuda") {
      use_cuda = true;
    } else if (arg == "--require") {
      required = true;
    } else if (arg == "--backend" || arg == "--compiler" ||
               arg == "--work-root" || arg == "--device") {
      if (i + 1 >= argc)
        return usage_error(arg + " needs a value");
      std::string value = argv[++i];
      if (arg == "--backend") {
        backend = value;
        if (backend != "c" && backend != "llvm" && backend != "asm")
          return usage_error("--backend must be c, llvm or asm");
      } else if (arg == "--compiler") {
        has_native = true;
        options.native.compiler = value;
      } else if (arg == "--work-root") {
        has_native = true;
        options.native.work_root = value;
      } else {
        has_device = true;
        auto parsed = std::from_chars(value.data(), value.data() + value.size(), ordinal);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || ordinal < 0)
          return usage_error("--device must be a nonnegative integer");
      }
    } else if (arg == "--help" || arg == "-h") {
      std::cout << usage;
      return 0;
    } else {
      return usage_error("unknown argument '" + arg + "'");
    }
  }
  if (!use_cuda && (has_device || required))
    return usage_error("--device and --require need --cuda");
  if (use_cuda && (!backend.empty() || has_native))
    return usage_error("--backend, --compiler and --work-root apply only to CPU execution");
  if (!use_cuda && backend.empty() && !has_native)
    use_cuda = CudaJitKernel::availability().available;

  try {
    options.device = use_cuda ? Device::cuda(ordinal) : Device::cpu();
    if (backend == "c") options.backend = Backend::C;
    else if (backend == "llvm") options.backend = Backend::LLVM;
    else if (backend == "asm") options.backend = Backend::ASM;
    if (use_cuda) {
      const auto available = CudaJitKernel::availability(ordinal);
      if (!available.available) {
        std::cout << "CUDA unavailable: " << available.reason << '\n';
        return required ? 1 : 77;
      }
    }

    auto x = tensor({3}, {1.0f, 2.0f, 3.0f});
    auto w = tensor({3}, {2.0f, 2.0f, 2.0f});
    auto bias = tensor({3}, {1.0f, 1.0f, 1.0f});
    auto kernel = Kernel::compile(x * w + bias, options);
    check(kernel.run(), {3, 5, 7});
    check(kernel.run(), {3, 5, 7});

    size_t x_argument = 0;
    bool found = false;
    for (const auto &binding : kernel.generated().bindings)
      if (binding.role == BufferRole::Input && binding.input == x) {
        x_argument = binding.argument_index;
        found = true;
      }
    if (!found) throw std::runtime_error("missing input binding");
    std::vector<float> replacement{4, 5, 6};
    kernel.bind_input(x_argument, std::span<const float>(replacement));
    std::vector<float> output(3);
    kernel.run_into(output);
    check(output, {9, 11, 13});
    replacement[0] = 7; // Borrowed inputs expose later writes, including on CUDA.
    kernel.run_into(output);
    check(output, {15, 11, 13});
    kernel.reset_inputs(); // End the borrow before replacement is destroyed.
    check(kernel.run(), {3, 5, 7});
    kernel.bind_input(x_argument, tensor({3}, {9, 10, 11}));
    kernel.run_into(output);
    check(output, {19, 21, 23});
  } catch (const std::exception &e) {
    std::cerr << "execution: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
