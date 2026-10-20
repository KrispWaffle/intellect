#include "intellect.hpp"
#include <charconv>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

// Source emission is the default; compilation requires --run.

struct Example {
  std::shared_ptr<Tensor> output;
  std::vector<std::pair<std::string, std::shared_ptr<Tensor>>> inputs;
};

static Example neuron_example() {
  auto x = tensor({3}, {1.5f, 2.0f, 3.5f});
  auto w = tensor({3}, {0.5f, 0.1f, -0.5f});
  auto b = tensor({3}, {0.1f, 0.1f, 0.1f});
  return {x * w + b, {{"x", x}, {"w", w}, {"b", b}}};
}

static Example mul_add_example() {
  auto a = tensor({4}, {1, 2, 3, 4});
  auto b = tensor({4}, {5, 6, 7, 8});
  return {(a * b) + a, {{"a", a}, {"b", b}}};
}

static Example matmul_example() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  return {matmul(a, b), {{"a", a}, {"b", b}}};
}

static Example reduction_example() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  return {sum(a, std::vector<int>{1}), {{"a", a}}};
}

static Example broadcast_example() {
  auto a = tensor({2, 1}, {10, 20});
  auto b = tensor({3}, {1, 2, 3});
  return {a + b, {{"a", a}, {"b", b}}};
}

static const char *usage =
    "Usage: intellect [options]\n"
    "\n"
    "Generate a float32 kernel for a built-in example and print\n"
    "its source. Only --run compiles and executes it.\n"
    "\n"
    "Options:\n"
    "  --example NAME   neuron (default): out = x * w + b\n"
    "                   mul-add:          out = a * b + a\n"
    "                   matmul, reduction (row sums), broadcast\n"
    "  --run            compile once and print output values instead of source\n"
    "  --compiler FILE  GCC-compatible driver for native --run\n"
    "  --work-root DIR  JIT artifact parent directory for native --run\n"
    "  --device INDEX   CUDA device for --emit cuda --run (default: 0)\n"
    "  --emit KIND      c (default), llvm, asm or cuda\n"
    "  --name SYMBOL    kernel function name (default: kernel)\n"
    "  --output FILE    write the source to FILE instead of stdout\n"
    "  --no-opt         skip graph optimization\n"
    "  --abi ABI        x86-64 calling convention for --emit asm:\n"
    "                   native (default), sysv or windows\n"
    "  --bindings       describe the kernel arguments on stderr\n"
    "  -h, --help       show this help\n";

static int usage_error(const std::string &message) {
  std::cerr << "intellect: " << message << "\n"
            << "Try 'intellect --help'.\n";
  return 2;
}

static std::string shape_text(const std::vector<int> &shape) {
  std::string text = "[";
  for (size_t i = 0; i < shape.size(); i++) {
    if (i > 0)
      text += ",";
    text += std::to_string(shape[i]);
  }
  return text + "]";
}

static void print_bindings(const GeneratedKernel &kernel, const Example &example) {
  for (const auto &binding : kernel.bindings) {
    std::string label = binding.role == BufferRole::Scratch ? "scratch" : "out";
    if (binding.role == BufferRole::Input) {
      label = "?";
      for (const auto &[name, input] : example.inputs) {
        if (binding.input.get() == input.get())
          label = name;
      }
    }
    std::cerr << "arg" << binding.argument_index << " "
              << (binding.role == BufferRole::Input ? "input" :
                  binding.role == BufferRole::Scratch ? "scratch" : "output") << " "
              << label << " float32 shape=" << shape_text(binding.shape)
              << " bytes=" << binding.byte_size << "\n";
  }
}

int main(int argc, char **argv) {
  std::string example_name = "neuron";
  std::string emit = "c";
  std::string abi;
  std::string output_path;
  bool show_bindings = false;
  bool run = false;
  bool has_device = false, has_compiler = false, has_work_root = false;
  std::string compiler, work_root, device;
  int device_ordinal = 0;
  CompileOptions execution_options;
  GenerateOptions options;

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    auto value = [&](std::string &dest) {
      if (i + 1 >= argc)
        return false;
      dest = argv[++i];
      return true;
    };
    if (arg == "-h" || arg == "--help") {
      std::cout << usage;
      return 0;
    } else if (arg == "--example") {
      if (!value(example_name))
        return usage_error("--example needs a value");
    } else if (arg == "--emit") {
      if (!value(emit))
        return usage_error("--emit needs a value");
    } else if (arg == "--name") {
      if (!value(options.kernel_name))
        return usage_error("--name needs a value");
    } else if (arg == "--output") {
      if (!value(output_path))
        return usage_error("--output needs a value");
    } else if (arg == "--abi") {
      if (!value(abi))
        return usage_error("--abi needs a value");
    } else if (arg == "--run") {
      run = true;
    } else if (arg == "--compiler") {
      has_compiler = true;
      if (!value(compiler))
        return usage_error("--compiler needs a value");
    } else if (arg == "--work-root") {
      has_work_root = true;
      if (!value(work_root))
        return usage_error("--work-root needs a value");
    } else if (arg == "--device") {
      has_device = true;
      if (!value(device))
        return usage_error("--device needs a value");
    } else if (arg == "--no-opt") {
      options.optimize = false;
    } else if (arg == "--bindings") {
      show_bindings = true;
    } else {
      return usage_error("unknown argument '" + arg + "'");
    }
  }

  if (!run && (!compiler.empty() || !work_root.empty()))
    return usage_error("--compiler and --work-root require --run");
  if (run && !output_path.empty())
    return usage_error("--output cannot be combined with --run");
  execution_options.native.compiler = compiler;
  execution_options.native.work_root = work_root;

  Example example;
  if (example_name == "neuron")
    example = neuron_example();
  else if (example_name == "mul-add")
    example = mul_add_example();
  else if (example_name == "matmul")
    example = matmul_example();
  else if (example_name == "reduction")
    example = reduction_example();
  else if (example_name == "broadcast")
    example = broadcast_example();
  else
    return usage_error("unknown example '" + example_name +
                       "' (expected neuron, mul-add, matmul, reduction or broadcast)");

  if (emit == "c")
    options.backend = genType::C;
  else if (emit == "llvm")
    options.backend = genType::LLVM;
  else if (emit == "asm")
    options.backend = genType::ASM;
  else if (emit == "cuda")
    options.backend = genType::CUDA;
  else
    return usage_error("unknown --emit kind '" + emit +
                       "' (expected c, llvm, asm or cuda)");

  if (options.backend == genType::CUDA && (has_compiler || has_work_root))
    return usage_error("--compiler and --work-root apply only to native execution");
  if (has_device) {
    if (!run || options.backend != genType::CUDA)
      return usage_error("--device requires --emit cuda --run");
    auto parsed = std::from_chars(device.data(), device.data() + device.size(),
                                  device_ordinal);
    if (parsed.ec != std::errc{} || parsed.ptr != device.data() + device.size() ||
        device_ordinal < 0)
      return usage_error("--device must be a nonnegative integer");
  }

  if (!abi.empty()) {
    if (options.backend != genType::ASM)
      return usage_error("--abi only applies to --emit asm");
    if (abi == "native")
      options.x86_abi = native_x86_abi;
    else if (abi == "sysv")
      options.x86_abi = X86ABI::SystemV;
    else if (abi == "windows")
      options.x86_abi = X86ABI::Windows;
    else
      return usage_error("unknown --abi '" + abi +
                         "' (expected native, sysv or windows)");
  }

  GeneratedKernel kernel;
  try {
    kernel = generate(example.output, options);
  } catch (const std::exception &e) {
    std::cerr << "intellect: error: " << e.what() << "\n";
    return 1;
  }

  if (show_bindings)
    print_bindings(kernel, example);

  if (run) {
    try {
      execution_options.device = options.backend == genType::CUDA
          ? Device::cuda(device_ordinal) : Device::cpu();
      auto values = Kernel::compile(std::move(kernel), execution_options).run();
      for (size_t i = 0; i < values.size(); ++i)
        std::cout << (i ? " " : "") << values[i];
      std::cout << "\n";
      return std::cout ? 0 : 1;
    } catch (const std::exception &e) {
      std::cerr << "intellect: error: " << e.what() << "\n";
      return 1;
    }
  }

  if (output_path.empty()) {
    std::cout << kernel.source;
    std::cout.flush();
    if (!std::cout) {
      std::cerr << "intellect: error: failed to write to stdout\n";
      return 1;
    }
    return 0;
  }

  std::ofstream file(output_path, std::ios::binary);
  if (!file) {
    std::cerr << "intellect: error: cannot open '" << output_path
              << "' for writing\n";
    return 1;
  }
  file << kernel.source;
  file.close();
  if (!file) {
    std::cerr << "intellect: error: failed to write '" << output_path << "'\n";
    return 1;
  }
  return 0;
}
