#include "cli/kernel.hpp"
#include "cli/report.hpp"
#include "cli/source_capture.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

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
    "  --emit KIND      c (default), llvm, asm, cuda or wgsl\n"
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

int intellect_kernel_command(int argc, char **argv, TensorPtr user_kernel) {
  std::string example_name = "neuron";
  std::string emit = "c";
  std::string abi;
  std::string output_path;
  bool has_output = false;
  bool show_bindings = false;
  bool run = false;
  bool benchmark = false;
  bool inspect = false, profile = false;
  std::string report_format = "auto";
  bool has_format = false;
  int selected_kernel = 0;
  bool has_benchmark_options = false;
  int warmups = 3, samples = 15;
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
      has_output = true;
      if (!value(output_path))
        return usage_error("--output needs a value");
    } else if (arg == "--abi") {
      if (!value(abi))
        return usage_error("--abi needs a value");
    } else if (arg == "--benchmark") {
      benchmark = run = true;
    } else if (arg == "--inspect") {
      inspect = true;
    } else if (arg == "--profile") {
      profile = run = true;
    } else if (arg == "--format") {
      has_format = true;
      if (!value(report_format)) return usage_error("--format needs a value");
      if (report_format != "auto" && report_format != "table" && report_format != "csv")
        return usage_error("--format must be auto, table, or csv");
    } else if (arg == "--kernel") {
      std::string text;
      if (!value(text)) return usage_error("--kernel needs a value");
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), selected_kernel);
      if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || selected_kernel < 1)
        return usage_error("--kernel is out of range");
    } else if (arg == "--warmups" || arg == "--samples") {
      has_benchmark_options = true;
      std::string text;
      if (!value(text)) return usage_error(arg + " needs a value");
      int count = 0;
      auto parsed = std::from_chars(text.data(), text.data() + text.size(), count);
      if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
          count < (arg == "--samples" ? 1 : 0) || count > 10000)
        return usage_error(arg + " is out of range");
      (arg == "--samples" ? samples : warmups) = count;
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

  if (has_benchmark_options && !benchmark)
    return usage_error("--warmups and --samples require bench");
  if (has_format && !inspect && !profile && !benchmark)
    return usage_error("--format requires inspect, profile, or bench");
  const bool table_output = cli_report::table_output(report_format);
  auto print_report = [&](std::string_view command, const std::ostringstream &report) {
    std::cout << (table_output ? cli_report::table(command, report.str(), warmups) : report.str());
    // With --viz, the viewer blocks at exit; show the report first.
    std::cout.flush();
    return std::cout ? 0 : 1;
  };
  if (selected_kernel && (inspect || (run && !benchmark)))
    return usage_error("--kernel requires emit or bench");
  if (inspect && has_output)
    return usage_error("--output requires emit");
  if (selected_kernel > 1) {
    std::cerr << "intellect: kernel " << selected_kernel << " not found; this graph has kernel 1\n";
    return 1;
  }
  if (!run && (has_compiler || has_work_root))
    return usage_error("--compiler and --work-root require --run");
  if (run && has_output)
    return usage_error("--output cannot be combined with --run or bench");
  execution_options.native.compiler = compiler;
  execution_options.native.work_root = work_root;

  Example example;
  if (user_kernel)
    example.output = std::move(user_kernel);
  else if (example_name == "neuron")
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
  else if (emit == "wgsl")
    options.backend = genType::WGSL;
  else
    return usage_error("unknown --emit kind '" + emit +
                       "' (expected c, llvm, asm, cuda or wgsl)");

  if ((options.backend == genType::CUDA || options.backend == genType::WGSL) &&
      (has_compiler || has_work_root))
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

  if (inspect) {
    std::ostringstream report;
    report.imbue(std::locale::classic());
    report << source_capture::inspect_header;
    source_capture::write_inspection(report, 1, kernel);
    return print_report("inspect", report);
  }

  if (run) {
    try {
      execution_options.device = options.backend == genType::CUDA   ? Device::cuda(device_ordinal)
                                 : options.backend == genType::WGSL ? Device::webgpu()
                                                                    : Device::cpu();
      auto executable = Kernel::compile(std::move(kernel), execution_options);
      if (profile) {
        std::vector<float> output(executable.generated().bindings.back().numel);
        const auto start = std::chrono::steady_clock::now();
        executable.run_into(output);
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::ostringstream report;
        report.imbue(std::locale::classic());
        const auto &name = executable.generated().kernel_name;
        report << source_capture::profile_header << "kernel,1," << name << ',' << emit << ",1,0,"
               << std::setprecision(9) << elapsed << ',' << elapsed << ',' << elapsed << ','
               << elapsed << ",\"\"\n";
        if (viz::enabled())
          viz::profiled({{"kernel", name, emit, "", 1, 1, 1, 0, elapsed * 1000, elapsed * 1000,
                          elapsed * 1000}});
        return print_report("profile", report);
      }
      if (benchmark) {
        std::vector<float> output(executable.generated().bindings.back().numel);
        executable.run_into(output);
        const auto expected = output;
        auto poison = [&] {
          for (size_t i = 0; i < output.size(); ++i)
            output[i] = std::isnan(expected[i]) ? 0 : std::numeric_limits<float>::quiet_NaN();
        };
        auto checked_run = [&] {
          poison();
          executable.run_into(output);
          for (size_t i = 0; i < output.size(); ++i)
            if (std::bit_cast<std::uint32_t>(output[i]) != std::bit_cast<std::uint32_t>(expected[i]) &&
                !(std::isnan(output[i]) && std::isnan(expected[i])))
              throw std::runtime_error("benchmark output changed between calls");
        };
        for (int i = 0; i < warmups; ++i) checked_run();
        std::vector<double> times;
        for (int i = 0; i < samples; ++i) {
          poison();
          auto start = std::chrono::steady_clock::now();
          executable.run_into(output);
          times.push_back(std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start).count());
          for (size_t j = 0; j < output.size(); ++j)
            if (std::bit_cast<std::uint32_t>(output[j]) != std::bit_cast<std::uint32_t>(expected[j]) &&
                !(std::isnan(output[j]) && std::isnan(expected[j])))
              throw std::runtime_error("benchmark output changed between calls");
        }
        std::sort(times.begin(), times.end());
        const double median = (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2;
        std::ostringstream report;
        report.imbue(std::locale::classic());
        report << source_capture::bench_header << "1," << options.kernel_name << ',' << emit << ','
               << samples << ',' << output.size() << ',' << std::setprecision(9)
               << median << ',' << times.front() << ',' << times.back() << ",\"\"\n";
        return print_report("bench", report);
      }
      auto values = executable.run();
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
