#include "cli_kernel.hpp"
#include "tasks.hpp"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
namespace {
constexpr std::string_view kernels[]{"neuron", "mul-add", "matmul", "reduction", "broadcast"};
constexpr const char *help = R"(Usage: intellect <command> [options] <target> [arguments...]
       intellect <file.cpp> [arguments...]

Compile and run C++ programs, inspect kernels, and run benchmarks.

Commands:
  run TARGET       execute a kernel or program (also: intellect TARGET)
  emit TARGET      emit a graph or capture a program's kernel source
  bench TARGET     time kernel calls or run an existing benchmark
  list             list built-in kernels, examples, and benchmarks

Examples:
  intellect program.cpp
  intellect run matmul
  intellect emit matmul
  intellect bench cpu_schedule

Use 'intellect <command> --help' for command options.
Intellect options go before the target; program arguments go after it.
)";

constexpr const char *source_options = R"(
C++ file options:
  --config FILE    build-generated intellect.toml
  --cache-dir DIR  compiled program cache
  --verbose        show compilation commands and cache hits
)";

constexpr const char *graph_options = R"(  --emit KIND      c (default), llvm, asm, cuda
  --name SYMBOL    generated function name
  --abi ABI        native, sysv, windows (assembly only)
  --no-opt         disable graph optimization
  --bindings       print argument bindings
)";

void print_help(std::string_view command) {
  if (command.empty()) {
    std::cout << help;
    return;
  }
  if (command == "list") {
    std::cout << "Usage: intellect list\n\nList built-in kernels, examples, and benchmarks.\n";
    return;
  }
  if (command == "run") {
    std::cout << R"(Usage: intellect run [options] <target> [program arguments...]
       intellect <file.cpp> [program arguments...]

Compile and run a C++ file, or run a built-in kernel or example.
Programs with main() choose their own device and execution settings.
Arguments after the target go to the program, including --help.

For built-in kernels and files defining TensorPtr intellect_kernel() only:
)";
  } else if (command == "emit") {
    std::cout << R"(Usage: intellect emit [options] <kernel>

For main() programs, run the program and capture the kernels it compiles.
The program chooses its backend and device. Its output goes to stderr.
Program arguments go after the filename. This executes program side effects
and requires the program's runtime compiler and device.

For built-in kernels and TensorPtr intellect_kernel() files, generate source
without running the kernel.

Source options:
  --output FILE    write source to a file (default: stdout)

For graph-only targets (not main() programs):
)";
  } else if (command == "bench") {
    std::cout << R"(Usage: intellect bench [options] <kernel>
       intellect bench <benchmark> [benchmark arguments...]

For main() programs, repeat each main-thread run()/run_into() call with its
actual device and bound inputs. Print one CSV row per call. The program runs
normally, including side effects; its output goes to stderr.
Program arguments go after the filename. Compilation and printing are untimed.

Also supports built-in kernels, TensorPtr intellect_kernel() files, and named
benchmarks. Use 'intellect list' to find benchmark names.
Named benchmarks own their options: intellect bench cpu_schedule --help

Sampling options for programs and kernel graphs:
  --warmups N      untimed calls before sampling (default 3)
  --samples N      timed calls (default 15)

For graph-only targets (not main() programs):
)";
  }
  if (command == "run" || command == "bench") {
    std::cout << R"(  --device DEVICE  cpu (default), cuda, cuda:N, or a CUDA device index
  --compiler FILE  native JIT compiler
  --work-root DIR  native JIT work directory
)";
  }
  std::cout << graph_options << source_options
            << "\nPut Intellect options before the target. Use --help or -h to show this help.\n";
}

int usage_error(const std::string &message) {
  std::cerr << "intellect: " << message << "\nTry 'intellect --help'.\n";
  return 2;
}

template <class F>
int with_arguments(std::vector<std::string> args, F run) {
  std::vector<char *> pointers;
  for (auto &arg : args) pointers.push_back(arg.data());
  pointers.push_back(nullptr);
  return run(static_cast<int>(args.size()), pointers.data());
}

int spawn(const std::vector<std::string> &args) {
#ifdef _WIN32
  const auto program = fs::path(args.front()).wstring();
  std::vector<std::wstring> wide;
  for (const auto &arg : args) {
    std::wstring quoted = L"\"";
    size_t slashes = 0;
    for (wchar_t c : fs::path(arg).wstring()) {
      if (c == L'\\') { ++slashes; continue; }
      quoted.append(slashes * (c == L'"' ? 2 : 1), L'\\');
      slashes = 0;
      if (c == L'"') quoted += L'\\';
      quoted += c;
    }
    quoted.append(slashes * 2, L'\\');
    wide.push_back(quoted + L'"');
  }
  std::vector<const wchar_t *> pointers;
  for (const auto &arg : wide) pointers.push_back(arg.c_str());
  pointers.push_back(nullptr);
  auto status = _wspawnv(_P_WAIT, program.c_str(), pointers.data());
  if (status == -1) throw std::runtime_error("cannot start source runner");
  return static_cast<int>(status);
#else
  std::vector<char *> pointers;
  for (const auto &arg : args) pointers.push_back(const_cast<char *>(arg.c_str()));
  pointers.push_back(nullptr);
  auto pid = fork();
  if (pid < 0) throw std::runtime_error("cannot start source runner");
  if (pid == 0) {
    execv(pointers[0], pointers.data());
    perror("intellect: cannot start source runner");
    _exit(127);
  }
  int status;
  while (waitpid(pid, &status, 0) < 0)
    if (errno != EINTR) throw std::runtime_error("cannot wait for source runner");
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
}

bool takes_value(std::string_view arg) {
  constexpr std::string_view options[]{"--emit", "--device", "--compiler", "--work-root",
      "--name", "--output", "--abi", "--warmups", "--samples", "--example"};
  return std::find(std::begin(options), std::end(options), arg) != std::end(options);
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 1) {
    print_help({});
    return 0;
  }
  std::string command, target;
  std::vector<std::string> kernel_args, runner_args, tail;
  int i = 1;
  for (; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--") {
      if (++i == argc) return usage_error("-- needs a target");
      target = argv[i++];
      break;
    }
    if (arg == "--help" || arg == "-h") {
      print_help(command);
      return 0;
    }
    if (arg == "--config" || arg == "--cache-dir") {
      if (++i == argc) return usage_error(arg + " needs a value");
      runner_args.insert(runner_args.end(), {arg, argv[i]});
    } else if (arg == "--verbose") {
      runner_args.push_back(arg);
    } else if (!arg.empty() && arg[0] == '-') {
      kernel_args.push_back(arg);
      if (takes_value(arg)) {
        if (++i == argc) return usage_error(arg + " needs a value");
        kernel_args.emplace_back(argv[i]);
      } else if (arg != "--run" && arg != "--bindings" && arg != "--no-opt") {
        return usage_error("unknown argument '" + arg + "'");
      }
    } else if (command.empty() &&
               (arg == "run" || arg == "emit" || arg == "bench" || arg == "list")) {
      command = arg;
    } else {
      target = std::move(arg);
      ++i;
      break;
    }
  }
  for (; i < argc; ++i) tail.emplace_back(argv[i]);
  if (command == "list") {
    if (!target.empty() || !kernel_args.empty() || !runner_args.empty())
      return usage_error("list takes no arguments");
    for (auto name : kernels) std::cout << "kernel     " << name << '\n';
    for (const auto &task : intellect_tasks())
      std::cout << (task.kind == TaskKind::Benchmark ? "benchmark  " : "example    ") << task.name << '\n';
    return 0;
  }
  if (target.empty()) {
    if (!command.empty() || !runner_args.empty()) return usage_error("missing target");
    return intellect_kernel_command(argc, argv);
  }
  if (command.empty()) command = "run";
  if (std::find(kernel_args.begin(), kernel_args.end(), "--example") != kernel_args.end() ||
      std::find(kernel_args.begin(), kernel_args.end(), "--run") != kernel_args.end())
    return usage_error("--example and --run belong to the legacy interface; use a command and target");
  const bool has_kernel_options = !kernel_args.empty();
  const auto program_options = kernel_args;
  for (size_t n = 0; n + 1 < kernel_args.size(); ++n) {
    if (kernel_args[n] != "--device") continue;
    const auto device = kernel_args[n + 1];
    if (device == "cpu") {
      auto backend = std::find(kernel_args.begin(), kernel_args.end(), "--emit");
      if (backend != kernel_args.end() && *std::next(backend) == "cuda")
        return usage_error("--device cpu conflicts with --emit cuda");
      kernel_args.erase(kernel_args.begin() + n, kernel_args.begin() + n + 2);
    } else {
      auto backend = std::find(kernel_args.begin(), kernel_args.end(), "--emit");
      if (backend != kernel_args.end() && *std::next(backend) != "cuda")
        return usage_error("a CUDA device conflicts with a non-CUDA --emit backend");
      kernel_args[n + 1] = device == "cuda" ? "0" :
          device.starts_with("cuda:") ? device.substr(5) : device;
      const auto &text = kernel_args[n + 1];
      int ordinal = 0;
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), ordinal);
      if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || ordinal < 0)
        return usage_error("--device must be cpu, cuda, cuda:N, or a nonnegative integer");
      if (command == "emit")
        kernel_args.erase(kernel_args.begin() + n, kernel_args.begin() + n + 2);
      if (std::find(kernel_args.begin(), kernel_args.end(), "--emit") == kernel_args.end())
        kernel_args.insert(kernel_args.end(), {"--emit", "cuda"});
    }
    break;
  }
  if (command == "run") kernel_args.push_back("--run");
  if (command == "bench") kernel_args.push_back("--benchmark");

  fs::path path(target);
  const auto ext = path.extension().string();
  if (ext == ".cpp" || ext == ".cc" || ext == ".cxx") {
#ifdef INTELLECT_RUNNER_PYTHON
    std::vector<std::string> args{INTELLECT_RUNNER_PYTHON, INTELLECT_SOURCE_RUNNER,
                                 "--config", INTELLECT_RUNNER_CONFIG};
    args.insert(args.end(), runner_args.begin(), runner_args.end());
    args.insert(args.end(), {"--command", command});
    for (const auto &arg : program_options) args.push_back("--program-arg=" + arg);
    for (const auto &arg : kernel_args) args.push_back("--kernel-arg=" + arg);
    args.insert(args.end(), {"--source", fs::absolute(path).string(), "--"});
    args.insert(args.end(), tail.begin(), tail.end());
    return spawn(args);
#else
    throw std::runtime_error("C++ source runner requires Python 3.9+ at CMake configure time");
#endif
  }
  if (!runner_args.empty()) return usage_error("source runner options require a C++ file");
  for (const auto &task : intellect_tasks()) {
    if (task.name != target || (task.kind == TaskKind::Benchmark) != (command == "bench")) continue;
    if (command == "emit") return usage_error("emit requires a kernel target");
    if (has_kernel_options) return usage_error("put this program's options after its target name");
    std::vector<std::string> args{target};
    args.insert(args.end(), tail.begin(), tail.end());
    return with_arguments(std::move(args), task.run);
  }
  if (std::find(std::begin(kernels), std::end(kernels), target) == std::end(kernels)) {
    if (fs::is_regular_file(path)) return usage_error("unsupported file extension for '" + target + "'");
    return usage_error("unknown target '" + target + "' (see 'intellect list')");
  }
  if (!tail.empty()) return usage_error("kernel targets take no arguments after the target; put kernel options before it");
  std::vector<std::string> args{argv[0], "--example", target};
  args.insert(args.end(), kernel_args.begin(), kernel_args.end());
  return with_arguments(std::move(args), [](int count, char **values) {
    return intellect_kernel_command(count, values);
  });
} catch (const std::exception &error) {
  std::cerr << "intellect: error: " << error.what() << '\n';
  return 1;
}
