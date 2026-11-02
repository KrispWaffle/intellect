#include "cli_kernel.hpp"
#include "cli_list.hpp"
#include "jit_internal.hpp"
#include "source_capture.hpp"
#include "tasks.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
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
  inspect TARGET   list kernel IDs, backends, and argument shapes
  profile TARGET   summarize actual execution without repeating calls
  doctor           check the local compiler, runtime, and source runner
  list SUBJECT     discover cache entries, devices, or saved traces

Examples:
  intellect program.cpp
  intellect program.cpp --viz
  intellect run matmul
  intellect emit matmul
  intellect inspect program.cpp
  intellect emit --kernel 2 program.cpp
  intellect profile program.cpp
  intellect profile program.cpp --viz
  intellect doctor
  intellect list devices
  intellect list trace capture.html
  intellect bench cpu_schedule

Use 'intellect <command> --help' for command options.
Intellect options go before the target; --viz and --no-viz also work after it.
Other arguments after the target go to the program.
To pass a literal --viz or --no-viz to a program, put -- before it.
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
    std::cout << R"(Usage: intellect list <subject> [options]

Discover Intellect's execution environment and saved compilation data.
These commands do not compile or execute user programs.

Subjects:
  cache             cached programs, build configuration, validity, and bytes
  devices           CPU backends and CUDA devices available to this build
  trace FILE        kernels and schedules in a saved .json or viewer .html

Options (before or after the subject):
  --format FORMAT   auto (table in terminals, CSV when piped), table, or csv
  --probe, --p      compile, run, and verify a small kernel (devices only)
  --config FILE     build-generated intellect.toml (cache only)
  --cache-dir DIR   cache directory to inspect (cache only)

Examples:
  intellect list cache
  intellect list devices
  intellect list devices --probe
  intellect list trace capture.html
  intellect list devices --format csv
)";
    return;
  }
  if (command == "doctor") {
    std::cout << R"(Usage: intellect doctor [options]

Check the recorded toolchain, native JIT compiler, CUDA, and source cache.
This command does not compile a program or create cache entries.

Options:
  --config FILE    build-generated intellect.toml
  --cache-dir DIR  report this cache location
)";
    return;
  }
  if (command == "run") {
    std::cout << R"(Usage: intellect run [options] <target> [program arguments...]
       intellect <file.cpp> [program arguments...]

Compile and run a C++ file, or run a built-in kernel or example.
Programs with main() choose their own device and execution settings.
Arguments after the target go to the program, except --viz and --no-viz.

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
  --kernel ID      emit only this kernel from inspect

For graph-only targets (not main() programs):
)";
  } else if (command == "bench") {
    std::cout << R"(Usage: intellect bench [options] <kernel>
       intellect bench <benchmark> [benchmark arguments...]

For main() programs, benchmark each compiled kernel on its first successful
main-thread run()/run_into() call. Report each sampled kernel once. Later calls run
once with their current inputs. The program runs normally, including side
effects; its output goes to stderr. Stateful Program/resident steps are unsupported.
Program arguments go after the filename. Compilation and printing are untimed.

Also supports built-in kernels, TensorPtr intellect_kernel() files, and named
benchmarks. Names: matmul, cpu_schedule, cuda, cuda_matmul, cuda_residency, pytorch.
Named benchmarks own their options: intellect bench cpu_schedule --help

Sampling options for programs and kernel graphs:
  --warmups N      untimed calls before sampling (default 3)
  --samples N      timed calls (default 15)
  --kernel ID      sample only this kernel from inspect

For graph-only targets (not main() programs):
)";
  } else if (command == "inspect") {
    std::cout << R"(Usage: intellect inspect [options] <target> [program arguments...]

List kernel IDs, names, backends, and argument shapes.
For main() programs, execute the program and record successful compilations.
The program chooses its device and backend; its output goes to stderr.
IDs follow compilation order, including kernels that are never called.
For graph-only targets, inspect generated arguments without compiling a kernel.

For graph-only targets (not main() programs):
)";
  } else if (command == "profile") {
    std::cout << R"(Usage: intellect profile [options] <target> [program arguments...]

Run normally and summarize observed calls and elapsed time, slowest first.
Calls are never repeated for profiling. Resident training is supported.
Program output goes to stderr. Compilation is outside execution timing.
With --viz, it then opens the profiler timeline; Hotspots ranks kernels by total time.

For graph-only targets (not main() programs):
)";
  }
  if (command == "run" || command == "bench" || command == "profile") {
    std::cout << R"(  --device DEVICE  cpu (default), cuda, cuda:N, or a CUDA device index
  --compiler FILE  native JIT compiler
  --work-root DIR  native JIT work directory
)";
  }
  std::cout << graph_options << source_options;
  if (command == "bench" || command == "inspect" || command == "profile")
    std::cout << R"(
Report output:
  --format FORMAT  auto (default), table, or csv
Auto shows a readable table in a terminal and CSV when redirected or piped.
Named benchmark tasks have their own output options.
)";
  std::cout << R"(
Visualization:
  --viz           record kernels and open the viewer at exit, or write VIZ_PATH
  --no-viz        disable environment-driven tracing for this invocation
These flags work before or after the target and take no value.
For programs, -- and all later arguments pass through unchanged.
Use --help or -h for help.
)";
  if (command == "emit" || command == "bench" || command == "inspect" || command == "profile")
    std::cout << "This command shows the viewer after its output; VIZ_PATH writes it instead.\n";
}

void set_environment(const char *name, const std::string &value) {
#ifdef _WIN32
  if (_putenv_s(name, value.c_str()) != 0)
#else
  if (setenv(name, value.c_str(), 1) != 0)
#endif
    throw std::runtime_error(std::string("cannot set ") + name + " for this invocation");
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
      "--name", "--output", "--abi", "--warmups", "--samples", "--example", "--kernel", "--format"};
  return std::find(std::begin(options), std::end(options), arg) != std::end(options);
}

int doctor(const std::vector<std::string> &runner_args) {
  bool native_ready = true;
  for (auto backend : {genType::C, genType::LLVM}) {
    const auto label = backend == genType::C ? "Native C JIT" : "LLVM JIT (optional)";
    try {
      const auto compiler = jit_detail::compiler_path({}, backend);
      std::cout << label << ": " << compiler.string() << '\n';
    } catch (const std::exception &error) {
      std::cout << label << ": " << error.what() << '\n';
      if (backend == genType::C) native_ready = false;
    }
  }
  try {
    const auto cuda = CudaJitKernel::availability();
    std::cout << "CUDA (this executable, optional): "
              << (cuda.available ? "available" : cuda.reason) << '\n';
  } catch (const std::exception &error) {
    std::cout << "CUDA (this executable, optional): " << error.what() << '\n';
  }
  std::cout.flush();
#ifdef INTELLECT_RUNNER_PYTHON
  for (const char *path : {INTELLECT_RUNNER_PYTHON, INTELLECT_SOURCE_RUNNER}) {
    if (!fs::is_regular_file(path)) {
      std::cout << "Source runner: missing " << path << "; reconfigure and rebuild Intellect\n";
      return 1;
    }
  }
  std::vector<std::string> args{INTELLECT_RUNNER_PYTHON, INTELLECT_SOURCE_RUNNER,
                                "--config", INTELLECT_RUNNER_CONFIG, "--command", "doctor"};
  args.insert(args.end(), runner_args.begin(), runner_args.end());
  const auto status = spawn(args);
  return status ? status : native_ready ? 0 : 1;
#else
  std::cout << "Source runner: unavailable; configure with Python 3.9+ and rebuild\n";
  return 1;
#endif
}

int list_contents(const std::string &subject, const std::vector<std::string> &options) {
  if (subject.empty() && options.empty()) {
    print_help("list");
    return 0;
  }
  if (subject != "cache" && subject != "devices" && subject != "trace")
    return usage_error("list needs cache, devices, or trace");
  std::string format = "auto", file;
  std::vector<std::string> runner_options;
  bool literal = false, probe = false;
  for (size_t i = 0; i < options.size(); ++i) {
    const auto &arg = options[i];
    if (!literal && (arg == "--help" || arg == "-h")) {
      print_help("list");
      return 0;
    }
    if (!literal && arg == "--") { literal = true; continue; }
    if (!literal && (arg == "--probe" || arg == "--p")) {
      if (subject != "devices") return usage_error(arg + " applies only to list devices");
      probe = true;
    } else if (!literal && (arg == "--format" || arg == "--config" || arg == "--cache-dir")) {
      if (++i == options.size()) return usage_error(arg + " needs a value");
      if (arg == "--format") {
        format = options[i];
        if (format != "auto" && format != "table" && format != "csv")
          return usage_error("--format must be auto, table, or csv");
      } else {
        if (subject != "cache") return usage_error(arg + " applies only to list cache");
        runner_options.insert(runner_options.end(), {arg, options[i]});
      }
    } else if (subject == "trace" && file.empty() &&
               (literal || arg.empty() || arg.front() != '-')) {
      file = arg;
    } else {
      return usage_error("unexpected argument to list " + subject + ": " + arg);
    }
  }
  if (subject == "trace" && file.empty()) return usage_error("list trace needs a saved .json or .html file");
  if (subject == "devices") {
    if (probe) set_environment("VIZ", "0");
    return run_list_devices(format, probe);
  }
#ifdef INTELLECT_RUNNER_PYTHON
  std::vector<std::string> args{INTELLECT_RUNNER_PYTHON, INTELLECT_SOURCE_RUNNER,
      "--config", INTELLECT_RUNNER_CONFIG, "--command", "list", "--list-kind", subject,
      "--format", format};
  args.insert(args.end(), runner_options.begin(), runner_options.end());
  if (subject == "trace") args.insert(args.end(), {"--source", fs::absolute(file).string()});
  return spawn(args);
#else
  throw std::runtime_error("list cache and list trace require Python 3.9+ at CMake configure time");
#endif
}
} // namespace

int main(int argc, char **argv) try {
  if (argc == 1) {
    print_help({});
    return 0;
  }
  std::string command, target;
  std::vector<std::string> kernel_args, runner_args, tail;
  const char *viz = nullptr;
  auto take_viz = [&viz](std::string_view arg) {
    if (arg == "--no-viz") viz = "0";
    else if (arg == "--viz") viz = "1";
    else return false;
    return true;
  };
  bool literal_arguments = false;
  bool verbose_option = false;
  bool kernel_selection = false;
  bool report_format = false;
  int i = 1;
  for (; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--") {
      if (++i == argc) return usage_error("-- needs a target");
      target = argv[i++];
      literal_arguments = true;
      break;
    }
    if (take_viz(arg)) continue;
    if (arg.starts_with("--viz=") || arg.starts_with("--no-viz="))
      return usage_error("--viz and --no-viz take no value");
    if (arg == "--help" || arg == "-h") {
      print_help(command);
      return 0;
    }
    if (arg == "--config" || arg == "--cache-dir") {
      if (++i == argc) return usage_error(arg + " needs a value");
      runner_args.insert(runner_args.end(), {arg, argv[i]});
    } else if (arg == "--verbose") {
      runner_args.push_back(arg);
      verbose_option = true;
    } else if (!arg.empty() && arg[0] == '-') {
      kernel_args.push_back(arg);
      if (takes_value(arg)) {
        if (++i == argc) return usage_error(arg + " needs a value");
        kernel_args.emplace_back(argv[i]);
        if (arg == "--format") {
          report_format = true;
          const auto &value = kernel_args.back();
          if (value != "auto" && value != "table" && value != "csv")
            return usage_error("--format must be auto, table, or csv");
        }
        if (arg == "--kernel") {
          kernel_selection = true;
          const auto &value = kernel_args.back();
          int id = 0;
          const auto parsed = std::from_chars(value.data(), value.data() + value.size(), id);
          if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || id < 1)
            return usage_error("--kernel is out of range");
        }
      } else if (arg != "--run" && arg != "--bindings" && arg != "--no-opt" &&
                 arg != "--probe" && arg != "--p") {
        return usage_error("unknown argument '" + arg + "'");
      }
    } else if (command.empty() &&
               (arg == "run" || arg == "emit" || arg == "bench" || arg == "list" ||
                arg == "inspect" || arg == "profile" || arg == "doctor")) {
      command = arg;
    } else {
      target = std::move(arg);
      ++i;
      break;
    }
  }
  for (; i < argc; ++i) {
    std::string_view arg = argv[i];
    if (arg == "--") literal_arguments = true;
    if (!literal_arguments) {
      if (take_viz(arg)) continue;
      if (arg.starts_with("--viz=") || arg.starts_with("--no-viz="))
        return usage_error("--viz and --no-viz take no value");
    }
    tail.emplace_back(arg);
  }
  if (command == "list") {
    if (viz) return usage_error("list does not accept --viz or --no-viz");
    kernel_args.insert(kernel_args.end(), runner_args.begin(), runner_args.end());
    kernel_args.insert(kernel_args.end(), tail.begin(), tail.end());
    return list_contents(target, kernel_args);
  }
  if (command == "doctor") {
    if (!target.empty() || !kernel_args.empty() || viz || !tail.empty() || verbose_option)
      return usage_error("doctor accepts only --config and --cache-dir");
    return doctor(runner_args);
  }
  if (target.empty() && (!command.empty() || !runner_args.empty() || (viz && kernel_args.empty())))
    return usage_error("missing target");
  if (viz) set_environment("VIZ", viz);
  source_capture::assign_ids();
  if (target.empty()) {
    std::vector<std::string> args{argv[0]};
    args.insert(args.end(), kernel_args.begin(), kernel_args.end());
    return with_arguments(std::move(args), [](int count, char **values) {
      return intellect_kernel_command(count, values);
    });
  }
  if (command.empty()) command = "run";
  if (report_format && command != "inspect" && command != "profile" && command != "bench")
    return usage_error("--format requires inspect, profile, or bench");
  if (kernel_selection && command != "emit" && command != "bench")
    return usage_error("--kernel requires emit or bench");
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
      if (command == "emit" || command == "inspect")
        kernel_args.erase(kernel_args.begin() + n, kernel_args.begin() + n + 2);
      if (std::find(kernel_args.begin(), kernel_args.end(), "--emit") == kernel_args.end())
        kernel_args.insert(kernel_args.end(), {"--emit", "cuda"});
    }
    break;
  }
  if (command == "run") kernel_args.push_back("--run");
  if (command == "bench") kernel_args.push_back("--benchmark");
  if (command == "inspect") kernel_args.push_back("--inspect");
  if (command == "profile") kernel_args.push_back("--profile");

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
    // A program would serve its trace at exit, before the runner could print
    // the command's output. Collect the trace and serve it here afterwards.
    const char *tracing = std::getenv("VIZ");
    const char *trace_path = std::getenv("VIZ_PATH");
    if (command == "run" || !tracing || !*tracing || !std::strcmp(tracing, "0") ||
        (trace_path && *trace_path))
      return spawn(args);
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    const auto trace = fs::temp_directory_path() / ("intellect-viz-" + std::to_string(pid) + ".json");
    set_environment("VIZ_PATH", trace.string());
    const auto status = spawn(args);
    std::string json;
    if (std::ifstream file{trace, std::ios::binary})
      json.assign(std::istreambuf_iterator<char>(file), {});
    std::error_code ignored;
    fs::remove(trace, ignored);
    if (status || json.empty()) return status;
    viz::serve_saved(json);
    return 0;
#else
    throw std::runtime_error("C++ source runner requires Python 3.9+ at CMake configure time");
#endif
  }
  if (!runner_args.empty()) return usage_error("source runner options require a C++ file");
  for (const auto &task : intellect_tasks()) {
    if (task.name != target || (task.kind == TaskKind::Benchmark) != (command == "bench")) continue;
    if (command != "run" && command != "bench")
      return usage_error(command + " requires a kernel target or C++ file");
    if (has_kernel_options) return usage_error("put this program's options after its target name");
    std::vector<std::string> args{target};
    args.insert(args.end(), tail.begin(), tail.end());
    return with_arguments(std::move(args), task.run);
  }
  if (std::find(std::begin(kernels), std::end(kernels), target) == std::end(kernels)) {
    if (fs::is_regular_file(path)) return usage_error("unsupported file extension for '" + target + "'");
    return usage_error("unknown target '" + target + "' (see 'intellect --help')");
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
