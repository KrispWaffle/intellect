#include "cli/bench_suite.hpp"
#include "cli/kernel.hpp"
#include "cli/list.hpp"
#include "cli/process.hpp"
#include "runtime/jit_internal.hpp"
#include "cli/source_capture.hpp"
#include "cli/source_runner.hpp"
#include "backends/webgpu/device.hpp"
#include "support/cache_directory.hpp"
#include "viz/server.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
constexpr std::string_view kernels[]{"neuron", "mul-add", "matmul", "reduction", "broadcast"};
constexpr const char *help = R"(Usage: intellect <command> [options] <target> [arguments...]
       intellect <file.cpp> [arguments...]

Compile and run C++ programs, inspect kernels, and time them.

Commands:
  run TARGET       execute a kernel or program (also: intellect TARGET)
  emit TARGET      emit a graph or capture a program's kernel source
  bench TARGET     time kernel calls
  inspect TARGET   list kernel IDs, backends, and argument shapes
  profile TARGET   summarize actual execution without repeating calls
  export FILE      write a program as C source or for the browser
  doctor           check the local compiler, runtime, and source runner
  list SUBJECT     discover cache entries, devices, or saved traces
  relay            keep --viz traces for other machines to open by code
  cache clean      delete every cached program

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
  intellect export examples/webgpu/gpt2_chat.cpp MODEL_DIR -o gpt2-chat
  intellect list trace capture.html
  intellect cache clean

Use 'intellect <command> --help' for command options.
Use 'intellect --version' to print the version.
Intellect options go before the target; --viz and --no-viz also work after it.
Other arguments after the target go to the program.
To pass a literal --viz or --no-viz to a program, put -- before it.
)";

constexpr const char *source_options = R"(
C++ file options:
  --config FILE    build-generated intellect.toml
  --cache-dir DIR  compiled program cache
  --verbose        show compilation commands and cache hits
  --compile-memory-limit SIZE
                   memory each compile may use, such as 512M or 8G (default:
                   half the machine's memory, at most 16G); also limits the
                   native JIT for built-in kernels and kernel files
)";

constexpr const char *cache_help = R"(Usage: intellect cache clean [options]

Delete every cached program. Programs that are running stay until a later run.
The cache also trims itself: replaced builds are deleted, and the least recently
used programs go when it exceeds INTELLECT_CACHE_MAX_MB (default 2048; 0 for no
limit).

Options:
  --cache-dir DIR  cache directory to clean
)";

constexpr const char *graph_options = R"(  --emit KIND      c (default), llvm, asm, cuda, wgsl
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
  devices           CPU backends, CUDA devices, and WebGPU adapters
  trace FILE        kernels and schedules in a saved .json or viewer .html

Options (before or after the subject):
  --format FORMAT   auto (table in terminals, CSV when piped), table, or csv
  --probe, --p      compile, run, and verify a small kernel (devices only)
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
  if (command == "cache") {
    std::cout << cache_help;
    return;
  }
  if (command == "doctor") {
    std::cout << R"(Usage: intellect doctor [options]

Check the recorded toolchain, native JIT compiler, CUDA, WebGPU, and source cache.
This command does not compile a program or create cache entries.

Options:
  --config FILE    build-generated intellect.toml
  --cache-dir DIR  report this cache location
)";
    return;
  }
  if (command == "relay") {
    std::cout << R"(Usage: intellect relay [options]

Keep viz runs for other machines to open in a browser. Run it on a machine
that both the machines running programs and your browser can reach. On those
machines, set VIZ_RELAY to the address it prints:

  export VIZ_RELAY=http://relay-host:8800

Then --viz (or VIZ=1) prints a code such as K7F2-29QX and a link, and sends
the trace while the program runs, so the viewer shows a run live. Open the
relay's address to see every run and its kernels, or enter the code there,
or follow the link. On that page a run can be renamed, pinned or deleted.

Runs are kept on disk, so they are still there after the relay restarts, and
a program that is still running goes on with its live run. A run stays
--keep-days after its last chunk, or until newer runs need the space; a
pinned run stays through both.

Without a key, anyone who can reach the relay can upload, view and manage
every run. With one, programs send it from VIZ_RELAY_KEY and browsers log in
with it. The relay speaks plain HTTP, where the key can be read on the
network: across the internet, run it on --host 127.0.0.1 behind a reverse
proxy that adds HTTPS, and set VIZ_RELAY to the proxy's https:// address,
which programs reach with the curl command.

Options:
  --host ADDR      IPv4 address to listen on (default 0.0.0.0, every interface)
  --port PORT      port to listen on (default 8800; 0 lets the system pick)
  --dir DIR        where runs are kept (default: relay in the user cache
                   directory, such as ~/.cache/intellect/relay)
  --keep-days N    days a run stays after its last chunk (default 30; 0 keeps
                   it until it is deleted or space runs out)
  --max-mb MB      disk space for runs in all (default 1024)
  --private        do not list runs; a run opens only by its code or link,
                   and none can be renamed, pinned or deleted
  --key-file FILE  ask for the key on FILE's first line, of 16 characters or
                   more; INTELLECT_RELAY_KEY in the environment sets it too
  --notify URL     POST a line of text there, with a Title header, when a run
                   of ten seconds or more finishes, when a live run stops
                   without finishing, and when a run first has a value that is
                   not finite; an ntfy.sh topic URL works as it is
  --stop-after SEC seconds without a chunk before a live run counts as
                   stopped (default 30; programs send at least every 10)
)";
    return;
  }
  if (command == "export") {
    std::cout << R"(Usage: intellect export [options] <file.cpp> [program arguments...] -o DIR

Run a program with main() so it can write itself into a folder: as C source
with export_c(), or as WebGPU kernels for a browser with export_webgpu(). The
program sees the folder through export_directory() and writes it, plus any
files it copies there. A program that writes nothing fails. Existing files in
DIR with the same names are replaced.

Options:
  -o, --output DIR  folder to write (also accepted after the program arguments)
)" << source_options;
    return;
  }
  if (command == "run") {
    std::cout << R"(Usage: intellect run [options] <target> [program arguments...]
       intellect <file.cpp> [program arguments...]

Compile and run a C++ file, or run a built-in kernel.
Programs with main() choose their own device and execution settings.
Arguments after the target go to the program, except --viz and --no-viz.

For built-in kernels and files defining TensorPtr intellect_kernel() only:
)";
  } else if (command == "emit") {
    std::cout << R"(Usage: intellect emit [options] <target> [program arguments...]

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
    std::cout << R"(Usage: intellect bench [options] <target> [program arguments...]

For main() programs, benchmark each compiled kernel on its first successful
main-thread run()/run_into() call. Report each sampled kernel once. Later calls run
once with their current inputs. The program runs normally, including side
effects; its output goes to stderr. Stateful Program/resident steps and C and
CUDA jit() functions, which run as a Program, are unsupported.
Program arguments go after the filename. Compilation and printing are untimed.

Also supports built-in kernels and TensorPtr intellect_kernel() files.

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
  std::cout << "  --device DEVICE  cpu (default), cuda, cuda:N, or a CUDA device index\n";
  if (command == "run" || command == "bench" || command == "profile") {
    std::cout << R"(  --compiler FILE  native JIT compiler
  --work-root DIR  native JIT work directory
)";
  }
  std::cout << graph_options << source_options;
  if (command == "bench")
    std::cout << R"(
Benchmark suite:
  --suite [DIR]    build, check and time every program in DIR (default:
                   benchmarks/suite, found from the current directory), record
                   the run, and print each number with its change since this
                   machine's previous run; takes --device cpu, cuda, nerve or
                   webgpu, and INTELLECT_BENCH_HISTORY names the history folder
  --page           rewrite the history's stats page from its runs, pulling
                   them first when the history is a git checkout
)";
  if (command == "bench" || command == "inspect" || command == "profile")
    std::cout << R"(
Report output:
  --format FORMAT  auto (default), table, or csv
Auto shows a readable table in a terminal and CSV when redirected or piped.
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

bool takes_value(std::string_view arg) {
  constexpr std::string_view options[]{"--emit", "--device", "--compiler", "--work-root",
      "--name", "--output", "--abi", "--warmups", "--samples", "--example", "--kernel", "--format"};
  return std::find(std::begin(options), std::end(options), arg) != std::end(options);
}

int run_doctor(const source_runner::Settings &settings) {
  std::cout << "intellect " INTELLECT_VERSION "\n";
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
  const auto dawn = webgpu_library();
  std::cout << "WebGPU (Dawn " << webgpu_dawn_release << ", optional): ";
  if (!dawn.loaded) {
    std::cout << dawn.error << '\n';
  } else {
    std::cout << "found at " << dawn.path;
    try {
      const auto adapters = webgpu_adapters();
      for (size_t i = 0; i < adapters.size(); ++i)
        std::cout << (i ? ", " : "; adapters: ") << "webgpu:" << i << ' ' << adapters[i].name;
      if (adapters.empty()) std::cout << "; no adapters";
    } catch (const std::exception &error) {
      std::cout << "; " << error.what();
    }
    std::cout << '\n';
  }
  std::cout.flush();
  const auto status = source_runner::doctor(settings);
  return status ? status : native_ready ? 0 : 1;
}

int list_contents(const std::string &subject, const std::vector<std::string> &options) {
  if (subject.empty() && options.empty()) {
    print_help("list");
    return 0;
  }
  if (subject != "cache" && subject != "devices" && subject != "trace")
    return usage_error("list needs cache, devices, or trace");
  std::string format = "auto", file;
  source_runner::Settings settings;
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
    } else if (!literal && (arg == "--format" || arg == "--cache-dir")) {
      if (++i == options.size()) return usage_error(arg + " needs a value");
      if (arg == "--format") {
        format = options[i];
        if (format != "auto" && format != "table" && format != "csv")
          return usage_error("--format must be auto, table, or csv");
      } else {
        if (subject != "cache") return usage_error(arg + " applies only to list cache");
        settings.cache = options[i];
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
  if (subject == "trace") return run_list_trace(file, format);
  return source_runner::list_cache(settings, format);
}

int relay_command(int argc, char **argv) {
  viz::RelayOptions options;
  long max_mb = 1024;
  std::string key_file;
  for (int i = 2; i < argc; ++i) {
    std::string_view arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_help("relay");
      return 0;
    }
    if (arg == "--private") {
      options.listed = false;
      continue;
    }
    if (arg != "--host" && arg != "--port" && arg != "--dir" && arg != "--keep-days" &&
        arg != "--max-mb" && arg != "--key-file" && arg != "--notify" && arg != "--stop-after")
      return usage_error("unexpected argument to relay: " + std::string(arg));
    if (++i == argc) return usage_error(std::string(arg) + " needs a value");
    std::string_view value = argv[i];
    if (arg == "--host") {
      options.host = value;
      continue;
    }
    if (arg == "--dir") {
      if (value.empty()) return usage_error("--dir needs a directory");
      options.directory = value;
      continue;
    }
    if (arg == "--key-file") {
      if (value.empty()) return usage_error("--key-file needs a file");
      key_file = value;
      continue;
    }
    if (arg == "--notify") {
      if (!value.starts_with("http://") && !value.starts_with("https://"))
        return usage_error("--notify takes an http:// or https:// URL");
      options.notify = value;
      continue;
    }
    long number = -1;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
    const bool whole = parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size();
    if (arg == "--port" && (!whole || number < 0 || number > 65535))
      return usage_error("--port must be 0 to 65535");
    if (arg == "--keep-days" && (!whole || number < 0 || number > 36500))
      return usage_error("--keep-days must be 0 to 36500");
    if (arg == "--max-mb" && (!whole || number < 1 || number > (1L << 20)))
      return usage_error("--max-mb must be 1 to 1048576");
    if (arg == "--stop-after" && (!whole || number < 1 || number > 86400))
      return usage_error("--stop-after must be 1 to 86400");
    if (arg == "--port") options.port = static_cast<int>(number);
    else if (arg == "--keep-days") options.keep_days = static_cast<int>(number);
    else if (arg == "--stop-after") options.stop_after = static_cast<int>(number);
    else max_mb = number;
  }
  if (options.directory.empty()) {
    const std::filesystem::path cache = user_cache_directory();
    if (cache.empty()) return usage_error("no user cache directory to keep runs in; pass --dir");
    options.directory = cache / "relay";
  }
  options.max_bytes = static_cast<size_t>(max_mb) << 20;
  // The key comes from a file or the environment, never an argument, which
  // every user of the machine could read from the process list.
  const char *key = std::getenv("INTELLECT_RELAY_KEY");
  if (!key_file.empty()) {
    std::ifstream file(key_file);
    if (!std::getline(file, options.key))
      return usage_error("cannot read the relay's key from " + key_file);
    if (options.key.ends_with('\r')) options.key.pop_back();
  } else if (key) {
    options.key = key;
  }
  if ((!key_file.empty() || (key && *key)) && options.key.size() < 16)
    return usage_error("the relay's key must be at least 16 characters");
  viz::serve_relay(options);
  return 0;
}

int cache_command(const std::string &subject, const std::vector<std::string> &options) {
  source_runner::Settings settings;
  for (size_t i = 0; i < options.size(); ++i) {
    if (options[i] == "--help" || options[i] == "-h") {
      print_help("cache");
      return 0;
    }
    if (options[i] != "--cache-dir") return usage_error("unexpected argument to cache: " + options[i]);
    if (++i == options.size()) return usage_error("--cache-dir needs a value");
    settings.cache = options[i];
  }
  if (subject.empty()) {
    print_help("cache");
    return 0;
  }
  if (subject != "clean") return usage_error("cache needs clean");
  return source_runner::clean_cache(settings);
}
}

int main(int argc, char **argv) try {
  if (argc == 1) {
    print_help({});
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "--version") {
    std::cout << "intellect " INTELLECT_VERSION "\n";
    return 0;
  }
  if (std::string_view(argv[1]) == "relay") return relay_command(argc, argv);
  std::string command, target;
  std::vector<std::string> kernel_args, runner_args, tail;
  source_runner::Settings settings;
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
  std::optional<std::string> emit_backend;
  std::optional<std::string> memory_limit;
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
    if (arg == "-o") arg = "--output";
    if (arg == "--config" || arg == "--cache-dir") {
      if (++i == argc) return usage_error(arg + " needs a value");
      runner_args.insert(runner_args.end(), {arg, argv[i]});
      (arg == "--config" ? settings.config : settings.cache) = argv[i];
    } else if (arg == "--compile-memory-limit") {
      if (++i == argc) return usage_error(arg + " needs a value");
      settings.compile_memory_limit = parse_memory_size(argv[i]);
      if (!settings.compile_memory_limit) return usage_error(compile_memory_limit_usage);
      memory_limit = argv[i];
    } else if (arg == "--verbose") {
      runner_args.push_back(arg);
      settings.verbose = verbose_option = true;
    } else if (!arg.empty() && arg[0] == '-') {
      kernel_args.push_back(arg);
      if (takes_value(arg)) {
        if (++i == argc) return usage_error(arg + " needs a value");
        kernel_args.emplace_back(argv[i]);
        if (arg == "--emit") emit_backend = kernel_args.back();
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
                 arg != "--probe" && arg != "--p" && arg != "--suite" && arg != "--page") {
        return usage_error("unknown argument '" + arg + "'");
      }
    } else if (command.empty() &&
               (arg == "run" || arg == "emit" || arg == "bench" || arg == "list" ||
                arg == "inspect" || arg == "profile" || arg == "doctor" || arg == "cache" ||
                arg == "export")) {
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
      if (command == "export" && (arg == "-o" || arg == "--output")) {
        if (++i == argc) return usage_error("--output needs a value");
        kernel_args.insert(kernel_args.end(), {"--output", argv[i]});
        continue;
      }
      if (take_viz(arg)) continue;
      if (arg.starts_with("--viz=") || arg.starts_with("--no-viz="))
        return usage_error("--viz and --no-viz take no value");
    }
    tail.emplace_back(arg);
  }
  if (std::find(kernel_args.begin(), kernel_args.end(), "--page") != kernel_args.end()) {
    if (command != "bench") return usage_error("--page applies only to bench");
    if (kernel_args.size() != 1 || !runner_args.empty() || !target.empty() || !tail.empty() || viz)
      return usage_error("bench --page takes nothing else");
    return bench_suite::rewrite_page();
  }
  if (std::find(kernel_args.begin(), kernel_args.end(), "--suite") != kernel_args.end()) {
    if (command != "bench") return usage_error("--suite applies only to bench");
    if (viz) return usage_error("bench --suite does not accept --viz or --no-viz");
    if (!tail.empty()) return usage_error("bench --suite takes one folder; put options before it");
    std::string device;
    for (size_t n = 0; n < kernel_args.size(); ++n) {
      if (kernel_args[n] == "--suite") continue;
      if (kernel_args[n] == "--device" && n + 1 < kernel_args.size() && device.empty()) {
        device = kernel_args[++n];
        continue;
      }
      return usage_error("bench --suite accepts only --device, --config, --cache-dir and --verbose, not " +
                         kernel_args[n]);
    }
    return bench_suite::run(settings, target, device);
  }
  if (memory_limit && (command == "list" || command == "cache" || command == "doctor"))
    return usage_error("--compile-memory-limit does not apply to " + command);
  if (command == "list") {
    if (viz) return usage_error("list does not accept --viz or --no-viz");
    kernel_args.insert(kernel_args.end(), runner_args.begin(), runner_args.end());
    kernel_args.insert(kernel_args.end(), tail.begin(), tail.end());
    return list_contents(target, kernel_args);
  }
  if (command == "cache") {
    if (viz || verbose_option || std::find(runner_args.begin(), runner_args.end(), "--config") != runner_args.end())
      return usage_error("cache accepts only --cache-dir");
    kernel_args.insert(kernel_args.end(), runner_args.begin(), runner_args.end());
    kernel_args.insert(kernel_args.end(), tail.begin(), tail.end());
    return cache_command(target, kernel_args);
  }
  if (command == "export") {
    if (viz) return usage_error("export does not accept --viz or --no-viz");
    const auto ext = fs::path(target).extension().string();
    if (target.empty() || (ext != ".cpp" && ext != ".cc" && ext != ".cxx"))
      return usage_error("export needs a C++ file with main()");
    fs::path output;
    for (size_t n = 0; n < kernel_args.size(); ++n) {
      if (kernel_args[n] != "--output" || n + 1 == kernel_args.size())
        return usage_error("export accepts only --output, --config, --cache-dir and --verbose");
      output = kernel_args[++n];
    }
    if (output.empty()) return usage_error("export needs --output DIR (or -o DIR)");
    return source_runner::export_program(settings, target, output, tail);
  }
  if (command == "doctor") {
    if (!target.empty() || !kernel_args.empty() || viz || !tail.empty() || verbose_option)
      return usage_error("doctor accepts only --config and --cache-dir");
    return run_doctor(settings);
  }
  if (target.empty() && (!command.empty() || !runner_args.empty() || (viz && kernel_args.empty())))
    return usage_error("missing target");
  if (viz) set_environment("VIZ", viz);
  source_capture::assign_ids();
  if (target.empty()) {
    std::vector<std::string> args{argv[0]};
    args.insert(args.end(), kernel_args.begin(), kernel_args.end());
    if (memory_limit) args.insert(args.end(), {"--compile-memory-limit", *memory_limit});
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
  const auto program_options = kernel_args;
  for (size_t n = 0; n + 1 < kernel_args.size(); ++n) {
    if (kernel_args[n] != "--device") continue;
    const auto device = kernel_args[n + 1];
    if (device == "cpu") {
      if (emit_backend == "cuda") return usage_error("--device cpu conflicts with --emit cuda");
      kernel_args.erase(kernel_args.begin() + n, kernel_args.begin() + n + 2);
    } else {
      if (emit_backend && *emit_backend != "cuda")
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
      if (!emit_backend) kernel_args.insert(kernel_args.end(), {"--emit", "cuda"});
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
    std::vector<std::string> typed{"intellect"};
    typed.insert(typed.end(), argv + 1, argv + argc);
    set_environment("INTELLECT_VIZ_COMMAND", process::quote_command(typed));
    auto run_file = [&] {
      return source_runner::run(settings, command, path, program_options, kernel_args, tail);
    };
    const char *tracing = std::getenv("VIZ");
    const char *trace_path = std::getenv("VIZ_PATH");
    if (command == "run" || !tracing || !*tracing || !std::strcmp(tracing, "0") ||
        (trace_path && *trace_path))
      return run_file();
    // serve_saved runs until Ctrl+C, so the directory goes before it.
    struct TemporaryDirectory {
      fs::path path = viz::private_temp_directory("intellect-viz");
      ~TemporaryDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
      }
    };
    int status = 0;
    std::string json;
    {
      const TemporaryDirectory directory;
      const auto trace = directory.path / "trace.json";
      set_environment("VIZ_PATH", trace.string());
      status = run_file();
      if (std::ifstream file{trace, std::ios::binary})
        json.assign(std::istreambuf_iterator<char>(file), {});
    }
    if (status || json.empty()) return status;
    viz::serve_saved(json);
    return 0;
  }
  if (!runner_args.empty()) return usage_error("source runner options require a C++ file");
  if (std::find(std::begin(kernels), std::end(kernels), target) == std::end(kernels)) {
    if (fs::is_regular_file(path)) return usage_error("unsupported file extension for '" + target + "'");
    return usage_error("unknown target '" + target + "' (see 'intellect --help')");
  }
  if (!tail.empty()) return usage_error("kernel targets take no arguments after the target; put kernel options before it");
  std::vector<std::string> args{argv[0], "--example", target};
  args.insert(args.end(), kernel_args.begin(), kernel_args.end());
  if (memory_limit) args.insert(args.end(), {"--compile-memory-limit", *memory_limit});
  return with_arguments(std::move(args), [](int count, char **values) {
    return intellect_kernel_command(count, values);
  });
} catch (const source_runner::UsageError &error) {
  std::cerr << "intellect: " << error.what() << '\n';
  return 2;
} catch (const cli_process::Interrupted &interrupted) {
  std::cerr << "intellect: interrupted\n";
  return 128 + interrupted.signal;
} catch (const std::exception &error) {
  std::cerr << "intellect: error: " << error.what() << '\n';
  return 1;
}
