#ifndef JIT_HPP
#define JIT_HPP

#include "compiler/kernel.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <source_location>
#include <span>
#include <vector>

// Threads, the calling thread included, that may split one stage of a C
// kernel run by JitKernel, Kernel or a CPU program. Process-wide; 0 restores
// the default, the CPUs the process may run on: its affinity mask (on Linux,
// the main thread's), capped on Linux by a cgroup v2 CPU quota. A larger count,
// such as the unsigned -1, means the CPUs the process may run on when it is
// set. 1 runs every kernel on its caller's thread. Results do not depend on
// the count, apart from NaN payloads.
void set_cpu_threads(unsigned threads);
unsigned cpu_threads();

// $XDG_CACHE_HOME/intellect/jit (when absolute) or ~/.cache/intellect/jit,
// ~/Library/Caches/intellect/jit on macOS, %LOCALAPPDATA%\intellect\cache\jit
// on Windows. Empty when the variable it needs is unset, which disables the
// cache. See JitOptions::compile_cache_directory.
std::filesystem::path default_jit_cache_directory();

// Half the machine's physical memory, at most 16 GiB, or 16 GiB when its size
// cannot be read. See JitOptions::compile_memory_limit.
std::uint64_t default_compile_memory_limit();

struct JitOptions {
  // clang's executable path or name, not a shell command, for every backend.
  // Empty uses the configured INTELLECT_JIT_CLANG, then clang on PATH. A
  // compiler that is not clang fails the compile with an error that says so.
  std::filesystem::path compiler;
  // Empty uses temp_directory_path(). On POSIX it must belong to this user or
  // root, and must not be world-writable without the sticky bit.
  std::filesystem::path work_root;
  std::chrono::milliseconds compile_timeout{60000};
  bool keep_artifacts = false;
  // Modules built before, by any process, keyed by the compiler (its path and
  // its file's path, size and modification time), its arguments, on x86-64 the
  // CPU that -march=native compiles for, and every source byte. A hit starts
  // no compiler. Empty disables the cache; cache errors never fail a build,
  // and a record the loader cannot take is compiled again.
  // Anyone who can write this directory can run code in this process.
  std::filesystem::path compile_cache_directory = default_jit_cache_directory();
  // On Linux x86-64 the compiler writes an object per source, which the JIT
  // links and loads in memory without a temporary module file. true links a
  // shared library in the work directory and loads it with the system
  // loader instead, as other platforms always do, so that gdb, perf and
  // other profilers find the kernel's symbols. The JIT also takes that path,
  // and a trace's "loaders" says why, when the in-memory loader refuses an
  // object.
  bool shared_library = false;
  // Bytes the compiler and every process it starts may use together, for
  // each compiler the JIT runs. A compile that uses more stops with an error
  // that names the limit. Linux, macOS and Windows enforce it; see
  // docs/api.md.
  std::uint64_t compile_memory_limit = default_compile_memory_limit();
};

// Compiles and loads a native module in its own directory below work_root.
// On POSIX the directory is private to this user and removed once the module
// is loaded; on Windows it is removed with the kernel. keep_artifacts keeps
// it. Generated code runs with the host process's permissions.
//
// Input indices are binding argument_index values. Tensor inputs are retained;
// borrowed spans must remain valid until reset/rebind or the last run.
// Compiling allocates the kernel's scratch, which every run reuses and the
// kernel holds until destroyed. Do not run or rebind one kernel concurrently.
class JitKernel {
public:
  // where names the caller in `intellect inspect`, `profile`, and `bench`.
  static JitKernel compile(GeneratedKernel kernel, const JitOptions & = {},
                           std::source_location where = std::source_location::current());
  static JitKernel compile(const std::shared_ptr<Tensor> &output,
                           const GenerateOptions & = {},
                           const JitOptions & = {},
                           std::source_location where = std::source_location::current());
  ~JitKernel() noexcept;
  JitKernel(JitKernel &&) noexcept;
  JitKernel &operator=(JitKernel &&) noexcept;
  JitKernel(const JitKernel &) = delete;
  JitKernel &operator=(const JitKernel &) = delete;

  // Accessing bindings or executing a moved-from kernel throws std::logic_error.
  const GeneratedKernel &generated() const;
  void bind_input(size_t argument_index, std::span<const float> values);
  void bind_input(size_t argument_index, std::shared_ptr<const Tensor> input);
  void reset_inputs();
  // output must hold exactly the output binding's numel and must not overlap
  // any active input.
  void run_into(std::span<float> output) const;
  std::vector<float> run() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit JitKernel(std::unique_ptr<Impl> impl);
  const Impl &checked() const;
};

#endif
