#ifndef INTELLECT_SOURCE_CAPTURE_HPP
#define INTELLECT_SOURCE_CAPTURE_HPP

#include "compiler/kernel.hpp"
#include <chrono>
#include <cstdint>
#include <exception>
#include <iosfwd>
#include <source_location>
#include <span>

// The optional capture library installs these on the main thread. Null hooks
// keep the core library independent of the capture library.
namespace source_capture {
// ID 0 means unobserved.
struct Token {
  std::uint64_t id = 0;
  bool sampled = false;
};
enum class Kind { Kernel, Stage, Program, Resident, Function, Step };
using Run = void (*)(const void *, std::span<float>);

// Call through compiled(), which records last_id.
inline thread_local std::uint64_t (*on_compile)(const GeneratedKernel &) = nullptr;
// The latest ID compiled() returned on this thread. A program compiles its
// stages back to back, so the IDs after a snapshot taken before its
// construction name its stages.
inline thread_local std::uint64_t last_id = 0;
inline thread_local void (*on_run)(Token &, const void *, Run, std::span<float>) = nullptr;
inline thread_local void (*on_unsupported)(const char *) = nullptr;
inline thread_local void (*on_profile)(Kind, std::uint64_t first, std::uint64_t last,
                                       double ms, bool failed) noexcept = nullptr;

// The user's call into the outermost public compile function on this thread.
// Library functions that compile through other public functions keep it, so a
// kernel compiled by Optimizer::compile reports the caller's line, not nn.cpp.
inline thread_local std::source_location site;
inline thread_local bool has_site = false;

class Site {
public:
  explicit Site(const std::source_location &where) noexcept : outer(!has_site) {
    if (!outer) return;
    site = where;
    has_site = true;
  }
  ~Site() {
    if (outer) has_site = false;
  }
  Site(const Site &) = delete;
  Site &operator=(const Site &) = delete;

private:
  bool outer;
};

// Call after compilation can no longer fail.
inline std::uint64_t compiled(const GeneratedKernel &kernel) {
  if (!on_compile) return 0;
  last_id = on_compile(kernel);
  return last_id;
}

class Profile {
public:
  Profile(Kind kind, std::uint64_t first, std::uint64_t last)
      : on(on_profile && first && first <= last), kind(kind), first(first), last(last) {
    if (!on) return;
    exceptions = std::uncaught_exceptions();
    start = std::chrono::steady_clock::now();
  }
  ~Profile() {
    if (on)
      on_profile(kind, first, last,
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start).count(),
                 std::uncaught_exceptions() > exceptions);
  }
  Profile(const Profile &) = delete;
  Profile &operator=(const Profile &) = delete;

private:
  bool on;
  Kind kind;
  std::uint64_t first, last;
  int exceptions = 0;
  std::chrono::steady_clock::time_point start;
};

void assign_ids();
void initialize();
inline constexpr const char *inspect_header = "kernel_id,kernel,backend,inputs,output,source\n";
inline constexpr const char *profile_header =
    "kind,kernel_id,kernel,backend,calls,failures,total_ms,mean_ms,min_ms,max_ms,source\n";
inline constexpr const char *bench_header =
    "kernel_id,kernel,backend,samples,output_elements,median_ms,min_ms,max_ms,source\n";
void write_inspection(std::ostream &, std::uint64_t id, const GeneratedKernel &);
}

#endif
