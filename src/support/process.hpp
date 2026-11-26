#ifndef INTELLECT_SUPPORT_PROCESS_HPP
#define INTELLECT_SUPPORT_PROCESS_HPP

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sys/types.h>
#endif

// Nothing here changes process-wide state such as signal dispositions or
// console handlers: the CLI installs its own and stops a child through
// Child::signal or Child::terminate.
namespace process {
struct NameLess {
  bool operator()(const std::string &a, const std::string &b) const; // case-insensitive on Windows
};
// UTF-8 names and values.
using Environment = std::map<std::string, std::string, NameLess>;
Environment current_environment();

// A regular file this process may execute. On Windows only an .exe, because
// CreateProcess runs a .bat or .cmd through cmd.exe, which parses the quoted
// command line again: an argument such as C:\R&D\m.cpp would split at the &.
bool is_program(const std::filesystem::path &file);
// The first absolute PATH entry holding a program called name, a name without
// a directory. Windows also tries name.exe when name has no extension.
std::optional<std::filesystem::path> find_program(const std::filesystem::path &name);
// argv as a POSIX shell, or CommandLineToArgvW on Windows, reads it back.
std::string quote_command(const std::vector<std::string> &argv);
#ifdef _WIN32
std::wstring widen(const std::string &);
std::string narrow(const std::wstring &);
#endif

enum class Output {
  Inherit,
  ToStderr, // our standard streams, with stdout on our stderr
  // stdin from the null device and stdout and stderr to Request::log, with no
  // other descriptor inherited. On Windows it runs without a console in a job
  // that is emptied before wait() returns, so nothing it started still holds
  // its files.
  File,
};

struct Request {
  // UTF-8. argv[0] is a program, or a name that find_program resolves.
  std::vector<std::string> argv;
  Output output = Output::Inherit;
  std::filesystem::path log; // Output::File
  const Environment *environment = nullptr; // null: ours
  // Output::File only. On POSIX the child then gets its own process group, so
  // the timeout kills everything it started, and whatever it leaves running
  // is killed when it ends. Without a timeout or own_group it stays in our
  // group, where a terminal's Ctrl+C and a kill of our group reach it.
  std::optional<std::chrono::milliseconds> timeout;
  // Output::File only. Bytes the child and everything it starts may hold
  // together, measured every 200 ms. On Linux and macOS that is the child and
  // its descendants, found through each process's parent, so a process whose
  // parent exits before it is no longer counted: on Linux their resident and
  // swapped memory, on macOS their physical footprint. On Windows it is the
  // most the child's job has committed. Other systems do not enforce it. Over
  // the limit, the child and the descendants found then are killed, or its
  // group when a timeout gave it one. The limit leaves the child's process
  // group as it is.
  std::optional<std::uint64_t> memory_limit;
  // POSIX. Before a timeout or the memory limit kills the child, the process
  // holding the most memory among the child and its descendants that catch
  // SIGABRT gets one and this long for the child to end, so a compiler such as
  // clang can report the function it was compiling. A process that does
  // not catch SIGABRT never gets it, since it would dump core. 0: none.
  std::chrono::milliseconds report_grace{0};
#ifdef _WIN32
  // Empty: ours. Windows also searches the child's directory for DLLs.
  std::filesystem::path directory;
  // argv[1..] joined by spaces without quoting, for running cmd.exe, whose
  // /s /c parses its own syntax.
  bool cmd_tail = false;
#else
  // Its own process group, so a terminal's Ctrl+C at ours misses what the
  // child starts, and nothing in it is killed when the child ends. A timeout
  // gives the child a group of its own either way, one that is killed,
  // because only a group lets it stop what the child started. This flag is
  // then the only choice of group a caller makes, so it is not folded with
  // the timeout into one enum, which would add a timeout without a group.
  bool own_group = false;
#endif
};

struct Exit {
  enum class Kind {
    Exited,   // value is the exit code
    Signaled, // value is the signal
    TimedOut, // value is the timeout in milliseconds
    MemoryLimit, // value is the memory limit in bytes
    Unknown,  // the host ignores SIGCHLD or reaped the child itself
  };
  Kind kind = Kind::Unknown;
  long long value = 0;

  bool success() const { return kind == Kind::Exited && value == 0; }
  int status() const; // as a shell reports it: the code, 128 + the signal, else 1
  std::string describe() const;
};

// Throws std::runtime_error when argv[0] is not a program,
// std::invalid_argument for a timeout or memory limit without Output::File, and
// std::system_error when it cannot start.
class Child {
public:
  explicit Child(const Request &);
  Child(const Child &) = delete;
  Child &operator=(const Child &) = delete;
  ~Child(); // kills and reaps a child that wait() has not returned for

  // Until the child ends, the request's timeout passes or it exceeds the
  // memory limit. Later calls return the first result.
  Exit wait();
#ifdef _WIN32
  // Ends an Output::File child's job. Safe from a console control handler.
  void terminate() const noexcept;
#else
  // To the child, or to its process group when it has one. Async-signal-safe.
  void signal(int) const noexcept;
#endif

private:
  std::optional<std::chrono::milliseconds> timeout;
  std::optional<std::uint64_t> memory_limit;
  std::chrono::steady_clock::time_point started;
  std::optional<Exit> result;
#ifdef _WIN32
  using NativeHandle = void *;
  NativeHandle process = nullptr, job = nullptr;
#else
  pid_t pid = 0;
  bool group = false;
  std::chrono::milliseconds report_grace{0};
#endif
};
}

#endif
