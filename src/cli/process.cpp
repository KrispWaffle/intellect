#include "cli/process.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <spawn.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
extern char **environ;
#endif

namespace fs = std::filesystem;

namespace cli_process {
namespace {
std::atomic<bool> interrupted{false};

#ifdef _WIN32
std::wstring wide(const std::string &text) {
  if (text.empty()) return {};
  const int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  std::wstring out(static_cast<size_t>(size), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size);
  return out;
}

std::string narrow(const std::wstring &text) {
  if (text.empty()) return {};
  const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0,
                                       nullptr, nullptr);
  std::string out(static_cast<size_t>(size), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size, nullptr, nullptr);
  return out;
}

[[noreturn]] void fail(const std::string &what) {
  throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), what);
}

struct Handle {
  HANDLE h = nullptr;
  Handle() = default;
  explicit Handle(HANDLE h) : h(h) {}
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
  ~Handle() {
    if (h && h != INVALID_HANDLE_VALUE) CloseHandle(h);
  }
  bool valid() const { return h && h != INVALID_HANDLE_VALUE; }
};

// Quoting understood by CommandLineToArgvW and the MSVC/MinGW runtimes.
std::wstring quote(const std::wstring &arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == arg.npos) return arg;
  std::wstring out = L"\"";
  for (size_t i = 0;; ++i) {
    size_t slashes = 0;
    while (i < arg.size() && arg[i] == L'\\') { ++i; ++slashes; }
    if (i == arg.size()) { out.append(slashes * 2, L'\\'); break; }
    out.append(arg[i] == L'"' ? slashes * 2 + 1 : slashes, L'\\');
    out.push_back(arg[i]);
  }
  return out + L'"';
}

// An inheritable copy, so the child receives it whatever our handles allow.
HANDLE inheritable(HANDLE source, Handle &owner) {
  if (!source || source == INVALID_HANDLE_VALUE) return source;
  if (!DuplicateHandle(GetCurrentProcess(), source, GetCurrentProcess(), &owner.h, 0, TRUE,
                       DUPLICATE_SAME_ACCESS))
    return source;
  return owner.h;
}

// The running compiler's job, stopped at once on Ctrl+C: a batch file
// wrapping a compiler would otherwise ask whether to terminate.
std::mutex job_lock;
HANDLE active_job = nullptr;

BOOL WINAPI on_control(DWORD event) {
  if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
  interrupted = true;
  std::lock_guard lock(job_lock);
  if (active_job) TerminateJobObject(active_job, 130);
  return TRUE; // the child receives its own event
}
#else
volatile sig_atomic_t child = 0;

void on_signal(int signal) {
  interrupted = true;
  // The terminal delivers SIGINT and SIGQUIT to the whole foreground group.
  if ((signal == SIGTERM || signal == SIGHUP) && child > 0) kill(child, signal);
}
#endif
}

bool NameLess::operator()(const std::string &a, const std::string &b) const {
#ifdef _WIN32
  return _stricmp(a.c_str(), b.c_str()) < 0;
#else
  return a < b;
#endif
}

Environment current_environment() {
  Environment env;
#ifdef _WIN32
  LPWCH block = GetEnvironmentStringsW();
  if (!block) fail("cannot read the environment");
  for (LPWCH p = block; *p; p += wcslen(p) + 1) {
    const std::string entry = narrow(p);
    const auto split = entry.find('=', 1); // names such as "=C:" start with '='
    if (split != entry.npos) env[entry.substr(0, split)] = entry.substr(split + 1);
  }
  FreeEnvironmentStringsW(block);
#else
  for (char **p = environ; *p; ++p) {
    const std::string entry = *p;
    const auto split = entry.find('=');
    if (split != entry.npos) env.emplace(entry.substr(0, split), entry.substr(split + 1));
  }
#endif
  return env;
}

void set_environment(const std::string &name, const std::optional<std::string> &value) {
#ifdef _WIN32
  // _wputenv_s keeps the C runtime's copy and the process environment in step.
  // Windows cannot hold an empty value: it removes the variable instead.
  const bool failed = _wputenv_s(wide(name).c_str(), value ? wide(*value).c_str() : L"") != 0;
#else
  const bool failed = value ? setenv(name.c_str(), value->c_str(), 1) != 0 : unsetenv(name.c_str()) != 0;
#endif
  if (failed) throw std::runtime_error("cannot set " + name);
}

fs::path find_program(const std::string &name) {
  if (fs::path(name).has_parent_path()) return fs::is_regular_file(name) ? fs::path(name) : fs::path();
  const auto env = current_environment();
  const auto path = env.find("PATH");
  if (path == env.end()) return {};
#ifdef _WIN32
  const char separator = ';';
  std::vector<std::string> suffixes{""};
  if (fs::path(name).extension().empty()) suffixes = {".exe", ".cmd", ".bat", ""};
#else
  const char separator = ':';
  const std::vector<std::string> suffixes{""};
#endif
  size_t start = 0;
  for (;;) {
    const auto end = path->second.find(separator, start);
    const auto directory = path->second.substr(start, end - start);
    if (!directory.empty()) {
      for (const auto &suffix : suffixes) {
        const fs::path candidate = fs::path(directory) / (name + suffix);
        std::error_code error;
        if (fs::is_regular_file(candidate, error)) {
#ifndef _WIN32
          if (access(candidate.c_str(), X_OK) != 0) continue;
#endif
          return candidate;
        }
      }
    }
    if (end == path->second.npos) return {};
    start = end + 1;
  }
}

fs::path current_executable() {
#ifdef _WIN32
  std::wstring buffer(MAX_PATH, L'\0');
  for (;;) {
    const DWORD size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (size == 0) fail("cannot find the intellect executable");
    if (size < buffer.size()) return fs::path(buffer.substr(0, size));
    buffer.resize(buffer.size() * 2);
  }
#elif defined(__APPLE__)
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::string buffer(size, '\0');
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) throw std::runtime_error("cannot find the intellect executable");
  return fs::canonical(buffer.c_str());
#else
  return fs::canonical("/proc/self/exe");
#endif
}

bool stdout_is_terminal() {
#ifdef _WIN32
  return _isatty(_fileno(stdout)) != 0;
#else
  return isatty(fileno(stdout)) != 0;
#endif
}

size_t terminal_columns() {
#ifdef _WIN32
  CONSOLE_SCREEN_BUFFER_INFO info;
  if (!GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info)) return 0;
  return static_cast<size_t>(info.srWindow.Right - info.srWindow.Left + 1);
#else
  winsize size{};
  return ioctl(fileno(stdout), TIOCGWINSZ, &size) == 0 ? size.ws_col : 0;
#endif
}

std::string quote_command(const std::vector<std::string> &args) {
  std::string out;
  for (const auto &arg : args) {
    if (!out.empty()) out += ' ';
#ifdef _WIN32
    out += narrow(quote(wide(arg)));
#else
    if (!arg.empty() && arg.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                                              "@%+=:,./-_") == arg.npos) {
      out += arg;
    } else {
      out += '\'';
      for (char c : arg) out += c == '\'' ? std::string("'\"'\"'") : std::string(1, c);
      out += '\'';
    }
#endif
  }
  return out;
}

Result run(const std::vector<std::string> &args, Output output, const Environment *environment,
           const fs::path &log, bool raw_arguments) {
  if (args.empty()) throw std::invalid_argument("no program to run");
  auto program = find_program(args.front());
  if (program.empty()) throw std::runtime_error("cannot find " + args.front());
  interrupted = false;
#ifdef _WIN32
  std::wstring command = quote(program.wstring());
  for (size_t i = 1; i < args.size(); ++i) command += L" " + (raw_arguments ? wide(args[i]) : quote(wide(args[i])));

  std::vector<wchar_t> block;
  if (environment) {
    for (const auto &[name, value] : *environment) {
      const auto entry = wide(name + "=" + value);
      block.insert(block.end(), entry.begin(), entry.end());
      block.push_back(L'\0');
    }
    block.push_back(L'\0');
  }

  SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  Handle file, empty, in_copy, out_copy, err_copy;
  HANDLE in, out, err;
  if (output == Output::File) {
    file.h = CreateFileW(log.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                         CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (!file.valid()) fail("cannot create " + log.string());
    empty.h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
    if (!empty.valid()) fail("cannot open NUL");
    in = empty.h;
    out = err = file.h;
  } else {
    in = inheritable(GetStdHandle(STD_INPUT_HANDLE), in_copy);
    err = inheritable(GetStdHandle(STD_ERROR_HANDLE), err_copy);
    out = output == Output::ToStderr ? err : inheritable(GetStdHandle(STD_OUTPUT_HANDLE), out_copy);
  }

  // Only the standard handles reach the child, whatever else is inheritable.
  std::vector<HANDLE> handles;
  for (HANDLE h : {in, out, err})
    if (h && h != INVALID_HANDLE_VALUE && std::find(handles.begin(), handles.end(), h) == handles.end())
      handles.push_back(h);
  SIZE_T size = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
  std::vector<unsigned char> storage(size);
  auto attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
  if (!InitializeProcThreadAttributeList(attributes, 1, 0, &size)) fail("cannot initialize process attributes");
  struct AttributeGuard {
    LPPROC_THREAD_ATTRIBUTE_LIST list;
    ~AttributeGuard() { DeleteProcThreadAttributeList(list); }
  } guard{attributes};
  if (!handles.empty() && !UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(),
                                                     handles.size() * sizeof(HANDLE), nullptr, nullptr))
    fail("cannot restrict inherited handles");

  Handle job;
  if (output == Output::File) {
    job.h = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!job.valid() ||
        !SetInformationJobObject(job.h, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
      fail("cannot create a job object");
  }

  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = in;
  startup.StartupInfo.hStdOutput = out;
  startup.StartupInfo.hStdError = err;
  startup.lpAttributeList = attributes;
  PROCESS_INFORMATION info{};
  SetConsoleCtrlHandler(on_control, TRUE);
  struct ControlGuard {
    ~ControlGuard() { SetConsoleCtrlHandler(on_control, FALSE); }
  } control_guard;
  if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, !handles.empty(),
                      CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
                      environment ? block.data() : nullptr, nullptr, &startup.StartupInfo, &info))
    fail("cannot start " + program.string());
  Handle process(info.hProcess), thread(info.hThread);
  if (job.valid() && !AssignProcessToJobObject(job.h, process.h)) {
    TerminateProcess(process.h, 1);
    fail("cannot assign " + program.string() + " to a job object");
  }
  struct ActiveJob {
    explicit ActiveJob(HANDLE job) {
      std::lock_guard lock(job_lock);
      active_job = job;
    }
    ~ActiveJob() {
      std::lock_guard lock(job_lock);
      active_job = nullptr;
    }
  } active{job.valid() ? job.h : nullptr};
  ResumeThread(thread.h);
  if (WaitForSingleObject(process.h, INFINITE) == WAIT_FAILED) fail("cannot wait for " + program.string());
  DWORD code = 1;
  GetExitCodeProcess(process.h, &code);
  return {static_cast<int>(code), interrupted.load()};
#else
  (void)raw_arguments;
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  struct ActionGuard {
    posix_spawn_file_actions_t *actions;
    ~ActionGuard() { posix_spawn_file_actions_destroy(actions); }
  } action_guard{&actions};
  int fd = -1;
  if (output == Output::File) {
    fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    // With a standard descriptor closed, the log could become 0, 1, or 2, and
    // the redirections below would then replace or duplicate it.
    if (fd >= 0 && fd < 3) {
      const int high = fcntl(fd, F_DUPFD_CLOEXEC, 3);
      const int error = errno;
      close(fd);
      fd = high;
      errno = error;
    }
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "cannot create " + log.string());
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, fd, 1);
    posix_spawn_file_actions_adddup2(&actions, fd, 2);
  } else if (output == Output::ToStderr) {
    posix_spawn_file_actions_adddup2(&actions, 2, 1);
  }
  struct FileGuard {
    int fd;
    ~FileGuard() {
      if (fd >= 0) close(fd);
    }
  } file_guard{fd};
  std::vector<std::string> strings{program.string()};
  strings.insert(strings.end(), args.begin() + 1, args.end());
  std::vector<char *> argv;
  for (auto &s : strings) argv.push_back(s.data());
  argv.push_back(nullptr);
  std::vector<std::string> entries;
  std::vector<char *> envp;
  if (environment) {
    for (const auto &[name, value] : *environment) entries.push_back(name + "=" + value);
    for (auto &e : entries) envp.push_back(e.data());
    envp.push_back(nullptr);
  }

  // Catch these while waiting, except where our parent ignores them. The child
  // then starts with the dispositions it would have had if run directly: exec
  // resets handlers to the default, and ignored signals stay ignored.
  static constexpr int caught[]{SIGINT, SIGQUIT, SIGTERM, SIGHUP};
  struct SignalGuard {
    struct sigaction old[4]{};
    bool installed[4]{};
    SignalGuard() {
      struct sigaction handler{};
      handler.sa_handler = on_signal;
      sigemptyset(&handler.sa_mask);
      for (int i = 0; i < 4; ++i) {
        sigaction(caught[i], nullptr, &old[i]);
        if (old[i].sa_handler != SIG_IGN) installed[i] = sigaction(caught[i], &handler, nullptr) == 0;
      }
    }
    ~SignalGuard() {
      child = 0;
      for (int i = 0; i < 4; ++i)
        if (installed[i]) sigaction(caught[i], &old[i], nullptr);
    }
  } signal_guard;
  // An ignored SIGCHLD survives exec from our parent and would discard the
  // child's exit status. The CLI owns its signals, so take the default back.
  signal(SIGCHLD, SIG_DFL);

  pid_t pid = 0;
  const int rc = posix_spawn(&pid, program.c_str(), &actions, nullptr, argv.data(),
                             environment ? envp.data() : environ);
  if (rc != 0) throw std::system_error(rc, std::generic_category(), "cannot start " + program.string());
  child = pid;
  int status = 0;
  while (waitpid(pid, &status, 0) < 0)
    if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "cannot wait for " + program.string());
  const int code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 1;
  return {code, interrupted.load()};
#endif
}
}
