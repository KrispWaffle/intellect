#include "support/process.hpp"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <stdexcept>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <cwchar>
#include <cwctype>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <libproc.h>
#include <sys/sysctl.h>
#endif
extern char **environ;
#endif

namespace fs = std::filesystem;

namespace process {
namespace {
constexpr std::chrono::milliseconds memory_poll{200};

std::string memory_size(unsigned long long bytes) {
  constexpr unsigned long long mib = 1ull << 20, gib = 1ull << 30;
  if (bytes >= gib && bytes % gib == 0) return std::to_string(bytes / gib) + " GiB";
  if (bytes >= mib) return std::to_string(bytes / mib) + " MiB";
  return std::to_string(bytes) + " bytes";
}

#ifndef _WIN32
struct Member {
  pid_t pid;
  std::uint64_t bytes;
  bool catches_abort;
};

#if defined(__linux__)
const char *read_proc(const char *path, char (&buffer)[4096]) {
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return nullptr;
  const auto size = read(fd, buffer, sizeof buffer - 1);
  close(fd);
  buffer[size > 0 ? size : 0] = '\0';
  return buffer;
}

std::vector<Member> members(pid_t root) {
  std::vector<std::pair<pid_t, pid_t>> parents;
  std::error_code unlisted;
  char buffer[4096], path[64];
  for (fs::directory_iterator entry("/proc", unlisted), end; !unlisted && entry != end; entry.increment(unlisted)) {
    const auto name = entry->path().filename().string();
    pid_t pid = 0;
    const auto parsed = std::from_chars(name.data(), name.data() + name.size(), pid);
    if (parsed.ec != std::errc{} || parsed.ptr != name.data() + name.size()) continue;
    std::snprintf(path, sizeof path, "/proc/%d/stat", static_cast<int>(pid));
    // The command name in parentheses may hold anything; the state and the
    // parent follow the last ')'.
    const char *stat = read_proc(path, buffer);
    const char *fields = stat ? std::strrchr(stat, ')') : nullptr;
    char state = 0;
    long long parent = 0;
    if (fields && std::sscanf(fields + 1, " %c %lld", &state, &parent) == 2)
      parents.emplace_back(static_cast<pid_t>(parent), pid);
  }
  std::sort(parents.begin(), parents.end());
  std::vector<pid_t> tree{root};
  for (size_t i = 0; i < tree.size(); ++i)
    for (auto it = std::lower_bound(parents.begin(), parents.end(), std::pair<pid_t, pid_t>{tree[i], 0});
         it != parents.end() && it->first == tree[i]; ++it)
      tree.push_back(it->second);
  std::vector<Member> out;
  for (const pid_t pid : tree) {
    std::snprintf(path, sizeof path, "/proc/%d/status", static_cast<int>(pid));
    const char *line = read_proc(path, buffer);
    if (!line) continue;
    Member member{pid, 0, false};
    while (line && *line) {
      if (!std::strncmp(line, "VmRSS:", 6) || !std::strncmp(line, "VmSwap:", 7))
        member.bytes += std::strtoull(std::strchr(line, ':') + 1, nullptr, 10) * 1024;
      else if (!std::strncmp(line, "SigCgt:", 7))
        member.catches_abort = (std::strtoull(line + 7, nullptr, 16) >> (SIGABRT - 1)) & 1;
      const char *next = std::strchr(line, '\n');
      line = next ? next + 1 : nullptr;
    }
    out.push_back(member);
  }
  return out;
}
#elif defined(__APPLE__)
std::vector<Member> members(pid_t root) {
  std::vector<pid_t> tree{root}, children(64);
  for (size_t i = 0; i < tree.size(); ++i) {
    int count = 0;
    while ((count = proc_listchildpids(tree[i], children.data(), static_cast<int>(children.size() * sizeof(pid_t)))) >=
           static_cast<int>(children.size()))
      children.resize(children.size() * 2);
    tree.insert(tree.end(), children.begin(), children.begin() + std::max(count, 0));
  }
  std::vector<Member> out;
  for (const pid_t pid : tree) {
    rusage_info_v2 usage{};
    if (proc_pid_rusage(pid, RUSAGE_INFO_V2, reinterpret_cast<rusage_info_t *>(&usage)) != 0) continue;
    kinfo_proc info{};
    size_t size = sizeof info;
    int name[]{CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    const bool catches = sysctl(name, 4, &info, &size, nullptr, 0) == 0 && size == sizeof info &&
                         (info.kp_proc.p_sigcatch & (1u << (SIGABRT - 1)));
    out.push_back({pid, usage.ri_phys_footprint, catches});
  }
  return out;
}
#else
std::vector<Member> members(pid_t root) { return {{root, 0, false}}; }
#endif

// Without a group, every descendant is found before any is killed, and the
// processes sampled over the limit die too: a driver that exits leaves its
// subprocesses running, no longer its descendants.
void kill_all(pid_t child, bool group, const std::vector<Member> &sampled) {
  if (group) {
    kill(-child, SIGKILL);
    return;
  }
  const auto found = members(child);
  for (const auto &member : sampled) kill(member.pid, SIGKILL);
  for (const auto &member : found) kill(member.pid, SIGKILL);
}
#endif

#ifdef _WIN32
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
    if (valid()) CloseHandle(h);
  }
  bool valid() const { return h && h != INVALID_HANDLE_VALUE; }
  HANDLE release() { return std::exchange(h, nullptr); }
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
#endif
}

#ifdef _WIN32
std::wstring widen(const std::string &text) {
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
#endif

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

bool is_program(const fs::path &file) {
  std::error_code ec;
  if (!fs::is_regular_file(file, ec)) return false;
#ifdef _WIN32
  std::wstring ext = file.extension().wstring();
  for (auto &c : ext) c = static_cast<wchar_t>(std::towlower(c));
  return ext == L".exe";
#else
  return access(file.c_str(), X_OK) == 0;
#endif
}

std::optional<fs::path> find_program(const fs::path &name) {
#ifdef _WIN32
  const DWORD size = GetEnvironmentVariableW(L"PATH", nullptr, 0);
  if (!size) return std::nullopt;
  std::wstring value(size, L'\0');
  value.resize(GetEnvironmentVariableW(L"PATH", value.data(), size));
  const wchar_t separator = L';';
#else
  const char *raw = std::getenv("PATH");
  if (!raw) return std::nullopt;
  const std::string value = raw;
  const char separator = ':';
#endif
  for (size_t start = 0; start <= value.size();) {
    size_t end = value.find(separator, start);
    if (end == value.npos) end = value.size();
    auto directory = value.substr(start, end - start);
    start = end + 1;
#ifdef _WIN32
    if (directory.size() >= 2 && directory.front() == L'"' && directory.back() == L'"')
      directory = directory.substr(1, directory.size() - 2);
#endif
    // An empty or relative entry would search the current directory.
    if (directory.empty() || !fs::path(directory).is_absolute()) continue;
    fs::path candidate = fs::path(directory) / name;
    if (is_program(candidate)) return candidate;
#ifdef _WIN32
    if (!name.has_extension() && is_program(candidate += L".exe")) return candidate;
#endif
  }
  return std::nullopt;
}

std::string quote_command(const std::vector<std::string> &argv) {
  std::string out;
  for (const auto &arg : argv) {
    if (!out.empty()) out += ' ';
#ifdef _WIN32
    out += narrow(quote(widen(arg)));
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

int Exit::status() const {
  switch (kind) {
  case Kind::Exited:
    return static_cast<int>(value);
  case Kind::Signaled:
    return 128 + static_cast<int>(value);
  case Kind::TimedOut:
  case Kind::MemoryLimit:
  case Kind::Unknown:
    break;
  }
  return 1;
}

std::string Exit::describe() const {
  switch (kind) {
  case Kind::Exited:
    return "exited with code " + std::to_string(value);
  case Kind::Signaled:
    return "killed by signal " + std::to_string(value);
  case Kind::TimedOut:
    return "timed out after " + std::to_string(value) + " ms";
  case Kind::MemoryLimit:
    return "used more than its " + memory_size(static_cast<unsigned long long>(value)) + " memory limit";
  case Kind::Unknown:
    break;
  }
  return "ended with a status the host took";
}

static fs::path resolve(const Request &request) {
  if (request.argv.empty()) throw std::invalid_argument("no program to run");
  if ((request.timeout || request.memory_limit) && request.output != Output::File)
    throw std::invalid_argument("a timeout or memory limit needs Output::File");
  const auto &text = request.argv.front();
#ifdef _WIN32
  const fs::path name = widen(text);
#else
  const fs::path name = text;
#endif
  if (!name.has_parent_path()) {
    if (auto found = find_program(name)) return *found;
    throw std::runtime_error("cannot find " + text + " on PATH");
  }
  if (!is_program(name))
#ifdef _WIN32
    throw std::runtime_error(text + " is not an .exe file");
#else
    throw std::runtime_error(text + " is not an executable file");
#endif
  return name;
}

#ifdef _WIN32
Child::Child(const Request &request) : timeout(request.timeout), memory_limit(request.memory_limit) {
  const auto program = resolve(request);
  const std::wstring exe = program.wstring();
  std::wstring command = L"\"" + exe + L"\""; // a Windows path cannot hold a quote
  for (size_t i = 1; i < request.argv.size(); ++i)
    command += L" " + (request.cmd_tail ? widen(request.argv[i]) : quote(widen(request.argv[i])));

  std::vector<wchar_t> block;
  if (request.environment) {
    for (const auto &[name, value] : *request.environment) {
      const auto entry = widen(name + "=" + value);
      block.insert(block.end(), entry.begin(), entry.end());
      block.push_back(L'\0');
    }
    if (block.empty()) block.push_back(L'\0');
    block.push_back(L'\0');
  }

  const bool file = request.output == Output::File;
  SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  Handle log, empty, in_copy, out_copy, err_copy;
  HANDLE in, out, err;
  if (file) {
    log.h = CreateFileW(request.log.wstring().c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (!log.valid()) fail("cannot create " + request.log.string());
    empty.h = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
    if (!empty.valid()) fail("cannot open NUL");
    in = empty.h;
    out = err = log.h;
  } else {
    in = inheritable(GetStdHandle(STD_INPUT_HANDLE), in_copy);
    err = inheritable(GetStdHandle(STD_ERROR_HANDLE), err_copy);
    out = request.output == Output::ToStderr ? err : inheritable(GetStdHandle(STD_OUTPUT_HANDLE), out_copy);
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

  Handle owned_job;
  if (file) {
    owned_job.h = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!owned_job.valid() ||
        !SetInformationJobObject(owned_job.h, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
      fail("cannot create a job object");
  }

  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = in;
  startup.StartupInfo.hStdOutput = out;
  startup.StartupInfo.hStdError = err;
  startup.lpAttributeList = attributes;
  const std::wstring directory = request.directory.wstring();
  PROCESS_INFORMATION info{};
  if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, !handles.empty(),
                      CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT |
                          (file ? CREATE_NO_WINDOW : 0),
                      request.environment ? block.data() : nullptr, directory.empty() ? nullptr : directory.c_str(),
                      &startup.StartupInfo, &info))
    fail("cannot start " + program.string());
  Handle owned_process(info.hProcess), thread(info.hThread);
  if (owned_job.valid() && !AssignProcessToJobObject(owned_job.h, owned_process.h)) {
    const DWORD error = GetLastError();
    TerminateProcess(owned_process.h, 1);
    WaitForSingleObject(owned_process.h, INFINITE);
    throw std::system_error(static_cast<int>(error), std::system_category(),
                            "cannot assign " + program.string() + " to a job object");
  }
  if (ResumeThread(thread.h) == static_cast<DWORD>(-1)) {
    const DWORD error = GetLastError();
    TerminateProcess(owned_process.h, 1);
    WaitForSingleObject(owned_process.h, INFINITE);
    throw std::system_error(static_cast<int>(error), std::system_category(), "cannot resume " + program.string());
  }
  started = std::chrono::steady_clock::now();
  process = owned_process.release();
  job = owned_job.release();
}

Child::~Child() {
  if (!result) {
    if (job) TerminateJobObject(job, 1);
    else TerminateProcess(process, 1);
    WaitForSingleObject(process, INFINITE);
  }
  if (job) CloseHandle(job);
  CloseHandle(process);
}

void Child::terminate() const noexcept {
  if (job) TerminateJobObject(job, 1);
}

Exit Child::wait() {
  if (result) return *result;
  const auto elapsed = [&] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count();
  };
  auto over_limit = [&] {
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION usage{};
    return memory_limit &&
           QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &usage, sizeof(usage), nullptr) &&
           usage.PeakJobMemoryUsed > *memory_limit;
  };
  std::optional<Exit> stopped;
  DWORD waited;
  for (;;) {
    long long chunk = memory_limit ? memory_poll.count() : INFINITE - 1;
    if (timeout) chunk = std::min(chunk, std::max<long long>(0, timeout->count() - elapsed()));
    waited = WaitForSingleObject(process, timeout || memory_limit ? static_cast<DWORD>(chunk) : INFINITE);
    if (waited != WAIT_TIMEOUT) break;
    if (over_limit()) {
      stopped = Exit{Exit::Kind::MemoryLimit, static_cast<long long>(*memory_limit)};
      break;
    }
    if (timeout && elapsed() >= timeout->count()) {
      stopped = Exit{Exit::Kind::TimedOut, timeout->count()};
      break;
    }
  }
  if (waited == WAIT_FAILED) {
    const DWORD error = GetLastError();
    throw std::system_error(static_cast<int>(error), std::system_category(), "cannot wait for a child process");
  }
  Exit exit;
  if (stopped) {
    exit = *stopped;
  } else {
    DWORD code = 1;
    GetExitCodeProcess(process, &code);
    exit = {Exit::Kind::Exited, static_cast<long long>(code)};
  }
  if (job) {
    // Also ends anything the child left behind, before its files are read or
    // deleted.
    TerminateJobObject(job, 1);
    WaitForSingleObject(process, 10000);
    for (int i = 0; i < 200; i++) {
      JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting{};
      if (!QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &accounting, sizeof(accounting),
                                     nullptr) ||
          accounting.ActiveProcesses == 0)
        break;
      Sleep(10);
    }
    // The job keeps its peak, so this also catches a job that passed the
    // limit after the last poll, whatever the child's result.
    if (over_limit()) exit = {Exit::Kind::MemoryLimit, static_cast<long long>(*memory_limit)};
  }
  result = exit;
  return exit;
}
#else
Child::Child(const Request &request)
    : timeout(request.timeout), memory_limit(request.memory_limit),
      group(request.timeout.has_value()), report_grace(request.report_grace) {
  const auto program = resolve(request);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  struct ActionGuard {
    posix_spawn_file_actions_t *actions;
    ~ActionGuard() { posix_spawn_file_actions_destroy(actions); }
  } action_guard{&actions};
  posix_spawnattr_t attributes;
  posix_spawnattr_init(&attributes);
  struct AttributeGuard {
    posix_spawnattr_t *attributes;
    ~AttributeGuard() { posix_spawnattr_destroy(attributes); }
  } attribute_guard{&attributes};
  int fd = -1;
  if (request.output == Output::File) {
    fd = open(request.log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    // With a standard descriptor closed, the log could become 0, 1, or 2, and
    // the redirections below would then replace or duplicate it.
    if (fd >= 0 && fd < 3) {
      const int high = fcntl(fd, F_DUPFD_CLOEXEC, 3);
      const int error = errno;
      close(fd);
      fd = high;
      errno = error;
    }
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "cannot create " + request.log.string());
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, fd, 1);
    posix_spawn_file_actions_adddup2(&actions, fd, 2);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 34)
    posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#elif !defined(__APPLE__)
    // Closes what is open now. A descriptor another thread opens without
    // O_CLOEXEC before the spawn still reaches the child.
    std::error_code unlisted;
    for (const auto &entry : fs::directory_iterator("/proc/self/fd", unlisted)) {
      const auto name = entry.path().filename().string();
      int open_fd = -1;
      std::from_chars(name.data(), name.data() + name.size(), open_fd);
      if (open_fd > 2) posix_spawn_file_actions_addclose(&actions, open_fd);
    }
#endif
  } else if (request.output == Output::ToStderr) {
    posix_spawn_file_actions_adddup2(&actions, 2, 1);
  }
  struct FileGuard {
    int fd;
    ~FileGuard() {
      if (fd >= 0) close(fd);
    }
  } file_guard{fd};
  // An ignored SIGCHLD survives exec, and a compiler driver such as clang
  // then cannot wait for its own subprograms.
  sigset_t defaults;
  sigemptyset(&defaults);
  sigaddset(&defaults, SIGCHLD);
  posix_spawnattr_setsigdefault(&attributes, &defaults);
  short flags = POSIX_SPAWN_SETSIGDEF;
#ifdef __APPLE__
  if (request.output == Output::File) flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
  if (group || request.own_group) {
    flags |= POSIX_SPAWN_SETPGROUP;
    posix_spawnattr_setpgroup(&attributes, 0);
  }
  posix_spawnattr_setflags(&attributes, flags);

  std::vector<std::string> strings{program.string()};
  strings.insert(strings.end(), request.argv.begin() + 1, request.argv.end());
  std::vector<char *> argv;
  for (auto &s : strings) argv.push_back(s.data());
  argv.push_back(nullptr);
  std::vector<std::string> entries;
  std::vector<char *> envp;
  if (request.environment) {
    for (const auto &[name, value] : *request.environment) entries.push_back(name + "=" + value);
    for (auto &e : entries) envp.push_back(e.data());
    envp.push_back(nullptr);
  }
  const int rc = posix_spawn(&pid, program.c_str(), &actions, &attributes, argv.data(),
                             request.environment ? envp.data() : environ);
  if (rc != 0) throw std::system_error(rc, std::generic_category(), "cannot start " + program.string());
  started = std::chrono::steady_clock::now();
}

Child::~Child() {
  if (result) return;
  signal(SIGKILL);
  while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
  }
}

void Child::signal(int number) const noexcept { kill(group ? -pid : pid, number); }

Exit Child::wait() {
  if (result) return *result;
  int status = 0, error = 0;
  auto reap = [&] {
    while (waitpid(pid, &status, 0) < 0)
      if (errno != EINTR) {
        error = errno;
        return;
      }
  };
  std::optional<Exit> stopped;
  std::vector<Member> sampled;
  if (!timeout && !memory_limit) {
    reap();
  } else {
    auto reaped = std::async(std::launch::async, reap);
    for (;;) {
      auto until = memory_limit ? std::chrono::steady_clock::now() + memory_poll : started + *timeout;
      if (timeout) until = std::min(until, started + *timeout);
      if (reaped.wait_until(until) == std::future_status::ready) break;
      if (memory_limit) {
        sampled = members(pid);
        std::uint64_t held = 0;
        for (const auto &member : sampled) held += member.bytes;
        if (held > *memory_limit) {
          stopped = Exit{Exit::Kind::MemoryLimit, static_cast<long long>(*memory_limit)};
          break;
        }
        // The child may have ended while the sample ran past the deadline.
        if (reaped.wait_for(std::chrono::seconds(0)) == std::future_status::ready) break;
      }
      if (timeout && std::chrono::steady_clock::now() >= started + *timeout) {
        stopped = Exit{Exit::Kind::TimedOut, timeout->count()};
        break;
      }
    }
    if (stopped && report_grace.count() > 0) {
      std::optional<Member> reporter;
      for (const auto &member : members(pid))
        if (member.catches_abort && (!reporter || member.bytes > reporter->bytes)) reporter = member;
      if (reporter) {
        kill(reporter->pid, SIGABRT);
        reaped.wait_for(report_grace);
      }
    }
    if (stopped) kill_all(pid, group, sampled);
    reaped.get();
  }
  if (group || (error && error != ECHILD)) signal(SIGKILL);
  Exit exit;
  if (error && error != ECHILD) {
    result = exit;
    throw std::system_error(error, std::generic_category(), "cannot wait for a child process");
  }
  if (stopped)
    exit = *stopped;
  else if (!error)
    exit = WIFSIGNALED(status) ? Exit{Exit::Kind::Signaled, WTERMSIG(status)}
                               : Exit{Exit::Kind::Exited, WEXITSTATUS(status)};
  result = exit;
  return exit;
}
#endif
}
