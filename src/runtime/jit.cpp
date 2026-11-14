#include "runtime/jit.hpp"
#include "viz/trace.hpp"
#include "cli/source_capture.hpp"
#include "runtime/cpu_pool.hpp"
#include "runtime/jit_internal.hpp"
#include "runtime/module_cache.hpp"
#include "render/codegen.hpp"
#include "render/cstyle.hpp"
#include "support/cache_directory.hpp"
#include "support/sha256.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <variant>

#ifdef _WIN32
#include <cwchar>
#include <cwctype>
// tensor.hpp declares min/max functions.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef CONST // would rewrite Op::CONST
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace fs = std::filesystem;

using cpu_detail::LoadedStage;
using cpu_detail::RangeEntry;

[[noreturn]] static void fail(const std::string &msg) {
  throw std::runtime_error("jit: " + msg);
}

[[noreturn]] static void reject(const std::string &msg) {
  throw std::invalid_argument("jit: " + msg);
}

static std::string backend_name(genType backend) {
  switch (backend) {
  case genType::C:
    return "C";
  case genType::LLVM:
    return "LLVM";
  case genType::ASM:
    return "ASM";
  case genType::CUDA:
    return "CUDA";
  case genType::WGSL:
    return "WGSL";
  }
  return "genType(" + std::to_string(static_cast<int>(backend)) + ")";
}

static std::string role_name(BufferRole role) {
  switch (role) {
  case BufferRole::Input:
    return "input";
  case BufferRole::Scratch:
    return "scratch";
  case BufferRole::Output:
    return "output";
  }
  return "BufferRole(" + std::to_string(static_cast<int>(role)) + ")";
}

static std::string binding_name(const BufferBinding &b) {
  return role_name(b.role) + " binding " + std::to_string(b.argument_index);
}

std::string jit_detail::random_hex() {
  static std::atomic<unsigned long long> counter{0};
  std::random_device rd;
  unsigned long long value =
      (static_cast<unsigned long long>(rd()) << 32) ^ rd() ^
      (counter.fetch_add(1) * 0x9e3779b97f4a7c15ull) ^
      static_cast<unsigned long long>(
          std::chrono::steady_clock::now().time_since_epoch().count());
  std::ostringstream out;
  out << std::hex << value;
  return out.str();
}

static const float *tensor_storage(const BufferBinding &b,
                                   const std::shared_ptr<const Tensor> &t,
                                   const char *what) {
  auto name = [&] { return what + (" for " + binding_name(b)); };
  if (!t)
    reject(name() + " is null");
  if (t->shape != b.shape)
    reject(name() + " has shape " + shape_to_str(t->shape) + ", expected " +
           shape_to_str(b.shape));
  if (!t->has_storage())
    reject(name() + " has no storage");
  return t->values().data();
}

static void validate_kernel(const GeneratedKernel &k) {
  if (k.backend == genType::CUDA)
    reject("CUDA kernels require CudaJitKernel");
  if (k.backend == genType::WGSL)
    reject("WGSL kernels require WebGpuKernel");
  try {
    validate_kernel_name(k.kernel_name);
  } catch (const std::runtime_error &e) {
    reject(e.what());
  }
  if (k.backend != genType::C && k.backend != genType::LLVM &&
      k.backend != genType::ASM)
    reject("unsupported backend " + backend_name(k.backend));
  if (k.backend == genType::ASM) {
    if (k.x86_abi != X86ABI::SystemV && k.x86_abi != X86ABI::Windows)
      reject("unsupported x86 ABI X86ABI(" +
             std::to_string(static_cast<int>(k.x86_abi)) + ")");
#if !(defined(__x86_64__) || defined(_M_X64)) || defined(__APPLE__)
    reject("ASM kernels can only run on x86-64 Windows or ELF hosts");
#endif
    if (k.x86_abi != native_x86_abi)
      reject(std::string("ASM kernel targets the ") +
             (k.x86_abi == X86ABI::Windows ? "Windows" : "SystemV") +
             " ABI, which is not this host's native x86-64 ABI");
  }
  if (k.source.empty())
    reject("kernel source is empty");
  if (k.bindings.empty())
    reject("kernel has no bindings");
  int stage = 0; // 0 inputs, 1 scratch, 2 output
  for (size_t i = 0; i < k.bindings.size(); i++) {
    const BufferBinding &b = k.bindings[i];
    if (b.argument_index != i)
      reject("binding " + std::to_string(i) + " has argument_index " +
             std::to_string(b.argument_index));
    std::string name = binding_name(b);
    int order;
    switch (b.role) {
    case BufferRole::Input:
      order = 0;
      break;
    case BufferRole::Scratch:
      order = 1;
      break;
    case BufferRole::Output:
      order = 2;
      break;
    default:
      reject("binding " + std::to_string(i) + " has unknown " +
             role_name(b.role));
    }
    if (order < stage || (stage == 2 && order == 2))
      reject(name + " is out of order: bindings must be inputs, then "
                    "scratch, then exactly one output");
    stage = order;
    if ((order == 2) != (i + 1 == k.bindings.size()))
      reject("the output must be the last binding, " + name + " is not");
    if (b.dtype != Dtype::FLOAT)
      reject(name + " has dtype " + dtype_to_str(b.dtype) + ", expected FLOAT");
    size_t numel;
    try {
      numel = static_cast<size_t>(checked_numel(b.shape));
    } catch (const std::exception &e) {
      reject(name + " has invalid shape " + shape_to_str(b.shape) + ": " +
             e.what());
    }
    if (b.numel != numel)
      reject(name + " has numel " + std::to_string(b.numel) + ", shape " +
             shape_to_str(b.shape) + " has " + std::to_string(numel));
    if (numel > static_cast<size_t>(-1) / sizeof(float))
      reject(name + " byte size overflows size_t");
    if (b.byte_size != numel * sizeof(float))
      reject(name + " has byte_size " + std::to_string(b.byte_size) +
             ", expected " + std::to_string(numel * sizeof(float)));
    if (order == 0)
      tensor_storage(b, b.input, "retained input");
    else if (b.input)
      reject(name + " must not carry an input Tensor");
  }
}

static bool overlaps(const void *a, size_t a_bytes, const void *b,
                     size_t b_bytes) {
  if (!a_bytes || !b_bytes)
    return false;
  auto x = reinterpret_cast<std::uintptr_t>(a);
  auto y = reinterpret_cast<std::uintptr_t>(b);
  return x <= y ? y - x < a_bytes : x - y < b_bytes;
}

static bool is_executable(const fs::path &p) {
  std::error_code ec;
  if (!fs::is_regular_file(p, ec))
    return false;
#ifdef _WIN32
  std::wstring ext = p.extension().wstring();
  for (auto &c : ext)
    c = static_cast<wchar_t>(std::towlower(c));
  // .bat/.cmd would run through cmd.exe, which reparses the command line.
  return ext == L".exe";
#else
  return access(p.c_str(), X_OK) == 0;
#endif
}

static std::optional<fs::path> find_on_path(const fs::path &name) {
#ifdef _WIN32
  DWORD size = GetEnvironmentVariableW(L"PATH", nullptr, 0);
  if (!size)
    return std::nullopt;
  std::wstring value(size, L'\0');
  value.resize(GetEnvironmentVariableW(L"PATH", value.data(), size));
  const wchar_t sep = L';';
#else
  const char *raw = std::getenv("PATH");
  if (!raw)
    return std::nullopt;
  std::string value = raw;
  const char sep = ':';
#endif
  size_t start = 0;
  while (start <= value.size()) {
    size_t end = value.find(sep, start);
    if (end == value.npos)
      end = value.size();
    auto dir = value.substr(start, end - start);
    start = end + 1;
#ifdef _WIN32
    if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"')
      dir = dir.substr(1, dir.size() - 2);
#endif
    // An empty entry would mean the current directory.
    if (dir.empty() || !fs::path(dir).is_absolute())
      continue;
    fs::path candidate = fs::path(dir) / name;
    if (is_executable(candidate))
      return candidate;
#ifdef _WIN32
    if (!name.has_extension()) {
      candidate += L".exe";
      if (is_executable(candidate))
        return candidate;
    }
#endif
  }
  return std::nullopt;
}

fs::path jit_detail::compiler_path(const JitOptions &options, genType backend) {
  if (!options.compiler.empty()) {
    const fs::path &c = options.compiler;
    if (!c.has_parent_path()) {
      if (auto found = find_on_path(c))
        return found->make_preferred();
      fail("compiler '" + c.string() + "' was not found on PATH");
    }
    fs::path p = fs::absolute(c).make_preferred();
    if (!is_executable(p))
      fail("compiler '" + p.string() + "' is not an executable file");
    return p;
  }
  std::vector<fs::path> configured;
  std::vector<std::string> names;
  if (backend == genType::LLVM) {
#ifdef INTELLECT_JIT_CLANG
    configured.emplace_back(INTELLECT_JIT_CLANG);
#endif
    names = {"clang"};
  } else {
#ifdef INTELLECT_JIT_CC
    configured.emplace_back(INTELLECT_JIT_CC);
#endif
    names = {"cc", "gcc", "clang"};
  }
  for (auto &p : configured) {
    if (p.is_absolute() && is_executable(p))
      return fs::path(p).make_preferred();
  }
  for (auto &n : names) {
    if (auto found = find_on_path(n))
      return found->make_preferred();
  }
  std::string tried;
  for (auto &p : configured)
    tried += "'" + p.string() + "', ";
  for (auto &n : names)
    tried += "'" + n + "' on PATH, ";
  tried.resize(tried.size() - 2);
  fail("no compiler for the " + backend_name(backend) + " backend (tried " +
       tried + "); set JitOptions::compiler");
}

class WorkDir {
public:
  WorkDir() = default;
  WorkDir(const WorkDir &) = delete;
  WorkDir &operator=(const WorkDir &) = delete;
  ~WorkDir() { remove(); }

  // Claims a new directory below root; only a directory this call created
  // is ever removed.
  void create(const fs::path &root, bool keep_) {
    keep = keep_;
    fs::create_directories(root);
    if (!fs::is_directory(root))
      fail("work root '" + root.string() + "' is not a directory");
    for (int attempt = 0; attempt < 64; attempt++) {
      fs::path candidate = root / ("jit-" + jit_detail::random_hex());
      std::error_code ec;
      if (fs::create_directory(candidate, ec)) {
        path = candidate;
        return;
      }
      if (ec && !fs::exists(candidate))
        throw fs::filesystem_error("jit: cannot create work directory",
                                   candidate, ec);
    }
    fail("could not create a unique work directory below '" + root.string() +
         "'");
  }

  void remove() noexcept {
    if (path.empty() || keep)
      return;
    // Antivirus and indexers can hold a just-written file for a moment.
    for (int attempt = 0; attempt < 20; attempt++) {
      std::error_code ec;
      fs::remove_all(path, ec);
      if (!ec && !fs::exists(path, ec))
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    path.clear();
  }

  fs::path path;
  bool keep = false;
};

class NativeModule {
public:
  NativeModule() = default;
  NativeModule(const NativeModule &) = delete;
  NativeModule &operator=(const NativeModule &) = delete;
  ~NativeModule() { unload(); }

  void load(const fs::path &file) {
#ifdef _WIN32
    // Dependencies resolve from the module's directory and System32 only,
    // never the current directory or PATH.
    handle = LoadLibraryExW(file.wstring().c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!handle)
      throw std::system_error(static_cast<int>(GetLastError()),
                              std::system_category(),
                              "jit: cannot load '" + file.string() + "'");
#else
    handle = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      const char *err = dlerror();
      fail("cannot load '" + file.string() + "': " + (err ? err : "unknown"));
    }
#endif
  }

  RangeEntry symbol(const std::string &name) const {
#ifdef _WIN32
    FARPROC proc = GetProcAddress(handle, name.c_str());
    if (!proc)
      throw std::system_error(static_cast<int>(GetLastError()),
                              std::system_category(),
                              "jit: module does not export " + name);
    return std::bit_cast<RangeEntry>(proc);
#else
    dlerror();
    void *sym = dlsym(handle, name.c_str());
    if (!sym)
      fail("module does not export " + name);
    return std::bit_cast<RangeEntry>(sym);
#endif
  }

  void unload() noexcept {
    if (!handle)
      return;
#ifdef _WIN32
    FreeLibrary(handle);
#else
    dlclose(handle);
#endif
    handle = nullptr;
  }

private:
#ifdef _WIN32
  HMODULE handle = nullptr;
#else
  void *handle = nullptr;
#endif
};

struct ProcessResult {
  bool timed_out = false;
  std::string status;
  bool success = false;
};

static std::string read_log(const fs::path &log) {
  constexpr size_t limit = 32 * 1024;
  std::ifstream in(log, std::ios::binary);
  std::string text(limit + 1, '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  text.resize(static_cast<size_t>(in.gcount()));
  if (text.size() > limit) {
    text.resize(limit);
    text += "\n[diagnostics truncated]";
  }
  return text;
}

#ifdef _WIN32
class Handle {
public:
  explicit Handle(HANDLE h = nullptr) : h(h) {}
  Handle(const Handle &) = delete;
  Handle &operator=(const Handle &) = delete;
  ~Handle() {
    if (h && h != INVALID_HANDLE_VALUE)
      CloseHandle(h);
  }
  HANDLE get() const { return h; }
  bool valid() const { return h && h != INVALID_HANDLE_VALUE; }

private:
  HANDLE h;
};

[[noreturn]] static void fail_windows(const std::string &what) {
  throw std::system_error(static_cast<int>(GetLastError()),
                          std::system_category(), "jit: " + what);
}

// Quoting understood by CommandLineToArgvW and the MSVC/MinGW runtimes.
static std::wstring quote_argument(const std::wstring &arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == arg.npos)
    return arg;
  std::wstring out = L"\"";
  for (size_t i = 0;; i++) {
    size_t backslashes = 0;
    while (i < arg.size() && arg[i] == L'\\') {
      i++;
      backslashes++;
    }
    if (i == arg.size()) {
      out.append(backslashes * 2, L'\\');
      break;
    }
    if (arg[i] == L'"')
      out.append(backslashes * 2 + 1, L'\\');
    else
      out.append(backslashes, L'\\');
    out.push_back(arg[i]);
  }
  out.push_back(L'"');
  return out;
}

// The current environment with the compiler's directory first on PATH, so a
// configured MinGW gcc finds the DLLs of its own subprograms.
static std::vector<wchar_t> child_environment(const fs::path &compiler) {
  std::wstring dir = compiler.parent_path().wstring();
  LPWCH block = GetEnvironmentStringsW();
  if (!block)
    fail_windows("cannot read the environment");
  std::vector<wchar_t> env;
  bool found = false;
  for (LPWCH p = block; *p; p += wcslen(p) + 1) {
    std::wstring entry = p;
    if (!found && entry.size() >= 5 && _wcsnicmp(entry.c_str(), L"PATH=", 5) == 0) {
      found = true;
      std::wstring rest = entry.substr(5);
      entry = entry.substr(0, 5) + dir + (rest.empty() ? L"" : L";" + rest);
    }
    env.insert(env.end(), entry.begin(), entry.end());
    env.push_back(L'\0');
  }
  FreeEnvironmentStringsW(block);
  if (!found) {
    std::wstring entry = L"PATH=" + dir;
    env.insert(env.end(), entry.begin(), entry.end());
    env.push_back(L'\0');
  }
  env.push_back(L'\0');
  return env;
}

static ProcessResult run_process(const fs::path &program,
                                 const std::vector<fs::path> &args,
                                 const fs::path &cwd, const fs::path &log,
                                 std::chrono::milliseconds timeout) {
  std::wstring exe = program.wstring();
  if (exe.find(L'"') != exe.npos)
    fail("compiler path contains a quote");
  std::wstring command = L"\"" + exe + L"\"";
  for (auto &a : args)
    command += L" " + quote_argument(a.wstring());

  SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  Handle out(CreateFileW(log.wstring().c_str(), GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                         CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
  if (!out.valid())
    fail_windows("cannot create '" + log.string() + "'");
  Handle in(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        &inherit, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                        nullptr));
  if (!in.valid())
    fail_windows("cannot open NUL");

  // Only these two handles reach the compiler, whatever else is inheritable.
  SIZE_T size = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
  std::vector<unsigned char> storage(size);
  auto attributes =
      reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
  if (!InitializeProcThreadAttributeList(attributes, 1, 0, &size))
    fail_windows("cannot initialize process attributes");
  struct AttributeGuard {
    LPPROC_THREAD_ATTRIBUTE_LIST list;
    ~AttributeGuard() { DeleteProcThreadAttributeList(list); }
  } attribute_guard{attributes};
  HANDLE inherited[2] = {in.get(), out.get()};
  if (!UpdateProcThreadAttribute(attributes, 0,
                                 PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                 sizeof(inherited), nullptr, nullptr))
    fail_windows("cannot restrict inherited handles");

  // Closing the job kills every process the compiler started.
  Handle job(CreateJobObjectW(nullptr, nullptr));
  if (!job.valid())
    fail_windows("cannot create a job object");
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation,
                               &limits, sizeof(limits)))
    fail_windows("cannot configure the job object");

  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = in.get();
  startup.StartupInfo.hStdOutput = out.get();
  startup.StartupInfo.hStdError = out.get();
  startup.lpAttributeList = attributes;
  std::vector<wchar_t> env = child_environment(program);
  std::wstring dir = cwd.wstring();
  PROCESS_INFORMATION info{};
  if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE,
                      CREATE_SUSPENDED | CREATE_NO_WINDOW |
                          CREATE_UNICODE_ENVIRONMENT |
                          EXTENDED_STARTUPINFO_PRESENT,
                      env.data(), dir.c_str(), &startup.StartupInfo, &info))
    fail_windows("cannot start '" + program.string() + "'");
  Handle process(info.hProcess);
  Handle thread(info.hThread);
  if (!AssignProcessToJobObject(job.get(), process.get())) {
    DWORD err = GetLastError();
    TerminateProcess(process.get(), 1);
    WaitForSingleObject(process.get(), INFINITE);
    throw std::system_error(static_cast<int>(err), std::system_category(),
                            "jit: cannot assign the compiler to a job object");
  }
  if (ResumeThread(thread.get()) == static_cast<DWORD>(-1)) {
    DWORD err = GetLastError();
    TerminateJobObject(job.get(), 1);
    WaitForSingleObject(process.get(), INFINITE);
    throw std::system_error(static_cast<int>(err), std::system_category(),
                            "jit: cannot resume the compiler");
  }

  long long ms = timeout.count();
  ProcessResult result;
  auto started = std::chrono::steady_clock::now();
  DWORD waited;
  do {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - started).count();
    auto remaining = std::max<long long>(0, ms - elapsed);
    DWORD chunk = static_cast<DWORD>(
        std::min<long long>(remaining, INFINITE - 1));
    waited = WaitForSingleObject(process.get(), chunk);
    if (remaining <= chunk)
      break;
  } while (waited == WAIT_TIMEOUT);
  if (waited == WAIT_FAILED) {
    DWORD err = GetLastError();
    TerminateJobObject(job.get(), 1);
    throw std::system_error(static_cast<int>(err), std::system_category(),
                            "jit: cannot wait for the compiler");
  }
  if (waited == WAIT_TIMEOUT) {
    result.timed_out = true;
    result.status = "timed out after " + std::to_string(ms) + " ms";
  } else {
    DWORD code = 1;
    GetExitCodeProcess(process.get(), &code);
    result.success = code == 0;
    result.status = "exited with code " + std::to_string(code);
  }
  // Also ends anything the compiler left behind, before its files are read
  // or deleted.
  TerminateJobObject(job.get(), 1);
  WaitForSingleObject(process.get(), 10000);
  for (int i = 0; i < 200; i++) {
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION accounting{};
    if (!QueryInformationJobObject(job.get(),
                                   JobObjectBasicAccountingInformation,
                                   &accounting, sizeof(accounting), nullptr) ||
        accounting.ActiveProcesses == 0)
      break;
    Sleep(10);
  }
  return result;
}
#else
static ProcessResult run_process(const fs::path &program,
                                 const std::vector<fs::path> &args,
                                 const fs::path &, const fs::path &log,
                                 std::chrono::milliseconds timeout) {
  int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  // Keep the log clear of the standard descriptors even if the host closed
  // one of them before calling us.
  if (fd >= 0 && fd < 3) {
    int high = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    int err = errno;
    close(fd);
    fd = high;
    errno = err;
  }
  if (fd < 0)
    throw std::system_error(errno, std::generic_category(),
                            "jit: cannot create '" + log.string() + "'");
  std::vector<std::string> strings{program.string()};
  for (auto &a : args)
    strings.push_back(a.string());
  std::vector<char *> argv;
  for (auto &s : strings)
    argv.push_back(s.data());
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&actions, fd, 1);
  posix_spawn_file_actions_adddup2(&actions, fd, 2);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 34)
  // Only the standard descriptors reach the compiler, as on Windows.
  posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#endif
  posix_spawnattr_t attr;
  posix_spawnattr_init(&attr);
  // Its own process group, so a timeout can kill the whole compiler tree.
  // SIGCHLD at its default, because an ignored SIGCHLD survives exec and
  // clang then cannot wait for its own subprograms.
  sigset_t defaults;
  sigemptyset(&defaults);
  sigaddset(&defaults, SIGCHLD);
  posix_spawnattr_setsigdefault(&attr, &defaults);
  posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF);
  posix_spawnattr_setpgroup(&attr, 0);
  pid_t pid = 0;
  int rc = posix_spawn(&pid, program.c_str(), &actions, &attr, argv.data(),
                       environ);
  posix_spawnattr_destroy(&attr);
  posix_spawn_file_actions_destroy(&actions);
  close(fd);
  if (rc != 0)
    throw std::system_error(rc, std::generic_category(),
                            "jit: cannot start '" + program.string() + "'");

  auto started = std::chrono::steady_clock::now();
  ProcessResult result;
  int status = 0;
  bool reaped = false;
  for (;;) {
    pid_t done = waitpid(pid, &status, WNOHANG);
    if (done == pid)
      break;
    // The host ignores SIGCHLD or reaped the compiler itself, so it has
    // exited with a status we cannot read; the caller checks the module.
    if (done < 0 && errno == ECHILD) {
      reaped = true;
      break;
    }
    if (done < 0 && errno != EINTR) {
      kill(-pid, SIGKILL);
      fail("lost track of the compiler process");
    }
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - started) >= timeout) {
      kill(-pid, SIGKILL);
      while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
      }
      result.timed_out = true;
      result.status =
          "timed out after " + std::to_string(timeout.count()) + " ms";
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  // Ends anything the compiler left behind in its group.
  kill(-pid, SIGKILL);
  if (reaped) {
    result.success = true;
  } else if (!result.timed_out) {
    if (WIFEXITED(status)) {
      result.success = WEXITSTATUS(status) == 0;
      result.status = "exited with code " + std::to_string(WEXITSTATUS(status));
    } else if (WIFSIGNALED(status)) {
      result.status = "killed by signal " + std::to_string(WTERMSIG(status));
    } else {
      result.status = "ended abnormally";
    }
  }
  return result;
}
#endif

namespace {
// One function of a kernel's source that the module exports an adapter for,
// in run order.
struct StageCall {
  std::string callee;
  bool ranged; // a stage function; else the whole entry, which takes no range
  size_t iterations;
  double work;
  std::vector<size_t> buffers; // the bindings it takes, in parameter order
};
} // namespace

// Checks the kernel's cpu_stages against its bindings and source and lists
// the calls that run it. A C kernel that lists its stages runs each stage
// function over ranges of its iterations. Any other kernel runs its whole
// entry once, as one call that never splits.
static std::vector<StageCall> stage_calls(const GeneratedKernel &k) {
  if (k.cpu_stages.empty()) {
    StageCall whole{k.kernel_name, false, 1, 0, {}};
    for (size_t b = 0; b < k.bindings.size(); b++)
      whole.buffers.push_back(b);
    return {whole};
  }
  if (k.backend != genType::C)
    reject(backend_name(k.backend) + " kernels have no CPU stages");
  const auto outputs = cpu_stage_outputs(k.bindings);
  if (k.cpu_stages.size() != outputs.size())
    reject("kernel lists " + std::to_string(k.cpu_stages.size()) +
           " CPU stages, but its bindings have " + std::to_string(outputs.size()) +
           " nonempty scratch or output buffers");
  std::vector<size_t> destinations;
  for (size_t b = 0; b < k.bindings.size(); b++)
    if (k.bindings[b].role != BufferRole::Input && k.bindings[b].numel)
      destinations.push_back(b);
  std::vector<StageCall> calls;
  for (size_t s = 0; s < outputs.size(); s++) {
    const auto &stage = k.cpu_stages[s];
    if (!(std::isfinite(stage.work) && stage.work >= 0))
      reject("CPU stage " + std::to_string(s) + " has work " + std::to_string(stage.work) +
             ", not a finite nonnegative estimate");
    // Each iteration writes at least one output of its own.
    if (!stage.iterations || stage.iterations > outputs[s])
      reject("CPU stage " + std::to_string(s) + " runs " + std::to_string(stage.iterations) +
             " iterations for its " + std::to_string(outputs[s]) + " outputs");
    const auto &buffers = stage.buffers;
    if (buffers.empty() || buffers.back() != destinations[s] ||
        std::adjacent_find(buffers.begin(), buffers.end(), std::greater_equal<size_t>()) !=
            buffers.end())
      reject("CPU stage " + std::to_string(s) + " must take ascending binding indices ending at "
             "the binding it writes, " + std::to_string(destinations[s]));
    calls.push_back(
        {stage_name(k.kernel_name, s), true, stage.iterations, stage.work, buffers});
  }
  std::vector<BufferRole> roles;
  for (const auto &b : k.bindings)
    roles.push_back(b.role);
  // An edited entry would never run, because the stage functions are called
  // directly. The entry also pins each stage's iterations and buffers to its
  // source.
  if (k.source.find(c_entry_source(k.kernel_name, roles, k.cpu_stages)) == std::string::npos)
    reject("C kernel '" + k.kernel_name +
           "' lists cpu_stages, so the JIT calls its stage functions and not its entry, "
           "but the source does not contain the generated entry; clear cpu_stages to run "
           "a custom entry");
  return calls;
}

// Stage functions a kernel's generated source defines. C source defines one
// per nonempty stage even when cpu_stages is cleared to run the entry whole.
static size_t source_stages(const GeneratedKernel &k) {
  return k.backend == genType::C ? cpu_stage_outputs(k.bindings).size() : 0;
}

// The symbols a kernel's source defines.
static void insert_symbols(const GeneratedKernel &k, std::unordered_set<std::string> &symbols) {
  symbols.insert(k.kernel_name);
  for (size_t s = 0; s < source_stages(k); s++)
    symbols.insert(stage_name(k.kernel_name, s));
}

// Exports entries[s] as a RangeEntry that calls calls[s] with the binding
// pointers.
static std::string entry_source(const GeneratedKernel &k, const std::vector<StageCall> &calls,
                                const std::vector<std::string> &entries) {
  // A parameter named like a callee would shadow it, and in a program module
  // the macro that renames a kernel's symbols would rename the parameter too.
  std::unordered_set<std::string> defined;
  insert_symbols(k, defined);
  auto local = [&](std::string name) {
    while (defined.count(name))
      name += '_';
    return name;
  };
  const auto args = local("args"), begin = local("begin"), end = local("end");
  std::ostringstream out;
  for (size_t s = 0; s < calls.size(); s++) {
    const auto &call = calls[s];
    std::string pointers, arguments;
    for (size_t i = 0; i < call.buffers.size(); i++) {
      pointers += std::string(i ? ", " : "") + "float *";
      arguments += std::string(i ? ", " : "") + args + "[" + std::to_string(call.buffers[i]) + "]";
    }
    out << "void " << call.callee << "(" << pointers << (call.ranged ? ", int, int" : "")
        << ");\n"
        << "#if defined(_WIN32)\n"
           "__declspec(dllexport)\n"
           "#elif defined(__GNUC__)\n"
           "__attribute__((visibility(\"default\")))\n"
           "#endif\n"
        << "void " << entries[s] << "(float **" << args << ", int " << begin << ", int " << end
        << ") {\n  " << call.callee << "(" << arguments;
    if (call.ranged)
      out << ", " << begin << ", " << end << ");\n";
    else
      out << ");\n  (void)" << begin << ";\n  (void)" << end << ";\n";
    out << "}\n";
  }
  return out.str();
}

static std::string unique_symbol(std::string name, std::unordered_set<std::string> &symbols) {
  while (!symbols.insert(name).second)
    name += '_';
  return name;
}

static void write_file(const fs::path &file, const std::string &text) {
  std::ofstream out(file, std::ios::binary);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.close();
  if (!out)
    fail("cannot write '" + file.string() + "'");
}

static fs::path module_file(const fs::path &dir) {
#if defined(_WIN32)
  return dir / "module.dll";
#elif defined(__APPLE__)
  return dir / "module.dylib";
#else
  return dir / "module.so";
#endif
}

struct SourceFile {
  std::string name; // in the work directory
  std::string text;
};
using ModuleSources = std::vector<SourceFile>;

static std::vector<fs::path> compiler_args(const ModuleSources &sources, const fs::path &dir) {
  // Generated code never reads errno. Without -fno-math-errno, GCC and clang
  // keep sqrtf a call that may set it, so its loops do not vectorize.
  std::vector<fs::path> args{"-std=c11", "-O2", "-fno-fast-math", "-ffp-contract=off",
                             "-fno-math-errno"};
#ifndef _WIN32
  args.emplace_back("-fPIC");
  for (const auto &[name, text] : sources)
    if (fs::path(name).extension() == ".s") {
      args.emplace_back("-Wa,--noexecstack"); // else dlopen may refuse it
      break;
    }
#endif
  args.emplace_back("-shared");
  for (const auto &[name, text] : sources)
    args.push_back(dir / name);
  args.insert(args.end(), {"-o", module_file(dir)});
#ifndef _WIN32
  args.emplace_back("-lm");
#endif
  return args;
}

fs::path default_jit_cache_directory() {
  const auto root = user_cache_directory();
  return root.empty() ? root : root / "jit";
}

// A universal compiler builds for the architecture of the process that runs it.
static constexpr std::string_view host_architecture =
#if defined(__x86_64__) || defined(_M_X64)
    "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    "arm64";
#elif defined(__i386__) || defined(_M_IX86)
    "x86";
#elif defined(__arm__) || defined(_M_ARM)
    "arm";
#else
    "unknown";
#endif

static std::optional<std::string> cache_key(const fs::path &compiler, const ModuleSources &sources) {
  // The key cannot see a file that #include, #embed, .include or .incbin pulls
  // in. Generated sources never name one, so any mention skips the cache.
  for (const auto &[name, text] : sources)
    for (const char *word : {"include", "incbin", "embed"})
      if (text.find(word) != std::string::npos)
        return std::nullopt;
  std::error_code ec;
  const auto file = fs::canonical(compiler, ec);
  const auto size = ec ? 0 : fs::file_size(file, ec);
  const auto modified = ec ? fs::file_time_type{} : fs::last_write_time(file, ec);
  if (ec)
    return std::nullopt;
  sha256::Sha256 digest;
  auto field = [&](const void *data, size_t bytes) {
    digest.update(std::to_string(bytes) + ":");
    digest.update(data, bytes);
  };
  auto text = [&](std::string_view s) { field(s.data(), s.size()); };
  auto path = [&](const fs::path &p) {
    field(p.native().data(), p.native().size() * sizeof(fs::path::value_type));
  };
  text("intellect-jit-1");
  text(INTELLECT_VERSION);
  text(host_architecture);
  // Links such as clang++ or ccache's gcc resolve to one file but compile differently.
  path(compiler);
  path(file);
  text(std::to_string(size));
  // libc++ counts file time in __int128, which std::to_string does not accept.
  text(std::to_string(static_cast<long long>(modified.time_since_epoch().count())));
  for (const auto &arg : compiler_args(sources, {}))
    path(arg);
  for (const auto &[name, source] : sources) {
    text(name);
    text(source);
  }
  return digest.hex();
}

static fs::path build_module(const fs::path &compiler, const ModuleSources &sources,
                             const fs::path &dir, const JitOptions &options,
                             const std::string &what) {
  for (const auto &[name, text] : sources)
    write_file(dir / name, text);
  const auto module = module_file(dir);
  const auto &cache = options.compile_cache_directory;
  const auto key = cache.empty() ? std::nullopt : cache_key(compiler, sources);
  if (key)
    if (const auto bytes = module_cache::load(cache, *key)) {
      write_file(module, *bytes);
      return module;
    }
  const auto log = dir / "compiler.log";
  const auto result =
      run_process(compiler, compiler_args(sources, dir), dir, log, options.compile_timeout);
  if (!result.success || !fs::is_regular_file(module)) {
    const auto diagnostics = read_log(log);
    fail("compiling " + what + " with '" + compiler.string() + "' " +
         (result.success ? "produced no module" : result.status) +
         (diagnostics.empty() ? "" : ":\n" + diagnostics));
  }
  if (key)
    module_cache::store(cache, *key, module);
  return module;
}

struct jit_detail::ProgramModule::Impl {
  WorkDir dir; // Remove artifacts only after unloading the shared module.
  NativeModule module;
  std::vector<std::vector<LoadedStage>> stages; // per program stage
  std::vector<std::uint64_t> capture_ids;
};

jit_detail::ProgramModule::ProgramModule(
    std::span<const GeneratedKernel *const> kernels, const JitOptions &options)
    : impl(std::make_unique<Impl>()) {
  if (source_capture::on_unsupported) source_capture::on_unsupported("Program execution");
  if (options.compile_timeout.count() <= 0)
    reject("compile_timeout must be positive");
  if (kernels.empty())
    return;
  std::unordered_set<std::string> symbols;
  std::vector<std::vector<StageCall>> calls;
  for (const auto *kernel : kernels) {
    if (!kernel || kernel->backend != genType::C || kernel->source.empty())
      reject("program stages require nonempty C source");
    insert_symbols(*kernel, symbols);
    calls.push_back(stage_calls(*kernel));
  }
  const auto compiler = compiler_path(options, genType::C);
  viz::run_detail("compilers", "C", compiler.string());
  auto root = options.work_root.empty() ? fs::current_path() / ".intellect-jit"
                                       : fs::absolute(options.work_root);
  root.make_preferred();
  impl->dir.create(root, options.keep_artifacts);
  std::string combined;
  std::vector<std::vector<std::string>> entries;
  for (size_t k = 0; k < kernels.size(); k++) {
    const auto &kernel = *kernels[k];
    const auto base = "intellect_program_" + std::to_string(k);
    // Rename every symbol the source defines, so each program stage's entries
    // bind its own code even when generated names repeat. Missing or
    // mismatched definitions must not bind another stage's code.
    std::vector<std::pair<std::string, std::string>> renames{
        {kernel.kernel_name, unique_symbol(base + "_kernel", symbols)}};
    for (size_t s = 0; s < source_stages(kernel); s++)
      renames.emplace_back(stage_name(kernel.kernel_name, s),
                           unique_symbol(stage_name(base, s), symbols));
    auto &stage_entries = entries.emplace_back();
    for (size_t s = 0; s < calls[k].size(); s++)
      stage_entries.push_back(unique_symbol(base + "_entry_" + std::to_string(s), symbols));
    for (const auto &[from, to] : renames)
      combined += "#define " + from + " " + to + "\n";
    combined += kernel.source + "\n" + entry_source(kernel, calls[k], stage_entries);
    for (const auto &[from, to] : renames)
      combined += "#undef " + from + "\n";
    combined += "\n";
  }
  impl->module.load(build_module(compiler, {{"program.c", combined}}, impl->dir.path, options,
                                 "the C program"));
  for (size_t k = 0; k < kernels.size(); k++) {
    auto &loaded = impl->stages.emplace_back();
    for (size_t s = 0; s < calls[k].size(); s++)
      loaded.push_back({impl->module.symbol(entries[k][s]), calls[k][s].iterations, calls[k][s].work});
  }
  for (const auto *kernel : kernels)
    impl->capture_ids.push_back(source_capture::compiled(*kernel));
}

jit_detail::ProgramModule::~ProgramModule() noexcept = default;

void jit_detail::ProgramModule::run(size_t stage, float **arguments) const {
  const auto &loaded = impl->stages.at(stage);
  const auto id = impl->capture_ids[stage];
  source_capture::Profile profile(source_capture::Kind::Stage, id, id);
  for (const auto &range : loaded)
    cpu_detail::run(range, arguments);
}

struct JitKernel::Impl {
  WorkDir dir;          // declared first: removed after the module unloads
  NativeModule module;
  GeneratedKernel kernel;
  std::vector<LoadedStage> stages;
  mutable source_capture::Token capture;
  using Replacement =
      std::variant<std::span<const float>, std::shared_ptr<const Tensor>>;
  std::vector<std::optional<Replacement>> replacements;
  // Kept across runs, which never overlap: scratch needs no initialization.
  // Scratch entries of arguments point into scratch; each run sets the rest.
  mutable std::vector<std::vector<float>> scratch;
  mutable std::vector<float *> arguments;

  const float *input_data(size_t i) const {
    const BufferBinding &b = kernel.bindings[i];
    const auto &r = replacements[i];
    if (!r)
      return tensor_storage(b, b.input, "retained input");
    if (auto *values = std::get_if<std::span<const float>>(&*r))
      return values->data();
    return tensor_storage(b, std::get<std::shared_ptr<const Tensor>>(*r),
                          "replacement input");
  }
};

JitKernel::JitKernel(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
JitKernel::~JitKernel() noexcept = default;
JitKernel::JitKernel(JitKernel &&) noexcept = default;
JitKernel &JitKernel::operator=(JitKernel &&) noexcept = default;

const JitKernel::Impl &JitKernel::checked() const {
  if (!impl)
    throw std::logic_error("jit: JitKernel was moved from");
  return *impl;
}

JitKernel JitKernel::compile(const std::shared_ptr<Tensor> &output,
                             const GenerateOptions &generate_options,
                             const JitOptions &options, std::source_location where) {
  source_capture::Site site(where);
  return compile(generate(output, generate_options), options);
}

JitKernel JitKernel::compile(GeneratedKernel kernel, const JitOptions &options,
                             std::source_location where) {
  source_capture::Site site(where);
  validate_kernel(kernel);
  const auto calls = stage_calls(kernel);
  if (options.compile_timeout.count() <= 0)
    reject("compile_timeout must be positive");
  fs::path compiler = jit_detail::compiler_path(options, kernel.backend);
  viz::run_detail("compilers",
                  kernel.backend == genType::C ? "C" : kernel.backend == genType::LLVM ? "LLVM" : "ASM",
                  compiler.string());
  fs::path root = options.work_root.empty()
                      ? fs::current_path() / ".intellect-jit"
                      : fs::absolute(options.work_root);
  root.make_preferred();

  auto impl = std::make_unique<Impl>();
  impl->dir.create(root, options.keep_artifacts);
  std::unordered_set<std::string> symbols;
  insert_symbols(kernel, symbols);
  std::vector<std::string> entries;
  for (size_t s = 0; s < calls.size(); s++)
    entries.push_back(unique_symbol("intellect_jit_entry_" + std::to_string(s), symbols));
  const char *extension = kernel.backend == genType::C      ? ".c"
                          : kernel.backend == genType::LLVM ? ".ll"
                                                            : ".s";
  impl->module.load(build_module(
      compiler,
      {{std::string("kernel") + extension, kernel.source},
       {"entry.c", entry_source(kernel, calls, entries)}},
      impl->dir.path, options,
      "the " + backend_name(kernel.backend) + " kernel '" + kernel.kernel_name + "'"));
  for (size_t s = 0; s < calls.size(); s++)
    impl->stages.push_back({impl->module.symbol(entries[s]), calls[s].iterations, calls[s].work});
  impl->replacements.resize(kernel.bindings.size());
  impl->scratch.resize(kernel.bindings.size());
  impl->arguments.resize(kernel.bindings.size());
  for (const auto &b : kernel.bindings)
    if (b.role == BufferRole::Scratch && b.numel) {
      auto &buffer = impl->scratch[b.argument_index];
      buffer.resize(b.numel);
      impl->arguments[b.argument_index] = buffer.data();
    }
  impl->capture.id = source_capture::compiled(kernel);
  impl->kernel = std::move(kernel);
  return JitKernel(std::move(impl));
}

const GeneratedKernel &JitKernel::generated() const { return checked().kernel; }

static const BufferBinding &input_binding(const GeneratedKernel &k,
                                          size_t argument_index) {
  if (argument_index >= k.bindings.size())
    reject("argument index " + std::to_string(argument_index) +
           " is out of range for " + std::to_string(k.bindings.size()) +
           " bindings");
  const BufferBinding &b = k.bindings[argument_index];
  if (b.role != BufferRole::Input)
    reject("argument " + std::to_string(argument_index) + " is the " +
           binding_name(b) + ", only inputs can be bound");
  return b;
}

void JitKernel::bind_input(size_t argument_index,
                           std::span<const float> values) {
  checked();
  const BufferBinding &b = input_binding(impl->kernel, argument_index);
  if (values.size() != b.numel)
    reject("replacement for " + binding_name(b) + " has " +
           std::to_string(values.size()) + " elements, expected " +
           std::to_string(b.numel));
  if (!values.data() && b.numel)
    reject("replacement for " + binding_name(b) + " has no storage");
  impl->replacements[argument_index] = values;
}

void JitKernel::bind_input(size_t argument_index,
                           std::shared_ptr<const Tensor> input) {
  checked();
  const BufferBinding &b = input_binding(impl->kernel, argument_index);
  tensor_storage(b, input, "replacement input");
  impl->replacements[argument_index] = std::move(input);
}

void JitKernel::reset_inputs() {
  checked();
  for (auto &r : impl->replacements)
    r.reset();
}

void JitKernel::run_into(std::span<float> output) const {
  const Impl &k = checked();
  if (source_capture::on_run && !k.capture.sampled) {
    source_capture::on_run(k.capture, this, [](const void *object, std::span<float> values) {
      static_cast<const JitKernel *>(object)->run_into(values);
    }, output);
    return;
  }
  source_capture::Profile profile(source_capture::Kind::Kernel, k.capture.id, k.capture.id);
  const auto &bindings = k.kernel.bindings;
  const BufferBinding &out = bindings.back();
  if (output.size() != out.numel)
    reject("output span has " + std::to_string(output.size()) +
           " elements, expected " + std::to_string(out.numel));
  if (!output.data() && out.numel)
    reject("output span has no storage");

  auto &args = k.arguments;
  for (size_t i = 0; i + 1 < bindings.size(); i++) {
    const BufferBinding &b = bindings[i];
    if (b.role != BufferRole::Input)
      continue;
    const float *data = k.input_data(i);
    if (overlaps(data, b.byte_size, output.data(), out.byte_size))
      reject("output span overlaps " + binding_name(b));
    args[i] = b.numel ? const_cast<float *>(data) : nullptr;
  }
  args.back() = out.numel ? output.data() : nullptr;
  for (const auto &stage : k.stages)
    cpu_detail::run(stage, args.data());
}

std::vector<float> JitKernel::run() const {
  std::vector<float> output(checked().kernel.bindings.back().numel);
  run_into(output);
  return output;
}
