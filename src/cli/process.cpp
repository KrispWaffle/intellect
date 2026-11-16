#include "cli/process.hpp"
#include <atomic>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <iterator>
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
#include <sys/ioctl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace fs = std::filesystem;

namespace cli_process {
namespace {
std::atomic<int> received{0};
int scopes = 0;

#ifdef _WIN32
std::mutex active_lock;
const process::Child *active = nullptr;

BOOL WINAPI on_control(DWORD event) {
  if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
  std::lock_guard lock(active_lock);
  received = SIGINT;
  // Ending the job at once keeps cmd.exe from asking "Terminate batch job (Y/N)?".
  if (active) active->terminate();
  return TRUE; // the child receives its own event
}
#else
std::atomic<const process::Child *> active{nullptr};
static_assert(std::atomic<const process::Child *>::is_always_lock_free);
static_assert(std::atomic<int>::is_always_lock_free);

constexpr int caught[]{SIGINT, SIGQUIT, SIGTERM, SIGHUP};
struct sigaction previous[std::size(caught)];
bool installed[std::size(caught)];

void on_signal(int signal) {
  received = signal;
  // The terminal delivers SIGINT and SIGQUIT to the whole foreground group.
  if (signal == SIGTERM || signal == SIGHUP)
    if (const auto *child = active.load()) child->signal(signal);
}
#endif
}

SignalScope::SignalScope() {
  if (scopes++) return;
  received = 0;
#ifdef _WIN32
  SetConsoleCtrlHandler(on_control, TRUE);
#else
  // Catch these, except where our parent ignores them. A child then starts
  // with the dispositions it would have had if run directly: exec resets
  // handlers to the default, and ignored signals stay ignored.
  struct sigaction handler{};
  handler.sa_handler = on_signal;
  handler.sa_flags = SA_RESTART;
  sigemptyset(&handler.sa_mask);
  for (size_t i = 0; i < std::size(caught); ++i) {
    sigaction(caught[i], nullptr, &previous[i]);
    installed[i] = previous[i].sa_handler != SIG_IGN && sigaction(caught[i], &handler, nullptr) == 0;
  }
  // An ignored SIGCHLD survives exec from our parent and makes waitpid lose
  // the child's exit status.
  signal(SIGCHLD, SIG_DFL);
#endif
}

SignalScope::~SignalScope() {
  if (--scopes) return;
#ifdef _WIN32
  SetConsoleCtrlHandler(on_control, FALSE);
#else
  for (size_t i = 0; i < std::size(caught); ++i)
    if (installed[i]) sigaction(caught[i], &previous[i], nullptr);
#endif
}

fs::path current_executable() {
#ifdef _WIN32
  std::wstring buffer(MAX_PATH, L'\0');
  for (;;) {
    const DWORD size = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (size == 0)
      throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                              "cannot find the intellect executable");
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

Result run(const process::Request &request) {
  SignalScope scope;
#ifdef _WIN32
  // The handler takes the lock, so Ctrl+C either comes before the check or
  // finds the child published.
  std::unique_lock lock(active_lock);
  if (const int signal = received.load()) throw Interrupted{signal};
  process::Child child(request);
  active = &child;
  lock.unlock();
  struct Active {
    ~Active() {
      std::lock_guard lock(active_lock);
      active = nullptr;
    }
  } publish;
#else
  if (const int signal = received.load()) throw Interrupted{signal};
  process::Child child(request);
  active = &child;
  struct Active {
    ~Active() { active = nullptr; }
  } publish;
  // A signal that came while the child was starting may have missed it.
  if (const int signal = received.load()) child.signal(signal);
#endif
  return {child.wait().status(), received.load()};
}
}
