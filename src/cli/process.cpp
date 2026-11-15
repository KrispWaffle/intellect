#include "cli/process.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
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
#include <csignal>
#include <sys/ioctl.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#endif

namespace fs = std::filesystem;

namespace cli_process {
namespace {
std::atomic<bool> interrupted{false};

#ifdef _WIN32
std::mutex active_lock;
const process::Child *active = nullptr;

BOOL WINAPI on_control(DWORD event) {
  if (event != CTRL_C_EVENT && event != CTRL_BREAK_EVENT) return FALSE;
  interrupted = true;
  std::lock_guard lock(active_lock);
  if (active) active->terminate();
  return TRUE; // the child receives its own event
}
#else
std::atomic<const process::Child *> active{nullptr};
static_assert(std::atomic<const process::Child *>::is_always_lock_free);

void on_signal(int signal) {
  interrupted = true;
  // The terminal delivers SIGINT and SIGQUIT to the whole foreground group.
  if (signal == SIGTERM || signal == SIGHUP)
    if (const auto *child = active.load()) child->signal(signal);
}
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
  interrupted = false;
#ifdef _WIN32
  SetConsoleCtrlHandler(on_control, TRUE);
  struct ControlGuard {
    ~ControlGuard() { SetConsoleCtrlHandler(on_control, FALSE); }
  } control_guard;
  process::Child child(request);
  struct Active {
    explicit Active(const process::Child *child) {
      std::lock_guard lock(active_lock);
      active = child;
    }
    ~Active() {
      std::lock_guard lock(active_lock);
      active = nullptr;
    }
  } publish{&child};
#else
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
      for (int i = 0; i < 4; ++i)
        if (installed[i]) sigaction(caught[i], &old[i], nullptr);
    }
  } signal_guard;
  // An ignored SIGCHLD survives exec from our parent and would discard the
  // child's exit status. The CLI owns its signals, so take the default back.
  signal(SIGCHLD, SIG_DFL);
  process::Child child(request);
  active = &child;
  struct Active {
    ~Active() { active = nullptr; }
  } publish;
#endif
  return {child.wait().status(), interrupted.load()};
}
}
