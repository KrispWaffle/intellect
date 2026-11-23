// A compiler stand-in that needs more memory than one process holds. It starts
// a copy of itself as its child; each touches 192 MiB, and once both hold it
// the first waits two seconds, ends the child and exits 0 without writing a
// module. Only the two together exceed a 256 MiB limit. When the files among
// its arguments define a stage function (`void <name>_stage_<k>(`, renamed by
// any #define) or a program's entry, into which clang inlines a stage, it
// answers SIGABRT as clang does: it prints `Running pass "..." on function
// "<the last one>"` and exits 1.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <string>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <csignal>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif

namespace fs = std::filesystem;

namespace {
char report[512];

#ifndef _WIN32
extern "C" void on_abort(int) {
  const auto written = write(STDERR_FILENO, report, std::strlen(report));
  static_cast<void>(written);
  _exit(1);
}
#endif

std::string last_stage(int argc, char **argv) {
  const std::regex define(R"(^#define (\w+) (\w+))"), undef(R"(^#undef (\w+))"),
      stage(R"(^void (\w+_stage_\d+|intellect_program_\d+_entry_\d+)\()");
  std::string last;
  for (int i = 1; i < argc; ++i) {
    std::ifstream in(argv[i]);
    std::map<std::string, std::string> renamed;
    std::smatch match;
    for (std::string line; std::getline(in, line);) {
      if (std::regex_search(line, match, define)) {
        renamed[match[1]] = match[2];
      } else if (std::regex_search(line, match, undef)) {
        renamed.erase(match[1]);
      } else if (std::regex_search(line, match, stage)) {
        const auto found = renamed.find(match[1]);
        last = found == renamed.end() ? std::string(match[1]) : found->second;
      }
    }
  }
  return last;
}

std::unique_ptr<char[]> hold() {
  constexpr size_t bytes = size_t{192} << 20;
  std::unique_ptr<char[]> block(new char[bytes]);
  volatile char *pages = block.get();
  for (size_t at = 0; at < bytes; at += 4096) pages[at] = 1;
  return block;
}
}

int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--child") {
    const auto block = hold();
    std::ofstream(argv[2]).close();
    std::this_thread::sleep_for(std::chrono::seconds(30));
    return 0;
  }
#ifndef _WIN32
  if (const auto stage = last_stage(argc, argv); !stage.empty()) {
    std::snprintf(report, sizeof report, "4.\tRunning pass \"loop-unroll<O2>\" on function \"%s\"\n",
                  stage.c_str());
    std::signal(SIGABRT, on_abort);
  }
  const auto pid = static_cast<long>(getpid());
#else
  const auto pid = static_cast<long>(_getpid());
#endif
  const auto block = hold();
  const auto ready = fs::temp_directory_path() / ("intellect-hog-" + std::to_string(pid));
  fs::remove(ready);
#ifdef _WIN32
  // cmd /c strips the outer quotes and keeps the inner ones. The job we run
  // in counts the child and ends it.
  const auto child = "\"start \"\" /b \"" + std::string(argv[0]) + "\" --child \"" + ready.string() + "\"\"";
  if (std::system(child.c_str()) != 0) return 1;
#else
  // A direct child: a memory limit counts descendants, and a shell that
  // backgrounds the child orphans it when it exits.
  std::string flag = "--child", path = ready.string();
  char *child_argv[]{argv[0], flag.data(), path.data(), nullptr};
  pid_t child = 0;
  if (posix_spawn(&child, argv[0], nullptr, nullptr, child_argv, environ) != 0) return 1;
#endif
  const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!fs::exists(ready) && std::chrono::steady_clock::now() < give_up)
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  std::this_thread::sleep_for(std::chrono::seconds(2));
  fs::remove(ready);
#ifndef _WIN32
  kill(child, SIGKILL);
  waitpid(child, nullptr, 0);
#endif
  return 0;
}
