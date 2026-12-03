#include "cli/bench_machine.hpp"
#include "support/private_directory.hpp"
#include "support/process.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace bench_machine {
namespace {
[[maybe_unused]] constexpr const char *posix_only = "bench --suite runs on Linux and macOS for now";

std::string trim(std::string text) {
  text.erase(0, text.find_first_not_of(" \t\r\n"));
  text.erase(text.find_last_not_of(" \t\r\n") + 1);
  return text;
}

std::optional<std::string> output_of(const std::vector<std::string> &argv,
                                     std::chrono::seconds timeout = std::chrono::seconds(30)) {
  if (!process::find_program(argv[0])) return std::nullopt;
  struct Scratch {
    fs::path path = make_private_directory(fs::temp_directory_path(), "intellect-bench-");
    ~Scratch() {
      std::error_code ignored;
      fs::remove_all(path, ignored);
    }
  } scratch;
  process::Request request{argv, process::Output::File, scratch.path / "output", nullptr, timeout};
  if (!process::Child(request).wait().success()) return std::nullopt;
  std::ifstream in(request.log, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

std::vector<std::string> lines_of(const std::string &text) {
  std::vector<std::string> lines;
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);)
    if (auto trimmed = trim(line); !trimmed.empty()) lines.push_back(std::move(trimmed));
  return lines;
}
}

std::string machine_name() {
#ifdef _WIN32
  throw std::runtime_error(posix_only);
#else
  char name[256] = {};
  if (gethostname(name, sizeof name - 1) != 0) throw std::system_error(errno, std::generic_category(), "gethostname");
  std::string safe = name;
  for (char &c : safe)
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '_' && c != '-') c = '-';
  return safe.empty() ? "unknown" : safe;
#endif
}

std::string cpu_name() {
#ifdef __APPLE__
  char name[256] = {};
  size_t size = sizeof name - 1;
  if (sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0) != 0) return {};
  return trim(name);
#endif
  std::ifstream in("/proc/cpuinfo");
  for (std::string line; std::getline(in, line);)
    if (line.starts_with("model name"))
      if (const auto colon = line.find(':'); colon != line.npos) return trim(line.substr(colon + 1));
  return {};
}

std::string gpu_name() {
  const auto output = output_of({"nvidia-smi", "--query-gpu=name", "--format=csv,noheader"});
  if (!output) return {};
  const auto lines = lines_of(*output);
  return lines.empty() ? std::string() : lines.front();
}

std::optional<std::string> git(const fs::path &dir, std::vector<std::string> args) {
  args.insert(args.begin(), {"git", "-C", dir.string()});
  return output_of(args, std::chrono::seconds(120));
}

std::optional<Commit> commit(const fs::path &checkout, const fs::path &suite) {
  const auto git = [&](std::vector<std::string> args) {
    args.insert(args.begin(), {"git", "-C", checkout.string()});
    return output_of(args);
  };
  const auto id = git({"rev-parse", "HEAD"});
  const auto subject = git({"log", "-1", "--format=%s"});
  const auto branch = git({"rev-parse", "--abbrev-ref", "HEAD"});
  const auto status = git({"status", "--porcelain", "--untracked-files=no"});
  const auto untracked = git({"ls-files", "--others", "--exclude-standard", "--", suite.string(), "src"});
  if (!id || !subject || !branch || !status || !untracked) return std::nullopt;
  Commit commit{trim(*id), trim(*subject), trim(*branch), {}};
  for (const auto &line : lines_of(*status))
    commit.uncommitted.push_back(line.size() > 3 ? trim(line.substr(2)) : line);
  for (auto &file : lines_of(*untracked)) commit.uncommitted.push_back(std::move(file));
  return commit;
}

std::vector<std::string> busy(bool gpu) {
#ifdef _WIN32
  (void)gpu;
  throw std::runtime_error(posix_only);
#else
  static const std::set<std::string> names{"cmake", "ninja", "make",   "ctest", "cc1", "cc1plus",
                                           "clang", "clang++", "ld", "nvcc",  "ptxas"};
  const auto listing = output_of({"ps", "-A", "-o", "pid=,ppid=,comm="});
  if (!listing) throw std::runtime_error("cannot list processes with ps");
  struct Process {
    long parent;
    std::string name;
  };
  std::map<long, Process> processes;
  for (const auto &line : lines_of(*listing)) {
    std::istringstream fields(line);
    long pid = 0, parent = 0;
    std::string name;
    if (!(fields >> pid >> parent)) continue;
    std::getline(fields, name);
    // macOS prints the executable's path.
    processes[pid] = {parent, fs::path(trim(name)).filename().string()};
  }
  std::set<long> ours;
  for (long pid = getpid(); pid > 0 && ours.insert(pid).second;) {
    const auto found = processes.find(pid);
    if (found == processes.end()) break;
    pid = found->second.parent;
  }
  std::vector<std::string> found;
  for (const auto &[pid, process] : processes)
    if (!ours.count(pid) && (names.count(process.name) || process.name.starts_with("intellect_")))
      found.push_back(process.name + " (pid " + std::to_string(pid) + ")");
  if (gpu)
    if (const auto apps = output_of({"nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"}))
      for (const auto &line : lines_of(*apps)) {
        const auto comma = line.find(',');
        const long pid = std::atol(line.substr(0, comma).c_str());
        if (comma == line.npos || ours.count(pid)) continue;
        found.push_back(fs::path(trim(line.substr(comma + 1))).filename().string() + " (pid " + std::to_string(pid) +
                        ", on the GPU)");
      }
  return found;
#endif
}

Locks::~Locks() {
#ifndef _WIN32
  for (int fd : opened) close(fd);
#endif
}

bool Locks::try_take(const fs::path &path) {
#ifdef _WIN32
  (void)path;
  throw std::runtime_error(posix_only);
#else
  struct stat file {};
  if (stat(path.c_str(), &file) == 0) {
    const long limit = std::min(sysconf(_SC_OPEN_MAX), 4096L);
    for (int fd = 0; fd < limit; ++fd) {
      struct stat open {};
      if (fstat(fd, &open) == 0 && open.st_dev == file.st_dev && open.st_ino == file.st_ino) {
        if (flock(fd, LOCK_EX | LOCK_NB) == 0) return true;
        if (errno == EWOULDBLOCK) return false;
        throw std::system_error(errno, std::generic_category(), "cannot lock " + path.string());
      }
    }
  }
  const int fd = open(path.c_str(), O_RDONLY | O_CREAT | O_CLOEXEC, 0666);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), "cannot open " + path.string());
  if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
    opened.push_back(fd);
    return true;
  }
  const int error = errno;
  close(fd);
  if (error == EWOULDBLOCK) return false;
  throw std::system_error(error, std::generic_category(), "cannot lock " + path.string());
#endif
}
}
