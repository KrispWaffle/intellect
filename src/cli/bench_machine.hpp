#ifndef INTELLECT_CLI_BENCH_MACHINE_HPP
#define INTELLECT_CLI_BENCH_MACHINE_HPP

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace bench_machine {
std::string machine_name();
std::string cpu_name();
std::string gpu_name();

std::optional<std::string> git(const std::filesystem::path &dir, std::vector<std::string> args);

struct Commit {
  std::string id, subject, branch;
  std::vector<std::string> uncommitted;
};
// uncommitted lists changed tracked files and the untracked files a suite run
// builds: those under suite and the checkout's src/.
std::optional<Commit> commit(const std::filesystem::path &checkout, const std::filesystem::path &suite);

std::vector<std::string> busy(bool gpu);

class Locks {
public:
  Locks() = default;
  Locks(const Locks &) = delete;
  Locks &operator=(const Locks &) = delete;
  ~Locks();
  // False when another process holds path. A descriptor this process
  // inherited on the same file, as from `flock FILE intellect ...`, is locked
  // in place: flock on an open file description that already holds the lock
  // succeeds, where a second open of the file would conflict with it.
  bool try_take(const std::filesystem::path &path);

private:
  std::vector<int> opened;
};
}

#endif
