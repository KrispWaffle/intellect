#ifndef INTELLECT_CLI_PROCESS_HPP
#define INTELLECT_CLI_PROCESS_HPP

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

// Child processes and environments for the CLI. Strings are UTF-8.
namespace cli_process {
struct NameLess {
  bool operator()(const std::string &a, const std::string &b) const; // case-insensitive on Windows
};
using Environment = std::map<std::string, std::string, NameLess>;

Environment current_environment();
// Changes this process's environment, which later children inherit. On
// Windows, an empty value removes the variable.
void set_environment(const std::string &name, const std::optional<std::string> &value);

enum class Output {
  Inherit,  // the child's stdout and stderr are ours
  ToStderr, // the child's stdout goes to our stderr
  File,     // stdout and stderr go to a log file; stdin is empty
};

struct Result {
  int status = 0;           // exit code, or 128 + signal number on POSIX
  bool interrupted = false; // the user pressed Ctrl+C or sent SIGINT/SIGTERM meanwhile
};

// Runs args[0] (an absolute path or a name searched on PATH) and waits.
// Ctrl+C reaches the child; the CLI keeps waiting so it can clean up and
// report the child's status. On Windows, File output children (compilers)
// also stop if the CLI is killed. `raw_arguments` passes args[1...] to a
// Windows command line unquoted, for cmd.exe's own quoting rules.
Result run(const std::vector<std::string> &args, Output output, const Environment *environment = nullptr,
           const std::filesystem::path &log = {}, bool raw_arguments = false);

std::filesystem::path find_program(const std::string &name); // empty when not on PATH
std::filesystem::path current_executable();
bool stdout_is_terminal();
std::string quote_command(const std::vector<std::string> &args); // for --verbose output
} // namespace cli_process

#endif
