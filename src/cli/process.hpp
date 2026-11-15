#ifndef INTELLECT_CLI_PROCESS_HPP
#define INTELLECT_CLI_PROCESS_HPP

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cli_process {
struct NameLess {
  bool operator()(const std::string &a, const std::string &b) const; // case-insensitive on Windows
};
using Environment = std::map<std::string, std::string, NameLess>;

Environment current_environment();
void set_environment(const std::string &name, const std::optional<std::string> &value);

enum class Output {
  Inherit,
  ToStderr,
  File,
};

struct Result {
  int status = 0;
  bool interrupted = false;
};

Result run(const std::vector<std::string> &args, Output output, const Environment *environment = nullptr,
           const std::filesystem::path &log = {}, bool raw_arguments = false);

std::filesystem::path find_program(const std::string &name);
std::filesystem::path current_executable();
bool stdout_is_terminal();
size_t terminal_columns(); // 0 when stdout is not a terminal
std::string quote_command(const std::vector<std::string> &args);
}

#endif
