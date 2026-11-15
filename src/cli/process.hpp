#ifndef INTELLECT_CLI_PROCESS_HPP
#define INTELLECT_CLI_PROCESS_HPP

#include "support/process.hpp"
#include <filesystem>

namespace cli_process {
struct Result {
  int status = 0;
  bool interrupted = false; // Ctrl+C, SIGTERM or SIGHUP arrived while waiting
};

// Runs a child and waits for it. While it waits, Ctrl+C reaches the child as
// it would from a shell, and SIGTERM and SIGHUP are passed on to it; on
// Windows, Ctrl+C ends an Output::File child's job at once, so a batch file
// does not ask whether to stop.
Result run(const process::Request &);

std::filesystem::path current_executable();
bool stdout_is_terminal();
size_t terminal_columns(); // 0 when stdout is not a terminal
}

#endif
