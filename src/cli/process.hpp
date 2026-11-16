#ifndef INTELLECT_CLI_PROCESS_HPP
#define INTELLECT_CLI_PROCESS_HPP

#include "support/process.hpp"
#include <filesystem>

namespace cli_process {
// A signal arrived inside a SignalScope. main reports it and exits with
// 128 + signal, as a shell reports a process the signal ended.
struct Interrupted {
  int signal;
};

// While one exists, SIGINT, SIGQUIT, SIGTERM and SIGHUP (Ctrl+C and
// Ctrl+Break on Windows) do not end the CLI, so it can remove its work. They
// reach the child that run() waits for as they would from a shell. After one
// arrives, run() throws Interrupted instead of starting a child. Scopes nest.
class SignalScope {
public:
  SignalScope();
  ~SignalScope();
  SignalScope(const SignalScope &) = delete;
  SignalScope &operator=(const SignalScope &) = delete;
};

struct Result {
  int status = 0;
  int signal = 0; // one that arrived before the child ended
};

// Runs a child inside a SignalScope and waits for it.
Result run(const process::Request &);

std::filesystem::path current_executable();
bool stdout_is_terminal();
size_t terminal_columns(); // 0 when stdout is not a terminal
}

#endif
