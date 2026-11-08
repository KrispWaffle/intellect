#ifndef INTELLECT_SOURCE_RUNNER_HPP
#define INTELLECT_SOURCE_RUNNER_HPP

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Compiles one C++ file with the toolchain recorded in intellect.toml, caches
// the executable, and runs it.
namespace source_runner {
// Invalid command-line use; the CLI exits with status 2.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Settings {
  std::filesystem::path config; // empty: found next to the executable
  std::filesystem::path cache;  // empty: the user's cache directory
  bool verbose = false;
};

std::filesystem::path config_path(const Settings &settings);
std::filesystem::path cache_path(const Settings &settings);

// `command` is run, emit, bench, inspect, profile, or export. `program_options` are the
// CLI options as given, for main() programs; `kernel_args` are the translated
// options for intellect_kernel() files. `tail` follows the source file.
int run(const Settings &settings, std::string_view command, const std::filesystem::path &source,
        const std::vector<std::string> &program_options, const std::vector<std::string> &kernel_args,
        const std::vector<std::string> &tail);
// Runs a main() program with INTELLECT_EXPORT_DIR naming a fresh folder,
// then moves what the program wrote there into `output`.
int export_program(const Settings &settings, const std::filesystem::path &source,
                   const std::filesystem::path &output, const std::vector<std::string> &tail);
int doctor(const Settings &settings);
int list_cache(const Settings &settings, std::string_view format);
int clean_cache(const Settings &settings);
} // namespace source_runner

#endif
