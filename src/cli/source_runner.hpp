#ifndef INTELLECT_SOURCE_RUNNER_HPP
#define INTELLECT_SOURCE_RUNNER_HPP

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace source_runner {
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Settings {
  std::filesystem::path config;
  std::filesystem::path cache;
  bool verbose = false;
};

std::filesystem::path config_path(const Settings &settings);
std::filesystem::path cache_path(const Settings &settings);

int run(const Settings &settings, std::string_view command, const std::filesystem::path &source,
        const std::vector<std::string> &program_options, const std::vector<std::string> &kernel_args,
        const std::vector<std::string> &tail);
int export_program(const Settings &settings, const std::filesystem::path &source,
                   const std::filesystem::path &output, const std::vector<std::string> &tail);
int doctor(const Settings &settings);
int list_cache(const Settings &settings, std::string_view format);
int clean_cache(const Settings &settings);
}

#endif
