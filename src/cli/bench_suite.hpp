#ifndef INTELLECT_CLI_BENCH_SUITE_HPP
#define INTELLECT_CLI_BENCH_SUITE_HPP

#include "cli/source_runner.hpp"
#include <filesystem>
#include <string_view>

namespace bench_suite {
int run(const source_runner::Settings &settings, const std::filesystem::path &suite, std::string_view device);
int rewrite_page();
}

#endif
