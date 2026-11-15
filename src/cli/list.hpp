#ifndef INTELLECT_CLI_LIST_HPP
#define INTELLECT_CLI_LIST_HPP

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cli_list {
using Row = std::vector<std::string>;
void print_rows(std::string_view title, const Row &header, const std::vector<Row> &rows, std::string_view format);
}

int run_list_devices(std::string_view format, bool probe);
int run_list_trace(const std::filesystem::path &file, std::string_view format);

#endif
