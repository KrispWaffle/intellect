#ifndef INTELLECT_CLI_LIST_HPP
#define INTELLECT_CLI_LIST_HPP

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cli_list {
using Row = std::vector<std::string>;
void print_rows(std::string_view title, const Row &header, const std::vector<Row> &rows, std::string_view format);
// The width a terminal view wraps to: COLUMNS, else the terminal's, else 100; within 40 to 100.
size_t table_width();
std::vector<std::string> wrap(const std::string &text, size_t width);
std::string readable_size(double bytes);
}

int run_list_devices(std::string_view format, bool probe);
int run_list_trace(const std::filesystem::path &file, std::string_view format);

#endif
