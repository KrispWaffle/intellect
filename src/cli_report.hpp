#ifndef INTELLECT_CLI_REPORT_HPP
#define INTELLECT_CLI_REPORT_HPP

#include <string>
#include <string_view>

namespace cli_report {
bool table_output(std::string_view format);
std::string table(std::string_view command, std::string_view csv, int warmups = 3);
}

#endif
