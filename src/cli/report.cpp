#include "cli/report.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iterator>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace cli_report {
namespace {
using Row = std::vector<std::string>;

std::vector<Row> read_rows(std::string_view csv, std::string_view header) {
  std::istringstream input{std::string(csv)};
  std::string line;
  std::getline(input, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != header) throw std::invalid_argument("unexpected kernel report header");
  const auto columns = static_cast<size_t>(std::count(header.begin(), header.end(), ',')) + 1;
  std::vector<Row> rows;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    Row row(1);
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
      if (line[i] == '"') {
        if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
          row.back() += '"';
          ++i;
        } else {
          quoted = !quoted;
        }
      } else if (line[i] == ',' && !quoted) {
        row.emplace_back();
      } else {
        row.back() += line[i];
      }
    }
    if (quoted || row.size() != columns)
      throw std::invalid_argument("invalid kernel report row");
    rows.push_back(std::move(row));
  }
  return rows;
}

std::string backend_label(std::string_view backend) {
  if (backend == "c") return "CPU (C)";
  if (backend == "llvm") return "CPU (LLVM)";
  if (backend == "asm") return "CPU (ASM)";
  if (backend == "cuda") return "CUDA";
  return std::string(backend);
}

std::string shapes(std::string_view value) {
  if (value.empty()) return "none";
  std::string result;
  while (!value.empty()) {
    const auto end = value.find(';');
    const auto shape = value.substr(0, end);
    if (!result.empty()) result += "; ";
    result += shape == "[]" ? "scalar" : shape;
    if (end == std::string_view::npos) break;
    value.remove_prefix(end + 1);
  }
  return result;
}

// A nonnegative finite duration; empty means no successful calls.
double duration(const std::string &text) {
  double value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      !std::isfinite(value) || value < 0)
    throw std::invalid_argument("invalid kernel report timing");
  return value;
}

std::string milliseconds(const std::string &text) {
  if (text.empty()) return "-";
  const double value = duration(text);
  if (value > 0 && value < 0.0001) return "<0.0001";
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(4) << value;
  return out.str();
}

void write_table(std::ostream &out, const Row &header, const std::vector<Row> &rows,
                 size_t numeric_start) {
  std::vector<size_t> widths;
  for (const auto &cell : header) widths.push_back(cell.size());
  for (const auto &row : rows)
    for (size_t i = 0; i < row.size(); ++i) widths[i] = std::max(widths[i], row[i].size());
  auto write = [&](const Row &row) {
    for (size_t i = 0; i < row.size(); ++i) {
      if (i) out << "  ";
      const bool numeric = i == 0 || i >= numeric_start;
      const auto padding = widths[i] - row[i].size();
      if (numeric) out << std::string(padding, ' ');
      out << row[i];
      if (!numeric && i + 1 < row.size()) out << std::string(padding, ' ');
    }
    out << '\n';
  };
  write(header);
  Row divider;
  for (const auto width : widths) divider.emplace_back(width, '-');
  write(divider);
  for (const auto &row : rows) write(row);
}
}

bool table_output(std::string_view format) {
  if (format == "table") return true;
  if (format == "csv") return false;
  if (format != "auto")
    throw std::invalid_argument("--format must be auto, table, or csv");
#ifdef _WIN32
  return _isatty(_fileno(stdout)) != 0;
#else
  return isatty(fileno(stdout)) != 0;
#endif
}
std::string table(std::string_view command, std::string_view csv, int warmups) {
  const std::string_view header = command == "inspect" ?
      "kernel_id,kernel,backend,inputs,output,source" : command == "profile" ?
      "kind,kernel_id,kernel,backend,calls,failures,total_ms,mean_ms,min_ms,max_ms,source" :
      command == "bench" ?
      "kernel_id,kernel,backend,samples,output_elements,median_ms,min_ms,max_ms,source" : "";
  if (header.empty()) throw std::invalid_argument("unknown kernel report command");
  if (csv.empty()) return {};
  const auto rows = read_rows(csv, header);
  std::ostringstream out;
  out.imbue(std::locale::classic());
  // Source is the third display column. Built-in graphs have no source, so
  // their reports drop it.
  const bool sourced = std::any_of(rows.begin(), rows.end(),
                                   [](const Row &row) { return !row.back().empty(); });
  auto write = [&](Row head, std::vector<Row> display, size_t numeric_start) {
    if (!sourced) {
      head.erase(head.begin() + 2);
      for (auto &row : display) row.erase(row.begin() + 2);
      --numeric_start;
    }
    write_table(out, head, display, numeric_start);
  };
  if (command == "inspect") {
    out << "Kernel inspection\nKernels: " << rows.size() << "\n\n";
    std::vector<Row> display;
    for (const auto &row : rows)
      display.push_back({row[0], row[1], row[5], backend_label(row[2]), shapes(row[3]),
                         shapes(row[4])});
    write({"ID", "Kernel", "Source", "Backend", "Inputs", "Output"}, display, 6);
    out << "\nShapes are float32. A scalar is one value.\n"
           "Use --kernel ID with emit or bench to select a kernel.\n";
  } else if (command == "bench") {
    out << "Kernel benchmark\nWarmups: " << warmups << "\n\n";
    std::vector<Row> display;
    for (const auto &row : rows)
      display.push_back({row[0], row[1], row[8], backend_label(row[2]), row[3], row[4],
                         milliseconds(row[5]), milliseconds(row[6]), milliseconds(row[7])});
    write({"ID", "Kernel", "Source", "Backend", "Samples", "Output values", "Median (ms)",
           "Min (ms)", "Max (ms)"}, display, 4);
    out << "\nRepeated calls after warmup. Compilation and output checks excluded.\n"
           "Times include synchronous CUDA transfers.\n";
  } else {
    out << "Execution profile\n";
    constexpr std::string_view kinds[]{"kernel", "stage", "program", "resident", "function", "step"};
    constexpr std::string_view titles[]{"Kernels", "Native stages", "Programs", "Resident steps",
                                        "Functions", "Training steps"};
    for (const auto &row : rows)
      if (std::find(std::begin(kinds), std::end(kinds), row[0]) == std::end(kinds))
        throw std::invalid_argument("unknown kernel report row kind");
    bool nested = false;
    for (size_t kind = 0; kind < std::size(kinds); ++kind) {
      std::vector<std::pair<double, Row>> ranked;
      for (const auto &row : rows)
        if (row[0] == kinds[kind]) {
          // Rows with only failures have no total; they sort last.
          ranked.push_back({row[6].empty() ? -1 : duration(row[6]),
                            {row[1], row[2], row[10], backend_label(row[3]), row[4], row[5],
                             milliseconds(row[6]), milliseconds(row[7])}});
        }
      if (ranked.empty()) continue;
      std::stable_sort(ranked.begin(), ranked.end(),
                       [](const auto &a, const auto &b) { return a.first > b.first; });
      std::vector<Row> display;
      for (auto &entry : ranked) display.push_back(std::move(entry.second));
      nested |= kind != 0;
      out << '\n' << titles[kind] << '\n';
      write({"ID", "Kernel", "Source", "Backend", "Calls", "Failed", "Total (ms)", "Mean (ms)"},
            display, 4);
    }
    out << "\nActual calls; no repeats. Initial compilation excluded. Slowest first.\n"
           "Includes first-call setup and transfers; bench measures warmed calls.\n";
    if (std::any_of(rows.begin(), rows.end(), [](const Row &row) { return row[5] != "0"; }))
      out << "Failed calls have no timings.\n";
    if (nested)
      out << "Sections overlap. Do not sum their times.\n";
  }
  return out.str();
}
}
