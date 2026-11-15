#include "cli/list.hpp"
#include "support/json.hpp"
#include "cli/process.hpp"
#include "cli/report.hpp"
#include "runtime/execution.hpp"
#include "runtime/jit_internal.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if INTELLECT_ENABLE_CUDA
#include "backends/cuda/jit.hpp"
#include <cuda.h>
#include <nvrtc.h>
#endif

namespace {
using Row = cli_list::Row;
using cli_list::print_rows;

void probe_device(Row &row, genType backend, [[maybe_unused]] int ordinal = 0) {
  try {
    const auto expression = tensor({3}, {1.f, 2.f, 3.f}) * tensor(2.f) + tensor(1.f);
    std::array<float, 3> output;
    output.fill(std::numeric_limits<float>::quiet_NaN());
    if (backend == genType::WGSL) {
      auto kernel = Kernel::compile(expression, Device::webgpu(ordinal));
      kernel.run_into(output);
    } else
#if INTELLECT_ENABLE_CUDA
    if (backend == genType::CUDA) {
      CudaJitOptions options;
      options.device = ordinal;
      auto kernel = CudaJitKernel::compile(expression, {genType::CUDA}, options);
      kernel.run_into(output);
    } else
#endif
    {
      JitOptions options;
      options.work_root = std::filesystem::temp_directory_path();
      options.compile_cache_directory.clear();
      auto kernel = JitKernel::compile(expression, {backend}, options);
      kernel.run_into(output);
    }
    if (output != std::array{3.f, 5.f, 7.f})
      throw std::runtime_error("probe output mismatch (expected 3, 5, 7)");
    row[4] = "probe passed";
    row[5] += "; compile, execution, and output verified";
  } catch (const std::exception &error) {
    row[4] = "probe failed";
    row[5] += "; " + std::string(error.what());
  }
}

// The table's title says what a listing without --probe leaves unverified, and the
// table leaves a loader's own error to `doctor`; CSV rows carry both.
std::vector<Row> devices(bool probe, bool table) {
  const std::string unprobed = probe || table ? "" : "; execution not probed";
  std::vector<Row> rows;
  for (const auto &[backend, name] : {
         std::pair{genType::C, "c"}, {genType::LLVM, "llvm"}, {genType::ASM, "asm"}}) {
    try {
#if !(defined(__x86_64__) || defined(_M_X64)) || defined(__APPLE__)
      if (backend == genType::ASM) {
        rows.push_back({"cpu", name, "Host CPU", "", "unavailable", "native assembly execution requires x86-64 Windows or ELF"});
        continue;
      }
#endif
      rows.push_back({"cpu", name, "Host CPU", "", "compiler found",
                      jit_detail::compiler_path({}, backend).string() + unprobed});
      if (probe) probe_device(rows.back(), backend);
    } catch (const std::runtime_error &error) {
      rows.push_back({"cpu", name, "Host CPU", "", "unavailable", error.what()});
    }
  }
#if INTELLECT_ENABLE_CUDA
  auto check = [](CUresult result, const char *operation) {
    if (result == CUDA_SUCCESS) return;
    const char *reason = nullptr;
    cuGetErrorString(result, &reason);
    throw std::runtime_error(std::string(operation) + ": " + (reason ? reason : "CUDA driver error"));
  };
  try {
    check(cuInit(0), "cuInit");
    int count = 0, driver = 0, nvrtc_major = 0, nvrtc_minor = 0;
    check(cuDeviceGetCount(&count), "cuDeviceGetCount");
    check(cuDriverGetVersion(&driver), "cuDriverGetVersion");
    const auto rtc = nvrtcVersion(&nvrtc_major, &nvrtc_minor);
    if (rtc != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(rtc));
    if (!count) rows.push_back({"cuda", "cuda", "", "", "unavailable", "no CUDA devices"});
    for (int index = 0; index < count; ++index) {
      CUdevice device;
      char name[256]{};
      size_t bytes = 0;
      int major = 0, minor = 0;
      check(cuDeviceGet(&device, index), "cuDeviceGet");
      check(cuDeviceGetName(name, sizeof name, device), "cuDeviceGetName");
      check(cuDeviceTotalMem(&bytes, device), "cuDeviceTotalMem");
      check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
      check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
      rows.push_back({"cuda:" + std::to_string(index), "cuda", name, std::to_string(bytes), "device found",
                      "compute " + std::to_string(major) + "." + std::to_string(minor) +
                      "; driver " + std::to_string(driver) + "; NVRTC " + std::to_string(nvrtc_major) +
                      "." + std::to_string(nvrtc_minor) + unprobed});
      if (probe) probe_device(rows.back(), genType::CUDA, index);
    }
  } catch (const std::runtime_error &error) {
    rows.push_back({"cuda", "cuda", "", "", "unavailable", error.what()});
  }
#else
  rows.push_back({"cuda", "cuda", "", "", "unavailable", "CUDA runtime disabled in this build; CUDA source generation is available"});
#endif
  const auto dawn = webgpu_library();
  if (!dawn.loaded) {
    rows.push_back({"webgpu", "wgsl", "", "", "unavailable",
                    "Dawn not found: " +
                        (table ? "cannot load " + dawn.path + " (intellect doctor prints the loader's error)" : dawn.error) +
                        "; WGSL source generation is available"});
    return rows;
  }
  try {
    const auto adapters = webgpu_adapters();
    if (adapters.empty())
      rows.push_back({"webgpu", "wgsl", "", "", "unavailable", "Dawn " + dawn.path + " found no adapter"});
    for (size_t index = 0; index < adapters.size(); ++index) {
      const auto &a = adapters[index];
      rows.push_back({"webgpu:" + std::to_string(index), "wgsl", a.name, "", "adapter found",
                      a.backend + " " + a.type + "; largest binding " +
                      std::to_string(a.max_storage_buffer_binding_size) + " bytes; Dawn " + dawn.path + unprobed});
      if (probe) probe_device(rows.back(), genType::WGSL, static_cast<int>(index));
    }
  } catch (const std::runtime_error &error) {
    rows.push_back({"webgpu", "wgsl", "", "", "unavailable", error.what()});
  }
  return rows;
}

void print_device_table(std::string_view title, const std::vector<Row> &rows) {
  static constexpr size_t shown[]{0, 1, 4};
  const Row header{"Device", "Backend", "Status"};
  const size_t width = cli_list::table_width();
  std::vector<size_t> widths;
  size_t left = 0;
  for (size_t i = 0; i < header.size(); ++i) {
    widths.push_back(header[i].size());
    for (const auto &row : rows) widths[i] = std::max(widths[i], row[shown[i]].size());
    left += widths[i] + 2;
  }
  // Details go beside a row while the terminal leaves them room, and below it otherwise.
  const bool beside = width >= left + 30;
  const std::string indent(beside ? left : 4, ' ');
  std::vector<std::vector<std::string>> details;
  size_t longest = 7;
  for (const auto &row : rows) {
    // "Host CPU" names nothing the device column has not, so only GPU rows show a name.
    std::string text = row[5];
    if (row[0] != "cpu" && !row[2].empty())
      text = row[2] + (row[3].empty() ? "" : ", " + cli_list::readable_size(std::stod(row[3]))) + "; " + text;
    details.push_back(cli_list::wrap(text, width - indent.size()));
    for (const auto &line : details.back()) longest = std::max(longest, line.size());
  }
  auto write = [&](const Row &cells, const std::vector<std::string> &lines) {
    std::string first;
    for (size_t i = 0; i < cells.size(); ++i) first += cells[i] + std::string(widths[i] - cells[i].size() + 2, ' ');
    size_t next = 0;
    if (beside && !lines.empty()) first += lines[next++];
    std::cout << first.substr(0, first.find_last_not_of(' ') + 1) << '\n';
    for (; next < lines.size(); ++next) std::cout << indent << lines[next] << '\n';
  };
  for (const auto &line : cli_list::wrap(std::string(title), width)) std::cout << line << '\n';
  std::cout << '\n';
  Row divider;
  for (auto column : widths) divider.emplace_back(column, '-');
  write(header, beside ? std::vector<std::string>{"Details"} : std::vector<std::string>{});
  // A word longer than the column overflows it; the divider stays inside the terminal.
  write(divider, beside ? std::vector<std::string>{std::string(std::min(longest, width - left), '-')} :
                          std::vector<std::string>{});
  for (size_t i = 0; i < rows.size(); ++i) write({rows[i][0], rows[i][1], rows[i][4]}, details[i]);
}

}

size_t cli_list::table_width() {
  size_t width = cli_process::terminal_columns();
  if (const char *columns = std::getenv("COLUMNS")) {
    const std::string_view text = columns;
    if (!text.empty() && text.size() < 6 && text.find_first_not_of("0123456789") == text.npos)
      width = std::stoul(std::string(text));
  }
  return width ? std::clamp<size_t>(width, 40, 100) : 100;
}

std::vector<std::string> cli_list::wrap(const std::string &text, size_t width) {
  std::vector<std::string> lines;
  std::istringstream words(text);
  for (std::string word; words >> word;) {
    if (lines.empty() || lines.back().size() + 1 + word.size() > width) lines.push_back(word);
    else lines.back() += " " + word;
  }
  return lines;
}

std::string cli_list::readable_size(double value) {
  for (const char *unit : {"B", "KiB", "MiB", "GiB", "TiB"}) {
    if (value < 1024 || std::string_view(unit) == "TiB") {
      char text[32];
      std::snprintf(text, sizeof text, std::string_view(unit) == "B" ? "%.0f %s" : "%.1f %s", value, unit);
      return text;
    }
    value /= 1024;
  }
  return {};
}

namespace {
// Cells can come from a trace file, so control characters, which a terminal
// would run as escape sequences, print as '?'. A table also turns line
// breaks and tabs into spaces.
std::string printable(std::string_view text, bool table) {
  std::string out;
  for (size_t i = 0; i < text.size(); ++i) {
    const auto c = static_cast<unsigned char>(text[i]);
    const bool c1 = c == 0xC2 && i + 1 < text.size() && static_cast<unsigned char>(text[i + 1]) < 0xA0 &&
                    static_cast<unsigned char>(text[i + 1]) >= 0x80;
    if (c == '\n' || c == '\r' || c == '\t') out += table ? ' ' : static_cast<char>(c);
    else if (c < 0x20 || c == 0x7F || c1) {
      out += '?';
      i += c1;
    } else out += static_cast<char>(c);
  }
  return out;
}
}

void cli_list::print_rows(std::string_view title, const Row &header, const std::vector<Row> &rows,
                          std::string_view format) {
  const bool table = cli_report::table_output(format);
  std::vector<size_t> widths(header.size());
  if (table) {
    std::cout << title << "\n\n";
    for (size_t i = 0; i < header.size(); ++i) {
      widths[i] = header[i].size();
      for (const auto &row : rows) widths[i] = std::max(widths[i], row[i].size());
    }
  }
  auto write = [&](const Row &row) {
    for (size_t i = 0; i < row.size(); ++i) {
      if (i) std::cout << (table ? "  " : ",");
      const std::string cell = printable(row[i], table);
      if (table) {
        std::cout << cell;
        if (i + 1 < row.size()) std::cout << std::string(widths[i] - cell.size(), ' ');
      } else {
        std::cout << '"';
        for (char c : cell) {
          if (c == '"') std::cout << '"';
          std::cout << c;
        }
        std::cout << '"';
      }
    }
    std::cout << '\n';
  };
  write(header);
  if (table) {
    Row divider;
    for (auto width : widths) divider.emplace_back(width, '-');
    write(divider);
  }
  for (const auto &row : rows) write(row);
}

int run_list_devices(std::string_view format, bool probe) {
  const bool table = cli_report::table_output(format);
  const auto rows = devices(probe, table);
  if (table)
    print_device_table(probe ? "Execution devices (compile and execution probes)" :
                           "Execution devices (discovery only; use --probe to verify execution)",
                       rows);
  else
    print_rows("", {"device", "backend", "name", "memory_bytes", "status", "details"}, rows, "csv");
  const bool passed = std::any_of(rows.begin(), rows.end(), [](const Row &row) { return row[4] == "probe passed"; });
  const bool failed = std::any_of(rows.begin(), rows.end(), [](const Row &row) { return row[4] == "probe failed"; });
  return probe && (!passed || failed) ? 1 : 0;
}

namespace {
using json::Value;

bool equal_lower(std::string_view text, std::string_view lower) {
  return text.size() == lower.size() &&
         std::equal(text.begin(), text.end(), lower.begin(), [](char a, char b) {
           return std::tolower(static_cast<unsigned char>(a)) == b;
         });
}

size_t find_lower(std::string_view text, std::string_view lower, size_t from) {
  for (size_t at = from; at + lower.size() <= text.size(); ++at)
    if (equal_lower(text.substr(at, lower.size()), lower)) return at;
  return std::string_view::npos;
}

std::string embedded_trace(std::string_view html) {
  std::optional<std::string> found;
  for (size_t at = 0; (at = find_lower(html, "<script", at)) != html.npos;) {
    at += 7;
    if (at < html.size() && !std::isspace(static_cast<unsigned char>(html[at])) && html[at] != '>') continue;
    std::string id, type;
    while (at < html.size() && html[at] != '>') {
      if (std::isspace(static_cast<unsigned char>(html[at])) || html[at] == '/') { ++at; continue; }
      const size_t name_start = at;
      while (at < html.size() && !std::isspace(static_cast<unsigned char>(html[at])) && html[at] != '=' &&
             html[at] != '>' && html[at] != '/')
        ++at;
      std::string name(html.substr(name_start, at - name_start));
      std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
      while (at < html.size() && std::isspace(static_cast<unsigned char>(html[at]))) ++at;
      std::string value;
      if (at < html.size() && html[at] == '=') {
        ++at;
        while (at < html.size() && std::isspace(static_cast<unsigned char>(html[at]))) ++at;
        if (at < html.size() && (html[at] == '"' || html[at] == '\'')) {
          const char quote = html[at++];
          const size_t end = html.find(quote, at);
          if (end == html.npos) throw std::runtime_error("no complete trace found in this file");
          value = html.substr(at, end - at);
          at = end + 1;
        } else {
          const size_t start = at;
          while (at < html.size() && !std::isspace(static_cast<unsigned char>(html[at])) && html[at] != '>') ++at;
          value = html.substr(start, at - start);
        }
      }
      if (name == "id") id = value;
      if (name == "type") type = value;
    }
    if (at == html.size()) break;
    ++at;
    if (id != "trace" || type != "application/json") continue;
    if (found) throw std::runtime_error("multiple embedded traces");
    const size_t end = find_lower(html, "</script", at);
    if (end == html.npos) throw std::runtime_error("no complete trace found in this file");
    found = std::string(html.substr(at, end - at));
    at = end;
  }
  if (!found) throw std::runtime_error("no complete trace found in this file");
  return *found;
}

bool is_integer(const Value *value, bool nonnegative = false) {
  return value && value->is(Value::Kind::Number) && value->integer && (!nonnegative || value->number >= 0);
}

// A JSON integer can exceed every integer type, so print the double itself.
std::string integer_text(const Value &value) {
  char text[400];
  std::snprintf(text, sizeof text, "%.0f", value.number);
  return text;
}
}

int run_list_trace(const std::filesystem::path &file, std::string_view format) {
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + file.string());
  std::string text{std::istreambuf_iterator<char>(in), {}};
  if (text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == text.npos || text[first] != '{') text = embedded_trace(text);
  const auto trace = json::parse(text);
  const Value *version = trace.find("version");
  if (!trace.is(Value::Kind::Object) || !is_integer(version) || version->number != 1)
    throw std::runtime_error("unsupported trace version (expected 1)");
  const Value *kernels = trace.find("kernels");
  if (!kernels || !kernels->is(Value::Kind::Array)) throw std::runtime_error("trace kernels must be a list");
  std::vector<Row> rows;
  static const Value empty_list = [] {
    Value v;
    v.kind = Value::Kind::Array;
    return v;
  }();
  for (const auto &kernel : kernels->items) {
    if (!kernel.is(Value::Kind::Object) || !is_integer(kernel.find("id")))
      throw std::runtime_error("trace kernel must have an integer id");
    auto list = [&](const char *key) -> const Value & {
      const Value *value = kernel.find(key);
      return value ? *value : empty_list;
    };
    auto text_field = [&](const char *key) -> std::optional<std::string> {
      const Value *value = kernel.find(key);
      if (!value) return std::string();
      if (!value->is(Value::Kind::String)) return std::nullopt;
      return value->text;
    };
    const auto &shape = list("shape"), &ids = list("compiled_ids"), &sources = list("compiled_sources"),
               &steps = list("steps");
    const auto name = text_field("name"), backend = text_field("backend"), schedule = text_field("schedule");
    bool valid = shape.is(Value::Kind::Array) && ids.is(Value::Kind::Array) && sources.is(Value::Kind::Array) &&
                 steps.is(Value::Kind::Array) && name && backend && schedule;
    for (const auto &n : valid ? shape.items : empty_list.items) valid = valid && is_integer(&n, true);
    for (const auto &n : valid ? ids.items : empty_list.items) valid = valid && is_integer(&n, true);
    for (const auto &s : valid ? sources.items : empty_list.items) valid = valid && s.is(Value::Kind::String);
    for (const auto &s : valid ? steps.items : empty_list.items) valid = valid && s.is(Value::Kind::Object);
    if (!valid) throw std::runtime_error("invalid metadata for trace kernel " + integer_text(*kernel.find("id")));
    std::vector<std::string> stages;
    for (const auto &step : steps.items) {
      const Value *kind = step.find("kind");
      if (!kind || !kind->is(Value::Kind::String) || kind->text != "schedule") continue;
      const Value *planned = step.find("stages");
      if (planned && !planned->is(Value::Kind::Array)) throw std::runtime_error("trace schedule stages must be a list");
      for (const auto &stage : planned ? planned->items : empty_list.items) {
        const Value *index = stage.find("index"), *mode = stage.find("schedule");
        if (!stage.is(Value::Kind::Object) || !is_integer(index) || !mode || !mode->is(Value::Kind::String))
          throw std::runtime_error("invalid trace stage schedule");
        stages.push_back("S" + integer_text(*index) + ": " + mode->text);
      }
    }
    auto join = [](const std::vector<std::string> &parts, std::string_view separator) {
      std::string out;
      for (const auto &part : parts) out += (out.empty() ? "" : std::string(separator)) + part;
      return out;
    };
    std::vector<std::string> id_text, shape_text, unique_sources;
    for (const auto &n : ids.items) id_text.push_back(integer_text(n));
    for (const auto &n : shape.items) shape_text.push_back(integer_text(n));
    for (const auto &s : sources.items)
      if (std::find(unique_sources.begin(), unique_sources.end(), s.text) == unique_sources.end())
        unique_sources.push_back(s.text);
    rows.push_back({integer_text(*kernel.find("id")), join(id_text, ";"), *name, *backend,
                    "[" + join(shape_text, ",") + "]", join(unique_sources, "; "), *schedule, join(stages, "; ")});
  }
  print_rows("Saved trace kernels", {"graph_id", "kernel_ids", "name", "backend", "shape", "source", "schedule", "stages"},
             rows, format);
  return 0;
}
