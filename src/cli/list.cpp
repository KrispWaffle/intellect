#include "cli/list.hpp"
#include "support/json.hpp"
#include "cli/report.hpp"
#include "runtime/execution.hpp"
#include "runtime/jit_internal.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <limits>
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

std::vector<Row> devices(bool probe) {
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
                      jit_detail::compiler_path({}, backend).string() + (probe ? "" : "; execution not probed")});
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
                      "." + std::to_string(nvrtc_minor) + (probe ? "" : "; execution not probed")});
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
                    "Dawn not found: " + dawn.error + "; WGSL source generation is available"});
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
                      std::to_string(a.max_storage_buffer_binding_size) + " bytes; Dawn " + dawn.path +
                      (probe ? "" : "; execution not probed")});
      if (probe) probe_device(rows.back(), genType::WGSL, static_cast<int>(index));
    }
  } catch (const std::runtime_error &error) {
    rows.push_back({"webgpu", "wgsl", "", "", "unavailable", error.what()});
  }
  return rows;
}

} // namespace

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
      if (table) {
        auto cell = row[i];
        std::replace_if(cell.begin(), cell.end(), [](char c) {
          return c == '\n' || c == '\r' || c == '\t';
        }, ' ');
        std::cout << cell;
        if (i + 1 < row.size()) std::cout << std::string(widths[i] - cell.size(), ' ');
      } else {
        std::cout << '"';
        for (char c : row[i]) {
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
  const auto rows = devices(probe);
  print_rows(probe ? "Execution devices (compile and execution probes)" :
                 "Execution devices (discovery only; use --probe to verify execution)",
         {"device", "backend", "name", "memory_bytes", "status", "details"}, rows, format);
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

// The JSON inside <script type="application/json" id="trace"> in a saved viewer.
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
    ++at; // '>'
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

std::string integer_text(const Value &value) { return std::to_string(static_cast<long long>(value.number)); }
} // namespace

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
