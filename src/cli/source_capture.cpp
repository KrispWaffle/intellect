#include "cli/source_capture.hpp"
#include "cli/report.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace source_capture {
namespace {
enum class Mode { None, Emit, Bench, Inspect, Profile };
constexpr std::array kind_names{"kernel", "stage", "program", "resident", "function", "step"};
static_assert(kind_names.size() == static_cast<size_t>(Kind::Step) + 1);

struct Stats {
  std::uint64_t calls = 0, failures = 0, last = 0;
  double total = 0, min = 0, max = 0;
};

struct Compiled {
  std::string name;
  genType backend = genType::C;
  std::vector<std::vector<int>> inputs;
  std::vector<int> output;
  std::string source; // file:line of the compile call, or empty
  std::array<Stats, kind_names.size()> stats;
};

struct Session {
  Mode mode = Mode::None;
  std::string path;
  std::string trace; // profile only: viz trace with the profile attached
  int warmups = 3, samples = 15;
  std::uint64_t selected = 0;
  std::uint64_t count = 0;
  std::vector<Compiled> kernels;
  bool table = false;
  bool bench_header = false, sampled_selected = false, failed = false;
  std::string unsupported;
};

Session &session() {
  static Session value;
  return value;
}

const char *backend_name(genType backend) {
  return backend == genType::C ? "c" : backend == genType::LLVM ? "llvm" :
      backend == genType::ASM ? "asm" : backend == genType::CUDA ? "cuda" : "wgsl";
}

void fail(const std::string &message) {
  auto &state = session();
  if (state.failed) return;
  state.failed = true;
  std::ofstream(state.path + ".error") << message;
}

void append(const std::string &text) {
  std::ofstream file(session().path, std::ios::binary | std::ios::app);
  file << text;
  file.close();
  if (!file) throw std::runtime_error("cannot write kernel capture report");
}

template <class F> void record(F body) {
  try {
    body();
  } catch (const std::exception &error) {
    fail(error.what());
    throw;
  }
}

// Relative to the working directory when the file is below it, so a program
// in the current directory reads as "train.cpp:12".
std::string call_site() {
  if (!has_site) return {};
  const std::filesystem::path file(site.file_name());
  std::error_code error;
  const auto relative = file.lexically_relative(std::filesystem::current_path(error));
  const bool inside = !error && !relative.empty() && *relative.begin() != "..";
  return (inside ? relative : file).generic_string() + ':' + std::to_string(site.line());
}

Compiled describe(const GeneratedKernel &kernel, std::string source = {}) {
  Compiled entry{kernel.kernel_name, kernel.backend, {}, {}, std::move(source), {}};
  for (const auto &binding : kernel.bindings)
    if (binding.role == BufferRole::Input) entry.inputs.push_back(binding.shape);
  if (!kernel.bindings.empty()) entry.output = kernel.bindings.back().shape;
  return entry;
}

void put_shape(std::ostream &out, const std::vector<int> &shape) {
  out << '[';
  for (size_t i = 0; i < shape.size(); ++i) out << (i ? "," : "") << shape[i];
  out << ']';
}

void put_quoted(std::ostream &out, std::string_view text) {
  out << '"';
  for (const char c : text) out << (c == '"' ? "\"\"" : std::string(1, c));
  out << '"';
}

void write_row(std::ostream &out, std::uint64_t id, const Compiled &entry) {
  out << id << ',' << entry.name << ',' << backend_name(entry.backend) << ",\"";
  for (size_t i = 0; i < entry.inputs.size(); ++i) {
    if (i) out << ';';
    put_shape(out, entry.inputs[i]);
  }
  out << "\",\"";
  put_shape(out, entry.output);
  out << "\",";
  put_quoted(out, entry.source);
  out << '\n';
}

std::uint64_t compile(const GeneratedKernel &kernel) {
  auto &state = session();
  if (state.mode == Mode::None) {
    viz::compiled(kernel, ++state.count, call_site());
    return state.count;
  }
  record([&] {
    state.kernels.push_back(describe(kernel, call_site()));
    const auto id = ++state.count;
    viz::compiled(kernel, id, state.kernels.back().source);
    if (state.mode == Mode::Emit && (!state.selected || state.selected == id)) {
      const auto prefix = kernel.backend == genType::LLVM ? "; " :
          kernel.backend == genType::ASM ? "# " : "// ";
      const auto &source = state.kernels.back().source;
      append(std::string(prefix) + "Captured kernel " + std::to_string(id) + ": " +
             kernel.kernel_name + (source.empty() ? "" : " (" + source + ")") + "\n" +
             kernel.source + "\n");
    }
  });
  return state.count;
}

void unsupported(const char *operation) {
  auto &state = session();
  if (state.selected) {
    if (state.unsupported.empty()) state.unsupported = operation;
    return;
  }
  fail(std::string("program kernel capture does not support ") + operation);
}

void bench(Token &token, const void *object, Run run, std::span<float> output) {
  auto &state = session();
  const bool chosen = token.id && (!state.selected || state.selected == token.id);
  token.sampled = true;
  if (!chosen) {
    run(object, output);
    return;
  }
  try {
    run(object, output);
  } catch (...) {
    token.sampled = false;
    throw;
  }
  record([&] {
    const std::vector<float> expected(output.begin(), output.end());
    auto poison = [&] {
      for (size_t i = 0; i < output.size(); ++i)
        output[i] = std::isnan(expected[i]) ? 0 : std::numeric_limits<float>::quiet_NaN();
    };
    auto check = [&] {
      for (size_t i = 0; i < output.size(); ++i)
        if (std::bit_cast<std::uint32_t>(output[i]) != std::bit_cast<std::uint32_t>(expected[i]) &&
            !(std::isnan(output[i]) && std::isnan(expected[i])))
          throw std::runtime_error("benchmark output changed between calls");
    };
    for (int i = 0; i < state.warmups; ++i) {
      poison();
      run(object, output);
      check();
    }
    std::vector<double> times;
    times.reserve(state.samples);
    for (int i = 0; i < state.samples; ++i) {
      poison();
      const auto start = std::chrono::steady_clock::now();
      run(object, output);
      times.push_back(std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count());
      check();
    }
    std::sort(times.begin(), times.end());
    if (!state.bench_header)
      append(bench_header);
    state.bench_header = true;
    const auto &entry = state.kernels[token.id - 1];
    std::ostringstream row;
    row.imbue(std::locale::classic());
    row << token.id << ',' << entry.name << ',' << backend_name(entry.backend) << ','
        << state.samples << ',' << output.size() << ',' << std::setprecision(9)
        << (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2 << ','
        << times.front() << ',' << times.back() << ',';
    put_quoted(row, entry.source);
    row << '\n';
    append(row.str());
  });
  if (state.selected) state.sampled_selected = true;
}

void profile(Kind kind, std::uint64_t first, std::uint64_t last, double ms,
             bool failed) noexcept {
  auto &kernels = session().kernels;
  if (first > kernels.size()) return;
  auto &stats = kernels[first - 1].stats[static_cast<size_t>(kind)];
  stats.last = last;
  if (failed) {
    ++stats.failures;
    return;
  }
  stats.min = stats.calls ? std::min(stats.min, ms) : ms;
  stats.max = std::max(stats.max, ms);
  stats.total += ms;
  ++stats.calls;
}

// Calls f(kind, id, entry, stats) for each kind and first ID that has calls or
// failures, in report order.
template <class F> void each_profiled(const std::vector<Compiled> &kernels, F f) {
  for (size_t kind = 0; kind < kind_names.size(); ++kind)
    for (size_t index = 0; index < kernels.size(); ++index) {
      const auto &stats = kernels[index].stats[kind];
      if (stats.calls || stats.failures) f(kind, index + 1, kernels[index], stats);
    }
}

std::string profile_label(size_t kind, std::uint64_t id, const Compiled &entry,
                          const Stats &stats) {
  if (kind == static_cast<size_t>(Kind::Kernel) || kind == static_cast<size_t>(Kind::Stage))
    return entry.name;
  return stats.last == id ? "stage " + std::to_string(id)
                          : "stages " + std::to_string(id) + "-" + std::to_string(stats.last);
}

std::string profile_report(const std::vector<Compiled> &kernels) {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(9);
  each_profiled(kernels, [&](size_t kind, std::uint64_t id, const Compiled &entry,
                             const Stats &stats) {
    out << kind_names[kind] << ',' << id << ',' << profile_label(kind, id, entry, stats) << ','
        << backend_name(entry.backend) << ',' << stats.calls << ',' << stats.failures << ',';
    if (stats.calls)
      out << stats.total << ',' << stats.total / static_cast<double>(stats.calls)
          << ',' << stats.min << ',' << stats.max;
    else
      out << ",,,";
    out << ',';
    put_quoted(out, entry.source);
    out << '\n';
  });
  const auto rows = out.str();
  return rows.empty() ? rows : profile_header + rows;
}

void save_trace(const Session &state) {
  std::vector<viz::ProfileRow> rows;
  each_profiled(state.kernels, [&](size_t kind, std::uint64_t id, const Compiled &entry,
                                   const Stats &stats) {
    rows.push_back({kind_names[kind], profile_label(kind, id, entry, stats),
                    backend_name(entry.backend), entry.source, id, stats.last, stats.calls,
                    stats.failures, stats.total * 1000, stats.min * 1000, stats.max * 1000});
  });
  viz::profiled(std::move(rows));
  viz::save(state.trace);
}

void finish() {
  auto &state = session();
  try {
    const auto selected = std::to_string(state.selected);
    if (state.selected > state.count)
      throw std::runtime_error("kernel " + selected + " was not compiled; the program compiled " +
                               std::to_string(state.count) + " kernels");
    if (state.mode == Mode::Bench && state.selected && !state.sampled_selected)
      throw std::runtime_error(
          "kernel " + selected + " never ran through run() or run_into()" +
          (state.unsupported.empty() ? std::string() :
               "; program kernel capture does not support " + state.unsupported));
    if (state.mode == Mode::Inspect && !state.kernels.empty()) {
      std::ostringstream out;
      out.imbue(std::locale::classic());
      out << inspect_header;
      for (size_t i = 0; i < state.kernels.size(); ++i) write_row(out, i + 1, state.kernels[i]);
      append(out.str());
    }
    if (state.mode == Mode::Profile)
      if (const auto report = profile_report(state.kernels); !report.empty()) append(report);
    if (!state.trace.empty()) save_trace(state);
    if (!state.failed && state.table &&
        (state.mode == Mode::Bench || state.mode == Mode::Inspect || state.mode == Mode::Profile) &&
        std::filesystem::exists(state.path)) {
      std::ifstream input(state.path, std::ios::binary);
      if (!input) throw std::runtime_error("cannot read kernel capture report");
      std::string csv, line;
      while (std::getline(input, line)) csv += line + '\n';
      if (input.bad() || !input.eof())
        throw std::runtime_error("cannot read kernel capture report");
      input.clear();
      input.close();
      if (!input) throw std::runtime_error("cannot close kernel capture report");
      if (csv.empty()) return;
      const auto command = state.mode == Mode::Bench ? "bench" :
          state.mode == Mode::Inspect ? "inspect" : "profile";
      const auto report = cli_report::table(command, csv, state.warmups);
      std::ofstream output(state.path, std::ios::binary);
      output << report;
      output.close();
      if (!output) throw std::runtime_error("cannot write kernel capture report");
    }
  } catch (const std::exception &error) {
    fail(error.what());
  }
}

long long number(const char *name, long long minimum, long long maximum, long long fallback) {
  const auto text = std::getenv(name);
  if (!text) return fallback;
  const std::string_view value(text);
  long long result = 0;
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
      result < minimum || result > maximum)
    throw std::runtime_error(std::string("invalid ") + name);
  return result;
}
}

void write_inspection(std::ostream &out, std::uint64_t id, const GeneratedKernel &kernel) {
  write_row(out, id, describe(kernel));
}

void assign_ids() {
  on_compile = compile;
}

void initialize() {
  assign_ids();
  const auto mode = std::getenv("INTELLECT_CAPTURE_MODE");
  const auto path = std::getenv("INTELLECT_CAPTURE_REPORT");
  if (!mode || !path) return;
  auto &state = session();
  state.path = path;
  if (const auto format = std::getenv("INTELLECT_CAPTURE_FORMAT")) {
    const std::string_view value(format);
    if (value != "table" && value != "csv")
      throw std::runtime_error("invalid INTELLECT_CAPTURE_FORMAT (expected table or csv)");
    state.table = value == "table";
  }
  const std::string_view name(mode);
  state.mode = name == "emit" ? Mode::Emit : name == "bench" ? Mode::Bench :
      name == "inspect" ? Mode::Inspect : name == "profile" ? Mode::Profile : Mode::None;
  if (state.mode == Mode::Emit || state.mode == Mode::Bench)
    state.selected = static_cast<std::uint64_t>(
        number("INTELLECT_CAPTURE_KERNEL", 1, std::numeric_limits<int>::max(), 0));
  if (state.mode == Mode::Bench) {
    state.warmups = static_cast<int>(number("INTELLECT_CAPTURE_WARMUPS", 0, 10000, 3));
    state.samples = static_cast<int>(number("INTELLECT_CAPTURE_SAMPLES", 1, 10000, 15));
    on_run = bench;
    on_unsupported = unsupported;
  }
  if (state.mode == Mode::Profile) {
    on_profile = profile;
    if (const auto trace = std::getenv("INTELLECT_CAPTURE_TRACE"); trace && *trace) {
      state.trace = trace;
      viz::enable();
    }
  }
  if (state.mode != Mode::None) std::atexit(finish);
  // Child processes must not append to this process's capture report.
  for (const char *variable : {"INTELLECT_CAPTURE_MODE", "INTELLECT_CAPTURE_REPORT",
                               "INTELLECT_CAPTURE_WARMUPS", "INTELLECT_CAPTURE_SAMPLES",
                               "INTELLECT_CAPTURE_KERNEL", "INTELLECT_CAPTURE_FORMAT",
                               "INTELLECT_CAPTURE_TRACE"}) {
#ifdef _WIN32
    _putenv_s(variable, "");
#else
    unsetenv(variable);
#endif
  }
}
}
