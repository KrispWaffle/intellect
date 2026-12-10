#include "cli/bench_suite.hpp"
#include "bench_page.hpp"
#include "cli/bench_machine.hpp"
#include "cli/process.hpp"
#include "support/cache_directory.hpp"
#include "support/json.hpp"
#include "support/private_directory.hpp"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using source_runner::UsageError;

namespace bench_suite {
namespace {
struct SuiteDevice {
  std::string_view name;
  bool gpu;
};
constexpr SuiteDevice suite_devices[]{{"cpu", false}, {"cuda", true}, {"nerve", true}, {"webgpu", true}};

constexpr const char *quiet_lock = "/tmp/intellect-quiet.lock";
constexpr const char *gpu_lock = "/tmp/intellect-gpu.lock";
constexpr std::string_view empty_page_data = R"({"generated":null,"records":[],"bands":[]})";

enum class Better { Higher, Lower };

struct Result {
  std::string name, device, unit;
  double value = 0;
  Better better = Better::Higher;
};

struct Record {
  std::string time, machine, build, commit, subject, compiler, cpu, gpu;
  bool dirty = false;
  std::vector<Result> results;
  fs::path file;
};

enum class Mode { Measure, Rehearse };

std::string series(const Record &record) {
  if (record.build == "Release") return record.machine;
  return record.machine + " (" + (record.build.empty() ? "unknown build" : record.build) + ")";
}

std::string utc_now() {
  using namespace std::chrono;
  const auto now = floor<milliseconds>(system_clock::now());
  const auto day = floor<days>(now);
  const year_month_day date{day};
  const hh_mm_ss time{now - day};
  char text[40];
  std::snprintf(text, sizeof text, "%04d-%02u-%02uT%02d:%02d:%02d.%03dZ", int(date.year()), unsigned(date.month()),
                unsigned(date.day()), int(time.hours().count()), int(time.minutes().count()),
                int(time.seconds().count()), int(time.subseconds().count()));
  return text;
}

std::string join(const std::vector<std::string> &items) {
  std::string out;
  for (const auto &item : items) out += (out.empty() ? "" : ", ") + item;
  return out;
}

std::string read_file(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  return {std::istreambuf_iterator<char>(in), {}};
}

void write_atomically(const fs::path &file, std::string_view contents) {
  const auto temporary = file.parent_path() / ("." + file.filename().string() + ".tmp");
  {
    std::ofstream out(temporary, std::ios::binary);
    out << contents;
    if (!out.flush()) throw std::runtime_error("cannot write " + temporary.string());
  }
  fs::rename(temporary, file);
}

std::string format_number(double value) {
  if (!std::isfinite(value)) throw std::runtime_error("cannot write non-finite number to JSON");
  char text[32];
  const auto [ptr, ec] = std::to_chars(text, text + sizeof text, value);
  if (ec != std::errc{}) throw std::runtime_error("cannot format number for JSON");
  return {text, ptr};
}

bool valid_timestamp(std::string_view text) {
  if (text.size() != 24 || text[4] != '-' || text[7] != '-' || text[10] != 'T' || text[13] != ':' || text[16] != ':' ||
      text[19] != '.' || text[23] != 'Z')
    return false;
  auto digits = [&](size_t start, size_t count) -> std::optional<unsigned> {
    unsigned value = 0;
    for (size_t i = 0; i < count; ++i) {
      const char c = text[start + i];
      if (c < '0' || c > '9') return std::nullopt;
      value = value * 10 + static_cast<unsigned>(c - '0');
    }
    return value;
  };
  const auto year = digits(0, 4);
  const auto month = digits(5, 2);
  const auto day = digits(8, 2);
  const auto hour = digits(11, 2);
  const auto minute = digits(14, 2);
  const auto second = digits(17, 2);
  const auto millis = digits(20, 3);
  if (!year || !month || !day || !hour || !minute || !second || !millis) return false;
  const std::chrono::year_month_day date{std::chrono::year{static_cast<int>(*year)},
                                         std::chrono::month{*month}, std::chrono::day{*day}};
  return date.ok() && *hour <= 23 && *minute <= 59 && *second <= 59;
}

const char *word(Better better) { return better == Better::Higher ? "higher" : "lower"; }

bool all_of(std::string_view text, std::string_view extra, bool upper) {
  return !text.empty() && std::all_of(text.begin(), text.end(), [&](char c) {
    return (c >= 'a' && c <= 'z') || (upper && c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           extra.find(c) != extra.npos;
  });
}

struct Output {
  std::vector<Result> results;
  bool skipped = false;
};

Output parse_output(std::string_view stem, std::string_view device, const std::string &log) {
  Output output;
  auto &results = output.results;
  std::set<std::string> names;
  std::istringstream lines(log);
  for (std::string line; std::getline(lines, line);) {
    if (line.ends_with('\r')) line.pop_back();
    if (line == "skip " + std::string(stem)) {
      output.skipped = true;
      continue;
    }
    if (!line.starts_with("result ")) continue;
    auto fail = [&](const std::string &reason) { throw std::runtime_error(reason + ": " + line); };
    std::vector<std::string> fields;
    for (size_t start = 0;;) {
      const auto space = line.find(' ', start);
      fields.push_back(line.substr(start, space - start));
      if (space == line.npos) break;
      start = space + 1;
    }
    if (fields.size() != 5) fail("a result line has five fields");
    Result result{fields[1], std::string(device), fields[2]};
    if (!result.name.starts_with(std::string(stem) + ".") || result.name.size() == stem.size() + 1)
      fail("a result name starts with the file's stem and a dot, here " + std::string(stem) + ".");
    if (!all_of(result.name, ".-", false)) fail("a result name holds only lowercase letters, digits, '.' and '-'");
    if (!all_of(result.unit, "/%._-", true)) fail("a unit holds only letters, digits and /%._-");
    const auto &text = fields[3];
    char *end = nullptr;
    result.value = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(result.value) || result.value <= 0)
      fail("a value is a finite number above 0");
    if (fields[4] == "higher") result.better = Better::Higher;
    else if (fields[4] == "lower") result.better = Better::Lower;
    else fail("the last field is higher or lower");
    if (!names.insert(result.name).second) fail("a result name appears once");
    results.push_back(std::move(result));
  }
  if (output.skipped && !results.empty()) throw std::runtime_error("printed result lines and a skip line");
  if (!output.skipped && results.empty()) throw std::runtime_error("printed no result lines");
  return output;
}

std::string to_json(const Record &r, std::string_view series_label = {}) {
  std::string out = "{\"format\": 1, \"time\": " + json::quote(r.time) + ", \"machine\": " + json::quote(r.machine) +
                    ", \"build\": " + json::quote(r.build) + ", \"commit\": " + json::quote(r.commit) +
                    ", \"subject\": " + json::quote(r.subject) + ", \"dirty\": " + (r.dirty ? "true" : "false") +
                    ", \"compiler\": " + json::quote(r.compiler) + ", \"cpu\": " + json::quote(r.cpu) +
                    ", \"gpu\": " + json::quote(r.gpu);
  if (!series_label.empty()) out += ", \"series\": " + json::quote(series_label);
  out += ", \"results\": [";
  for (size_t i = 0; i < r.results.size(); ++i) {
    const auto &result = r.results[i];
    out += std::string(i ? "," : "") + "\n  {\"name\": " + json::quote(result.name) +
           ", \"device\": " + json::quote(result.device) + ", \"unit\": " + json::quote(result.unit) +
           ", \"value\": " + format_number(result.value) + ", \"better\": \"" + word(result.better) + "\"}";
  }
  return out + (r.results.empty() ? "]}" : "\n]}");
}

Record parse_record(const fs::path &file) {
  try {
    const auto value = json::parse(read_file(file));
    auto field = [](const json::Value &object, std::string_view key, json::Value::Kind kind) -> const json::Value & {
      const auto *found = object.find(key);
      if (!found || !found->is(kind)) throw std::runtime_error("\"" + std::string(key) + "\" is missing or mistyped");
      return *found;
    };
    using Kind = json::Value::Kind;
    if (!value.is(Kind::Object)) throw std::runtime_error("not a JSON object");
    if (field(value, "format", Kind::Number).number != 1) throw std::runtime_error("format is not 1");
    auto text = [&](std::string_view key) { return field(value, key, Kind::String).text; };
    Record record{text("time"), text("machine"),  text("build"), text("commit"), text("subject"),
                  text("compiler"), text("cpu"), text("gpu"), field(value, "dirty", Kind::Bool).boolean, {}, file};
    if (!valid_timestamp(record.time))
      throw std::runtime_error("\"time\" is not a UTC timestamp (YYYY-MM-DDTHH:MM:SS.mmmZ)");
    for (const auto &item : field(value, "results", Kind::Array).items) {
      if (!item.is(Kind::Object)) throw std::runtime_error("a result is not an object");
      const auto &better = field(item, "better", Kind::String).text;
      if (better != "higher" && better != "lower") throw std::runtime_error("\"better\" is not higher or lower");
      const double number = field(item, "value", Kind::Number).number;
      if (!std::isfinite(number) || number <= 0)
        throw std::runtime_error("\"value\" is not a finite number above 0");
      record.results.push_back({field(item, "name", Kind::String).text, field(item, "device", Kind::String).text,
                                field(item, "unit", Kind::String).text, number,
                                better == "higher" ? Better::Higher : Better::Lower});
    }
    return record;
  } catch (const std::exception &error) {
    throw std::runtime_error("cannot read the recorded run " + file.string() + ": " + error.what());
  }
}

std::vector<Record> read_history(const fs::path &history) {
  std::vector<fs::path> files;
  if (fs::is_directory(history / "runs"))
    for (const auto &entry : fs::directory_iterator(history / "runs"))
      if (entry.is_regular_file() && entry.path().extension() == ".json") files.push_back(entry.path());
  std::sort(files.begin(), files.end());
  std::vector<Record> records;
  for (const auto &file : files) records.push_back(parse_record(file));
  std::stable_sort(records.begin(), records.end(), [](const Record &a, const Record &b) { return a.time < b.time; });
  return records;
}

fs::path history_directory() {
  if (const char *set = std::getenv("INTELLECT_BENCH_HISTORY"); set && *set) return fs::absolute(set);
  const auto data = user_data_directory();
  if (data.empty()) throw std::runtime_error("no user data directory for the history; set INTELLECT_BENCH_HISTORY");
  return data / "bench";
}

bool shared_through_git(const fs::path &history) {
  auto top = bench_machine::git(history, {"rev-parse", "--show-toplevel"});
  if (!top) return false;
  while (!top->empty() && std::isspace(static_cast<unsigned char>(top->back()))) top->pop_back();
  std::error_code error;
  return fs::equivalent(*top, history, error);
}

bool has_upstream(const fs::path &history) {
  return bench_machine::git(history, {"rev-parse", "--abbrev-ref", "@{upstream}"}).has_value();
}

void pull(const fs::path &history) {
  if (has_upstream(history) && !bench_machine::git(history, {"pull", "--rebase", "--quiet"}))
    std::cerr << "intellect: git pull failed in " << history.string() << "; using the runs it holds" << std::endl;
}

void share(const fs::path &history, const fs::path &file, const std::string &message) {
  using bench_machine::git;
  const auto run = fs::relative(file, history).generic_string();
  if (!git(history, {"add", "--", run}) || !git(history, {"commit", "--quiet", "-m", message, "--", run})) {
    std::cerr << "intellect: could not commit " << run << " in " << history.string() << std::endl;
    return;
  }
  if (!has_upstream(history)) {
    std::cerr << "intellect: committed " << run << " in " << history.string() << " (no upstream to push to)\n";
    return;
  }
  if (git(history, {"push", "--quiet"}) ||
      (git(history, {"pull", "--rebase", "--quiet"}) && git(history, {"push", "--quiet"}))) {
    std::cerr << "intellect: committed and pushed " << run << '\n';
    return;
  }
  std::cerr << "intellect: committed " << run << " but could not push it; run git -C " << history.string()
            << " push\n";
}

fs::path write_run(const fs::path &history, const Record &record) {
  std::string time;
  for (char c : record.time)
    if (c != '-' && c != ':') time += c;
  std::string name = time + "-" + record.machine + "-" + record.commit.substr(0, 8);
  if (record.build != "Release") {
    std::string build = record.build.empty() ? "unknown" : record.build;
    for (char &c : build)
      if (!std::isalnum(static_cast<unsigned char>(c))) c = '-';
    name += "-" + build;
  }
  const auto file = history / "runs" / (name + ".json");
  fs::create_directories(file.parent_path());
  if (fs::exists(file)) throw std::runtime_error(file.string() + " already exists");
  write_atomically(file, to_json(record) + "\n");
  return file;
}

double spread(double a, double b) { return std::max(a, b) / std::min(a, b) - 1; }

struct BandKey {
  std::string series, device, name, unit;
  auto operator<=>(const BandKey &) const = default;
};

std::map<BandKey, double> noise_bands(const std::vector<Record> &records) {
  std::map<std::pair<std::string, std::string>, std::vector<const Record *>> repeats;
  for (const auto &record : records)
    if (!record.dirty && record.commit != "unknown") repeats[{series(record), record.commit}].push_back(&record);
  std::map<BandKey, double> bands;
  for (const auto &[key, runs] : repeats)
    for (size_t i = 0; i < runs.size(); ++i)
      for (size_t j = i + 1; j < runs.size(); ++j)
        for (const auto &a : runs[i]->results)
          for (const auto &b : runs[j]->results)
            if (a.device == b.device && a.name == b.name && a.unit == b.unit) {
              const double s = spread(a.value, b.value);
              if (!std::isfinite(s))
                throw std::runtime_error("noise band for " + a.name + " on " + a.device + " is not finite between " +
                                         runs[i]->file.string() + " and " + runs[j]->file.string());
              double &band = bands[{key.first, a.device, a.name, a.unit}];
              band = std::max(band, s);
            }
  return bands;
}

std::string render_page(const std::vector<Record> &records, const std::string &generated) {
  std::string data = "{\"generated\": " + json::quote(generated) + ", \"records\": [";
  for (size_t i = 0; i < records.size(); ++i) data += (i ? ",\n" : "\n") + to_json(records[i], series(records[i]));
  data += "],\n\"bands\": [";
  bool first = true;
  for (const auto &[key, band] : noise_bands(records)) {
    data += std::string(first ? "\n" : ",\n") + "{\"series\": " + json::quote(key.series) +
            ", \"device\": " + json::quote(key.device) + ", \"name\": " + json::quote(key.name) +
            ", \"unit\": " + json::quote(key.unit) + ", \"band\": " + format_number(band) + "}";
    first = false;
  }
  data += "]}";
  std::string escaped;
  for (char c : data) escaped += c == '<' ? std::string("\\u003c") : std::string(1, c);
  std::string page(reinterpret_cast<const char *>(intellect_bench_page), sizeof intellect_bench_page);
  return page.replace(page.find(empty_page_data), empty_page_data.size(), escaped);
}

const Record *previous(const std::vector<Record> &history, const std::string &label, std::string_view device) {
  const Record *found = nullptr;
  for (const auto &record : history)
    if (series(record) == label &&
        std::any_of(record.results.begin(), record.results.end(), [&](const Result &r) { return r.device == device; }))
      found = &record;
  return found;
}

std::string readable(double value) {
  char text[32];
  std::snprintf(text, sizeof text, value >= 1000 ? "%.0f" : "%.4g", value);
  return text;
}

void print_result(const Result &result, const Record *before, std::optional<double> band) {
  char line[256];
  std::snprintf(line, sizeof line, "%-5s %-32s %10s %-8s", result.device.c_str(), result.name.c_str(),
                readable(result.value).c_str(), result.unit.c_str());
  std::string change = "new";
  if (before)
    for (const auto &was : before->results)
      if (was.device == result.device && was.name == result.name && was.unit == result.unit) {
        const double ratio = result.value / was.value - 1;
        const char *verdict = result.value == was.value                                ? "same"
                              : band && spread(result.value, was.value) <= *band        ? "noise"
                              : (ratio > 0) == (result.better == Better::Higher) ? "better"
                                                                                       : "worse";
        char text[160];
        std::snprintf(text, sizeof text, "%+6.1f%%  %-6s (was %s, %s", 100 * ratio, verdict,
                      readable(was.value).c_str(), before->commit.substr(0, 7).c_str());
        change = text;
        if (band) {
          std::snprintf(text, sizeof text, ", noise %.1f%%", 100 * *band);
          change += text;
        }
        change += ")";
      }
  std::cout << line << ' ' << change << std::endl;
}

std::string tail_of(const fs::path &log, size_t count) {
  std::vector<std::string> lines;
  std::istringstream in(fs::exists(log) ? read_file(log) : std::string());
  for (std::string line; std::getline(in, line);) lines.push_back(line);
  std::string out;
  for (size_t i = lines.size() > count ? lines.size() - count : 0; i < lines.size(); ++i) out += "  " + lines[i] + "\n";
  return out;
}

fs::path find_suite(fs::path from) {
  for (auto at = from; !at.empty(); at = at.parent_path()) {
    if (fs::is_directory(at / "benchmarks" / "suite")) return at / "benchmarks" / "suite";
    if (at == at.parent_path()) break;
  }
  throw UsageError("no benchmarks/suite in " + from.string() + " or its parents; run inside an intellect checkout "
                   "or name the folder");
}

fs::path checkout_of(const fs::path &suite) {
  for (auto at = suite; !at.empty(); at = at.parent_path()) {
    if (fs::is_regular_file(at / "src" / "intellect.hpp")) return at;
    if (at == at.parent_path()) break;
  }
  throw UsageError(suite.string() + " is not inside an intellect checkout (no src/intellect.hpp above it)");
}

std::vector<fs::path> programs_in(const fs::path &suite) {
  std::vector<fs::path> programs;
  for (const auto &entry : fs::directory_iterator(suite))
    if (entry.is_regular_file() && entry.path().extension() == ".cpp") programs.push_back(entry.path());
  if (programs.empty()) throw UsageError("no .cpp programs in " + suite.string());
  std::sort(programs.begin(), programs.end());
  return programs;
}

std::optional<fs::file_time_type> newest_build_time(const source_runner::BuildInfo &info, const fs::path &config) {
  std::vector<fs::path> products = info.libraries;
  products.push_back(config.parent_path() / "intellect");
  std::optional<fs::file_time_type> newest;
  for (const auto &product : products) {
    std::error_code error;
    const auto time = fs::last_write_time(product, error);
    if (!error && (!newest || time > *newest)) newest = time;
  }
  return newest;
}

std::vector<std::string> refusals(const std::optional<bench_machine::Commit> &commit, const fs::path &checkout,
                                  const source_runner::BuildInfo &info, const fs::path &config) {
  std::vector<std::string> reasons;
  if (!commit) {
    reasons.push_back(checkout.string() + " has no git commit to name (not a repository, or git is missing)");
  } else {
    if (commit->branch != "main") {
      reasons.push_back("the checkout is on branch \"" + commit->branch +
                        "\", not \"main\"; record main only so branch heads stay off main's line");
    }
    if (const auto &uncommitted = commit->uncommitted; !uncommitted.empty()) {
      std::vector<std::string> files(uncommitted.begin(), uncommitted.begin() + std::min<size_t>(5, uncommitted.size()));
      if (uncommitted.size() > 5) files.push_back("...");
      reasons.push_back("the checkout has uncommitted changes (" + join(files) + "); a recorded run names a commit");
    }
  }
  const auto built = newest_build_time(info, config);
  if (!built) {
    reasons.push_back("cannot find the build's libraries; rebuild intellect");
    return reasons;
  }
  for (const auto &entry : fs::recursive_directory_iterator(checkout / "src"))
    if (entry.is_regular_file() && entry.last_write_time() > *built) {
      reasons.push_back(fs::relative(entry.path(), checkout).string() + " is newer than the build; rebuild it");
      break;
    }
  return reasons;
}

struct Scratch {
  fs::path path = make_private_directory(fs::temp_directory_path(), "intellect-suite-");
  ~Scratch() {
    std::error_code ignored;
    fs::remove_all(path, ignored);
  }
};
}

int run(const source_runner::Settings &settings, const fs::path &suite_argument, std::string_view device) {
  const auto machine = bench_machine::machine_name();
  const auto suite = fs::weakly_canonical(fs::absolute(suite_argument.empty() ? find_suite(fs::current_path())
                                                                              : suite_argument));
  if (!fs::is_directory(suite)) throw UsageError(suite.string() + " is not a folder");
  const auto programs = programs_in(suite);
  std::vector<SuiteDevice> devices;
  for (const auto &known : suite_devices)
    if (device.empty() || device == known.name) devices.push_back(known);
  if (devices.empty()) throw UsageError("--device for --suite is cpu, cuda, nerve or webgpu");
  const bool gpu = std::any_of(devices.begin(), devices.end(), [](const SuiteDevice &d) { return d.gpu; });

  const auto config = source_runner::config_path(settings);
  const auto info = source_runner::build_info(settings);
  const auto checkout = checkout_of(suite);
  std::error_code error;
  if (std::none_of(info.includes.begin(), info.includes.end(),
                   [&](const fs::path &include) { return fs::equivalent(include, checkout / "src", error); }))
    throw UsageError("the build at " + config.parent_path().string() + " does not compile " +
                     (checkout / "src").string() + "; run the suite with that checkout's build, or pass its --config");
  const Mode mode = info.build_type == "Release" ? Mode::Measure : Mode::Rehearse;
  const auto commit = bench_machine::commit(checkout, suite);
  if (mode == Mode::Measure)
    if (const auto reasons = refusals(commit, checkout, info, config); !reasons.empty()) {
      for (const auto &reason : reasons) std::cerr << "intellect: " << reason << '\n';
      std::cerr << "intellect: nothing measured; a Debug build rehearses without these checks\n";
      return 1;
    }

  Record record{"",           machine, info.build_type, commit ? commit->id : "unknown", commit ? commit->subject : "",
                info.compiler, bench_machine::cpu_name(), "", commit && !commit->uncommitted.empty(), {}};
  const auto label = series(record);
  std::vector<std::string> names;
  for (const auto &program : programs) names.push_back(program.filename().string());
  std::cerr << "intellect: suite " << suite.string() << ": " << join(names) << '\n'
            << "intellect: " << label << ", " << (info.build_type.empty() ? "unknown build" : info.build_type) << ", "
            << record.commit.substr(0, 7) << ' ' << record.subject << (record.dirty ? " (uncommitted changes)" : "")
            << '\n';
  if (mode == Mode::Rehearse)
    std::cerr << "intellect: not a Release build: recording as \"" << label
              << "\", which never shares a line with Release runs; no locks or quiet check" << std::endl;
  const auto history_dir = history_directory();
  const bool shared = shared_through_git(history_dir);
  if (shared) pull(history_dir);
  const auto history = read_history(history_dir);
  const auto bands = noise_bands(history);
  // The band the page will show once this run is recorded: the history's,
  // widened by this run's spread from earlier clean runs at its commit.
  auto band_of = [&](const Result &result) {
    std::optional<double> band;
    if (const auto found = bands.find({label, result.device, result.name, result.unit}); found != bands.end())
      band = found->second;
    if (!record.dirty && record.commit != "unknown")
      for (const auto &old : history)
        if (series(old) == label && old.commit == record.commit && !old.dirty)
          for (const auto &was : old.results)
            if (was.device == result.device && was.name == result.name && was.unit == result.unit) {
              const double s = spread(result.value, was.value);
              if (!std::isfinite(s))
                throw std::runtime_error("noise band for " + result.name + " on " + result.device +
                                         " is not finite with " + old.file.string());
              band = std::max(band.value_or(0), s);
            }
    return band;
  };

  bench_machine::Locks locks;
  std::vector<const char *> needed{quiet_lock};
  if (gpu) needed.push_back(gpu_lock);
  if (mode == Mode::Measure)
    for (const char *lock : needed)
      if (!locks.try_take(lock)) {
        std::cerr << "intellect: " << lock << " is held by another process; nothing measured\n";
        return 75;
      }

  struct Built {
    fs::path source;
    source_runner::Program program;
  };
  std::vector<Built> built;
  bool failed = false;
  for (const auto &source : programs) {
    try {
      built.push_back({source, source_runner::compile_program(settings, source)});
    } catch (const std::exception &failure) {
      std::cerr << "intellect: " << source.filename().string() << " did not build; nothing recorded for it:\n  "
                << failure.what() << std::endl;
      failed = true;
    }
  }

  if (const auto busy = bench_machine::busy(gpu); !busy.empty()) {
    if (mode == Mode::Measure) {
      std::cerr << "intellect: machine is busy: " << join(busy) << "; nothing measured\n";
      return 75;
    }
    std::cerr << "intellect: machine is busy (" << join(busy) << "); a rehearsal continues" << std::endl;
  }
  record.time = utc_now();

  Scratch scratch;
  bool unavailable = false;
  for (const auto &target : devices) {
    const std::string name(target.name);
    const Record *before = previous(history, label, name);
    bool skipped = false;
    std::set<std::string> reported;
    for (const auto &[source, program] : built) {
      const auto stem = source.stem().string();
      const auto log = scratch.path / (stem + "-" + name + ".log");
      auto env = program.environment;
      env["VIZ"] = "0";
      const auto result =
          cli_process::run({{program.executable.string(), "--device", name}, process::Output::File, log, &env});
      if (result.signal) throw cli_process::Interrupted{result.signal};
      if (result.exit.kind == process::Exit::Kind::Exited && result.exit.value == 77) {
        std::cerr << "intellect: " << name << " is unavailable; " << (device.empty() ? "skipped it" : "nothing ran")
                  << ":\n" << tail_of(log, 3);
        unavailable = !device.empty();
        skipped = true;
        break;
      }
      if (!result.exit.success()) {
        std::cerr << "intellect: " << source.filename().string() << " failed on " << name << " ("
                  << result.exit.describe() << "); nothing recorded for it there:\n" << tail_of(log, 20);
        failed = true;
        continue;
      }
      Output output;
      try {
        output = parse_output(stem, name, read_file(log));
      } catch (const std::exception &failure) {
        std::cerr << "intellect: " << source.filename().string() << " on " << name << ": " << failure.what()
                  << "; nothing recorded for it there\n";
        failed = true;
        continue;
      }
      if (output.skipped) {
        std::cerr << "intellect: " << source.filename().string() << " has no workload for " << name << std::endl;
        continue;
      }
      for (const auto &r : output.results) {
        print_result(r, before, band_of(r));
        reported.insert(r.name);
        record.results.push_back(r);
      }
    }
    if (skipped) continue;
    if (target.gpu && record.gpu.empty()) record.gpu = bench_machine::gpu_name();
    if (!before) continue;
    std::vector<std::string> missing;
    for (const auto &was : before->results)
      if (was.device == name && !reported.count(was.name)) missing.push_back(was.name);
    if (!missing.empty())
      std::cerr << "intellect: missing since the previous run on " << name << ": " << join(missing) << std::endl;
  }

  if (mode == Mode::Measure)
    if (const auto busy = bench_machine::busy(gpu); !busy.empty()) {
      std::cerr << "intellect: machine became busy while measuring: " << join(busy) << "; nothing recorded\n";
      return 75;
    }
  if (record.results.empty()) {
    std::cerr << "intellect: nothing recorded\n";
  } else {
    const auto file = write_run(history_dir, record);
    if (shared) share(history_dir, file, "bench: " + label + " at " + record.commit.substr(0, 7));
    const auto page = history_dir / "index.html";
    write_atomically(page, render_page(read_history(history_dir), utc_now()));
    std::vector<std::string> ran;
    for (const auto &target : devices)
      if (std::any_of(record.results.begin(), record.results.end(),
                      [&](const Result &r) { return r.device == target.name; }))
        ran.emplace_back(target.name);
    std::cerr << "intellect: recorded " << join(ran) << " to " << file.string() << '\n'
              << "intellect: page " << page.string() << '\n';
  }
  return failed ? 1 : unavailable ? 77 : 0;
}

int rewrite_page() {
  const auto history = history_directory();
  if (shared_through_git(history)) pull(history);
  fs::create_directories(history);
  const auto page = history / "index.html";
  write_atomically(page, render_page(read_history(history), utc_now()));
  std::cerr << "intellect: page " << page.string() << '\n';
  return 0;
}
}
