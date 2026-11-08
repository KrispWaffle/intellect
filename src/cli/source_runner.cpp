#include "cli/source_runner.hpp"
#include "cli/hash.hpp"
#include "support/json.hpp"
#include "cli/list.hpp"
#include "cli/object.hpp"
#include "cli/process.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>

namespace fs = std::filesystem;
using json::Value;
using Environment = cli_process::Environment;

namespace source_runner {
namespace {
// Bump when the compile or cache procedure changes, so older entries miss.
constexpr std::string_view cache_format = "intellect-source-cache-2";
constexpr auto stale_after = std::chrono::hours(1);
constexpr const char *capture_variables[]{"INTELLECT_CAPTURE_MODE", "INTELLECT_CAPTURE_REPORT",
                                          "INTELLECT_CAPTURE_WARMUPS", "INTELLECT_CAPTURE_SAMPLES",
                                          "INTELLECT_CAPTURE_KERNEL", "INTELLECT_CAPTURE_FORMAT",
                                          "INTELLECT_CAPTURE_TRACE"};

// Ctrl+C during compilation; the CLI exits as a shell would after SIGINT.
struct Interrupted {};

std::string read_file(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  return {std::istreambuf_iterator<char>(in), {}};
}

void write_file(const fs::path &path, std::string_view text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
  if (!out.flush()) throw std::runtime_error("cannot write " + path.string());
}

std::string random_hex(size_t bytes) {
  static std::random_device device;
  static constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (size_t i = 0; i < bytes; ++i) {
    const auto value = device();
    out += digits[(value >> 4) & 15];
    out += digits[value & 15];
  }
  return out;
}

bool is_hex(std::string_view text, size_t size) {
  return text.size() == size && text.find_first_not_of("0123456789abcdef") == text.npos;
}

std::optional<std::string> environment(const char *name) {
  if (const char *value = std::getenv(name)) return std::string(value);
  return std::nullopt;
}

// A directory removed with its contents when this goes out of scope.
struct ScratchDirectory {
  fs::path path;
  explicit ScratchDirectory(const fs::path &parent, std::string_view prefix) {
    fs::create_directories(parent);
    for (;;) {
      path = parent / (std::string(prefix) + random_hex(8));
      if (fs::create_directory(path)) return;
    }
  }
  ScratchDirectory(const ScratchDirectory &) = delete;
  ScratchDirectory &operator=(const ScratchDirectory &) = delete;
  ~ScratchDirectory() {
    std::error_code ignored;
    if (!path.empty()) fs::remove_all(path, ignored);
  }
};

// --- Manifest ---------------------------------------------------------------

struct Manifest {
  fs::path path;
  std::string digest;
  std::string cxx, compiler_id, compiler_frontend, compiler_version;
  std::string vcvarsall, vcvars_arch, vswhere, jit_cc, jit_clang;
  std::vector<std::string> flags, link_flags, includes, definitions, links, libraries, runtime_dirs;

  // MSVC, or clang-cl, which takes MSVC options.
  bool msvc_style() const { return compiler_id == "MSVC" || compiler_frontend == "MSVC"; }
};

Manifest load_manifest(const fs::path &path) {
  const std::string contents = read_file(path);
  std::map<std::string, Value> values;
  std::istringstream lines(contents);
  for (std::string line; std::getline(lines, line);) {
    const auto first = line.find_first_not_of(" \t\r");
    if (first == line.npos || line[first] == '#') continue;
    const auto split = line.find('=');
    if (split == line.npos) throw std::runtime_error("expected 'key = value' in " + path.string());
    auto key = line.substr(first, split - first);
    key.erase(key.find_last_not_of(" \t") + 1);
    if (values.count(key)) throw std::runtime_error("duplicate manifest key: " + key);
    values.emplace(key, json::parse(std::string_view(line).substr(split + 1)));
  }
  auto field = [&](const char *key) -> const Value & {
    const auto found = values.find(key);
    if (found == values.end()) throw std::runtime_error(std::string("manifest is missing ") + key);
    return found->second;
  };
  auto text = [&](const char *key) {
    const auto &value = field(key);
    if (!value.is(Value::Kind::String)) throw std::runtime_error(std::string("manifest ") + key + " must be a string");
    return value.text;
  };
  // Entries beginning with ./ or ../ are relative to the manifest, so an
  // installed tree can move.
  auto list = [&](const char *key) {
    std::vector<std::string> out;
    const auto &value = field(key);
    if (!value.is(Value::Kind::Array)) throw std::runtime_error(std::string("manifest ") + key + " must be a list");
    for (const auto &item : value.items) {
      if (!item.is(Value::Kind::String)) throw std::runtime_error(std::string("manifest ") + key + " must list strings");
      if (item.text.empty()) continue; // an empty generator-expression list
      out.push_back(item.text.starts_with("./") || item.text.starts_with("../")
                        ? (path.parent_path() / item.text).lexically_normal().string()
                        : item.text);
    }
    return out;
  };
  const auto &schema = field("schema");
  if (!schema.is(Value::Kind::Number) || schema.number != 2)
    throw std::runtime_error("unsupported intellect.toml schema; reconfigure Intellect");
  Manifest m;
  m.path = path;
  m.digest = cli_hash::text(contents);
  m.cxx = text("cxx");
  m.compiler_id = text("compiler_id");
  m.compiler_frontend = text("compiler_frontend");
  m.compiler_version = text("compiler_version");
  m.vcvarsall = text("vcvarsall");
  m.vcvars_arch = text("vcvars_arch");
  m.vswhere = text("vswhere");
  m.jit_cc = text("jit_cc");
  m.jit_clang = text("jit_clang");
  m.flags = list("flags");
  m.link_flags = list("link_flags");
  m.includes = list("includes");
  m.definitions = list("definitions");
  m.links = list("links");
  m.libraries = list("libraries");
  m.runtime_dirs = list("runtime_dirs");
  if (m.compiler_id != "GNU" && m.compiler_id != "Clang" && m.compiler_id != "AppleClang" && m.compiler_id != "MSVC")
    throw std::runtime_error("the source runner supports GCC, Clang, AppleClang, clang-cl, and MSVC, not " +
                             m.compiler_id);
  return m;
}

// The recorded compiler, or one with the same name on PATH for an installed
// tree on another machine. Its identity is checked before compiling.
fs::path compiler_path(const Manifest &m) {
  if (fs::is_regular_file(m.cxx)) return m.cxx;
  if (auto found = cli_process::find_program(fs::path(m.cxx).filename().string()); !found.empty()) return found;
  throw std::runtime_error("cannot find the recorded C++ compiler " + m.cxx + "; reconfigure Intellect");
}

Environment execution_environment(const Manifest &m) {
  auto env = cli_process::current_environment();
#ifdef _WIN32
  const char separator = ';';
#else
  const char separator = ':';
#endif
  std::string path = fs::path(m.cxx).parent_path().string();
  for (const auto &directory : m.runtime_dirs) path += separator + directory;
  if (const auto old = env.find("PATH"); old != env.end()) path += separator + old->second;
  env["PATH"] = path;
  for (const char *name : capture_variables) env.erase(name);
  return env;
}

#ifdef _WIN32
std::string utf16_file(const fs::path &path) {
  const std::string bytes = read_file(path);
  std::wstring text;
  for (size_t i = 0; i + 1 < bytes.size(); i += 2)
    text += static_cast<wchar_t>(static_cast<unsigned char>(bytes[i]) | static_cast<unsigned char>(bytes[i + 1]) << 8);
  return fs::path(text).string();
}
#endif

// The recorded Developer Prompt environment for MSVC and clang-cl.
void add_msvc_environment(const Manifest &m, Environment &env, const fs::path &scratch) {
#ifdef _WIN32
  if (m.vcvarsall.empty()) return;
  if (!fs::is_regular_file(m.vcvarsall)) {
    if (env.count("INCLUDE")) return; // already a Developer Prompt
    throw std::runtime_error("cannot find the recorded " + m.vcvarsall +
                             "; reconfigure Intellect or run from a Developer Command Prompt");
  }
  if (m.vcvarsall.find_first_of("\"%\r\n&|<>^") != std::string::npos)
    throw std::runtime_error("unsupported character in recorded vcvarsall path");
  if (m.vcvars_arch != "x64" && m.vcvars_arch != "x86" && m.vcvars_arch != "amd64_arm64")
    throw std::runtime_error("unsupported recorded MSVC architecture");
  if (!m.vswhere.empty()) env["PATH"] = fs::path(m.vswhere).parent_path().string() + ";" + env["PATH"];
  const auto shell = env.count("COMSPEC") ? env["COMSPEC"] : std::string("cmd.exe");
  const auto log = scratch / "vcvars.txt";
  // /u makes `set` write UTF-16, so values outside the console code page survive.
  const auto result = cli_process::run(
      {shell, "/d /u /s /c \"\"" + m.vcvarsall + "\" " + m.vcvars_arch + " >nul && set\""},
      cli_process::Output::File, &env, log, true);
  if (result.interrupted) throw Interrupted{};
  if (result.status) throw std::runtime_error("cannot prepare the MSVC environment with " + m.vcvarsall);
  std::istringstream lines(utf16_file(log));
  for (std::string line; std::getline(lines, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const auto split = line.find('=', 1);
    if (split != line.npos) env[line.substr(0, split)] = line.substr(split + 1);
  }
#else
  (void)m, (void)env, (void)scratch;
#endif
}

// Fails unless `cxx` reports the recorded compiler family and version.
void check_identity(const Manifest &m, const fs::path &cxx, const Environment &env, const fs::path &scratch) {
  const auto log = scratch / "identity.txt";
  const auto result = cli_process::run({cxx.string(), m.compiler_id == "MSVC" ? "/Bv" : "--version"},
                                       cli_process::Output::File, &env, log);
  if (result.interrupted) throw Interrupted{};
  const auto identity = read_file(log);
  // CMake versions can carry a fourth component, such as AppleClang's build
  // number, that the compiler does not print.
  std::string version = m.compiler_version;
  for (int dots = 0, i = 0; i < static_cast<int>(version.size()); ++i)
    if (version[i] == '.' && ++dots == 3) version.resize(i);
  const bool family = m.compiler_id == "MSVC"         ? identity.find("Microsoft") != identity.npos
                      : m.compiler_id == "AppleClang" ? identity.find("Apple clang") != identity.npos
                      : m.compiler_id == "Clang"      ? identity.find("clang") != identity.npos
                                                      : identity.find("g++") != identity.npos ||
                                                       identity.find("gcc") != identity.npos ||
                                                       identity.find("GCC") != identity.npos ||
                                                       identity.find("Free Software Foundation") != identity.npos;
  if (!family || identity.find(version) == identity.npos)
    throw std::runtime_error("recorded compiler identity changed; reconfigure and rebuild Intellect");
}

// --- Cache records ----------------------------------------------------------

using Digests = std::map<std::string, std::string>;

struct Record {
  std::string entry, kind, source, config;
  std::vector<std::string> flags;
  std::string compiler_path, compiler_id, compiler_version;
  Digests inputs;       // content hashes of the source and manifest
  Digests libraries;    // size and modification time of linked build outputs
  Digests dependencies; // content hashes of the files the compiler read
};

std::string to_json(const Digests &digests) {
  std::string out = "{";
  for (const auto &[path, digest] : digests)
    out += (out.size() > 1 ? ", " : "") + json::quote(path) + ": " + json::quote(digest);
  return out + "}";
}

std::string to_json(const Record &r) {
  std::string flags = "[";
  for (const auto &flag : r.flags) flags += (flags.size() > 1 ? ", " : "") + json::quote(flag);
  return "{\"format\": " + json::quote(cache_format) + ", \"entry\": " + json::quote(r.entry) +
         ", \"kind\": " + json::quote(r.kind) + ", \"source\": " + json::quote(r.source) +
         ", \"config\": " + json::quote(r.config) + ", \"flags\": " + flags +
         "], \"compiler\": {\"path\": " + json::quote(r.compiler_path) + ", \"id\": " +
         json::quote(r.compiler_id) + ", \"version\": " + json::quote(r.compiler_version) +
         "}, \"inputs\": " + to_json(r.inputs) + ", \"libraries\": " + to_json(r.libraries) +
         ", \"dependencies\": " + to_json(r.dependencies) + "}\n";
}

Record parse_record(const fs::path &path) {
  const auto value = json::parse(read_file(path));
  auto text = [&](const Value *field, const char *what) {
    if (!field || !field->is(Value::Kind::String)) throw std::runtime_error(std::string("missing ") + what);
    return field->text;
  };
  auto digests = [&](const char *key, bool hashes) {
    const Value *field = value.find(key);
    if (!field || !field->is(Value::Kind::Object)) throw std::runtime_error(std::string("missing ") + key);
    Digests out;
    for (const auto &[file, digest] : field->members) {
      if (!fs::path(file).is_absolute() || !digest.is(Value::Kind::String) || (hashes && !is_hex(digest.text, 64)))
        throw std::runtime_error(std::string("invalid ") + key);
      out[file] = digest.text;
    }
    return out;
  };
  if (!value.is(Value::Kind::Object) || text(value.find("format"), "format") != cache_format)
    throw std::runtime_error("unsupported cache metadata");
  Record r;
  r.entry = text(value.find("entry"), "entry");
  r.kind = text(value.find("kind"), "kind");
  if (!is_hex(r.entry, 64) || (r.kind != "program" && r.kind != "kernel"))
    throw std::runtime_error("invalid cache metadata");
  r.source = text(value.find("source"), "source");
  r.config = text(value.find("config"), "config");
  if (const Value *flags = value.find("flags"); flags && flags->is(Value::Kind::Array))
    for (const auto &flag : flags->items)
      if (flag.is(Value::Kind::String)) r.flags.push_back(flag.text);
  if (const Value *compiler = value.find("compiler"); compiler && compiler->is(Value::Kind::Object)) {
    r.compiler_path = text(compiler->find("path"), "compiler path");
    r.compiler_id = text(compiler->find("id"), "compiler id");
    r.compiler_version = text(compiler->find("version"), "compiler version");
  }
  r.inputs = digests("inputs", true);
  r.libraries = digests("libraries", false);
  r.dependencies = digests("dependencies", true);
  if (r.dependencies.empty()) throw std::runtime_error("invalid cache metadata");
  return r;
}

std::string library_stamp(const fs::path &path) {
  std::error_code error;
  const auto size = fs::file_size(path, error);
  if (error) return "missing";
  const auto time = fs::last_write_time(path, error);
  if (error) return "missing";
  // libc++ counts file time in __int128, which std::to_string does not accept.
  return std::to_string(size) + ":" + std::to_string(static_cast<long long>(time.time_since_epoch().count()));
}

// The first changed or missing recorded input, or nothing when all match.
std::optional<std::string> changed_input(const Record &r, std::map<std::string, std::string> &hashes) {
  auto hash = [&](const std::string &path) -> const std::string & {
    auto [it, inserted] = hashes.try_emplace(path);
    if (inserted) {
      try {
        it->second = cli_hash::file(path);
      } catch (const std::exception &) {
        it->second = "missing";
      }
    }
    return it->second;
  };
  for (const auto *digests : {&r.inputs, &r.dependencies})
    for (const auto &[path, digest] : *digests)
      if (hash(path) != digest) return path;
  for (const auto &[path, stamp] : r.libraries)
    if (library_stamp(path) != stamp) return path;
  return std::nullopt;
}

fs::path executable_in(const fs::path &directory) {
#ifdef _WIN32
  return directory / "program.exe";
#else
  return directory / "program";
#endif
}

uint64_t directory_size(const fs::path &directory) {
  uint64_t size = 0;
  std::error_code error;
  for (fs::recursive_directory_iterator it(directory, error), end; !error && it != end; it.increment(error))
    if (std::error_code e; it->is_regular_file(e)) size += it->file_size(e);
  return size;
}

bool older_than(const fs::path &path, std::chrono::hours age) {
  std::error_code error;
  const auto time = fs::last_write_time(path, error);
  return !error && time < fs::file_time_type::clock::now() - age;
}

uint64_t cache_limit() {
  const auto text = environment("INTELLECT_CACHE_MAX_MB");
  if (!text) return 2048ull << 20;
  if (text->empty() || text->find_first_not_of("0123456789") != text->npos || text->size() > 9)
    throw UsageError("INTELLECT_CACHE_MAX_MB must be a whole number of MiB (0 disables the limit)");
  const uint64_t limit = std::stoull(*text) << 20;
  return limit ? limit : UINT64_MAX;
}

// Runs after publishing `kept` in place of `replaced` (the entry its index
// selected before, if any). Removes that entry, other builds of the same file
// with the same manifest, interrupted builds, artifacts no index selects, and,
// while the cache is above its limit, the least recently used entries. Files in
// use, such as a running Windows program, stay until a later run.
void evict(const fs::path &root, const Record &kept, const std::string &replaced, uint64_t limit) {
  const auto &keep = kept.entry;
  std::error_code error;
  if (!replaced.empty() && replaced != keep) fs::remove_all(root / replaced, error);
  std::map<std::string, fs::path> indexed; // entry -> its index
  std::vector<fs::path> entries;
  for (const auto &item : fs::directory_iterator(root, error)) {
    const auto name = item.path().filename().string();
    const auto stem = item.path().stem().string();
    if (item.path().extension() == ".json" && is_hex(stem, 64)) {
      try {
        const auto record = parse_record(item.path());
        if (record.entry != keep && record.source == kept.source && record.config == kept.config) {
          fs::remove(item.path(), error); // replaced by this build
          fs::remove_all(root / record.entry, error);
          continue;
        }
        indexed[record.entry] = item.path();
      } catch (const std::exception &) {
        fs::remove(item.path(), error); // damaged; the next build rewrites it
      }
    } else if (is_hex(name, 64)) {
      entries.push_back(item.path());
    } else if ((name.starts_with("compile-") || name.starts_with("index-")) && older_than(item.path(), stale_after)) {
      fs::remove_all(item.path(), error);
    }
  }
  struct Used {
    fs::file_time_type time;
    fs::path index, entry;
    uint64_t size;
  };
  std::vector<Used> used;
  uint64_t total = 0;
  for (const auto &entry : entries) {
    const auto name = entry.filename().string();
    const auto index = indexed.find(name);
    if (index == indexed.end() && name != keep && older_than(entry, stale_after)) {
      fs::remove_all(entry, error);
      if (!fs::exists(entry)) continue;
    }
    // Unselected artifacts still occupy the budget, even while too young to
    // remove: one may be another invocation's build awaiting its index.
    const auto size = directory_size(entry);
    total += size;
    if (index == indexed.end()) continue;
    if (name != keep) used.push_back({fs::last_write_time(index->second, error), index->second, entry, size});
  }
  std::sort(used.begin(), used.end(), [](const Used &a, const Used &b) { return a.time < b.time; });
  for (const auto &item : used) {
    if (total <= limit) break;
    fs::remove(item.index, error);
    fs::remove_all(item.entry, error);
    total -= std::min(total, item.size);
  }
}

// --- Compilation ------------------------------------------------------------

std::vector<std::string> make_dependencies(const fs::path &path) {
  std::string text = read_file(path);
  std::vector<std::string> out;
  const auto colon = text.find(": ");
  if (colon == text.npos) return out;
  std::string word;
  auto finish = [&] {
    if (word.empty()) return;
    // Make escapes each $ as $$; decode left to right, once per pair.
    for (size_t at = 0; (at = word.find("$$", at)) != word.npos; ++at) word.erase(at, 1);
    out.push_back(word);
    word.clear();
  };
  for (size_t i = colon + 2; i < text.size(); ++i) {
    const char c = text[i];
    if (c == '\\' && i + 1 < text.size()) {
      const char next = text[i + 1];
      if (next == '\n' || next == '\r') { finish(); ++i; continue; } // line continuation
      if (next == ' ' || next == '\t' || next == '#' || next == ':') { word += next; ++i; continue; }
      word += c;
      word += next;
      ++i;
    } else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      finish();
    } else {
      word += c;
    }
  }
  finish();
  return out;
}

std::vector<std::string> msvc_dependencies(const fs::path &path) {
  auto text = read_file(path);
  if (text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
  const auto value = json::parse(text);
  const Value *data = value.find("Data");
  const Value *source = data ? data->find("Source") : nullptr;
  if (!source || !source->is(Value::Kind::String)) throw std::runtime_error("invalid compiler dependency report");
  std::vector<std::string> out{source->text};
  if (const Value *includes = data->find("Includes"); includes && includes->is(Value::Kind::Array))
    for (const auto &item : includes->items)
      if (item.is(Value::Kind::String)) out.push_back(item.text);
  return out;
}

Digests hash_files(const std::vector<std::string> &files) {
  Digests out;
  for (const auto &file : files) {
    const auto path = fs::weakly_canonical(fs::path(file)).string();
    out[path] = cli_hash::file(path);
  }
  return out;
}

struct Toolchain {
  const Manifest &m;
  fs::path cxx;
  Environment env;
  fs::path scratch;
  bool verbose;

  void compile(std::vector<std::string> args, const std::string &step) const {
    args.insert(args.begin(), cxx.string());
    if (verbose) std::cerr << "intellect: " << step << ' ' << cli_process::quote_command(args) << std::endl;
    const auto log = scratch / (step + ".log");
    const auto result = cli_process::run(args, cli_process::Output::File, &env, log);
    if (result.interrupted) throw Interrupted{};
    if (result.status) {
      std::cerr << read_file(log);
      throw std::runtime_error("compiler failed with exit " + std::to_string(result.status));
    }
  }

  std::vector<std::string> source_options(const fs::path &source) const {
    std::vector<std::string> args = m.flags;
    const char *include = m.msvc_style() ? "/I" : "-I";
    const char *define = m.msvc_style() ? "/D" : "-D";
    for (const auto &dir : m.includes) args.push_back(include + dir);
    for (const auto &definition : m.definitions) args.push_back(define + definition);
    if (m.msvc_style()) {
      args.insert(args.end(), {"/FIcli/source_capture_entry.hpp", "/nologo"});
    } else {
      args.insert(args.end(), {"-include", "cli/source_capture_entry.hpp"});
    }
    args.push_back(source.string());
    return args;
  }

  // MSVC reports dependencies as JSON; GCC and every Clang driver, including
  // clang-cl, write make rules.
  bool json_dependencies() const { return m.compiler_id == "MSVC"; }

  // A make-rule dependency option, passed through clang-cl's /clang: prefix.
  std::string dependency_option(const std::string &option) const {
    return m.msvc_style() ? "/clang:" + option : option;
  }

  std::vector<std::string> dependencies(const fs::path &report) const {
    return json_dependencies() ? msvc_dependencies(report) : make_dependencies(report);
  }

  // The files the preprocessor reads, before compilation starts.
  std::vector<std::string> scan(const fs::path &source) const {
    auto args = source_options(source);
    const auto deps = scratch / (json_dependencies() ? "scan.json" : "scan.d");
    if (json_dependencies()) {
      args.insert(args.end(), {"/P", "/Fi" + (scratch / "scan.i").string(), "/sourceDependencies", deps.string()});
    } else {
      args.insert(args.end(), {dependency_option("-MM"), dependency_option("-MF" + deps.string()),
                               dependency_option("-MTsource")});
    }
    compile(args, "scan");
    return dependencies(deps);
  }

  std::vector<std::string> build(const fs::path &source, const fs::path &obj, const fs::path &executable) const {
    auto args = source_options(source);
    const auto deps = scratch / (json_dependencies() ? "deps.json" : "deps.d");
    if (m.msvc_style()) {
      args.insert(args.end(), {"/c", "/Fo" + obj.string(), "/Fd" + (scratch / "source.pdb").string()});
    } else {
      args.insert(args.end(), {"-c", "-o", obj.string()});
    }
    if (json_dependencies()) {
      args.insert(args.end(), {"/sourceDependencies", deps.string()});
    } else {
      args.insert(args.end(), {dependency_option("-MMD"), dependency_option("-MF" + deps.string()),
                               dependency_option("-MTsource")});
    }
    compile(args, "compile");
    std::vector<std::string> link = m.flags;
    link.push_back(obj.string());
    link.insert(link.end(), m.links.begin(), m.links.end());
    if (m.msvc_style()) {
      link.insert(link.end(), {"/nologo", "/Fe" + executable.string(), "/link", "/SUBSYSTEM:CONSOLE"});
    } else {
      link.insert(link.end(), {"-o", executable.string()});
    }
    link.insert(link.end(), m.link_flags.begin(), m.link_flags.end());
    compile(link, "link");
    auto files = dependencies(deps);
    if (files.empty()) throw std::runtime_error("compiler did not report source dependencies");
    return files;
  }
};

struct Built {
  fs::path executable;
  std::string kind;
};

Built build(const fs::path &source, const Manifest &m, const fs::path &root, const Environment &run_env,
            bool verbose) {
  const auto limit = cache_limit();
  const auto source_digest = cli_hash::file(source);
  Digests inputs{{source.string(), source_digest}, {m.path.string(), m.digest}};
  Digests libraries;
  for (const auto &library : m.libraries) libraries[library] = library_stamp(library);
  std::string identity = std::string(cache_format) + "\n" + to_json(inputs) + to_json(libraries);
  const auto key = cli_hash::text(identity);
  fs::create_directories(root);
  const auto index = root / (key + ".json");
  std::string replaced; // the entry this key's index selects now
  try {
    const auto previous = parse_record(index);
    replaced = previous.entry;
    std::map<std::string, std::string> hashes;
    const auto executable = executable_in(root / previous.entry);
    if (!changed_input(previous, hashes) && fs::is_regular_file(executable)) {
      if (verbose) std::cerr << "intellect: cache hit " << executable.string() << std::endl;
      std::error_code ignored;
      fs::last_write_time(index, fs::file_time_type::clock::now(), ignored); // recency for eviction
      return {executable, previous.kind};
    }
  } catch (const std::exception &) {
  }
  if (verbose) std::cerr << "intellect: cache miss " << source.string() << std::endl;

  ScratchDirectory scratch(root, "compile-");
  Toolchain tools{m, compiler_path(m), run_env, scratch.path, verbose};
  add_msvc_environment(m, tools.env, scratch.path);
  check_identity(m, tools.cxx, tools.env, scratch.path);
  // Snapshot every file the preprocessor reads before compiling, and compare
  // it afterwards: an edit during compilation, even one that keeps the file's
  // size and timestamp, fails the build instead of caching a mixed result.
  const auto before = hash_files(tools.scan(source));
  const auto obj = scratch.path / (m.msvc_style() ? "source.obj" : "source.o");
  const auto executable = executable_in(scratch.path);
  const auto after = hash_files(tools.build(source, obj, executable));
  const std::string kind = object_defines_main(obj) ? "program" : "kernel";
  bool changed = cli_hash::file(source) != source_digest;
  for (const auto &[file, digest] : after) {
    const auto found = before.find(file);
    changed = changed || found == before.end() || found->second != digest;
  }
  for (const auto &[library, stamp] : libraries) changed = changed || library_stamp(library) != stamp;
  if (changed) throw std::runtime_error("source or included files changed during compilation; rerun");

  Record record{random_hex(32), kind, source.string(), m.path.string(), m.flags, tools.cxx.string(),
                m.compiler_id, m.compiler_version, inputs, libraries, after};
  for (const auto &name : {"scan.i", "scan.json", "scan.d", "source.obj", "source.o"})
    fs::remove(scratch.path / name);
  write_file(scratch.path / "metadata.json", to_json(record));
  // Each publication owns its directory, so concurrent builds of one input
  // never replace an executable that another invocation may be running.
  const auto destination = root / record.entry;
  fs::rename(scratch.path, destination);
  scratch.path.clear();
  const auto staged = root / ("index-" + random_hex(8));
  write_file(staged, to_json(record));
  std::error_code error;
  fs::rename(staged, index, error);
  if (error) {
    // Another invocation holds the index open; its build stays selected.
    fs::remove(staged, error);
    if (!fs::is_regular_file(index)) throw std::runtime_error("cannot publish " + index.string());
  } else {
    evict(root, record, replaced, limit);
  }
  return {executable_in(destination), kind};
}

int capture_program(const fs::path &executable, std::string_view command,
                    const std::vector<std::string> &options, const std::vector<std::string> &tail,
                    Environment env) {
  std::map<std::string, std::string> values{{"--warmups", "3"}, {"--samples", "15"}, {"--format", "auto"}};
  const std::set<std::string> allowed =
      command == "emit"    ? std::set<std::string>{"--output", "--kernel"}
      : command == "bench" ? std::set<std::string>{"--warmups", "--samples", "--kernel", "--format"}
                           : std::set<std::string>{"--format"};
  for (size_t i = 0; i < options.size(); ++i) {
    const auto &option = options[i];
    if (!allowed.count(option)) {
      for (const char *graph : {"--emit", "--device", "--compiler", "--work-root", "--name", "--abi", "--no-opt",
                                "--bindings"})
        if (option == graph)
          throw UsageError(option + " does not apply to main() programs; choose the device and backend in your code");
      throw UsageError(option + " does not apply to " + std::string(command) + " for main() programs");
    }
    if (++i == options.size()) throw UsageError(option + " needs a value");
    const auto &value = options[i];
    if (option == "--warmups" || option == "--samples" || option == "--kernel") {
      const long long minimum = option == "--warmups" ? 0 : 1;
      const long long maximum = option == "--kernel" ? 2147483647 : 10000;
      if (value.empty() || value.size() > 10 || value.find_first_not_of("0123456789") != value.npos ||
          std::stoll(value) < minimum || std::stoll(value) > maximum)
        throw UsageError(option + " is out of range");
    }
    values[option] = value;
  }
  const bool table = command != "emit" && (values["--format"] == "table" ||
                                           (values["--format"] == "auto" && cli_process::stdout_is_terminal()));
  ScratchDirectory directory(fs::temp_directory_path(), "intellect-capture-");
  const auto report = directory.path / "report";
  const auto failure = directory.path / "report.error";
  env["INTELLECT_CAPTURE_MODE"] = std::string(command);
  env["INTELLECT_CAPTURE_REPORT"] = report.string();
  env["INTELLECT_CAPTURE_FORMAT"] = table ? "table" : "csv";
  env["INTELLECT_CAPTURE_WARMUPS"] = values["--warmups"];
  env["INTELLECT_CAPTURE_SAMPLES"] = values["--samples"];
  if (values.count("--kernel")) env["INTELLECT_CAPTURE_KERNEL"] = values["--kernel"];
  const auto viz = env.find("VIZ"), viz_path = env.find("VIZ_PATH");
  if (command == "profile" && viz != env.end() && !viz->second.empty() && viz->second != "0" &&
      viz_path != env.end() && !viz_path->second.empty()) {
    // The capture library writes the trace with the profile attached; VIZ=1
    // would also make the program serve or rewrite it at exit.
    env["INTELLECT_CAPTURE_TRACE"] = fs::absolute(viz_path->second).string();
    env["VIZ"] = "0";
  }
  if (table) std::cerr << "Program output\n--------------" << std::endl;
  std::vector<std::string> args{executable.string()};
  args.insert(args.end(), tail.begin(), tail.end());
  const auto result = cli_process::run(args, cli_process::Output::ToStderr, &env);
  if (table) std::cerr << std::endl;
  if (result.status) {
    if (fs::exists(failure)) std::cerr << "intellect: " << read_file(failure) << std::endl;
    return result.status;
  }
  if (fs::exists(failure)) throw std::runtime_error(read_file(failure));
  std::error_code error;
  if (!fs::is_regular_file(report) || fs::file_size(report, error) == 0) {
    const char *required = command == "emit" || command == "inspect" ? "compilations" : "supported calls";
    throw std::runtime_error("no kernels captured on the main thread; " + std::string(command) + " needs " + required);
  }
  if (values.count("--output")) {
    fs::copy_file(report, values["--output"], fs::copy_options::overwrite_existing);
  } else {
    std::cout << read_file(report) << std::flush;
  }
  return 0;
}

// --- Listing ----------------------------------------------------------------

std::string readable_size(double value) {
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

std::string clean(std::string text) {
  std::string out;
  for (char c : text) out += c == '\n' ? "\\n" : c == '\r' ? "\\r" : c == '\t' ? "\\t" : std::string(1, c);
  return out;
}

void wrapped(const std::string &text, size_t width, const std::string &indent = "") {
  std::istringstream words(clean(text));
  std::string line = indent;
  for (std::string word; words >> word;) {
    if (line.size() > indent.size() && line.size() + 1 + word.size() > width) {
      std::cout << line << '\n';
      line = indent;
    }
    line += (line.size() > indent.size() ? " " : "") + word;
  }
  if (line.size() > indent.size()) std::cout << line << '\n';
}

struct CacheRow {
  std::string entry, source, kind, compiler, config, flags, status, reason;
  uint64_t bytes = 0;
};

void print_cache_table(const fs::path &root, const std::vector<CacheRow> &rows) {
  size_t width = 100;
  if (const auto columns = environment("COLUMNS"); columns && !columns->empty() &&
                                                   columns->find_first_not_of("0123456789") == columns->npos &&
                                                   columns->size() < 6)
    width = std::clamp<size_t>(std::stoul(*columns), 40, 100);
  static constexpr const char *states[]{"valid", "stale", "missing", "invalid", "unindexed", "unknown"};
  auto rank = [](const std::string &status) {
    return std::find(std::begin(states), std::end(states), status) - std::begin(states);
  };
  std::cout << "Program cache\n\n";
  wrapped("Location: " + root.string(), width);
  if (rows.empty()) {
    std::cout << '\n';
    wrapped("No cached programs. Entries appear after running a C++ file.", width);
    return;
  }
  uint64_t total = 0;
  for (const auto &row : rows) total += row.bytes;
  wrapped(std::to_string(rows.size()) + (rows.size() == 1 ? " item" : " items") + "  |  " +
              readable_size(static_cast<double>(total)) + " listed size",
          width);
  std::string counts;
  for (const char *state : states) {
    const auto count = std::count_if(rows.begin(), rows.end(), [&](const CacheRow &r) { return r.status == state; });
    if (count) counts += (counts.empty() ? "" : "  |  ") + std::to_string(count) + " " + state;
  }
  wrapped(counts, width);

  std::map<std::string, std::vector<const CacheRow *>> groups;
  for (const auto &row : rows) groups[row.source].push_back(&row);
  std::vector<std::string> order;
  for (const auto &[source, _] : groups) order.push_back(source);
  auto folded = [](std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text;
  };
  std::sort(order.begin(), order.end(), [&](const std::string &a, const std::string &b) {
    return std::pair(a == "unknown", folded(a)) < std::pair(b == "unknown", folded(b));
  });
  for (const auto &source : order) {
    auto entries = groups[source];
    uint64_t bytes = 0;
    for (const auto *row : entries) bytes += row->bytes;
    std::string label = source == "unknown" ? "Source unknown" : source;
    if (source != "unknown") {
      std::error_code error;
      const auto relative = fs::path(source).lexically_relative(fs::current_path(error));
      if (!relative.empty() && !relative.string().starts_with("..")) label = relative.string();
    }
    std::cout << '\n';
    wrapped(label + "  (" + std::to_string(entries.size()) + (entries.size() == 1 ? " item, " : " items, ") +
                readable_size(static_cast<double>(bytes)) + ")",
            width);
    std::cout << "  ID prefix     Status          Size\n  ------------  ---------  ---------\n";
    std::sort(entries.begin(), entries.end(), [&](const CacheRow *a, const CacheRow *b) {
      return std::pair(rank(a->status), a->entry) < std::pair(rank(b->status), b->entry);
    });
    for (const auto *row : entries) {
      std::string status = row->status;
      status[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(status[0])));
      char line[128];
      std::snprintf(line, sizeof line, "  %-12s  %-9s  %9s", row->entry.substr(0, 12).c_str(), status.c_str(),
                    readable_size(static_cast<double>(row->bytes)).c_str());
      std::cout << line << '\n';
      auto reason = row->reason;
      if (reason.starts_with("changed or missing: "))
        reason = "Changed or missing: " + fs::path(reason.substr(20)).filename().string();
      if (!reason.empty()) wrapped(reason, width, "    ");
    }
  }
  std::cout << '\n';
  if (std::any_of(rows.begin(), rows.end(), [](const CacheRow &r) { return r.status == "stale"; }))
    wrapped("Stale entries will be rebuilt when the program next runs.", width);
  wrapped("Use --format csv for full IDs, paths, compiler details, and flags.", width);
}
} // namespace

fs::path config_path(const Settings &settings) {
  if (!settings.config.empty()) return fs::weakly_canonical(fs::absolute(settings.config)).make_preferred();
  const auto directory = cli_process::current_executable().parent_path();
  // The build tree keeps it beside the executable; an installed tree in lib/.
  for (const auto &candidate : {directory / "intellect.toml", directory / ".." / "lib" / "intellect" / "intellect.toml"})
    if (fs::is_regular_file(candidate)) return fs::weakly_canonical(candidate);
  return directory / "intellect.toml";
}

fs::path cache_path(const Settings &settings) {
  if (!settings.cache.empty()) return fs::weakly_canonical(fs::absolute(settings.cache)).make_preferred();
#ifdef _WIN32
  if (const auto local = environment("LOCALAPPDATA"); local && !local->empty())
    return fs::path(*local) / "intellect" / "cache";
#elif defined(__APPLE__)
  if (const auto home = environment("HOME"); home && !home->empty())
    return fs::path(*home) / "Library" / "Caches" / "intellect";
#else
  if (const auto xdg = environment("XDG_CACHE_HOME"); xdg && fs::path(*xdg).is_absolute())
    return fs::path(*xdg) / "intellect";
  if (const auto home = environment("HOME"); home && !home->empty())
    return fs::path(*home) / ".cache" / "intellect";
#endif
  return fs::temp_directory_path() / "intellect-cache";
}

int run(const Settings &settings, std::string_view command, const fs::path &file,
        const std::vector<std::string> &program_options, const std::vector<std::string> &kernel_args,
        const std::vector<std::string> &tail) {
  std::error_code error;
  const auto source = fs::canonical(file, error);
  if (error) {
    auto reason = error.message();
    while (!reason.empty() && (reason.back() == '.' || std::isspace(static_cast<unsigned char>(reason.back()))))
      reason.pop_back();
    std::string message = "cannot open " + file.string() + ": " + reason;
#ifdef _WIN32
    if (fs::absolute(file, error).native().size() >= 260)
      message += "; Windows limits paths to 260 characters unless long paths are enabled "
                 "(LongPathsEnabled), which MSVC also needs, so enable them or move the file";
#endif
    throw std::runtime_error(message);
  }
  const auto manifest = load_manifest(config_path(settings));
  const auto env = execution_environment(manifest);
  Built built;
  try {
    built = build(source, manifest, cache_path(settings), env, settings.verbose);
  } catch (const Interrupted &) {
    std::cerr << "intellect: interrupted" << std::endl;
    return 130;
  }
  if (built.kind == "program") {
    if (command != "run") return capture_program(built.executable, command, program_options, tail, env);
    if (!program_options.empty())
      throw UsageError("kernel options do not apply to main() programs; choose execution settings in your code");
  } else if (!tail.empty()) {
    throw UsageError("kernel targets take no arguments after the target; put kernel options before it");
  }
  std::vector<std::string> args{built.executable.string()};
  if (built.kind == "kernel") args.insert(args.end(), kernel_args.begin(), kernel_args.end());
  args.insert(args.end(), tail.begin(), tail.end());
  return cli_process::run(args, cli_process::Output::Inherit, &env).status;
}

int export_program(const Settings &settings, const fs::path &file, const fs::path &output,
                   const std::vector<std::string> &tail) {
  const auto source = fs::canonical(file);
  const auto manifest = load_manifest(config_path(settings));
  auto env = execution_environment(manifest);
  Built built;
  try {
    built = build(source, manifest, cache_path(settings), env, settings.verbose);
  } catch (const Interrupted &) {
    std::cerr << "intellect: interrupted" << std::endl;
    return 130;
  }
  if (built.kind != "program") throw UsageError("export needs a program with main()");
  const auto destination = fs::absolute(output).lexically_normal();
  if (fs::exists(destination) && !fs::is_directory(destination))
    throw UsageError("--output " + output.string() + " is not a directory");
  fs::create_directories(destination.parent_path());
  ScratchDirectory staging(destination.parent_path(), ".intellect-export-");
  env["INTELLECT_EXPORT_DIR"] = staging.path.string();
  // An inherited VIZ=1 would make the program serve its trace at exit and
  // never return.
  env["VIZ"] = "0";
  std::vector<std::string> args{built.executable.string()};
  args.insert(args.end(), tail.begin(), tail.end());
  const auto status = cli_process::run(args, cli_process::Output::Inherit, &env).status;
  if (status) return status;
  if (fs::is_empty(staging.path))
    throw std::runtime_error("the program exported nothing; it should call export_webgpu(kernel, "
                             "webgpu_export_directory(), ...) when webgpu_export_directory() is not empty");
  fs::create_directories(destination);
  size_t files = 0;
  for (const auto &entry : fs::recursive_directory_iterator(staging.path)) {
    const auto target = destination / fs::relative(entry.path(), staging.path);
    if (entry.is_directory()) {
      fs::create_directories(target);
    } else {
      std::error_code copy_error;
      fs::copy_file(entry.path(), target, fs::copy_options::overwrite_existing, copy_error);
      if (copy_error)
        throw std::runtime_error("cannot replace " + target.string() + ": " + copy_error.message() +
                                 "; close programs that have it open, such as a web server serving " +
                                 destination.string() + ", and export again");
      ++files;
    }
  }
  std::cerr << "intellect: exported " << files << " files to " << destination.string() << std::endl;
  return 0;
}

int doctor(const Settings &settings) {
  const auto config = config_path(settings);
  const auto cache = cache_path(settings);
  std::cout << "Config: " << config.string() << '\n';
  std::cout << "Source cache: " << cache.string() << " (" << (fs::is_directory(cache) ? "exists" : "not created")
            << ")\n";
  std::vector<std::string> failures;
  if (fs::exists(cache) && !fs::is_directory(cache)) failures.push_back("cache path is not a directory: " + cache.string());
  try {
    const auto m = load_manifest(config);
    std::cout << "Source compiler: " << m.cxx << " (" << m.compiler_id << ' ' << m.compiler_version << ")\n";
    try {
      ScratchDirectory scratch(fs::temp_directory_path(), "intellect-doctor-");
      check_identity(m, compiler_path(m), execution_environment(m), scratch.path);
      std::cout << "Compiler identity: matches config\n";
    } catch (const std::exception &e) {
      failures.push_back(std::string("source compiler unavailable: ") + e.what());
    }
    for (const auto &library : m.libraries)
      if (!fs::is_regular_file(library)) failures.push_back("missing library: " + library + "; rebuild Intellect");
    for (const auto &include : m.includes)
      if (!fs::is_directory(include))
        failures.push_back("missing include directory: " + include + "; rebuild Intellect");
    if (!m.vcvarsall.empty() && !fs::is_regular_file(m.vcvarsall))
      failures.push_back("missing vcvarsall: " + m.vcvarsall + "; reconfigure the toolchain");
    std::cout << "Recorded native JIT: " << (m.jit_cc.empty() ? "PATH lookup" : m.jit_cc) << '\n';
    std::cout << "Recorded LLVM JIT: " << (m.jit_clang.empty() ? "PATH lookup" : m.jit_clang) << '\n';
    if (failures.empty()) std::cout << "Source runner: recorded tools and build files found (no compilation probe)\n";
  } catch (const std::exception &e) {
    failures.push_back(std::string("cannot load generated config: ") + e.what() + "; reconfigure Intellect");
  }
  for (const auto &failure : failures) std::cout << "FAIL: " << failure << '\n';
  return failures.empty() ? 0 : 1;
}

int list_cache(const Settings &settings, std::string_view format) {
  const auto root = cache_path(settings);
  std::map<std::string, Record> records; // entry -> record from its index
  std::map<std::string, std::string> damaged;
  std::set<std::string> entries;
  if (fs::exists(root)) {
    if (!fs::is_directory(root)) throw std::runtime_error("cache path is not a directory: " + root.string());
    for (const auto &item : fs::directory_iterator(root)) {
      const auto name = item.path().filename().string();
      if (item.is_directory() && is_hex(name, 64)) {
        entries.insert(name);
      } else if (item.path().extension() == ".json" && is_hex(item.path().stem().string(), 64)) {
        try {
          auto record = parse_record(item.path());
          records[record.entry] = std::move(record);
        } catch (const std::exception &e) {
          damaged[name] = e.what();
        }
      }
    }
  }
  for (const auto &[entry, _] : records) entries.insert(entry);
  std::vector<CacheRow> rows;
  std::map<std::string, std::string> hashes;
  for (const auto &entry : entries) {
    const auto directory = root / entry;
    std::optional<Record> record;
    if (const auto found = records.find(entry); found != records.end()) record = found->second;
    CacheRow row{entry, "unknown", "unknown", "unknown", "unknown", "[]", "unknown", ""};
    if (fs::is_regular_file(directory / "metadata.json")) {
      try {
        record = parse_record(directory / "metadata.json");
        if (record->entry != entry) throw std::runtime_error("entry does not match its directory");
      } catch (const std::exception &e) {
        record.reset();
        row.reason = std::string("invalid metadata: ") + e.what();
      }
    }
    if (record) {
      row.status = "valid";
      if (const auto changed = changed_input(*record, hashes)) {
        row.status = "stale";
        row.reason = "changed or missing: " + *changed;
      } else if (!records.count(entry)) {
        row.status = "unindexed";
        row.reason = "inputs match, but no cache index selects this entry";
      }
      row.source = record->source;
      row.kind = record->kind;
      row.compiler = record->compiler_id + " " + record->compiler_version + " " + record->compiler_path;
      row.config = record->config;
      row.flags = "[";
      for (const auto &flag : record->flags) row.flags += (row.flags.size() > 1 ? ", " : "") + json::quote(flag);
      row.flags += "]";
    } else if (row.reason.empty()) {
      row.reason = "no build metadata";
    }
    if (!fs::is_regular_file(executable_in(directory))) {
      row.status = "missing";
      row.reason = "cached executable is missing";
    }
    row.bytes = directory_size(directory);
    rows.push_back(std::move(row));
  }
  for (const auto &[name, reason] : damaged) {
    std::error_code error;
    rows.push_back({name, "unknown", "unknown", "unknown", "unknown", "[]", "invalid", reason,
                    fs::file_size(root / name, error)});
  }
  if (format == "table" || (format == "auto" && cli_process::stdout_is_terminal())) {
    print_cache_table(root, rows);
    return 0;
  }
  std::vector<std::vector<std::string>> table;
  for (const auto &r : rows)
    table.push_back({r.entry, r.source, r.kind, r.compiler, r.config, r.flags, r.status, r.reason,
                     std::to_string(r.bytes)});
  cli_list::print_rows("", {"entry", "source", "kind", "compiler", "config", "flags", "status", "reason", "bytes"},
                       table, "csv");
  return 0;
}

int clean_cache(const Settings &settings) {
  const auto root = cache_path(settings);
  size_t removed = 0, kept = 0;
  uint64_t bytes = 0;
  if (fs::is_directory(root)) {
    for (const auto &item : fs::directory_iterator(root)) {
      const auto name = item.path().filename().string();
      const bool ours = is_hex(name, 64) || (item.path().extension() == ".json" && is_hex(item.path().stem().string(), 64)) ||
                        name.starts_with("compile-") || name.starts_with("index-");
      if (!ours) continue;
      const bool entry = is_hex(name, 64);
      const auto size = entry ? directory_size(item.path()) : 0;
      std::error_code error;
      fs::remove_all(item.path(), error);
      if (!entry) continue;
      if (error || fs::exists(item.path())) {
        ++kept;
      } else {
        ++removed;
        bytes += size;
      }
    }
  }
  std::cout << "Removed " << removed << (removed == 1 ? " cached program" : " cached programs") << " ("
            << readable_size(static_cast<double>(bytes)) << ") from " << root.string() << '\n';
  if (kept) std::cout << kept << (kept == 1 ? " entry is" : " entries are") << " in use and stayed\n";
  return 0;
}
} // namespace source_runner
