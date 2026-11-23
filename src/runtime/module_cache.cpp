#include "runtime/module_cache.hpp"
#include "runtime/jit_internal.hpp"
#include "support/sha256.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <set>
#include <vector>

namespace fs = std::filesystem;

namespace module_cache {
namespace {
constexpr std::string_view magic = "intellect-jit-1\n";
constexpr size_t hex_digest = 64;
constexpr size_t header = magic.size() + hex_digest + 1;
constexpr std::uintmax_t limit = std::uintmax_t{512} << 20;
constexpr auto stale_temp = std::chrono::hours(1);
constexpr std::string_view temp_prefix = ".tmp-";

bool is_hex(std::string_view name, size_t digits) {
  return name.size() == digits && name.find_first_not_of("0123456789abcdef") == name.npos;
}

bool is_key(std::string_view name) { return is_hex(name, hex_digest); }

bool is_old_ptx_temp(std::string_view name) {
  if (!name.starts_with(temp_prefix)) return false;
  name.remove_prefix(temp_prefix.size());
  int groups = 0;
  for (size_t at = 0;; ++groups) {
    const auto end = std::min(name.find('-', at), name.size());
    const auto group = name.substr(at, end - at);
    if (group.empty() || group.find_first_not_of("0123456789abcdef") != group.npos) return false;
    if (end == name.size()) return groups == 2;
    at = end + 1;
  }
}

// The PTX cache wrote these before it moved to these records (#193), each
// staged in a .tmp-<hex>-<hex>-<hex> directory; nothing reads them.
bool is_old_ptx(std::string_view name) {
  constexpr std::string_view suffix = ".ptx-cache";
  return name.ends_with(suffix) && is_hex(name.substr(0, name.size() - suffix.size()), 16);
}

std::optional<std::string> read_file(const fs::path &file) {
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (!in || size < 0)
    return std::nullopt;
  std::string bytes(static_cast<size_t>(size), '\0');
  if (!in.seekg(0) || !in.read(bytes.data(), size))
    return std::nullopt;
  return bytes;
}

std::optional<std::string> parse(std::string_view record) {
  if (record.size() <= header || !record.starts_with(magic) || record[header - 1] != '\n')
    return std::nullopt;
  const auto module = record.substr(header);
  if (sha256::text(module) != record.substr(magic.size(), hex_digest))
    return std::nullopt;
  return std::string(module);
}

void trim(const fs::path &directory) {
  struct Record {
    fs::file_time_type used;
    std::uintmax_t size;
    fs::path path;
  };
  std::vector<Record> records;
  std::uintmax_t total = 0;
  const auto now = fs::file_time_type::clock::now();
  std::error_code ec;
  for (const auto &item : fs::directory_iterator(directory, ec)) {
    const auto name = item.path().filename().string();
    const auto used = item.last_write_time(ec);
    if (ec)
      continue;
    if (is_old_ptx(name)) {
      fs::remove(item.path(), ec);
    } else if (name.starts_with(temp_prefix)) {
      if (now - used > stale_temp) {
        if (is_old_ptx_temp(name) && !item.is_symlink(ec) && item.is_directory(ec))
          fs::remove(item.path() / "entry", ec);
        fs::remove(item.path(), ec);
      }
    } else if (is_key(name) && item.is_regular_file(ec)) {
      const auto size = item.file_size(ec);
      if (ec)
        continue;
      records.push_back({used, size, item.path()});
      total += size;
    }
  }
  std::sort(records.begin(), records.end(),
            [](const Record &a, const Record &b) { return a.used < b.used; });
  for (const auto &record : records) {
    if (total <= limit)
      break;
    if (fs::remove(record.path, ec))
      total -= record.size;
  }
}

bool first_store(const fs::path &directory) {
  static std::mutex mutex;
  static std::set<fs::path> stored;
  std::lock_guard lock(mutex);
  return stored.insert(directory).second;
}
}

std::optional<std::string> load(const fs::path &directory, std::string_view key) noexcept {
  try {
    const auto path = directory / key;
    std::error_code ec;
    const auto status = fs::status(path, ec);
    if (!fs::exists(status))
      return std::nullopt;
    if (fs::is_regular_file(status))
      if (const auto record = read_file(path))
        if (auto module = parse(*record)) {
          fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
          return module;
        }
    fs::remove(path, ec);
  } catch (...) {
  }
  return std::nullopt;
}

void store(const fs::path &directory, std::string_view key, const fs::path &module) noexcept {
  try {
    if (const auto bytes = read_file(module))
      store_bytes(directory, key, *bytes);
  } catch (...) {
  }
}

void store_bytes(const fs::path &directory, std::string_view key, std::string_view bytes) noexcept {
  try {
    const auto digest = sha256::text(bytes);
    std::error_code ec;
    fs::create_directories(directory, ec);
    const auto temp = directory / (std::string(temp_prefix) + jit_detail::random_hex());
    std::ofstream out(temp, std::ios::binary);
    out << magic << digest << '\n' << bytes;
    out.close();
    if (out)
      fs::rename(temp, directory / key, ec);
    if (!out || ec)
      fs::remove(temp, ec);
    if (first_store(directory))
      trim(directory);
  } catch (...) {
  }
}
}
