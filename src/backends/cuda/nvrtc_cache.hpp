#ifndef CUDA_NVRTC_CACHE_HPP
#define CUDA_NVRTC_CACHE_HPP

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cuda_detail {
// The filename hash is only an index. Every hit checks the complete identity,
// including source bytes, before returning PTX. The checksum detects damaged
// records; this cache is local build data, not an untrusted artifact format.
class NvrtcCache {
public:
  static std::string identity(std::string_view source, std::span<const std::string> options,
                              int major, int minor, std::string_view build) {
    std::string result = "intellect-nvrtc-1\n";
    for (const auto &field : {std::to_string(major), std::to_string(minor), std::string(build)})
      append(result, field);
    append(result, std::to_string(options.size()));
    for (const auto &option : options) append(result, option);
    append(result, source);
    return result;
  }

  static std::filesystem::path path(const std::filesystem::path &directory,
                                     std::string_view key) {
    std::ostringstream name;
    name << std::hex << std::setfill('0') << std::setw(16) << checksum(key) << ".ptx-cache";
    return directory / name.str();
  }

  static std::optional<std::vector<char>> load(const std::filesystem::path &directory,
                                               std::string_view key) {
    if (directory.empty()) return std::nullopt;
    const auto entry = path(directory, key);
    if (!std::filesystem::exists(entry)) return std::nullopt;
    std::ifstream input(entry, std::ios::binary);
    if (!input) fail("cannot read", entry);
    std::string magic;
    if (!std::getline(input, magic) || magic != "intellect-nvrtc-1") fail("invalid header", entry);
    const auto key_size = number(input, entry), ptx_size = number(input, entry);
    const auto expected_hash = number(input, entry);
    if (key_size != key.size()) return std::nullopt;
    const auto offset = input.tellg();
    const auto file_size = std::filesystem::file_size(entry);
    if (offset < 0 || static_cast<uint64_t>(offset) > file_size ||
        key_size > file_size - static_cast<uint64_t>(offset) ||
        ptx_size != file_size - static_cast<uint64_t>(offset) - key_size || !ptx_size ||
        ptx_size > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        ptx_size > std::vector<char>().max_size()) fail("invalid lengths", entry);
    std::string stored(key.size(), '\0');
    input.read(stored.data(), static_cast<std::streamsize>(stored.size()));
    if (!input) fail("truncated identity", entry);
    if (stored != key) return std::nullopt;
    std::vector<char> ptx(static_cast<size_t>(ptx_size));
    input.read(ptx.data(), static_cast<std::streamsize>(ptx.size()));
    if (!input || ptx.back() != '\0' ||
        checksum(std::string_view(ptx.data(), ptx.size())) != expected_hash)
      fail("invalid PTX checksum or terminator", entry);
    return ptx;
  }

  static void store(const std::filesystem::path &directory, std::string_view key,
                     std::span<const char> ptx) {
    if (directory.empty()) return;
    if (ptx.empty() || ptx.back() != '\0')
      throw std::invalid_argument("NVRTC cache: PTX must have a trailing NUL");
    std::filesystem::create_directories(directory);
    // Claim a private directory atomically, including when multiple processes
    // compile the same entry. Readers never see the unfinished record.
    static std::atomic<uint64_t> serial{0};
    std::filesystem::path temporary;
    do {
      std::ostringstream name;
      name << ".tmp-" << std::hex << std::random_device{}() << '-'
           << std::chrono::steady_clock::now().time_since_epoch().count() << '-' << serial++;
      temporary = directory / name.str();
    } while (!std::filesystem::create_directory(temporary));
    struct Cleanup {
      std::filesystem::path directory;
      ~Cleanup() {
        std::error_code ignored;
        std::filesystem::remove(directory / "entry", ignored);
        std::filesystem::remove(directory, ignored);
      }
    } cleanup{temporary};
    const auto pending = temporary / "entry", destination = path(directory, key);
    std::ofstream output(pending, std::ios::binary);
    output << "intellect-nvrtc-1\n" << key.size() << '\n' << ptx.size() << '\n'
           << checksum(std::string_view(ptx.data(), ptx.size())) << '\n';
    output.write(key.data(), static_cast<std::streamsize>(key.size()));
    output.write(ptx.data(), static_cast<std::streamsize>(ptx.size()));
    output.close();
    if (!output) fail("cannot write", pending);
    std::error_code error;
    std::filesystem::rename(pending, destination, error);
    // Windows does not replace an existing file. A concurrent winner must be
    // a complete, valid entry for this identity before its result is accepted.
    if (error && !load(directory, key)) fail("cannot publish", destination);
  }

private:
  static void append(std::string &result, std::string_view field) {
    result += std::to_string(field.size()) + ':';
    result.append(field);
  }
  static uint64_t checksum(std::string_view data) {
    uint64_t result = 14695981039346656037ULL;
    for (unsigned char byte : data) { result ^= byte; result *= 1099511628211ULL; }
    return result;
  }
  [[noreturn]] static void fail(const char *reason, const std::filesystem::path &entry) {
    throw std::runtime_error(std::string("NVRTC cache: ") + reason + ": " + entry.string());
  }
  static uint64_t number(std::istream &input, const std::filesystem::path &entry) {
    std::string line;
    uint64_t value = 0;
    if (!std::getline(input, line)) fail("truncated header", entry);
    auto [end, error] = std::from_chars(line.data(), line.data() + line.size(), value);
    if (error != std::errc{} || end != line.data() + line.size()) fail("invalid header number", entry);
    return value;
  }
};
}

#endif
