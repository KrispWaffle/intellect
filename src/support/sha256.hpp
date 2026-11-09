#ifndef INTELLECT_SUPPORT_SHA256_HPP
#define INTELLECT_SUPPORT_SHA256_HPP

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

// SHA-256 for cache keys and recorded input contents.
namespace sha256 {
class Sha256 {
public:
  Sha256();
  void update(const void *data, size_t size);
  void update(std::string_view text) { update(text.data(), text.size()); }
  std::string hex(); // finishes the digest

private:
  void block(const unsigned char *data);
  std::array<uint32_t, 8> state;
  std::array<unsigned char, 64> buffer{};
  size_t buffered = 0;
  uint64_t length = 0;
};

std::string text(std::string_view data);
std::string file(const std::filesystem::path &path); // throws on read errors
} // namespace sha256

#endif
