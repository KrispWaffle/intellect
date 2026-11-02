#include "cli_object.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
class Bytes {
public:
  explicit Bytes(std::vector<unsigned char> data) : data(std::move(data)) {}

  uint64_t read(uint64_t offset, int size) const {
    check(offset, static_cast<uint64_t>(size));
    uint64_t value = 0;
    for (int i = size - 1; i >= 0; --i) value = value << 8 | data[offset + i];
    return value;
  }
  // A NUL-terminated name, or a fixed field padded with NULs.
  std::string_view name(uint64_t offset, uint64_t limit = UINT64_MAX) const {
    if (offset >= data.size()) fail();
    auto start = reinterpret_cast<const char *>(data.data() + offset);
    const auto available = std::min<uint64_t>(limit, data.size() - offset);
    return {start, strnlen(start, static_cast<size_t>(available))};
  }
  bool starts_with(std::string_view magic) const {
    return data.size() >= magic.size() && std::memcmp(data.data(), magic.data(), magic.size()) == 0;
  }
  void check(uint64_t offset, uint64_t size) const {
    if (offset > data.size() || size > data.size() - offset) fail();
  }
  [[noreturn]] static void fail() { throw std::runtime_error("truncated or malformed object file"); }

private:
  std::vector<unsigned char> data;
};

bool coff(const Bytes &obj) {
  bool big = obj.read(0, 2) == 0 && obj.read(2, 2) == 0xFFFF;
  if (big) {
    // Only /bigobj objects; other anonymous objects carry link-time code.
    static constexpr unsigned char bigobj[16]{0xC7, 0xA1, 0xBA, 0xD1, 0xEE, 0xBA, 0xa9, 0x4b,
                                              0xAF, 0x20, 0xFA, 0xF6, 0x6A, 0xA4, 0xDC, 0xB8};
    for (int i = 0; i < 16; ++i)
      if (obj.read(12 + i, 1) != bigobj[i])
        throw std::runtime_error("unsupported object format; disable link-time code generation (/GL)");
  }
  const uint64_t table = obj.read(big ? 48 : 8, 4);
  const uint64_t count = obj.read(big ? 52 : 12, 4);
  const uint64_t size = big ? 20 : 18;
  obj.check(table, count * size);
  const uint64_t strings = table + count * size;
  for (uint64_t i = 0; i < count; ++i) {
    const uint64_t symbol = table + i * size;
    const auto section = big ? static_cast<int32_t>(obj.read(symbol + 12, 4))
                             : static_cast<int16_t>(obj.read(symbol + 12, 2));
    const auto storage = obj.read(symbol + (big ? 18 : 16), 1);
    const auto name = obj.read(symbol, 4) == 0 ? obj.name(strings + obj.read(symbol + 4, 4))
                                               : obj.name(symbol, 8);
    if (storage == 2 /* external */ && section > 0 && (name == "main" || name == "_main")) return true;
    i += obj.read(symbol + (big ? 19 : 17), 1); // auxiliary records
  }
  return false;
}

bool elf(const Bytes &obj) {
  const bool wide = obj.read(4, 1) == 2;
  if (obj.read(5, 1) != 1) throw std::runtime_error("big-endian ELF objects are unsupported");
  const uint64_t sections = obj.read(wide ? 0x28 : 0x20, wide ? 8 : 4);
  const uint64_t entry = obj.read(wide ? 0x3A : 0x2E, 2);
  uint64_t count = obj.read(wide ? 0x3C : 0x30, 2);
  if (count == 0 && sections) count = obj.read(sections + (wide ? 0x20 : 0x14), wide ? 8 : 4);
  auto field = [&](uint64_t section, uint64_t offset64, uint64_t offset32) {
    return obj.read(sections + section * entry + (wide ? offset64 : offset32), wide ? 8 : 4);
  };
  for (uint64_t s = 0; s < count; ++s) {
    if (obj.read(sections + s * entry + 4, 4) != 2 /* SHT_SYMTAB */) continue;
    const uint64_t offset = field(s, 0x18, 0x10), size = field(s, 0x20, 0x14);
    const uint64_t link = obj.read(sections + s * entry + (wide ? 0x28 : 0x18), 4);
    const uint64_t strings = field(link, 0x18, 0x10);
    const uint64_t symbol_size = wide ? 24 : 16;
    obj.check(offset, size);
    for (uint64_t at = offset; at + symbol_size <= offset + size; at += symbol_size) {
      const uint64_t info = obj.read(at + (wide ? 4 : 12), 1);
      const uint64_t section = obj.read(at + (wide ? 6 : 14), 2);
      const uint64_t binding = info >> 4;
      if (section != 0 && (binding == 1 || binding == 2) && obj.name(strings + obj.read(at, 4)) == "main")
        return true;
    }
  }
  return false;
}

bool macho(const Bytes &obj) {
  const uint64_t commands = obj.read(16, 4);
  uint64_t at = 32;
  for (uint64_t c = 0; c < commands; ++c) {
    const uint64_t command = obj.read(at, 4), size = obj.read(at + 4, 4);
    if (size < 8) Bytes::fail();
    if (command == 2 /* LC_SYMTAB */) {
      const uint64_t symbols = obj.read(at + 8, 4), count = obj.read(at + 12, 4);
      const uint64_t strings = obj.read(at + 16, 4);
      for (uint64_t i = 0; i < count; ++i) {
        const uint64_t symbol = symbols + i * 16;
        const uint64_t type = obj.read(symbol + 4, 1);
        if ((type & 0xE0) == 0 && (type & 0x0E) == 0x0E && (type & 1) &&
            obj.name(strings + obj.read(symbol, 4)) == "_main")
          return true;
      }
    }
    at += size;
  }
  return false;
}
} // namespace

bool object_defines_main(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  const Bytes obj(std::vector<unsigned char>(std::istreambuf_iterator<char>(in), {}));
  if (obj.starts_with("\x7f" "ELF")) return elf(obj);
  if (obj.starts_with("\xcf\xfa\xed\xfe")) return macho(obj);
  if (obj.starts_with("!<arch>") || obj.starts_with("\xca\xfe\xba\xbe") || obj.starts_with("BC"))
    throw std::runtime_error("unsupported object format in " + path.string());
  return coff(obj);
}
