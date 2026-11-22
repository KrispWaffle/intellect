#include "backends/nerve/cubin.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string_view>

// The ELF64 layouts are written out because <elf.h> exists on Linux only, and
// this file builds on every platform.
namespace {
struct Header {
  std::uint8_t ident[16];
  std::uint16_t type, machine;
  std::uint32_t version;
  std::uint64_t entry, program_offset, section_offset;
  std::uint32_t flags;
  std::uint16_t header_bytes, program_entry_bytes, program_count, section_entry_bytes, section_count, names_index;
};
struct Section {
  std::uint32_t name, type;
  std::uint64_t flags, address, offset, bytes;
  std::uint32_t link, info;
  std::uint64_t alignment, entry_bytes;
};
struct Symbol {
  std::uint32_t name;
  std::uint8_t info, other;
  std::uint16_t section;
  std::uint64_t value, bytes;
};
struct Rela {
  std::uint64_t offset, info;
  std::int64_t addend;
};
constexpr std::uint32_t progbits = 1, symtab = 2, rela = 4, nobits = 8, rel = 9;
constexpr std::uint64_t allocated = 2;
constexpr std::uint8_t format_sized = 4;
constexpr std::uint8_t attr_param_cbank = 0x0a;  // {symbol, u16 offset, u16 bytes}
constexpr std::uint8_t attr_max_threads = 0x05;  // {x, y, z} from __launch_bounds__
constexpr std::uint8_t attr_min_stack = 0x12;
constexpr std::uint8_t attr_kparam_info = 0x17;  // {index, u16 ordinal, u16 offset, flags}
constexpr std::uint8_t attr_kparam_info_v2 = 0x45;  // the same first eight bytes; ptxas writes it past 4,352 parameter bytes
constexpr std::uint8_t attr_regcount = 0x2f;
constexpr std::uint32_t r_cuda_64 = 2, r_cuda_abs32_lo = 0x38, r_cuda_abs32_hi = 0x39;

constexpr std::uint64_t max_image_bytes = 1ull << 30, max_constant0_bytes = 1ull << 16;

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("nerve: cubin " + what); }

bool starts_with(std::string_view text, std::string_view prefix) { return text.substr(0, prefix.size()) == prefix; }
}

namespace nerve_detail {
void Cubin::relocate(std::uint8_t *loaded, std::uint64_t address) const {
  for (const auto &r : relocations) {
    const std::uint64_t value = (address + r.target) >> r.shift;
    std::memcpy(loaded + r.offset, &value, r.bytes);
  }
}

Cubin read_cubin(std::span<const std::uint8_t> blob) {
  auto in_file = [&](std::uint64_t offset, std::uint64_t bytes, const char *what) {
    if (offset > blob.size() || bytes > blob.size() - offset) fail(std::string(what) + " lies outside the file");
    return blob.data() + offset;
  };
  Header header;
  std::memcpy(&header, in_file(0, sizeof header, "header"), sizeof header);
  if (std::memcmp(header.ident, "\x7f" "ELF", 4) != 0 || header.ident[4] != 2 || header.ident[5] != 1)
    fail("is not a little-endian ELF64 file");
  if (header.section_entry_bytes != sizeof(Section)) fail("has an unexpected section header size");
  std::vector<Section> sections(header.section_count);
  if (!sections.empty())
    std::memcpy(sections.data(), in_file(header.section_offset, sections.size() * sizeof(Section), "section table"),
                sections.size() * sizeof(Section));
  if (header.names_index >= sections.size()) fail("has no section names");
  auto text_at = [&](const Section &table, std::uint64_t at) {
    if (at >= table.bytes) fail("has a name outside its string table");
    const char *begin = reinterpret_cast<const char *>(in_file(table.offset, table.bytes, "string table"));
    const void *end = std::memchr(begin + at, 0, table.bytes - at);
    if (!end) fail("has an unterminated name");
    return std::string(begin + at, static_cast<const char *>(end));
  };
  std::vector<std::string> names;
  for (const auto &s : sections) names.push_back(text_at(sections[header.names_index], s.name));

  std::vector<Symbol> symbols;
  const Section *symbol_names = nullptr;
  for (const auto &s : sections) {
    if (s.type != symtab) continue;
    if (s.link >= sections.size()) fail("has a symbol table without names");
    const std::uint8_t *table = in_file(s.offset, s.bytes, "symbol table");
    symbols.resize(s.bytes / sizeof(Symbol));
    if (!symbols.empty()) std::memcpy(symbols.data(), table, symbols.size() * sizeof(Symbol));
    symbol_names = &sections[s.link];
  }

  const std::string_view text = ".text.", constant = ".nv.constant", shared = ".nv.shared.", info = ".nv.info";
  Cubin out;
  for (const auto &name : names)
    if (starts_with(name, text)) out.kernels[name.substr(text.size())];
  auto kernel = [&](const std::string &name) -> CubinKernel & {
    auto found = out.kernels.find(name);
    if (found == out.kernels.end()) fail("describes " + name + ", which has no code");
    return found->second;
  };

  // From sm_90 on a cubin has a .nv.shared.reserved section, and each kernel's
  // shared section starts with the driver's reservation, ahead of its variables.
  const bool reservation_in_kernel_sections =
      std::any_of(names.begin(), names.end(), [](const std::string &n) { return starts_with(n, ".nv.shared.reserved"); });
  constexpr std::uint64_t unplaced = ~0ull;
  std::vector<std::uint64_t> placed(sections.size(), unplaced);
  for (size_t i = 0; i < sections.size(); ++i) {
    const Section &s = sections[i];
    const std::string &name = names[i];
    const bool data = s.type == progbits || s.type == nobits;
    unsigned index = 0;
    size_t dot = std::string::npos;
    if (starts_with(name, constant) && data) {
      dot = name.find('.', constant.size());
      const std::string digits = name.substr(constant.size(), dot == std::string::npos ? dot : dot - constant.size());
      if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos || digits.size() > 2)
        fail("has a constant buffer named " + name);
      index = static_cast<unsigned>(std::stoul(digits));
      if (index == 0) {
        if (dot == std::string::npos) fail("has a constant buffer 0 without a kernel");
        if (s.bytes > max_constant0_bytes) fail("has an oversized constant buffer 0");
        const std::uint8_t *bytes = s.type == progbits ? in_file(s.offset, s.bytes, "constant buffer 0") : nullptr;
        auto &contents = kernel(name.substr(dot + 1)).constant0;
        contents.assign(s.bytes, 0);
        if (bytes) std::memcpy(contents.data(), bytes, s.bytes);
        continue;
      }
    } else if (starts_with(name, shared)) {
      if (starts_with(name, ".nv.shared.reserved")) continue;
      std::uint64_t bytes = s.bytes;
      if (reservation_in_kernel_sections) {
        if (bytes < shared_reserved_bytes) fail("has " + name + " smaller than the driver's shared reservation");
        bytes -= shared_reserved_bytes;
      }
      kernel(name.substr(shared.size())).static_shared_bytes = static_cast<std::uint32_t>(bytes);
      continue;
    }
    if (!data || !(s.flags & allocated)) continue;
    const std::uint8_t *contents = s.type == progbits ? in_file(s.offset, s.bytes, "section") : nullptr;
    out.image.resize((out.image.size() + 255) / 256 * 256);
    if (s.bytes > max_image_bytes - out.image.size()) fail("is larger than any module this backend loads");
    placed[i] = out.image.size();
    out.image.resize(out.image.size() + s.bytes, 0);
    if (contents && s.bytes) std::memcpy(out.image.data() + placed[i], contents, s.bytes);
    if (starts_with(name, text)) {
      auto &k = kernel(name.substr(text.size()));
      k.text_offset = placed[i], k.text_bytes = s.bytes;
    } else if (starts_with(name, constant)) {
      const CubinConstants c{index, placed[i], s.bytes};
      if (dot == std::string::npos) out.constants.push_back(c);
      else kernel(name.substr(dot + 1)).constants.push_back(c);
    }
  }

  for (size_t i = 0; i < sections.size(); ++i) {
    const Section &s = sections[i];
    const std::string &name = names[i];
    if (s.type == rela || s.type == rel) {
      if (s.info >= sections.size()) fail("has relocations for a missing section");
      if (placed[s.info] == unplaced) {
        if ((sections[s.info].flags & allocated) && s.bytes) fail("relocates " + names[s.info]);
        continue;
      }
      const size_t entry_bytes = s.type == rela ? sizeof(Rela) : offsetof(Rela, addend);
      const size_t count = s.bytes / entry_bytes;
      const std::uint8_t *entries = in_file(s.offset, count * entry_bytes, "relocations");
      for (size_t r = 0; r < count; ++r) {
        Rela entry{};
        std::memcpy(&entry, entries + r * entry_bytes, entry_bytes);
        const std::uint64_t symbol = entry.info >> 32;
        const std::uint32_t type = static_cast<std::uint32_t>(entry.info);
        if (symbol >= symbols.size()) fail("relocates against a missing symbol");
        const Symbol &target = symbols[symbol];
        if (target.section >= sections.size() || placed[target.section] == unplaced)
          fail("relocates against " + text_at(*symbol_names, target.name) + ", which is not loaded");
        const std::uint64_t at = placed[s.info] + entry.offset;
        if (at > out.image.size() || 8 > out.image.size() - at) fail("relocates outside " + names[s.info]);
        if (s.type == rel) {
          if (type != r_cuda_64) fail("uses relocation type " + std::to_string(type) + " without an addend in " + name);
          std::memcpy(&entry.addend, out.image.data() + at, 8);
        }
        const std::uint64_t to = placed[target.section] + target.value + static_cast<std::uint64_t>(entry.addend);
        CubinRelocation relocation;
        if (type == r_cuda_64) relocation = {at, to, 8, 0};
        else if (type == r_cuda_abs32_lo) relocation = {at + 4, to, 4, 0};
        else if (type == r_cuda_abs32_hi) relocation = {at + 4, to, 4, 32};
        else fail("uses relocation type " + std::to_string(type) + " in " + name);
        out.relocations.push_back(relocation);
      }
      continue;
    }
    if (!starts_with(name, info)) continue;
    const bool module = name == info;
    CubinKernel *owner = module ? nullptr : &kernel(name.substr(info.size() + 1));
    const std::uint8_t *bytes = in_file(s.offset, s.bytes, "kernel information");
    for (std::uint64_t at = 0; at + 4 <= s.bytes;) {
      const std::uint8_t format = bytes[at], attribute = bytes[at + 1];
      std::uint16_t size;
      std::memcpy(&size, bytes + at + 2, 2);
      const std::uint8_t *payload = bytes + at + 4;
      at += 4;
      if (format != format_sized) continue; // NVRTC puts the value where the size goes
      if (size > s.bytes - at) fail("has a truncated attribute in " + name);
      at += size;
      std::uint32_t first = 0, second = 0;
      if (size >= 8) std::memcpy(&first, payload, 4), std::memcpy(&second, payload + 4, 4);
      if (module && (attribute == attr_regcount || attribute == attr_min_stack) && size >= 8) {
        if (first >= symbols.size()) fail("describes a missing symbol");
        const auto found = out.kernels.find(text_at(*symbol_names, symbols[first].name));
        if (found == out.kernels.end()) continue;
        (attribute == attr_regcount ? found->second.registers : found->second.stack_bytes) = second;
      } else if (owner && attribute == attr_max_threads && size >= 12) {
        std::uint32_t z;
        std::memcpy(&z, payload + 8, 4);
        owner->max_threads = std::uint64_t(first) * second * z;
      } else if (owner && attribute == attr_param_cbank && size >= 8) {
        owner->argument_base = second & 0xffff;
      } else if (owner && (attribute == attr_kparam_info || attribute == attr_kparam_info_v2) && size >= 8) {
        const std::uint32_t ordinal = second & 0xffff, offset = second >> 16;
        if (owner->argument_offsets.size() <= ordinal) owner->argument_offsets.resize(ordinal + 1);
        owner->argument_offsets[ordinal] = offset;
      }
    }
  }
  for (const auto &[name, k] : out.kernels)
    if (!k.text_bytes) fail("has no code for " + name);
  constexpr std::uint64_t page = 0x1000, instruction_prefetch_overrun = page;
  out.image.resize((out.image.size() + page - 1) / page * page + instruction_prefetch_overrun, 0);
  return out;
}
}
