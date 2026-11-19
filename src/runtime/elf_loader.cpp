#include "runtime/elf_loader.hpp"

#if defined(__linux__) && defined(__x86_64__)
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <utility>
#include <vector>
#include <dlfcn.h>
#include <elf.h>
#include <sys/mman.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <gnu/lib-names.h>
#endif

namespace elf_loader {
namespace {
[[noreturn]] void reject(const std::string &why) { throw Rejected("in-memory loader: " + why); }

constexpr std::uint64_t page = 4096;
// Every rip-relative reference in the image must reach every other part.
constexpr std::uint64_t image_limit = std::uint64_t{1} << 30;

template <class T> T read(std::string_view bytes, std::uint64_t offset, const std::string &what) {
  if (offset > bytes.size() || bytes.size() - offset < sizeof(T))
    reject(what + " lies outside the object");
  T value;
  std::memcpy(&value, bytes.data() + offset, sizeof(T));
  return value;
}

std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment) {
  if (value > image_limit)
    reject("the image is larger than 1 GiB");
  return (value + alignment - 1) & ~(alignment - 1);
}

enum Region { Code, ReadOnly, Writable, Regions };

struct Placed {
  Region region = Code;
  std::uint64_t offset = 0;
};

struct Parsed {
  std::string name;
  std::string_view bytes;
  std::vector<Elf64_Shdr> sections;
  std::vector<std::string_view> section_names;
  std::vector<std::optional<Placed>> placed;
  std::vector<Elf64_Sym> symbols;
  std::vector<std::string_view> names;
  std::uint32_t symtab = 0;
};

Parsed parse(const Object &object) {
  Parsed p{std::string(object.name), object.bytes, {}, {}, {}, {}, {}, 0};
  const auto &bytes = object.bytes;
  const auto header = read<Elf64_Ehdr>(bytes, 0, p.name + "'s header");
  if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 || header.e_ident[EI_CLASS] != ELFCLASS64 ||
      header.e_ident[EI_DATA] != ELFDATA2LSB || header.e_ident[EI_VERSION] != EV_CURRENT)
    reject(p.name + " is not a 64-bit little-endian ELF file");
  if (header.e_type != ET_REL || header.e_machine != EM_X86_64)
    reject(p.name + " is not a relocatable x86-64 object");
  if (header.e_shentsize != sizeof(Elf64_Shdr) || header.e_shnum == 0 ||
      header.e_shnum >= SHN_LORESERVE)
    reject(p.name + " has a section table the loader does not read");
  for (std::uint64_t i = 0; i < header.e_shnum; i++) {
    const auto s = read<Elf64_Shdr>(bytes, header.e_shoff + i * sizeof(Elf64_Shdr),
                                    p.name + "'s section table");
    if (s.sh_type != SHT_NOBITS && (s.sh_offset > bytes.size() || bytes.size() - s.sh_offset < s.sh_size))
      reject(p.name + " section " + std::to_string(i) + " lies outside the object");
    p.sections.push_back(s);
    if (s.sh_type == SHT_SYMTAB) {
      if (p.symtab)
        reject(p.name + " has two symbol tables");
      p.symtab = static_cast<std::uint32_t>(i);
    }
  }
  if (!p.symtab)
    reject(p.name + " has no symbol table");
  if (header.e_shstrndx >= p.sections.size() || p.sections[header.e_shstrndx].sh_type != SHT_STRTAB)
    reject(p.name + " has no section names");
  const auto &shstrtab = p.sections[header.e_shstrndx];
  const auto section_strings = bytes.substr(shstrtab.sh_offset, shstrtab.sh_size);
  for (size_t i = 0; i < p.sections.size(); i++) {
    const auto at = p.sections[i].sh_name;
    const auto end = at < section_strings.size() ? section_strings.find('\0', at) : section_strings.npos;
    if (end == section_strings.npos)
      reject(p.name + " section " + std::to_string(i) + " has no name");
    p.section_names.push_back(section_strings.substr(at, end - at));
  }
  const auto &symtab = p.sections[p.symtab];
  if (symtab.sh_entsize != sizeof(Elf64_Sym) || symtab.sh_size % sizeof(Elf64_Sym) ||
      symtab.sh_link >= p.sections.size() || p.sections[symtab.sh_link].sh_type != SHT_STRTAB)
    reject(p.name + " has a symbol table the loader does not read");
  const auto &strtab = p.sections[symtab.sh_link];
  const auto strings = bytes.substr(strtab.sh_offset, strtab.sh_size);
  for (std::uint64_t i = 0; i < symtab.sh_size / sizeof(Elf64_Sym); i++) {
    const auto sym = read<Elf64_Sym>(bytes, symtab.sh_offset + i * sizeof(Elf64_Sym), p.name + "'s symbols");
    const auto end = sym.st_name < strings.size() ? strings.find('\0', sym.st_name) : strings.npos;
    if (end == strings.npos)
      reject(p.name + " symbol " + std::to_string(i) + " has no name in the string table");
    const auto bind = ELF64_ST_BIND(sym.st_info);
    if (bind != STB_LOCAL && bind != STB_GLOBAL && bind != STB_WEAK)
      reject(p.name + " symbol " + std::to_string(i) + " has binding " + std::to_string(bind));
    const auto type = ELF64_ST_TYPE(sym.st_info);
    if (type == STT_TLS || type == STT_GNU_IFUNC)
      reject(p.name + " symbol " + std::to_string(i) + " has type " + std::to_string(type));
    if (sym.st_shndx == SHN_COMMON || (sym.st_shndx >= SHN_LORESERVE && sym.st_shndx != SHN_ABS) ||
        (sym.st_shndx != SHN_UNDEF && sym.st_shndx < SHN_LORESERVE && sym.st_shndx >= p.sections.size()))
      reject(p.name + " symbol " + std::to_string(i) + " is in section " + std::to_string(sym.st_shndx));
    p.symbols.push_back(sym);
    p.names.push_back(strings.substr(sym.st_name, end - sym.st_name));
  }
  return p;
}

void place(Parsed &p, std::uint64_t (&sizes)[Regions]) {
  p.placed.resize(p.sections.size());
  for (size_t i = 0; i < p.sections.size(); i++) {
    const auto &s = p.sections[i];
    if (!(s.sh_flags & SHF_ALLOC))
      continue;
    const auto name = p.section_names[i];
    const auto where = p.name + " section " + std::string(name);
    if (s.sh_type != SHT_PROGBITS && s.sh_type != SHT_NOBITS && s.sh_type != SHT_NOTE &&
        s.sh_type != SHT_X86_64_UNWIND)
      reject(where + " has type " + std::to_string(s.sh_type));
    // The system loader runs these; the in-memory loader never does.
    for (std::string_view runs :
         {".init", ".fini", ".ctors", ".dtors", ".init_array", ".fini_array", ".preinit_array"})
      if (name == runs || (name.starts_with(runs) && name[runs.size()] == '.'))
        reject(where + " holds code that runs at load or unload");
    if (s.sh_flags & SHF_TLS)
      reject(where + " holds thread-local data");
    if ((s.sh_flags & SHF_WRITE) && (s.sh_flags & SHF_EXECINSTR))
      reject(where + " is both writable and executable");
    const std::uint64_t alignment = std::max<std::uint64_t>(s.sh_addralign, 1);
    if (alignment > page || (alignment & (alignment - 1)))
      reject(where + " has alignment " + std::to_string(s.sh_addralign));
    // Written only by relocations, as the linker's RELRO segment is.
    const bool relro = name == ".data.rel.ro" || name.starts_with(".data.rel.ro.");
    const Region region = s.sh_flags & SHF_EXECINSTR             ? Code
                          : (s.sh_flags & SHF_WRITE) && !relro ? Writable
                                                               : ReadOnly;
    const auto offset = round_up(sizes[region], alignment);
    sizes[region] = round_up(offset + std::min<std::uint64_t>(s.sh_size, image_limit + 1), 1);
    p.placed[i] = Placed{region, offset};
  }
}

void *host_symbol(const std::string &name) {
  if (void *found = dlsym(RTLD_DEFAULT, name.c_str()))
    return found;
#ifdef LIBM_SO
  // A host loaded with RTLD_LOCAL may keep libm out of the global scope.
  static void *const libm = dlopen(LIBM_SO, RTLD_NOW | RTLD_LOCAL);
  if (libm)
    if (void *found = dlsym(libm, name.c_str()))
      return found;
#endif
  return nullptr;
}

struct Definition {
  size_t object, symbol;
};

struct Target {
  std::optional<Definition> defined;
  std::uint64_t outside = 0;
  auto key() const {
    return defined ? std::pair(defined->object, defined->symbol) : std::pair(SIZE_MAX, size_t(outside));
  }
};

class Linker {
public:
  explicit Linker(std::span<const Object> objects) {
    for (const auto &object : objects)
      parsed.push_back(parse(object));
    for (size_t o = 0; o < parsed.size(); o++) {
      const auto &p = parsed[o];
      for (size_t i = 0; i < p.symbols.size(); i++) {
        const auto &sym = p.symbols[i];
        if (ELF64_ST_BIND(sym.st_info) == STB_LOCAL || sym.st_shndx == SHN_UNDEF)
          continue;
        const std::string name(p.names[i]);
        auto [at, inserted] = globals.try_emplace(name, Definition{o, i});
        if (inserted)
          continue;
        const bool weak = ELF64_ST_BIND(sym.st_info) == STB_WEAK;
        const auto &held = parsed[at->second.object].symbols[at->second.symbol];
        const bool held_weak = ELF64_ST_BIND(held.st_info) == STB_WEAK;
        if (!weak && !held_weak)
          reject(name + " is defined twice");
        if (held_weak && !weak)
          at->second = Definition{o, i};
      }
    }
  }

  Target target(size_t object, std::uint64_t index) {
    const auto &p = parsed[object];
    if (index >= p.symbols.size())
      reject(p.name + " relocates against symbol " + std::to_string(index) + ", which it does not have");
    const auto &sym = p.symbols[index];
    if (ELF64_ST_BIND(sym.st_info) != STB_LOCAL) {
      const auto found = globals.find(std::string(p.names[index]));
      if (found != globals.end())
        return {found->second, 0};
    }
    if (sym.st_shndx == SHN_ABS)
      return {std::nullopt, sym.st_value};
    if (sym.st_shndx != SHN_UNDEF)
      return {Definition{object, index}, 0};
    const std::string name(p.names[index]);
    if (ELF64_ST_VISIBILITY(sym.st_other) != STV_DEFAULT)
      reject(p.name + " needs " + name + ", which no object defines and the process may not provide");
    if (auto known = outside.find(name); known != outside.end())
      return {std::nullopt, known->second};
    void *found = host_symbol(name);
    if (!found)
      reject(p.name + " needs " + name + ", which this process does not define");
    outside.emplace(name, reinterpret_cast<std::uint64_t>(found));
    return {std::nullopt, reinterpret_cast<std::uint64_t>(found)};
  }

  std::uint64_t address(const Definition &d) const {
    const auto &p = parsed[d.object];
    const auto &sym = p.symbols[d.symbol];
    if (sym.st_shndx == SHN_ABS)
      return sym.st_value;
    const auto &placed = p.placed[sym.st_shndx];
    if (!placed)
      reject(p.name + " refers to " + std::string(p.names[d.symbol]) + " in section " +
             std::to_string(sym.st_shndx) + ", which is not loaded");
    if (sym.st_value > p.sections[sym.st_shndx].sh_size)
      reject(p.name + " places " + std::string(p.names[d.symbol]) + " outside its section");
    return start[placed->region] + placed->offset + sym.st_value;
  }

  std::uint64_t address(const Target &t) const { return t.defined ? address(*t.defined) : t.outside; }

  std::vector<Parsed> parsed;
  std::map<std::string, Definition> globals;
  std::map<std::string, std::uint64_t> outside;
  std::uint64_t start[Regions]{};
};

struct Relocation {
  size_t object, section;
  Elf64_Rela rela;
  Target target;
};

bool uses_got(std::uint32_t type) {
  return type == R_X86_64_GOTPCREL || type == R_X86_64_GOTPCRELX || type == R_X86_64_REX_GOTPCRELX;
}

std::vector<Relocation> relocations(Linker &linker) {
  std::vector<Relocation> out;
  for (size_t o = 0; o < linker.parsed.size(); o++) {
    const auto &p = linker.parsed[o];
    for (size_t i = 0; i < p.sections.size(); i++) {
      const auto &s = p.sections[i];
      if (s.sh_type != SHT_RELA && s.sh_type != SHT_REL)
        continue;
      const auto where = p.name + " section " + std::string(p.section_names[i]);
      if (s.sh_info >= p.sections.size())
        reject(where + " relocates section " + std::to_string(s.sh_info) + ", which the object does not have");
      if (s.sh_type == SHT_REL || s.sh_entsize != sizeof(Elf64_Rela) || s.sh_size % sizeof(Elf64_Rela) ||
          s.sh_link != p.symtab)
        reject(where + " holds relocations the loader does not read");
      if (!p.placed[s.sh_info])
        continue;
      if (p.sections[s.sh_info].sh_type == SHT_NOBITS)
        reject(where + " relocates a section without bytes");
      for (std::uint64_t r = 0; r < s.sh_size / sizeof(Elf64_Rela); r++) {
        const auto rela = read<Elf64_Rela>(p.bytes, s.sh_offset + r * sizeof(Elf64_Rela), where);
        const auto type = ELF64_R_TYPE(rela.r_info);
        switch (type) {
        case R_X86_64_NONE:
          continue;
        case R_X86_64_64:
        case R_X86_64_PC64:
        case R_X86_64_PC32:
        case R_X86_64_PLT32:
        case R_X86_64_32:
        case R_X86_64_32S:
        case R_X86_64_GOTPCREL:
        case R_X86_64_GOTPCRELX:
        case R_X86_64_REX_GOTPCRELX:
          break;
        default:
          reject(where + " has relocation type " + std::to_string(type));
        }
        const std::uint64_t width = type == R_X86_64_64 || type == R_X86_64_PC64 ? 8 : 4;
        const auto size = p.sections[s.sh_info].sh_size;
        if (rela.r_offset > size || size - rela.r_offset < width)
          reject(where + " relocates outside section " + std::to_string(s.sh_info));
        out.push_back({o, s.sh_info, rela, linker.target(o, ELF64_R_SYM(rela.r_info))});
      }
    }
  }
  return out;
}

void put32(std::byte *at, std::int64_t value, bool is_signed) {
  if (is_signed ? value != static_cast<std::int32_t>(value) : value != static_cast<std::uint32_t>(value))
    reject("a 32-bit relocation does not reach its target");
  const auto narrow = static_cast<std::uint32_t>(value);
  std::memcpy(at, &narrow, 4);
}
}

Image::Image(std::span<const Object> objects) {
  Linker linker(objects);
  std::uint64_t sizes[Regions]{};
  for (auto &p : linker.parsed)
    place(p, sizes);
  const auto all = relocations(linker);

  // Calls to functions outside the image go through a stub, and loads of an
  // address through a slot, because the image may sit farther than 2 GiB
  // from them.
  std::map<std::pair<size_t, size_t>, std::pair<Target, std::uint64_t>> slots, stubs;
  for (const auto &r : all) {
    const auto type = ELF64_R_TYPE(r.rela.r_info);
    if (uses_got(type) || (type == R_X86_64_PLT32 && !r.target.defined))
      slots.try_emplace(r.target.key(), r.target, 0);
    if (type == R_X86_64_PLT32 && !r.target.defined)
      stubs.try_emplace(r.target.key(), r.target, 0);
  }
  constexpr std::uint64_t stub_size = 16;
  sizes[Code] = round_up(sizes[Code], stub_size);
  for (auto &[key, stub] : stubs)
    stub.second = std::exchange(sizes[Code], sizes[Code] + stub_size);
  sizes[ReadOnly] = round_up(sizes[ReadOnly], 8);
  for (auto &[key, slot] : slots)
    slot.second = std::exchange(sizes[ReadOnly], sizes[ReadOnly] + 8);

  std::uint64_t offsets[Regions]{}, total = 0;
  for (int r = 0; r < Regions; r++) {
    offsets[r] = total;
    total = round_up(total + round_up(sizes[r], page), page);
  }
  void *mapped = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mapped == MAP_FAILED)
    reject("cannot map " + std::to_string(total) + " bytes");
  mapping = {mapped, Unmap{total}};
  auto *bytes = static_cast<std::byte *>(mapped);
  for (int r = 0; r < Regions; r++)
    linker.start[r] = reinterpret_cast<std::uint64_t>(bytes + offsets[r]);
  auto at = [&](Region region, std::uint64_t offset) {
    return bytes + offsets[region] + offset;
  };
  for (const auto &p : linker.parsed)
    for (size_t i = 0; i < p.sections.size(); i++)
      if (p.placed[i] && p.sections[i].sh_type != SHT_NOBITS)
        std::memcpy(at(p.placed[i]->region, p.placed[i]->offset), p.bytes.data() + p.sections[i].sh_offset,
                    p.sections[i].sh_size);
  for (const auto &[key, slot] : slots) {
    const auto value = linker.address(slot.first);
    std::memcpy(at(ReadOnly, slot.second), &value, 8);
  }
  constexpr unsigned char int3 = 0xcc;
  constexpr std::byte jmp_rip_relative[]{std::byte{0xff}, std::byte{0x25}};
  constexpr std::uint64_t jmp_size = sizeof jmp_rip_relative + 4;
  for (const auto &[key, stub] : stubs) {
    std::byte *code = at(Code, stub.second);
    std::memset(code, int3, stub_size);
    std::memcpy(code, jmp_rip_relative, sizeof jmp_rip_relative);
    const auto slot = linker.start[ReadOnly] + slots.at(key).second;
    put32(code + sizeof jmp_rip_relative,
          static_cast<std::int64_t>(slot - (reinterpret_cast<std::uint64_t>(code) + jmp_size)), true);
  }
  for (const auto &r : all) {
    const auto &placed = *linker.parsed[r.object].placed[r.section];
    std::byte *where = at(placed.region, placed.offset + r.rela.r_offset);
    const auto P = reinterpret_cast<std::uint64_t>(where);
    const auto A = static_cast<std::uint64_t>(r.rela.r_addend);
    const auto S = linker.address(r.target);
    const auto type = ELF64_R_TYPE(r.rela.r_info);
    std::uint64_t value = 0;
    switch (type) {
    case R_X86_64_64:
      value = S + A;
      std::memcpy(where, &value, 8);
      break;
    case R_X86_64_PC64:
      value = S + A - P;
      std::memcpy(where, &value, 8);
      break;
    case R_X86_64_PC32:
      put32(where, static_cast<std::int64_t>(S + A - P), true);
      break;
    case R_X86_64_PLT32: {
      const auto L = r.target.defined ? S : linker.start[Code] + stubs.at(r.target.key()).second;
      put32(where, static_cast<std::int64_t>(L + A - P), true);
      break;
    }
    case R_X86_64_32:
      put32(where, static_cast<std::int64_t>(S + A), false);
      break;
    case R_X86_64_32S:
      put32(where, static_cast<std::int64_t>(S + A), true);
      break;
    default: {
      const auto G = linker.start[ReadOnly] + slots.at(r.target.key()).second;
      put32(where, static_cast<std::int64_t>(G + A - P), true);
    }
    }
  }
  for (const auto &[name, definition] : linker.globals)
    globals.emplace(name, reinterpret_cast<void *>(linker.address(definition)));
  const int protections[Regions]{PROT_READ | PROT_EXEC, PROT_READ, PROT_READ | PROT_WRITE};
  for (int r = 0; r < Regions; r++) {
    const auto bytes_in = round_up(sizes[r], page);
    if (bytes_in && mprotect(at(Region(r), 0), bytes_in, protections[r]) != 0)
      reject("cannot protect the image");
  }
}

void Image::Unmap::operator()(void *base) const noexcept { munmap(base, size); }

void *Image::symbol(const std::string &name) const {
  const auto found = globals.find(name);
  return found == globals.end() ? nullptr : found->second;
}
}

#else

namespace elf_loader {
Image::Image(std::span<const Object>) { throw Rejected("in-memory loader: not Linux on x86-64"); }
void Image::Unmap::operator()(void *) const noexcept {}
void *Image::symbol(const std::string &) const { return nullptr; }
}

#endif
