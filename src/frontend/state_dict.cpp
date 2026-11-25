#include "frontend/state_dict.hpp"
#include "support/json.hpp"
#include "support/mapped_file.hpp"
#include "compiler/graph.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>
#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace nn {
namespace {
namespace fs = std::filesystem;
constexpr double max_exact_integer_double = 0x1p53;

// The format is little-endian. Tensor data moves as raw bytes, swapped in
// place on a big-endian host, so no float load can quiet a signaling NaN.
static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);

void put_le(char *out, std::uint64_t value, int bytes) {
  for (int b = 0; b < bytes; ++b)
    out[b] = static_cast<char>(value >> (8 * b));
}

std::uint64_t get_le(const char *in, int bytes) {
  std::uint64_t value = 0;
  for (int b = 0; b < bytes; ++b)
    value |= std::uint64_t(static_cast<unsigned char>(in[b])) << (8 * b);
  return value;
}

[[maybe_unused]] void swap_elements(char *bytes, size_t count, size_t size) {
  for (size_t i = 0; i < count; i += size)
    std::reverse(bytes + i, bytes + i + size);
}

void write_elements(std::ofstream &out, std::span<const std::byte> data, size_t size) {
  const auto *bytes = reinterpret_cast<const char *>(data.data());
  if constexpr (std::endian::native == std::endian::little) {
    out.write(bytes, static_cast<std::streamsize>(data.size()));
  } else {
    char chunk[4096];
    for (size_t at = 0; at < data.size(); at += sizeof chunk) {
      const size_t count = std::min(sizeof chunk, data.size() - at);
      std::copy(bytes + at, bytes + at + count, chunk);
      swap_elements(chunk, count, size);
      out.write(chunk, static_cast<std::streamsize>(count));
    }
  }
}

// Well-formed UTF-8 as RFC 3629 defines it: no overlong forms, surrogates or
// code points past U+10FFFF. safetensors headers must be valid UTF-8.
bool valid_utf8(std::string_view text) {
  for (size_t i = 0; i < text.size();) {
    const auto byte = [&](size_t k) { return static_cast<unsigned char>(text[k]); };
    const unsigned lead = byte(i);
    if (lead < 0x80) {
      ++i;
      continue;
    }
    size_t length = 0;
    unsigned low = 0x80, high = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) length = 2;
    else if (lead >= 0xE0 && lead <= 0xEF) length = 3;
    else if (lead >= 0xF0 && lead <= 0xF4) length = 4;
    else return false;
    if (lead == 0xE0) low = 0xA0;
    if (lead == 0xED) high = 0x9F;
    if (lead == 0xF0) low = 0x90;
    if (lead == 0xF4) high = 0x8F;
    if (text.size() - i < length || byte(i + 1) < low || byte(i + 1) > high)
      return false;
    for (size_t k = 2; k < length; ++k)
      if ((byte(i + k) & 0xC0) != 0x80)
        return false;
    i += length;
  }
  return true;
}

std::string escaped(std::string_view text) {
  std::string out;
  for (const unsigned char c : text) {
    if (c >= 0x20 && c < 0x7F) {
      out += static_cast<char>(c);
    } else {
      char hex[5];
      std::snprintf(hex, sizeof hex, "\\x%02x", c);
      out += hex;
    }
  }
  return out;
}

struct Dtype {
  std::string_view name;
  int size;
  StorageType kept;
  bool unsigned_integer;
  std::uint32_t (*widen)(std::uint64_t raw, std::string &bad);
};

template <StorageType type> std::uint32_t widen_float(std::uint64_t raw, std::string &) {
  return tensor_detail::widen_bits(static_cast<std::uint32_t>(raw), type);
}

std::uint32_t widen_bool(std::uint64_t raw, std::string &bad) {
  if (raw > 1)
    bad = "byte " + std::to_string(raw) + ", but a BOOL is 0 or 1";
  return std::bit_cast<std::uint32_t>(static_cast<float>(raw));
}

template <class T> std::uint32_t widen_integer(std::uint64_t raw, std::string &bad) {
  constexpr std::int64_t limit = 1 << 24;
  const T value = static_cast<T>(raw);
  if (std::cmp_greater(value, limit) || std::cmp_less(value, -limit))
    bad = std::to_string(value) + ", outside the +-2^24 range float32 holds exactly";
  return std::bit_cast<std::uint32_t>(static_cast<float>(value));
}

std::uint16_t round_to_bf16(std::uint32_t bits) {
  if ((bits & 0x7fffffffu) > 0x7f800000u)
    return static_cast<std::uint16_t>(bits >> 16 | 0x0040u);
  return static_cast<std::uint16_t>((bits + 0x7fffu + (bits >> 16 & 1u)) >> 16);
}

constexpr Dtype dtypes[] = {
    {"F32", 4, StorageType::F32, false, nullptr},
    {"F16", 2, StorageType::F16, false, widen_float<StorageType::F16>},
    {"BF16", 2, StorageType::BF16, false, widen_float<StorageType::BF16>},
    {"F8_E4M3", 1, StorageType::E4M3, false, widen_float<StorageType::E4M3>},
    {"BOOL", 1, StorageType::F32, false, widen_bool},
    {"U8", 1, StorageType::F32, true, widen_integer<std::uint8_t>},
    {"I8", 1, StorageType::F32, false, widen_integer<std::int8_t>},
    {"U16", 2, StorageType::F32, true, widen_integer<std::uint16_t>},
    {"I16", 2, StorageType::F32, false, widen_integer<std::int16_t>},
    {"U32", 4, StorageType::F32, true, widen_integer<std::uint32_t>},
    {"I32", 4, StorageType::F32, false, widen_integer<std::int32_t>},
    {"U64", 8, StorageType::F32, true, widen_integer<std::uint64_t>},
    {"I64", 8, StorageType::F32, false, widen_integer<std::int64_t>},
};
static_assert(std::all_of(std::begin(dtypes), std::end(dtypes),
                          [](const Dtype &d) {
                            return (d.kept != StorageType::F32) == tensor_detail::kept_by_half_floats(d.kept);
                          }),
              "errors suggest HalfFloats::Widen for exactly the types a float dtype keeps");

const char *saved_dtype(StorageType type) {
  switch (type) {
  case StorageType::F32:
    return "F32";
  case StorageType::F16:
    return "F16";
  case StorageType::BF16:
    return "BF16";
  case StorageType::E4M3:
    return "F8_E4M3";
  case StorageType::U8:
  case StorageType::U4:
  case StorageType::E2M1:
  case StorageType::E8M0:
    return "U8";
  }
  throw std::logic_error(std::string("save: no dtype for ") + storage_name(type));
}

// safetensors' own reader rejects a longer header.
constexpr std::uint64_t max_header_bytes = 100'000'000;
constexpr size_t max_header_values = size_t(1) << 20;

struct Entry {
  std::string name;
  const Dtype *dtype;
  std::vector<int> shape;
  std::uint64_t begin, end;
};

class Reader {
public:
  // Reads file's size bytes, or with no file, in's.
  Reader(const fs::path &path, std::shared_ptr<MappedFile> file, std::ifstream &in, std::uint64_t size,
         HalfFloats halves, Float32s floats, const IntegerStorage &integers)
      : path(path), in(in), size(size), halves(halves), floats(floats), integers(integers), file(std::move(file)) {}

  StateDict read() {
    if (size < 8)
      fail("shorter than the 8-byte header length");
    char prefix[8];
    take(prefix, 8);
    const std::uint64_t length = get_le(prefix, 8);
    if (length > max_header_bytes)
      fail("header length " + std::to_string(length) + " is past the limit of " +
           std::to_string(max_header_bytes) + " bytes");
    if (length > size - 8)
      fail("header length " + std::to_string(length) + " runs past the end of the file");
    std::string header(length, '\0');
    take(header.data(), length);
    if (header.empty() || header.front() != '{')
      fail("the header is not a JSON object");
    json::Value root;
    try {
      root = json::parse(header, max_header_values);
    } catch (const std::runtime_error &error) {
      fail(std::string("header: ") + error.what());
    }
    reject_duplicates(root);
    const std::uint64_t data_size = size - 8 - length;
    std::vector<Entry> entries;
    for (const auto &[name, info] : root.members)
      if (name != "__metadata__")
        entries.push_back(entry(name, info));
    std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
      return std::tie(a.begin, a.end) < std::tie(b.begin, b.end);
    });
    std::uint64_t at = 0;
    for (const auto &e : entries) {
      if (e.begin != at)
        fail("'" + e.name + "' data starts at byte " + std::to_string(e.begin) + ", not " +
             std::to_string(at) + (e.begin < at ? ": it overlaps another tensor" : ": a hole precedes it"));
      at = e.end;
    }
    if (at > data_size)
      fail("the tensors need " + std::to_string(at) + " data bytes, but the file holds " +
           std::to_string(data_size) + "; it may be truncated");
    if (at < data_size)
      fail(std::to_string(data_size - at) + " bytes after the last tensor belong to none");
    StateDict dict;
    for (const auto &e : entries) {
      const StorageType kept = kept_type(e);
      const std::uint64_t at_byte = 8 + length + e.begin;
      if (kept != StorageType::F32 || (floats == Float32s::Keep && !e.dtype->widen))
        if (auto mapped = try_map(e, kept, at_byte)) {
          dict.emplace(e.name, std::move(mapped));
          continue;
        }
      seek(at_byte);
      const Copied copied{file.get(), at_byte, e.end - e.begin};
      if (storage_bits(kept) == 16) {
        std::vector<std::uint16_t> bits((e.end - e.begin) / 2);
        auto *bytes = reinterpret_cast<char *>(bits.data());
        take(bytes, e.end - e.begin);
        if constexpr (std::endian::native == std::endian::big)
          swap_elements(bytes, e.end - e.begin, 2);
        dict.emplace(e.name, tensor(e.shape, kept, std::move(bits)));
        continue;
      }
      if (kept != StorageType::F32) {
        auto shape = kept_shape(e, kept);
        std::vector<std::uint8_t> bytes(e.end - e.begin);
        take(reinterpret_cast<char *>(bytes.data()), bytes.size());
        dict.emplace(e.name, packed(std::move(shape), kept, std::move(bytes)));
        continue;
      }
      if (floats == Float32s::RoundToBF16 && !e.dtype->widen) {
        dict.emplace(e.name, tensor(e.shape, StorageType::BF16, read_rounded(e)));
        continue;
      }
      auto value = zeros(e.shape);
      if (e.dtype->widen) {
        widen(e, value->values());
      } else {
        auto *bytes = reinterpret_cast<char *>(value->values().data());
        take(bytes, e.end - e.begin);
        if constexpr (std::endian::native == std::endian::big)
          swap_elements(bytes, e.end - e.begin, 4);
      }
      dict.emplace(e.name, std::move(value));
    }
    return dict;
  }

private:
  const fs::path &path;
  std::ifstream &in;
  const std::uint64_t size;
  const HalfFloats halves;
  const Float32s floats;
  const IntegerStorage &integers;
  std::shared_ptr<MappedFile> file;
  std::uint64_t at = 0;

  // An entry copied out of the mapped file leaves its pages there with no
  // tensor to read them.
  struct Copied {
    const MappedFile *file;
    std::uint64_t begin, size;
    ~Copied() {
      if (file)
        file->drop(file->bytes().subspan(begin, size));
    }
  };

  // An element's alignment is the bytes one takes, storage_size(type, 1), so
  // codes of a byte or less map at any offset.
  std::shared_ptr<Tensor> try_map(const Entry &e, StorageType type, std::uint64_t at_byte) const {
    if (!file || e.begin == e.end || std::endian::native != std::endian::little)
      return nullptr;
    const auto bytes = file->bytes().subspan(at_byte, e.end - e.begin);
    if (reinterpret_cast<std::uintptr_t>(bytes.data()) % storage_size(type, 1))
      return nullptr;
    return tensor_detail::mapped(kept_shape(e, type), type, bytes, file);
  }

  void seek(std::uint64_t to) {
    at = to;
    if (!file && !in.seekg(static_cast<std::streamoff>(to)))
      throw std::runtime_error("load: cannot read " + path.string());
  }

  void take(char *out, std::uint64_t count) {
    if (!count)
      return;
    if (file)
      std::memcpy(out, file->bytes().data() + at, count);
    else if (count && !in.read(out, static_cast<std::streamsize>(count)))
      throw std::runtime_error("load: cannot read " + path.string());
    at += count;
  }

  std::vector<std::uint16_t> read_rounded(const Entry &e) {
    std::vector<std::uint16_t> out((e.end - e.begin) / 4);
    char chunk[4096];
    for (size_t at = 0; at < out.size(); at += sizeof chunk / 4) {
      const size_t count = std::min(sizeof chunk / 4, out.size() - at);
      take(chunk, count * 4);
      for (size_t i = 0; i < count; ++i)
        out[at + i] = round_to_bf16(static_cast<std::uint32_t>(get_le(chunk + i * 4, 4)));
    }
    return out;
  }

  void widen(const Entry &e, std::span<float> out) {
    char chunk[4096];
    const size_t size = e.dtype->size, per_chunk = sizeof chunk / size;
    for (size_t at = 0; at < out.size(); at += per_chunk) {
      const size_t count = std::min(per_chunk, out.size() - at);
      take(chunk, count * size);
      for (size_t i = 0; i < count; ++i) {
        std::string bad;
        const auto bits = e.dtype->widen(get_le(chunk + i * size, e.dtype->size), bad);
        if (!bad.empty())
          fail("'" + e.name + "' element " + std::to_string(at + i) + " holds " + bad);
        std::memcpy(&out[at + i], &bits, sizeof bits);
      }
    }
  }

  [[noreturn]] void fail(const std::string &what) const {
    throw std::invalid_argument("load: " + path.string() + ": " + what);
  }

  std::string asked(const Entry &e, StorageType type) const {
    return "'" + e.name + "', " + std::string(e.dtype->name) + " " + shape_to_str(e.shape) +
           ", is asked to be kept as " + storage_name(type);
  }

  StorageType kept_type(const Entry &e) const {
    if (!e.dtype->unsigned_integer || !integers)
      return halves == HalfFloats::Keep ? e.dtype->kept : StorageType::F32;
    const StorageType type = integers(e.name);
    if (type != StorageType::F32 && 8 % storage_bits(type))
      fail(asked(e, type) + "; an integer tensor's bytes are kept as codes of 8 bits or fewer");
    return type;
  }

  std::vector<int> kept_shape(const Entry &e, StorageType type) const {
    const int bits = storage_bits(type), file_bits = 8 * e.dtype->size;
    auto shape = e.shape;
    if (file_bits == bits)
      return shape;
    const std::int64_t last = shape.empty() ? -1 : std::int64_t(shape.back()) * (file_bits / bits);
    if (last < 0 || last > INT_MAX)
      fail(asked(e, type) + ", which needs a last dimension of at most INT_MAX / " +
           std::to_string(file_bits / bits));
    shape.back() = static_cast<int>(last);
    try {
      checked_numel(shape);
    } catch (const std::exception &error) {
      fail(asked(e, type) + ": " + error.what());
    }
    return shape;
  }

  // JSON readers resolve a repeated name differently, so no object may have one.
  void reject_duplicates(const json::Value &value) const {
    std::set<std::string_view> names;
    for (const auto &[name, member] : value.members) {
      if (!names.insert(name).second)
        fail("duplicate name '" + name + "'");
      reject_duplicates(member);
    }
    for (const auto &item : value.items)
      reject_duplicates(item);
  }

  std::uint64_t whole(const json::Value &value, const std::string &what) const {
    if (!value.is(json::Value::Kind::Number) || !value.integer || value.number < 0 ||
        value.number > max_exact_integer_double)
      fail(what + " is not a nonnegative integer");
    return static_cast<std::uint64_t>(value.number);
  }

  Entry entry(const std::string &name, const json::Value &info) const {
    using Kind = json::Value::Kind;
    const auto *dtype = info.find("dtype"), *shape = info.find("shape");
    const auto *offsets = info.find("data_offsets");
    if (!valid_utf8(name))
      fail("the name '" + escaped(name) + "' is not valid UTF-8, which safetensors requires");
    if (!info.is(Kind::Object) || !dtype || !dtype->is(Kind::String) || !shape ||
        !shape->is(Kind::Array) || !offsets || !offsets->is(Kind::Array) || offsets->items.size() != 2)
      fail("'" + name + "' needs a dtype string, a shape array and data_offsets [begin, end]");
    const auto *known = std::find_if(std::begin(dtypes), std::end(dtypes),
                                     [&](const Dtype &d) { return d.name == dtype->text; });
    if (known == std::end(dtypes)) {
      std::string names;
      for (const auto &d : dtypes)
        names += (names.empty() ? "" : ", ") + std::string(d.name);
      fail("'" + name + "' has dtype " + dtype->text + "; load reads " + names +
           ", so convert it to float32 before saving");
    }
    Entry e{name, known, {}, 0, 0};
    for (const auto &dim : shape->items) {
      const auto d = whole(dim, "'" + name + "' shape dimension");
      if (d > INT_MAX)
        fail("'" + name + "' shape dimension " + std::to_string(d) + " exceeds INT_MAX");
      e.shape.push_back(static_cast<int>(d));
    }
    int numel;
    try {
      numel = checked_numel(e.shape);
    } catch (const std::exception &error) {
      fail("'" + name + "': " + error.what());
    }
    e.begin = whole(offsets->items[0], "'" + name + "' data_offsets");
    e.end = whole(offsets->items[1], "'" + name + "' data_offsets");
    const std::uint64_t bytes = std::uint64_t(known->size) * std::uint64_t(numel);
    if (e.end < e.begin || e.end - e.begin != bytes)
      fail("'" + name + "' data_offsets [" + std::to_string(e.begin) + ", " + std::to_string(e.end) +
           "] do not hold the " + std::to_string(bytes) + " bytes of " + dtype->text + " shape " +
           shape_to_str(e.shape));
    return e;
  }
};
}

std::span<const float> detail::checked_entry_values(const std::string &who, const std::string &key,
                                            const std::shared_ptr<Tensor> &value,
                                            const std::vector<int> &shape) {
  if (!value || value->op != Op::ARRAY)
    throw std::invalid_argument(who + ": '" + key + "' is not an ARRAY tensor");
  if (value->shape != shape)
    throw std::invalid_argument(who + ": '" + key + "' has shape " + shape_to_str(value->shape) +
                                ", expected " + shape_to_str(shape));
  if (value->storage_type() != StorageType::F32)
    throw std::invalid_argument(who + ": '" + key + "' is stored as " + storage_name(value->storage_type()) +
                                ", not float32; widen() it" +
                                (tensor_detail::kept_by_half_floats(value->storage_type())
                                     ? ", or load the file with nn::HalfFloats::Widen"
                                     : ""));
  return std::as_const(*value).values();
}

#ifndef _WIN32
namespace {
void flush_to_disk(const fs::path &file, const fs::path &path) {
  const int fd = ::open(file.c_str(), O_WRONLY);
  const int error = fd < 0 || ::fsync(fd) != 0 ? errno : 0;
  if (fd >= 0)
    ::close(fd);
  if (error)
    throw std::runtime_error("save: cannot flush " + path.string() + ": " + std::strerror(error));
}
}
#endif

void save(const StateDict &dict, const fs::path &path) {
  std::string header = "{";
  std::uint64_t offset = 0;
  std::vector<std::pair<std::span<const std::byte>, size_t>> data;
  for (const auto &[key, value] : dict) {
    if (key == "__metadata__")
      throw std::invalid_argument("save: the name __metadata__ is reserved");
    if (!valid_utf8(key))
      throw std::invalid_argument("save: the name '" + escaped(key) +
                                  "' is not valid UTF-8, which safetensors requires");
    if (!value)
      throw std::invalid_argument("save: '" + key + "' is null");
    const StorageType type = value->storage_type();
    const int bits = storage_bits(type);
    auto shape = value->shape;
    if (bits < 8) {
      if (shape.empty() || std::int64_t(shape.back()) * bits % 8)
        throw std::invalid_argument("save: '" + key + "' holds " + storage_name(type) + " " +
                                    shape_to_str(shape) + ", whose last dimension does not fill whole bytes");
      shape.back() = static_cast<int>(std::int64_t(shape.back()) * bits / 8);
    }
    data.emplace_back(type == StorageType::F32
                          ? std::as_bytes(detail::checked_entry_values("save", key, value, value->shape))
                          : value->bytes(),
                      std::max(bits / 8, 1));
    std::string dims;
    for (int d : shape)
      dims += (dims.empty() ? "" : ",") + std::to_string(d);
    const char *dtype = saved_dtype(type);
    const std::uint64_t end = offset + data.back().first.size();
    header += (header.size() > 1 ? "," : "") + json::quote(key) + ":{\"dtype\":\"" + dtype +
              "\",\"shape\":[" + dims + "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(end) + "]}";
    offset = end;
  }
  header += '}';
  // Padding to 8 bytes aligns the start of the data for readers that map the file.
  header.append((8 - header.size() % 8) % 8, ' ');
  char prefix[8];
  put_le(prefix, header.size(), 8);
  std::random_device random;
  char suffix[24];
  std::snprintf(suffix, sizeof suffix, ".%08x%08x.tmp", random(), random());
  fs::path temporary = path;
  temporary += suffix;
  try {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("save: cannot open " + path.string());
    out.write(prefix, sizeof prefix);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto &[bytes, size] : data)
      write_elements(out, bytes, size);
    out.close();
    if (!out)
      throw std::runtime_error("save: cannot write " + path.string());
#ifndef _WIN32
    // Unflushed, the rename can reach the disk before the data, and a crash
    // leaves path naming a short file.
    flush_to_disk(temporary, path);
#endif
    std::error_code error;
    fs::rename(temporary, path, error);
    if (error)
      throw std::runtime_error("save: cannot replace " + path.string() + ": " + error.message());
  } catch (...) {
    std::error_code ignored;
    fs::remove(temporary, ignored);
    throw;
  }
}

StateDict load(const fs::path &path, HalfFloats halves, Float32s floats, const IntegerStorage &integers) {
  // One open file serves the header and every tensor, so a save() that
  // replaces path meanwhile cannot mix two checkpoints.
  std::ifstream in;
  auto file = MappedFile::open(path);
  std::uint64_t size = file ? file->bytes().size() : 0;
  if (!file) {
    in.open(path, std::ios::binary | std::ios::ate);
    const auto end = in ? static_cast<std::streamoff>(in.tellg()) : -1;
    if (end < 0 || !in.seekg(0))
      throw std::runtime_error("load: cannot open " + path.string());
    size = static_cast<std::uint64_t>(end);
  }
  return Reader(path, std::move(file), in, size, halves, floats, integers).read();
}
}
