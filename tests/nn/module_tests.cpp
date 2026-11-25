#include "intellect.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include "support/resident_pages.hpp"
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <csignal>
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;
using nn::TensorPtr;

namespace {
CompileOptions options;
fs::path files;

void same_bits(std::span<const float> a, std::span<const float> b, const std::string &what) {
  check(a.size() == b.size(), what + ": size " + std::to_string(a.size()) + " versus " +
                                  std::to_string(b.size()));
  for (size_t i = 0; i < a.size(); ++i)
    check(std::bit_cast<std::uint32_t>(a[i]) == std::bit_cast<std::uint32_t>(b[i]),
          what + ": element " + std::to_string(i) + " differs");
}

void same_dicts(const nn::StateDict &a, const nn::StateDict &b, const std::string &what) {
  check(a.size() == b.size(), what + ": key count");
  for (const auto &[key, value] : a) {
    const auto found = b.find(key);
    check(found != b.end(), what + ": missing " + key);
    check(found->second->shape == value->shape, what + ": shape of " + key);
    same_bits(value->values(), found->second->values(), what + " " + key);
  }
}

TensorPtr scalar(float value) { return tensor(std::vector<int>{}, std::vector<float>{value}); }

std::string little_endian(std::uint64_t value, int bytes) {
  std::string out;
  for (int b = 0; b < bytes; ++b) out += static_cast<char>(value >> (8 * b));
  return out;
}

fs::path raw_bytes(const std::string &name, const std::string &header, const std::string &data,
                   std::uint64_t length = UINT64_MAX) {
  if (length == UINT64_MAX) length = header.size();
  const std::string bytes = little_endian(length, 8) + header + data;
  const auto path = files / name;
  std::ofstream(path, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
  return path;
}

fs::path raw_file(const std::string &name, const std::string &header, const std::vector<float> &data,
                  std::uint64_t length = UINT64_MAX) {
  std::string bytes;
  for (float value : data) bytes += little_endian(std::bit_cast<std::uint32_t>(value), 4);
  return raw_bytes(name, header, bytes, length);
}

std::string info(const std::string &dtype, const std::string &shape, int begin, int end) {
  return "{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" +
         std::to_string(begin) + "," + std::to_string(end) + "]}";
}

void file_round_trip() {
  const float inf = std::numeric_limits<float>::infinity();
  const nn::StateDict dict{
      {"scalar", scalar(-0.0f)},
      {"empty", zeros({0, 3})},
      {"special", tensor({6}, {std::numeric_limits<float>::quiet_NaN(), -0.0f, inf, -inf,
                               std::numeric_limits<float>::denorm_min(), -1.5f})},
      {"matrix", tensor({2, 3}, {1, 2, 3, 4, 5, 6})},
      {"quote \"and\" unicode \xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80", tensor({1}, {7})}};
  const auto path = files / "round_trip.safetensors";
  nn::save(dict, path);
  same_dicts(dict, nn::load(path), "file round trip");
  nn::save({}, path);
  check(nn::load(path).empty(), "an empty state dict round-trips");
}

void file_accepts_valid_layouts() {
  const std::string header = "{\"b\":" + info("F32", "[2]", 4, 12) +
                             ",\"__metadata__\":{\"format\":\"pt\"},\"a\":" + info("F32", "[]", 0, 4) +
                             ",\"z\":" + info("F32", "[0,2]", 4, 4) + "}    ";
  const auto loaded = nn::load(raw_file("valid.safetensors", header, {-2, 3, 4}));
  check(loaded.size() == 3 && !loaded.contains("__metadata__"), "metadata is not a tensor");
  same_bits(loaded.at("a")->values(), std::vector<float>{-2}, "rank-0 tensor");
  check(loaded.at("a")->shape.empty(), "rank-0 shape");
  same_bits(loaded.at("b")->values(), std::vector<float>{3, 4}, "tensor stored second");
  check(loaded.at("z")->shape == std::vector<int>{0, 2}, "zero-size tensor shape");
}

std::vector<float> from_bits(const std::vector<std::uint32_t> &bits) {
  std::vector<float> out(bits.size());
  std::memcpy(out.data(), bits.data(), 4 * bits.size());
  return out;
}

void file_widens_other_dtypes() {
  const std::int64_t edge = 1 << 24;
  const std::vector<std::tuple<std::string, int, std::vector<std::int64_t>>> integers = {
      {"BOOL", 1, {0, 1, 1}},
      {"U8", 1, {0, 1, 255}},
      {"I8", 1, {-128, -1, 0, 127}},
      {"U16", 2, {0, 65535}},
      {"I16", 2, {-32768, -1, 32767}},
      {"U32", 4, {0, 7, edge}},
      {"I32", 4, {-edge, -1, edge}},
      {"U64", 8, {0, edge - 1, edge}},
      {"I64", 8, {-edge, -3, 0, edge}}};
  for (const auto &[dtype, size, values] : integers) {
    std::string data;
    std::vector<float> expected;
    for (const auto value : values) {
      data += little_endian(static_cast<std::uint64_t>(value), size);
      expected.push_back(static_cast<float>(value));
    }
    const auto shape = "[" + std::to_string(values.size()) + "]";
    const auto loaded = nn::load(raw_bytes(dtype + ".safetensors",
                                          "{\"t\":" + info(dtype, shape, 0, int(data.size())) + "}", data));
    same_bits(loaded.at("t")->values(), expected, dtype + " widens exactly");
  }

  std::string data;
  for (const std::uint32_t bits : {0x3C00, 0xC000, 0x0001, 0x03FF, 0x8000, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01})
    data += little_endian(bits, 2);
  same_bits(nn::load(raw_bytes("f16.safetensors", "{\"t\":" + info("F16", "[10]", 0, 20) + "}", data),
                     nn::HalfFloats::Widen)
                .at("t")->values(),
            from_bits({0x3F800000, 0xC0000000, 0x33800000, 0x387FC000, 0x80000000, 0x477FE000, 0x7F800000,
                       0xFF800000, 0x7FC00000, 0x7F802000}),
            "F16 widens exactly, subnormals, -0, infinities and NaN payloads included");
  data.clear();
  for (const std::uint32_t bits : {0x3F80, 0x8001, 0xFF80, 0x7FC1})
    data += little_endian(bits, 2);
  same_bits(nn::load(raw_bytes("bf16.safetensors", "{\"t\":" + info("BF16", "[2,2]", 0, 8) + "}", data),
                     nn::HalfFloats::Widen)
                .at("t")->values(),
            from_bits({0x3F800000, 0x80010000, 0xFF800000, 0x7FC10000}), "BF16 widens exactly");

  data = little_endian(std::bit_cast<std::uint32_t>(-0.0f), 4) + little_endian(std::bit_cast<std::uint32_t>(2.5f), 4) +
         little_endian(5, 8) + little_endian(static_cast<std::uint64_t>(-1), 8) + little_endian(1, 1);
  const auto mixed = nn::load(raw_bytes("mixed.safetensors",
                                       "{\"w\":" + info("F32", "[2]", 0, 8) + ",\"ids\":" + info("I64", "[2]", 8, 24) +
                                           ",\"none\":" + info("I64", "[0,3]", 24, 24) +
                                           ",\"mask\":" + info("BOOL", "[]", 24, 25) + "}",
                                       data));
  same_bits(mixed.at("w")->values(), std::vector<float>{-0.0f, 2.5f}, "F32 beside widened tensors");
  same_bits(mixed.at("ids")->values(), std::vector<float>{5, -1}, "I64 beside F32");
  check(mixed.at("none")->shape == std::vector<int>{0, 3}, "an empty I64 tensor keeps its shape");
  check(mixed.at("mask")->shape.empty(), "a rank-0 BOOL keeps its shape");
  same_bits(mixed.at("mask")->values(), std::vector<float>{1}, "rank-0 BOOL");

  const auto path = files / "widened.safetensors";
  nn::save(mixed, path);
  same_dicts(mixed, nn::load(path), "a widened dict round-trips");
  std::ifstream saved(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());
  check(text.find("I64") == std::string::npos && text.find("BOOL") == std::string::npos &&
            text.find("\"F32\"") != std::string::npos,
        "save writes widened tensors as F32");
}

std::vector<std::uint16_t> patterns(const TensorPtr &t) {
  std::vector<std::uint16_t> bits(t->bytes().size() / 2);
  std::memcpy(bits.data(), t->bytes().data(), t->bytes().size());
  return bits;
}

void file_keeps_half_floats() {
  const std::vector<std::uint16_t> half{0x3C00, 0x8001, 0x7C00, 0x7E01, 0xFBFF, 0x0000},
      brain{0x3F80, 0x8001, 0xFF80, 0x7F81};
  std::string data;
  for (const auto bits : half) data += little_endian(bits, 2);
  for (const auto bits : brain) data += little_endian(bits, 2);
  data += little_endian(std::bit_cast<std::uint32_t>(-2.5f), 4) + little_endian(7, 8);
  const auto path = raw_bytes("halves.safetensors",
                              "{\"h\":" + info("F16", "[2,3]", 0, 12) + ",\"b\":" + info("BF16", "[4]", 12, 20) +
                                  ",\"f\":" + info("F32", "[1]", 20, 24) + ",\"i\":" + info("I64", "[]", 24, 32) + "}",
                              data);
  const auto kept = nn::load(path);
  check(kept.at("h")->storage_type() == StorageType::F16 && kept.at("h")->shape == std::vector<int>{2, 3} &&
            patterns(kept.at("h")) == half,
        "the default load keeps F16 bit for bit");
  check(kept.at("b")->storage_type() == StorageType::BF16 && patterns(kept.at("b")) == brain,
        "the default load keeps BF16 bit for bit");
  check(kept.at("f")->storage_type() == StorageType::F32 && kept.at("i")->storage_type() == StorageType::F32,
        "the default load reads F32 as it is and still widens integers");
  const auto widened = nn::load(path, nn::HalfFloats::Widen);
  for (const auto &[key, value] : kept)
    same_bits(widened.at(key)->values(), widen(value)->values(), "Widen widens " + key + " as widen() does");

  const auto saved = files / "halves_saved.safetensors";
  nn::save(kept, saved);
  std::ifstream in(saved, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  check(text.find("\"F16\"") != std::string::npos && text.find("\"BF16\"") != std::string::npos,
        "save writes f16 and bf16 tensors as F16 and BF16");
  const auto again = nn::load(saved, nn::HalfFloats::Keep);
  check(patterns(again.at("h")) == half && patterns(again.at("b")) == brain &&
            again.at("h")->shape == std::vector<int>{2, 3},
        "a kept dict round-trips its patterns");
  same_dicts(widened, nn::load(saved, nn::HalfFloats::Widen), "a saved kept dict widens to the same values");

  nn::Linear linear(3, 2);
  const nn::StateDict narrow{{"weight", tensor({2, 3}, StorageType::BF16, {0x3F80, 0xC000, 0x0001, 0x8000, 0x4040, 0x7F7F})},
                             {"bias", tensor({2}, StorageType::F16, {0x3555, 0x0001})}};
  const auto checkpoint = files / "linear_halves.safetensors";
  nn::save(narrow, checkpoint);
  linear.load_state_dict(nn::load(checkpoint));
  same_bits(linear.weight->values(), widen(narrow.at("weight"))->values(), "load_state_dict widens a bf16 entry");
  same_bits(linear.bias->values(), widen(narrow.at("bias"))->values(), "load_state_dict widens an f16 entry");
  check(linear.weight->storage_type() == StorageType::F32, "parameters stay float32");

  const auto message = rejects_exactly<std::invalid_argument>(
      [&] { nn::SGD optimizer({narrow.at("weight")}, 0.1f); }, "an optimizer of a bf16 parameter", "Optimizer: ");
  check(message.find("bf16") != std::string::npos && message.find("nn::HalfFloats::Widen") != std::string::npos,
        "the optimizer names the storage and how to widen at load: " + message);
  nn::Generator generator;
  const auto entry = rejects_exactly<std::invalid_argument>(
      [&] {
        generator.load_state_dict({{"seed", tensor({4}, StorageType::BF16, {0, 0, 0, 0})}, {"offset", zeros({4})}});
      },
      "a bf16 generator entry", "Generator::load_state_dict: ");
  check(entry.find("'seed'") != std::string::npos && entry.find("bf16") != std::string::npos &&
            entry.find("nn::HalfFloats::Widen") != std::string::npos,
        "a float32-only entry names its key, its storage and how to widen at load: " + entry);
}

std::string bytes_of(const TensorPtr &t) {
  return {reinterpret_cast<const char *>(t->bytes().data()), t->bytes().size()};
}

void file_keeps_packed_integers() {
  const std::vector<std::uint32_t> words{0x76543210, 0xFEDCBA98};
  std::string data;
  for (const auto w : words) data += little_endian(w, 4);
  data += little_endian(0x0201, 2) + std::string{'\x07', '\x00', '\xff'} + little_endian(9, 4) +
          little_endian(std::bit_cast<std::uint32_t>(1.5f), 4);
  const auto path = raw_bytes("packed.safetensors",
                              "{\"w\":" + info("U32", "[2,1]", 0, 8) + ",\"h\":" + info("U16", "[1]", 8, 10) +
                                  ",\"c\":" + info("U8", "[3]", 10, 13) + ",\"n\":" + info("U32", "[1]", 13, 17) +
                                  ",\"f\":" + info("F32", "[1]", 17, 21) + "}",
                              data);
  std::vector<std::string> asked;
  const auto loaded = nn::load(path, nn::HalfFloats::Keep, nn::Float32s::Keep, [&](const std::string &name) {
    asked.push_back(name);
    return name == "w" || name == "h" ? StorageType::U4 : name == "c" ? StorageType::U8 : StorageType::F32;
  });
  std::sort(asked.begin(), asked.end());
  check(asked == std::vector<std::string>{"c", "h", "n", "w"}, "load asks only about unsigned-integer tensors");
  const auto &w = loaded.at("w");
  check(w->storage_type() == StorageType::U4 && w->shape == std::vector<int>{2, 8} && bytes_of(w) == data.substr(0, 8),
        "U32 [2, 1] kept as u4 is [2, 8] holding the file's bytes");
  same_bits(widen(w)->values(), std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
            "each U32 word's codes widen low bits first");
  check(loaded.at("h")->shape == std::vector<int>{4}, "U16 [1] kept as u4 is [4]");
  same_bits(widen(loaded.at("h"))->values(), std::vector<float>{1, 0, 2, 0}, "U16 codes widen low bits first");
  check(loaded.at("c")->storage_type() == StorageType::U8 && loaded.at("c")->shape == std::vector<int>{3} &&
            bytes_of(loaded.at("c")) == std::string{'\x07', '\x00', '\xff'},
        "U8 kept as u8 keeps its shape and bytes");
  check(loaded.at("n")->storage_type() == StorageType::F32 && loaded.at("n")->values()[0] == 9.0f &&
            loaded.at("f")->storage_type() == StorageType::F32,
        "an integer the callback answers F32 for widens as before");

  auto rejected = [&](const std::string &name, const std::string &header, const std::string &bytes,
                      StorageType type, const std::string &what, std::uintmax_t sparse_data = 0) {
    const auto file = raw_bytes(name, header, bytes);
    fs::resize_file(file, fs::file_size(file) + sparse_data);
    const auto message = rejects_exactly<std::invalid_argument>(
        [&] { nn::load(file, nn::HalfFloats::Keep, nn::Float32s::Keep, [&](const std::string &) { return type; }); },
        what, "load: ");
    check(message.find("'t'") != std::string::npos && message.find(storage_name(type)) != std::string::npos,
          what + " names the tensor and the type asked for: " + message);
  };
  rejected("wide.safetensors", "{\"t\":" + info("U32", "[1]", 0, 4) + "}", little_endian(1, 4), StorageType::BF16,
           "an integer kept as bf16");
  rejected("scalar.safetensors", "{\"t\":" + info("U32", "[]", 0, 4) + "}", little_endian(1, 4), StorageType::U4,
           "a scalar U32 kept as u4");
  rejected("long.safetensors", "{\"t\":" + info("U32", "[0,268435456]", 0, 0) + "}", "", StorageType::U4,
           "a U32 row whose u4 length passes INT_MAX");
  rejected("many.safetensors", "{\"t\":" + info("U32", "[2,134217728]", 0, 1 << 30) + "}", "", StorageType::U4,
           "U32 whose u4 element count passes INT_MAX", 1ull << 30);

  const nn::StateDict dict{{"q", packed({2, 4}, StorageType::U4, {0x21, 0x43, 0x65, 0x87})},
                           {"c", packed({3}, StorageType::U8, {7, 0, 255})},
                           {"none", packed({0, 6}, StorageType::U4, {})},
                           {"s", tensor({2}, {0.5f, -2})}};
  const auto saved = files / "packed_saved.safetensors";
  nn::save(dict, saved);
  const auto plain = nn::load(saved);
  check(plain.at("q")->storage_type() == StorageType::F32 && plain.at("q")->shape == std::vector<int>{2, 2},
        "save writes u4 [2, 4] as U8 bytes [2, 2]");
  same_bits(plain.at("q")->values(), std::vector<float>{0x21, 0x43, 0x65, 0x87}, "save writes u4 codes as their bytes");
  same_bits(plain.at("c")->values(), std::vector<float>{7, 0, 255}, "save writes u8 codes as U8");
  const auto again = nn::load(saved, nn::HalfFloats::Keep, nn::Float32s::Keep, [](const std::string &name) {
    return name == "c" ? StorageType::U8 : StorageType::U4;
  });
  for (const auto &key : {"q", "c", "none"})
    check(again.at(key)->storage_type() == dict.at(key)->storage_type() && again.at(key)->shape == dict.at(key)->shape &&
              bytes_of(again.at(key)) == bytes_of(dict.at(key)),
          std::string("load with the same storage reads back ") + key);
  same_bits(again.at("s")->values(), dict.at("s")->values(), "float32 entries round-trip beside them");
  for (const auto &[what, t] : std::vector<std::pair<std::string, TensorPtr>>{
           {"an odd u4 row", packed({2, 3}, StorageType::U4, {0x21, 0x43, 0x65})},
           {"a u4 scalar", packed({}, StorageType::U4, {0x05})}}) {
    const auto message = rejects_exactly<std::invalid_argument>([&] { nn::save({{"t", t}}, saved); }, what, "save: ");
    check(message.find("'t'") != std::string::npos && message.find("u4") != std::string::npos,
          what + " names the tensor and its storage: " + message);
  }
}

void file_keeps_microscaling_codes() {
  const std::string e4m3{'\x38', '\x01', '\x7F', '\xFF', '\x80', '\x7E'}, e2m1{'\x21', '\xF8', '\x07', '\x90'},
      e8m0{'\x00', '\x7F', '\xFF'};
  const auto path = raw_bytes("microscaling.safetensors",
                              "{\"v\":" + info("F8_E4M3", "[2,3]", 0, 6) + ",\"q\":" + info("U8", "[2,2]", 6, 10) +
                                  ",\"s\":" + info("U8", "[3]", 10, 13) + "}",
                              e4m3 + e2m1 + e8m0);
  std::vector<std::string> asked;
  const nn::IntegerStorage codes = [&](const std::string &name) {
    asked.push_back(name);
    return name == "q" ? StorageType::E2M1 : StorageType::E8M0;
  };
  const auto kept = nn::load(path, nn::HalfFloats::Keep, nn::Float32s::Keep, codes);
  std::sort(asked.begin(), asked.end());
  check(asked == std::vector<std::string>{"q", "s"}, "load asks about the U8 tensors, not the F8_E4M3 one");
  const std::vector<std::uint32_t> e4m3_bits{0x3F800000, 0x3B000000, 0x7FF00000, 0xFFF00000, 0x80000000, 0x43E00000};
  check(kept.at("v")->storage_type() == StorageType::E4M3 && kept.at("v")->shape == std::vector<int>{2, 3} &&
            bytes_of(kept.at("v")) == e4m3,
        "F8_E4M3 is kept as e4m3 holding the file's bytes");
  same_bits(widen(kept.at("v"))->values(), from_bits(e4m3_bits),
            "e4m3 widens 1, 2^-9, the NaNs as PyTorch does, -0 and 448");
  same_bits(nn::load(path, nn::HalfFloats::Widen, nn::Float32s::Keep, codes).at("v")->values(), from_bits(e4m3_bits),
            "HalfFloats::Widen widens F8_E4M3 as widen() does");
  check(kept.at("q")->storage_type() == StorageType::E2M1 && kept.at("q")->shape == std::vector<int>{2, 4} &&
            bytes_of(kept.at("q")) == e2m1,
        "U8 [2, 2] kept as e2m1 is [2, 4] holding the file's bytes");
  same_bits(widen(kept.at("q"))->values(), std::vector<float>{0.5f, 1, -0.0f, -6, 6, 0, 0, -0.5f},
            "each byte holds two e2m1 codes, the low nibble first");
  check(kept.at("s")->storage_type() == StorageType::E8M0 && kept.at("s")->shape == std::vector<int>{3},
        "U8 kept as e8m0 keeps its shape");
  same_bits(widen(kept.at("s"))->values(), from_bits({0x00400000, 0x3F800000, 0x7FC00000}),
            "e8m0 codes widen to 2^-127, 1 and the quiet NaN");

  const auto saved = files / "microscaling_saved.safetensors";
  nn::save(kept, saved);
  const auto plain = nn::load(saved, nn::HalfFloats::Widen);
  check(plain.at("q")->shape == std::vector<int>{2, 2} && plain.at("s")->shape == std::vector<int>{3},
        "save writes e2m1 [2, 4] as U8 [2, 2] and e8m0 as U8");
  same_bits(plain.at("s")->values(), std::vector<float>{0, 127, 255}, "save writes e8m0 codes as their bytes");
  same_bits(plain.at("v")->values(), from_bits(e4m3_bits), "save writes e4m3 as F8_E4M3");
  const auto again = nn::load(saved, nn::HalfFloats::Keep, nn::Float32s::Keep, codes);
  for (const auto &key : {"v", "q", "s"})
    check(again.at(key)->storage_type() == kept.at(key)->storage_type() && again.at(key)->shape == kept.at(key)->shape &&
              bytes_of(again.at(key)) == bytes_of(kept.at(key)),
          std::string("load with the same storage reads back ") + key);
  const auto message = rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"t", packed({1, 3}, StorageType::E2M1, {0x21, 0x03})}}, saved); }, "an odd e2m1 row", "save: ");
  check(message.find("'t'") != std::string::npos && message.find("e2m1") != std::string::npos,
        "an odd e2m1 row names the tensor and its storage: " + message);
  const auto scalar_path = raw_bytes("scalar_codes.safetensors", "{\"t\":" + info("U8", "[]", 0, 1) + "}", "\x21");
  const auto scalar = rejects_exactly<std::invalid_argument>(
      [&] {
        nn::load(scalar_path, nn::HalfFloats::Keep, nn::Float32s::Keep,
                 [](const std::string &) { return StorageType::E2M1; });
      },
      "a U8 scalar kept as e2m1", "load: ");
  check(scalar.find("'t'") != std::string::npos && scalar.find("e2m1") != std::string::npos,
        "a U8 scalar kept as e2m1 names the tensor and the type: " + scalar);

  const auto e4m3_parameter = rejects_exactly<std::invalid_argument>(
      [&] { nn::SGD optimizer({kept.at("v")}, 0.1f); }, "an optimizer of an e4m3 parameter", "Optimizer: ");
  check(e4m3_parameter.find("e4m3") != std::string::npos &&
            e4m3_parameter.find("nn::HalfFloats::Widen") != std::string::npos,
        "an e4m3 parameter names how to widen at load: " + e4m3_parameter);
  const auto e2m1_parameter = rejects_exactly<std::invalid_argument>(
      [&] { nn::SGD optimizer({kept.at("q")}, 0.1f); }, "an optimizer of an e2m1 parameter", "Optimizer: ");
  check(e2m1_parameter.find("widen()") != std::string::npos &&
            e2m1_parameter.find("HalfFloats") == std::string::npos,
        "an e2m1 parameter, which no float dtype loads as, names only widen(): " + e2m1_parameter);
}

void file_rounds_float32_to_bf16() {
  const std::vector<std::uint32_t> floats{0x3F800000, 0x3F808000, 0x3F818000, 0x3F807FFF, 0x3F808001, 0x7F7FFFFF,
                                          0xFF800000, 0x7F800001, 0xFFC12345, 0x80000000, 0x00008000, 0x00018000};
  const std::vector<std::uint16_t> rounded{0x3F80, 0x3F80, 0x3F82, 0x3F80, 0x3F81, 0x7F80,
                                           0xFF80, 0x7FC0, 0xFFC1, 0x8000, 0x0000, 0x0002};
  std::string data;
  for (const auto bits : floats) data += little_endian(bits, 4);
  data += little_endian(0x3C01, 2) + little_endian(0x3F81, 2) + little_endian(7, 8);
  const auto path = raw_bytes("floats.safetensors",
                              "{\"f\":" + info("F32", "[3,4]", 0, 48) + ",\"h\":" + info("F16", "[1]", 48, 50) +
                                  ",\"b\":" + info("BF16", "[1]", 50, 52) + ",\"i\":" + info("I64", "[]", 52, 60) + "}",
                              data);
  const auto narrow = nn::load(path, nn::HalfFloats::Keep, nn::Float32s::RoundToBF16);
  check(narrow.at("f")->storage_type() == StorageType::BF16 && narrow.at("f")->shape == std::vector<int>{3, 4} &&
            patterns(narrow.at("f")) == rounded,
        "RoundToBF16 rounds each float32 to the nearest bf16, ties to even, and keeps NaN a NaN");
  check(narrow.at("h")->storage_type() == StorageType::F16 && patterns(narrow.at("h")) == std::vector<std::uint16_t>{0x3C01} &&
            narrow.at("b")->storage_type() == StorageType::BF16 &&
            patterns(narrow.at("b")) == std::vector<std::uint16_t>{0x3F81},
        "RoundToBF16 keeps F16 and BF16 entries as they are");
  check(narrow.at("i")->storage_type() == StorageType::F32 && narrow.at("i")->values()[0] == 7.0f,
        "RoundToBF16 widens integers to float32 as before");
  check(nn::load(path).at("f")->storage_type() == StorageType::F32, "load keeps float32 by default");
  const auto both = nn::load(path, nn::HalfFloats::Widen, nn::Float32s::RoundToBF16);
  check(both.at("f")->storage_type() == StorageType::BF16 && both.at("h")->storage_type() == StorageType::F32 &&
            both.at("b")->storage_type() == StorageType::F32,
        "Widen and RoundToBF16 each apply to their own entries");
}

void file_rejections() {
  auto rejected = [](const fs::path &path, const std::string &what) {
    return rejects_exactly<std::invalid_argument>([&] { nn::load(path); }, what, "load: ");
  };
  const auto dtype = rejected(
      raw_file("f64.safetensors", "{\"double\":" + info("F64", "[1]", 0, 8) + "}", {0, 0}),
      "a dtype that does not widen to float32 exactly");
  check(dtype.find("double") != std::string::npos && dtype.find("F64") != std::string::npos &&
            dtype.find("float32") != std::string::npos,
        "the dtype error names the tensor and dtype and asks for float32: " + dtype);
  const std::int64_t edge = 1 << 24;
  for (const auto &[dtype, size, value, text] : std::vector<std::tuple<std::string, int, std::int64_t, std::string>>{
           {"I64", 8, edge + 1, "16777217"},
           {"I64", 8, -edge - 1, "-16777217"},
           {"I32", 4, edge + 1, "16777217"},
           {"U32", 4, 0xFFFFFFFF, "4294967295"},
           {"U64", 8, -1, "18446744073709551615"},
           {"BOOL", 1, 2, "byte 2"}}) {
    const auto data = little_endian(0, size) + little_endian(static_cast<std::uint64_t>(value), size);
    const auto error = rejected(
        raw_bytes("inexact.safetensors", "{\"ids\":" + info(dtype, "[2]", 0, 2 * size) + "}", data),
        dtype + " value " + text);
    check(error.find("'ids' element 1 holds " + text) != std::string::npos,
          "the error names the tensor, element and value: " + error);
  }
  rejected(raw_file("i64_length.safetensors", "{\"ids\":" + info("I64", "[2]", 0, 8) + "}", {1, 2}),
           "I64 offsets sized for four-byte elements");
  rejected(raw_file("bool_length.safetensors", "{\"mask\":" + info("BOOL", "[3]", 0, 4) + "}", {1}),
           "BOOL offsets one byte too long");
  check(rejected(raw_file("truncated.safetensors", "{\"a\":" + info("F32", "[2]", 0, 8) + "}", {1}),
                 "truncated data").find("truncated") != std::string::npos,
        "the error says the file may be truncated");
  rejected(raw_file("overlap.safetensors",
                    "{\"a\":" + info("F32", "[2]", 0, 8) + ",\"b\":" + info("F32", "[2]", 4, 12) + "}",
                    {1, 2, 3}),
           "overlapping offsets");
  rejected(raw_file("hole.safetensors",
                    "{\"a\":" + info("F32", "[1]", 0, 4) + ",\"b\":" + info("F32", "[1]", 8, 12) + "}",
                    {1, 2, 3}),
           "a hole between tensors");
  rejected(raw_file("trailing.safetensors", "{\"a\":" + info("F32", "[1]", 0, 4) + "}", {1, 2}),
           "data no tensor covers");
  rejected(raw_file("reversed.safetensors", "{\"a\":" + info("F32", "[1]", 4, 0) + "}", {1}),
           "an end offset before its begin");
  rejected(raw_file("shape.safetensors", "{\"a\":" + info("F32", "[3]", 0, 8) + "}", {1, 2}),
           "offsets disagreeing with the shape");
  check(rejected(raw_file("duplicate.safetensors",
                          "{\"a\":" + info("F32", "[1]", 0, 4) + ",\"a\":" + info("F32", "[1]", 4, 8) + "}",
                          {1, 2}),
                 "a duplicate name").find("duplicate name 'a'") != std::string::npos,
        "the error names the duplicate");
  check(rejected(raw_file("duplicate_dtype.safetensors",
                          "{\"a\":{\"dtype\":\"F16\",\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
                          {1}),
                 "a duplicate name inside a tensor's info").find("duplicate name 'dtype'") != std::string::npos,
        "the error names the duplicate inside the info");
  check(rejected(raw_file("past_eof.safetensors", "{}", {}, 1000),
                 "a header length past the end of the file").find("header length") != std::string::npos,
        "the error names the header length");
  check(rejected(raw_file("long_header.safetensors", "{}", {}, 100'000'001),
                 "a header length past safetensors' limit").find("limit of 100000000 bytes") !=
            std::string::npos,
        "the error names the header limit");
  const auto metadata_of_zeros = [](size_t zeros) {
    std::string items = "0";
    for (size_t i = 1; i < zeros; i++)
      items += ",0";
    return "{\"__metadata__\":{\"k\":[" + items + "]}}";
  };
  check(nn::load(raw_file("most_values.safetensors", metadata_of_zeros((size_t(1) << 20) - 3), {})).empty(),
        "a header of 2^20 JSON values loads");
  check(rejected(raw_file("many_values.safetensors", metadata_of_zeros((size_t(1) << 20) - 2), {}),
                 "a header past 2^20 JSON values").find("more than 1048576 values") != std::string::npos,
        "the error names the value limit");
  for (const std::string name : {"a\\ud800b", "a\xff" "b"})
    check(rejected(raw_file("bad_name.safetensors", "{\"" + name + "\":" + info("F32", "[1]", 0, 4) + "}", {1}),
                   "a name that is not valid UTF-8").find("not valid UTF-8") != std::string::npos,
          "the error says the name is not valid UTF-8");
  rejected(raw_file("not_json.safetensors", "{\"a\":", {}), "a malformed header");
  rejected(raw_file("array.safetensors", "[]", {}), "a header that is not an object");
  rejected(raw_file("fraction.safetensors", "{\"a\":" + info("F32", "[1.5]", 0, 4) + "}", {1}),
           "a fractional dimension");
  const auto tensor_header = [](const std::string &dtype, const std::string &shape, const std::string &offsets) {
    return "{\"t\":{\"dtype\":" + dtype + ",\"shape\":" + shape + ",\"data_offsets\":" + offsets + "}}";
  };
  const std::string word(4, 'a');
  for (const auto &[what, header, data, reason] : std::vector<std::tuple<std::string, std::string, std::string, std::string>>{
           {"a shape past INT_MAX elements", tensor_header("\"F32\"", "[65536,65536]", "[0,0]"), "", "exceeds INT_MAX"},
           {"an empty shape past INT_MAX elements", tensor_header("\"F32\"", "[0,2147483647,2147483647]", "[0,0]"), "",
            "exceeds INT_MAX"},
           {"a dimension past INT_MAX", tensor_header("\"F32\"", "[4294967296]", "[0,0]"), "", "exceeds INT_MAX"},
           {"a negative dimension", tensor_header("\"F32\"", "[-1]", "[0,0]"), "", "not a nonnegative integer"},
           {"an exponent dimension", tensor_header("\"F32\"", "[1e0]", "[0,4]"), word, "not a nonnegative integer"},
           {"a dimension written 1.0", tensor_header("\"F32\"", "[1.0]", "[0,4]"), word, "not a nonnegative integer"},
           {"offsets past 2^53", tensor_header("\"F32\"", "[1]", "[1152921504606846976,1152921504606846980]"), word,
            "data_offsets is not a nonnegative integer"},
           {"an unknown dtype", tensor_header("\"C64\"", "[1]", "[0,8]"), word + word, "has dtype C64"},
           {"a lowercase dtype", tensor_header("\"f32\"", "[1]", "[0,4]"), word, "has dtype f32"},
           {"a numeric dtype", tensor_header("3", "[1]", "[0,4]"), word, "needs a dtype string"},
           {"three offsets", tensor_header("\"F32\"", "[1]", "[0,4,8]"), word, "data_offsets [begin, end]"},
           {"a tensor that is an array", "{\"t\":[1,2]}", "", "needs a dtype string"},
           {"data after the header object", "{}x", "", "unexpected trailing data"},
           {"a byte order mark", "\xef\xbb\xbf{}", "", "not a JSON object"},
           {"nesting 100000 deep", "{\"__metadata__\":" + std::string(100000, '[') + std::string(100000, ']') + "}", "",
            "nesting is too deep"}}) {
    const auto error = rejected(raw_bytes("hostile.safetensors", header, data), what);
    check(error.find(reason) != std::string::npos, what + " names the reason: " + error);
  }
  {
    std::ofstream(files / "short.safetensors", std::ios::binary) << "abc";
  }
  rejected(files / "short.safetensors", "a file shorter than the header length");
  rejects_exactly<std::runtime_error>([&] { nn::load(files / "missing.safetensors"); },
                                      "a missing file", "load: ");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"x", tensor({1}, {1}) + tensor({1}, {2})}}, files / "expr.safetensors"); },
      "saving an expression", "save: ");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"x", nullptr}}, files / "null.safetensors"); }, "saving a null tensor", "save: ");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"__metadata__", scalar(1)}}, files / "reserved.safetensors"); },
      "saving the reserved metadata name", "save: ");
  const auto latin1 = rejects_exactly<std::invalid_argument>(
      [&] { nn::save({{"caf\xe9", scalar(1)}}, files / "latin1.safetensors"); }, "saving a lone \\xe9",
      "save: ");
  check(latin1.find("caf\\xe9") != std::string::npos, "the error names the key: " + latin1);
  for (const std::string name : {"\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe2\x82", "\x80"})
    rejects_exactly<std::invalid_argument>([&] { nn::save({{name, scalar(1)}}, files / "utf8.safetensors"); },
                                           "saving a malformed UTF-8 name", "save: ");
  check(!fs::exists(files / "latin1.safetensors") && !fs::exists(files / "utf8.safetensors"),
        "a rejected name writes no file");
  rejects_exactly<std::runtime_error>(
      [&] { nn::save({}, files / "no-such-directory" / "x.safetensors"); },
      "saving into a missing directory", "save: ");
}

#if defined(__SANITIZE_ADDRESS__)
#define ADDRESS_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ADDRESS_SANITIZER 1
#endif
#endif

#ifndef ADDRESS_SANITIZER
long long memory(const std::string &field) {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.rfind(field + ":", 0) == 0)
      return 1024 * std::stoll(line.substr(field.size() + 1));
  return -1;
}

bool reset_peak() {
  std::ofstream clear("/proc/self/clear_refs");
  return clear << "5" && clear.flush() && memory("VmHWM") >= 0;
}
#endif

void files_stream_their_data() {
#ifdef ADDRESS_SANITIZER
  std::cout << "file memory checks skipped (AddressSanitizer keeps freed memory resident)\n";
#else
  if (!reset_peak()) {
    std::cout << "file memory checks skipped (no Linux peak-memory reset)\n";
    return;
  }
  const int tensors = 32, floats = 1 << 20;
  const long long bytes = 4LL * tensors * floats;
  nn::StateDict dict;
  for (int i = 0; i < tensors; ++i) {
    dict["t" + std::to_string(i)] = zeros({floats});
    dict["t" + std::to_string(i)]->values()[i] = static_cast<float>(i);
  }
  const auto path = files / "large.safetensors";
  reset_peak();
  long long before = memory("VmRSS");
  nn::save(dict, path);
  const long long saving = memory("VmHWM") - before;
  check(saving < bytes / 4, "saving " + std::to_string(bytes >> 20) + " MiB raised peak memory by " +
                                std::to_string(saving >> 20) + " MiB");
  reset_peak();
  before = memory("VmRSS");
  const auto loaded = nn::load(path);
  const long long loading = memory("VmHWM") - before;
  const long long copied = std::endian::native == std::endian::little ? 0 : bytes;
  check(loading < copied + bytes / 4, "loading " + std::to_string(bytes >> 20) + " MiB raised peak memory by " +
                                          std::to_string(loading >> 20) + " MiB");
  check(loaded.size() == dict.size(), "a streamed file round trip keeps every tensor");
  for (const auto &[key, value] : dict)
    check(loaded.at(key)->shape == value->shape &&
              std::memcmp(loaded.at(key)->values().data(), value->values().data(), 4LL * floats) == 0,
          "a streamed file round trip keeps " + key);
#endif
}

void loaded_tensors_read_the_file() {
  const int count = 1 << 18;
  std::vector<float> floats(count);
  std::vector<std::uint16_t> halves(count);
  for (int i = 0; i < count; ++i) {
    floats[i] = static_cast<float>(i) * 0.5f - 7;
    halves[i] = static_cast<std::uint16_t>(0x3F80 + i % 64);
  }
  const nn::StateDict dict{{"edge", tensor({count}, floats)},
                           {"fresh", tensor({count}, floats)},
                           {"half", tensor({count}, StorageType::BF16, halves)},
                           {"written", tensor({count}, floats)}};
  const auto path = files / "mapped.safetensors";
  nn::save(dict, path);
  const auto loaded = nn::load(path);
  const auto edge = loaded.at("edge"), fresh = loaded.at("fresh"), half = loaded.at("half"),
             written = loaded.at("written");
  const auto read = [](const TensorPtr &t) { return std::as_const(*t).values(); };
  const auto pages = [](const TensorPtr &t) { return *pages_in_memory(t->bytes()); };
  const bool paged = std::endian::native == std::endian::little && pages_in_memory(fresh->bytes()).has_value();
  if (!paged)
    std::cout << "file page checks skipped (they need Linux's page map and a host that maps files)\n";
  same_bits(read(fresh), floats, "a loaded float32 tensor");
  check(patterns(half) == halves, "a loaded bf16 tensor");
  if (paged)
    check(pages(fresh).whole >= 4 && pages(fresh).resident == pages(fresh).whole && pages(half).whole >= 4 &&
              pages(half).resident == pages(half).whole,
          "reading a loaded tensor pages it in");

  const auto rounded = nn::load(path, nn::HalfFloats::Keep, nn::Float32s::RoundToBF16);
  check(rounded.at("fresh")->storage_type() == StorageType::BF16 &&
            nn::load(path, nn::HalfFloats::Widen).at("half")->storage_type() == StorageType::F32,
        "a tensor load() rounds or widens is not the file's bytes");
  if (paged) {
    const size_t bytes = 4 * static_cast<size_t>(count);
    const auto in_file = *pages_in_memory({rounded.at("half")->bytes().data() - bytes, bytes});
    check(in_file.whole >= 4 && 2 * in_file.resident < in_file.whole,
          "load() gives back the file's pages of a tensor it rounds, beside one it keeps");
  }

  fresh->shape = {count + 1};
  check(!fresh->has_storage(), "a loaded tensor given a larger shape has no storage");
  fresh->shape = {count};

  edge->values()[count - 1] = -1;
  written->values()[0] = 42;
  written->values()[count / 2] = 43;
  written->version = 0;
  tensor_detail::drop_host_pages(*fresh);
  tensor_detail::drop_host_pages(*half);
  if (paged)
    check(pages(fresh).resident == 0 && pages(half).resident == 0,
          "an unwritten loaded tensor gives its pages back");
  same_bits(read(fresh), floats, "a float32 tensor read after its pages were given back");
  check(patterns(half) == halves, "a bf16 tensor read after its pages were given back");
  check(read(edge)[count - 1] == -1 && read(written)[0] == 42,
        "a tensor that gives its pages back keeps the pages it shares with the tensors beside it");

  auto changed = floats;
  changed[0] = 42;
  changed[count / 2] = 43;
  tensor_detail::drop_host_pages(*written);
  same_bits(read(written), changed, "a written loaded tensor keeps what was written");
  same_bits(read(nn::load(path).at("written")), floats, "a write to a loaded tensor never reaches the file");

  const auto owned = dict.at("fresh");
  tensor_detail::drop_host_pages(*owned);
  if (paged)
    check(pages(owned).resident == pages(owned).whole, "a tensor that owns its storage keeps its pages");
  same_bits(read(owned), floats, "a tensor that owns its storage keeps its values");

  nn::save({{"fresh", zeros({count})}}, path);
  tensor_detail::drop_host_pages(*fresh);
  same_bits(read(fresh), floats, "a loaded tensor reads the file it came from after save() replaces it");

  const int rows = 1 << 18;
  const std::string shape = "[" + std::to_string(rows) + "]";
  std::string data;
  for (int i = 0; i < rows; ++i) data += little_endian(halves[i], 2);
  for (int i = 0; i < rows; ++i) data += little_endian(std::bit_cast<std::uint32_t>(floats[i]), 4);
  std::string header = "{\"h\":" + info("BF16", shape, 0, 2 * rows) + ",\"f\":" +
                       info("F32", shape, 2 * rows, 6 * rows) + "}";
  header.append((4 - (8 + header.size()) % 4) % 4, ' ');
  for (const int shift : {0, 1, 2}) {
    const std::string what = "data " + std::to_string(shift) + " bytes past a multiple of 4";
    const auto shifted = nn::load(raw_bytes("shift" + std::to_string(shift) + ".safetensors",
                                            header + std::string(shift, ' '), data));
    const auto f = shifted.at("f"), h = shifted.at("h");
    same_bits(read(f), std::vector<float>(floats.begin(), floats.begin() + rows), what + ", float32");
    check(patterns(h) == std::vector<std::uint16_t>(halves.begin(), halves.begin() + rows), what + ", bf16");
    tensor_detail::drop_host_pages(*f);
    tensor_detail::drop_host_pages(*h);
    if (paged) {
      check(pages(f).whole >= 4 && pages(h).whole >= 4, what + ": both tensors span whole pages");
      check(pages(f).resident == (shift == 0 ? 0 : pages(f).whole),
            what + ": float32 is the file's pages where its elements are aligned, and a copy elsewhere");
      check(pages(h).resident == (shift != 1 ? 0 : pages(h).whole),
            what + ": bf16 is the file's pages where its elements are aligned, and a copy elsewhere");
    }
  }
}

void loaded_codes_read_the_file() {
  struct Codes {
    std::string name, dtype;
    int file_bytes;
    StorageType kept;
  };
  const std::vector<Codes> entries{{"q", "U32", 4, StorageType::U4},
                                   {"c", "U8", 1, StorageType::U8},
                                   {"nvfp4", "U8", 1, StorageType::E2M1},
                                   {"fp8", "F8_E4M3", 1, StorageType::E4M3},
                                   {"scale", "U8", 1, StorageType::E8M0}};
  const int size = 1 << 16;
  std::string header, data;
  std::vector<TensorPtr> expected;
  for (size_t e = 0; e < entries.size(); ++e) {
    std::vector<std::uint8_t> bytes(size);
    for (int i = 0; i < size; ++i) bytes[i] = static_cast<std::uint8_t>(i * 37 + e * 11 + i / 256);
    data.append(bytes.begin(), bytes.end());
    const int begin = static_cast<int>(e) * size;
    header += (e ? ",\"" : "{\"") + entries[e].name + "\":" +
              info(entries[e].dtype, "[" + std::to_string(size / entries[e].file_bytes) + "]", begin, begin + size);
    expected.push_back(packed({size * 8 / storage_bits(entries[e].kept)}, entries[e].kept, std::move(bytes)));
  }
  header += "}";
  header.append((4 - (8 + header.size()) % 4) % 4, ' ');
  const auto integers = [&](const std::string &name) {
    for (const auto &entry : entries)
      if (entry.name == name) return entry.kept;
    return StorageType::F32;
  };
  for (const int shift : {0, 1, 2, 3}) {
    const auto loaded = nn::load(raw_bytes("codes" + std::to_string(shift) + ".safetensors",
                                           header + std::string(shift, ' '), data),
                                 nn::HalfFloats::Keep, nn::Float32s::Keep, integers);
    for (size_t e = 0; e < entries.size(); ++e) {
      const std::string what = entries[e].dtype + " kept as " + storage_name(entries[e].kept) + ", data " +
                               std::to_string(shift) + " bytes past a multiple of 4";
      const auto codes = loaded.at(entries[e].name);
      check(codes->storage_type() == entries[e].kept && codes->shape == expected[e]->shape &&
                bytes_of(codes) == bytes_of(expected[e]),
            what + ": the file's bytes as codes");
      const auto pages = pages_in_memory(codes->bytes());
      const bool paged = pages && std::endian::native == std::endian::little;
      if (paged)
        check(tensor_detail::drops_host_pages(*codes), what + ": the codes are the file's pages at any offset");
      rejects<std::logic_error>([&] { codes->values(); }, what + ": writable values()");
      tensor_detail::drop_host_pages(*codes);
      if (paged)
        check(pages->whole >= 4 && pages_in_memory(codes->bytes())->resident == 0,
              what + ": refusing a write leaves the pages to give back");
      same_bits(widen(codes)->values(), widen(expected[e])->values(), what + ": read after their pages went back");
    }
  }
}

void failed_save_keeps_the_old_file() {
#if defined(__unix__) || defined(__APPLE__)
  struct FileSizeLimit {
    rlimit old{};
    void (*handler)(int);
    explicit FileSizeLimit(rlim_t bytes) : handler(std::signal(SIGXFSZ, SIG_IGN)) {
      getrlimit(RLIMIT_FSIZE, &old);
      rlimit limited = old;
      limited.rlim_cur = bytes;
      setrlimit(RLIMIT_FSIZE, &limited);
    }
    ~FileSizeLimit() {
      setrlimit(RLIMIT_FSIZE, &old);
      std::signal(SIGXFSZ, handler);
    }
  };
  const auto dir = files / "atomic";
  fs::create_directories(dir);
  const auto path = dir / "model.safetensors";
  const nn::StateDict previous{{"a", tensor({2}, {1, 2})}};
  nn::save(previous, path);
  {
    FileSizeLimit limit(4096);
    rejects_exactly<std::runtime_error>([&] { nn::save({{"big", zeros({1 << 16})}}, path); },
                                        "a save past the file size limit", "save: ");
  }
  same_dicts(previous, nn::load(path), "a failed save keeps the previous checkpoint");
  check(std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1,
        "a failed save leaves no temporary file");
  nn::save({{"b", scalar(3)}}, path);
  check(nn::load(path).contains("b") && std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1,
        "a save replaces the previous checkpoint");
#else
  std::cout << "failed-save check skipped (no file size limit)\n";
#endif
}

std::vector<std::string> names(const std::vector<std::pair<std::string, TensorPtr>> &named) {
  std::vector<std::string> result;
  for (const auto &entry : named) result.push_back(entry.first);
  return result;
}

std::vector<std::string> keys(const nn::StateDict &dict) {
  std::vector<std::string> result;
  for (const auto &entry : dict) result.push_back(entry.first);
  return result;
}

nn::StateDict snapshot(const nn::StateDict &dict) {
  nn::StateDict copy;
  for (const auto &[key, value] : dict)
    copy[key] = tensor(value->shape, std::vector<float>(value->values().begin(), value->values().end()));
  return copy;
}

struct Block : nn::Module {
  TensorPtr scale = register_parameter("scale", tensor({2}, {1, 2}));
  std::shared_ptr<nn::Linear> first = register_module("first", std::make_shared<nn::Linear>(2, 3));
  TensorPtr shift = register_parameter("shift", zeros({3}));
  std::shared_ptr<nn::Linear> second = register_module("second", std::make_shared<nn::Linear>(3, 1, false));
};

struct Outer : nn::Module {
  std::shared_ptr<Block> block = register_module("block", std::make_shared<Block>());
  TensorPtr gain = register_parameter("gain", scalar(1));
};

struct Tied : nn::Module {
  std::shared_ptr<nn::Linear> encoder = register_module("encoder", std::make_shared<nn::Linear>(3, 3));
  std::shared_ptr<nn::Linear> decoder = register_module("decoder", std::make_shared<nn::Linear>(3, 3));
  TensorPtr tied = register_parameter("tied", encoder->weight);
};

struct Open : nn::Module {
  using Module::register_module;
  using Module::register_parameter;
};

std::unique_ptr<nn::Sequential> classifier(std::uint64_t seed) {
  nn::manual_seed(seed);
  return std::unique_ptr<nn::Sequential>(new nn::Sequential{
      std::make_shared<nn::Linear>(4, 8), relu, std::make_shared<nn::Linear>(8, 3)});
}

constexpr int rows = 6;

std::pair<std::vector<float>, std::vector<float>> batch(int step) {
  std::vector<float> x(rows * 4), y(rows);
  std::uint32_t state = 2654435761u * static_cast<std::uint32_t>(step + 1);
  auto next = [&] {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state >> 8) * 0x1p-24f;
  };
  for (float &value : x) value = 4 * next() - 2;
  for (float &label : y) label = static_cast<float>(static_cast<int>(3 * next()));
  return {x, y};
}

void key_names_and_order() {
  nn::manual_seed(1);
  Block block;
  const std::vector<std::string> block_names{"scale", "shift", "first.weight", "first.bias",
                                             "second.weight"};
  check(names(block.named_parameters()) == block_names, "own parameters precede children's, in registration order");
  check(block.parameters() == std::vector<TensorPtr>{block.scale, block.shift, block.first->weight,
                                                     block.first->bias, block.second->weight},
        "parameters() follows named_parameters()");
  check(block.second->bias == nullptr && block.second->weight->shape == std::vector<int>{1, 3},
        "Linear without bias has weight [out, in] and no bias");
  Outer outer;
  check(names(outer.named_parameters()) ==
            std::vector<std::string>{"gain", "block.scale", "block.shift", "block.first.weight",
                                     "block.first.bias", "block.second.weight"},
        "nested names are prefixed and own parameters still come first");
  check(keys(outer.state_dict()) ==
            std::vector<std::string>{"block.first.bias", "block.first.weight", "block.scale",
                                     "block.second.weight", "block.shift", "gain"},
        "state_dict holds every nested name");
  check(outer.state_dict().at("block.scale") == outer.block->scale, "state_dict holds the live tensors");

  Tied tied;
  check(names(tied.named_parameters()) ==
            std::vector<std::string>{"tied", "encoder.bias", "decoder.weight", "decoder.bias"},
        "a tied tensor is listed once, under its first name");
  check(keys(tied.state_dict()) ==
            std::vector<std::string>{"decoder.bias", "decoder.weight", "encoder.bias", "encoder.weight", "tied"},
        "state_dict keeps every tied name");

  const auto net = classifier(1);
  const auto dict = net->state_dict();
  check(keys(dict) == std::vector<std::string>{"0.bias", "0.weight", "2.bias", "2.weight"},
        "Sequential{Linear, relu, Linear} has PyTorch's keys");
  check(dict.at("0.weight")->shape == std::vector<int>{8, 4} && dict.at("2.bias")->shape == std::vector<int>{3},
        "Sequential layer shapes");
  check(names(net->named_parameters()) == std::vector<std::string>{"0.weight", "0.bias", "2.weight", "2.bias"},
        "Sequential parameter order");
  const auto shared = std::make_shared<nn::Linear>(2, 2);
  nn::Sequential twice{shared, relu, shared};
  check(names(twice.named_parameters()) == std::vector<std::string>{"0.weight", "0.bias"} &&
            keys(twice.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "2.bias", "2.weight"},
        "a shared layer is listed once but saved under both indices");
  nn::Sequential functions{std::make_shared<nn::Linear>(2, 2), tanh, nn::silu, nn::sigmoid,
                           std::make_shared<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
                               std::make_shared<nn::Linear>(2, 1)})};
  check(keys(functions.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "4.0.bias", "4.0.weight"},
        "functions take an index and nested Sequentials prefix theirs");

  Open open;
  open.register_parameter("p", scalar(1));
  open.register_module("child", std::make_shared<nn::Linear>(1, 1));
  for (const std::string name : {"", "a.b", "p", "child"})
    rejects_exactly<std::invalid_argument>([&] { open.register_parameter(name, scalar(1)); },
                                           "parameter name '" + name + "'", "Module:");
  rejects_exactly<std::invalid_argument>(
      [&] { open.register_module("p", std::make_shared<nn::Linear>(1, 1)); }, "child named like a parameter", "Module:");
  rejects_exactly<std::invalid_argument>([&] { open.register_parameter("sum", sum(scalar(1))); },
                                         "an expression parameter", "Module:");
  rejects_exactly<std::invalid_argument>(
      [&] { open.register_module("null", std::shared_ptr<nn::Linear>()); }, "a null child", "Module:");
  rejects_exactly<std::invalid_argument>(
      [&] { nn::Sequential{std::shared_ptr<nn::Linear>()}; }, "a null Sequential layer", "Sequential:");
  check(names(open.named_parameters()) == std::vector<std::string>{"p", "child.weight", "child.bias"},
        "rejected registrations add nothing");
}

void sequential_callables() {
  auto first = std::make_shared<nn::Linear>(2, 2), last = std::make_shared<nn::Linear>(2, 1);
  first->load_state_dict({{"weight", tensor({2, 2}, {1, 0, 0, -1})}, {"bias", tensor({2}, {0, 0})}});
  last->load_state_dict({{"weight", tensor({1, 2}, {1, 1})}, {"bias", tensor({1}, {0})}});
  const float scale = 3;
  const std::function<TensorPtr(const TensorPtr &)> halve = [](const TensorPtr &x) { return x / tensor(2.0f); };
  nn::Sequential model{first, [](const TensorPtr &x) { return nn::leaky_relu(x, 0.25f); },
                       [scale](const TensorPtr &x) { return x * tensor(scale); }, halve, last};
  check(keys(model.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "4.bias", "4.weight"} &&
            model.parameters().size() == 4,
        "lambdas and std::functions take an index and register nothing");
  same_bits(Kernel::compile(model.forward(tensor({1, 2}, {2, 3})), options).run(), std::vector<float>{1.875f},
            "Sequential applies each callable in order");
  rejects_exactly<std::invalid_argument>(
      [] { nn::Sequential{std::function<TensorPtr(const TensorPtr &)>()}; }, "an empty std::function layer",
      "Sequential:");
  rejects_exactly<std::invalid_argument>(
      [] { nn::Sequential{static_cast<TensorPtr (*)(const TensorPtr &)>(nullptr)}; }, "a null function layer",
      "Sequential:");
}

void training_modes() {
  nn::manual_seed(2);
  Outer outer;
  auto modes = [&] {
    return std::vector<bool>{outer.is_training(), outer.block->is_training(),
                             outer.block->first->is_training(), outer.block->second->is_training()};
  };
  check(modes() == std::vector<bool>(4, true), "modules start in training mode");
  outer.eval();
  check(modes() == std::vector<bool>(4, false), "eval() reaches every descendant");
  outer.block->train();
  check(modes() == std::vector<bool>{false, true, true, true}, "train() sets a subtree, not its parent");
  outer.train(false);
  check(modes() == std::vector<bool>(4, false), "train(false) is eval()");
  outer.train();
  check(modes() == std::vector<bool>(4, true), "train() reaches every descendant");
}

std::vector<TensorPtr> resampled(const TensorPtr &root) {
  std::vector<TensorPtr> found, pending{root};
  std::unordered_set<const Tensor *> seen;
  while (!pending.empty()) {
    const auto node = pending.back();
    pending.pop_back();
    if (!seen.insert(node.get()).second) continue;
    if (node->op == Op::ARRAY && node->resample) found.push_back(node);
    pending.insert(pending.end(), node->src.begin(), node->src.end());
  }
  return found;
}

std::vector<float> copied(const TensorPtr &array) {
  return {array->values().begin(), array->values().end()};
}

TensorPtr counting_array(int &refills, std::vector<int> shape) {
  auto array = zeros(std::move(shape));
  array->resample = [&refills](std::span<float> values) {
    ++refills;
    std::fill(values.begin(), values.end(), static_cast<float>(refills));
  };
  return array;
}

void resampled_inputs() {
  for (const bool resident : {false, true})
    for (const int accumulation : {1, 2}) {
      const std::string what = std::string(resident ? "resident" : "host") + " steps accumulating " +
                               std::to_string(accumulation);
      int refills = 0;
      auto w = tensor({3}, {1, 2, 3});
      const auto r = counting_array(refills, {3});
      const auto loss = sum(w * r);
      nn::SGD sgd({w}, 1.0f);
      sgd.accumulation_steps = accumulation;
      std::vector<float> expected = copied(w);
      float summed = 0;
      auto train = [&](auto &step, auto &&download) {
        for (int call = 1; call <= 4; ++call) {
          const float total = expected[0] + expected[1] + expected[2];
          const float value = step();
          download();
          check(refills == call, what + ": one refill per call, including calls that only accumulate");
          check(value == call * total, what + ": call " + std::to_string(call) + "'s loss reads its own refill");
          summed += static_cast<float>(call);
          if (call % accumulation == 0) {
            for (float &v : expected) v -= summed;
            summed = 0;
          }
          same_bits(w->values(), expected, what + ": call " + std::to_string(call) + "'s gradient reads its own refill");
        }
      };
      if (resident) {
        auto step = nn::compile_resident(sgd, loss, options);
        train(step, [&] { step.download_state(); });
      } else {
        auto step = sgd.compile(loss, options);
        train(step, [] {});
      }
    }
  int refills = 0;
  auto kernel = Kernel::compile(sum(counting_array(refills, {2})), options);
  kernel.run();
  kernel.run();
  check(refills == 0, "a kernel from Kernel::compile never refills");
}

void dropout_values() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (const float p : {-0.25f, 1.5f, nan}) {
    rejects_exactly<std::invalid_argument>([&] { nn::Dropout{p}; }, "Dropout with p " + std::to_string(p),
                                           "Dropout:");
    rejects_exactly<std::invalid_argument>([&] { nn::dropout(scalar(1), p); },
                                           "dropout with p " + std::to_string(p), "dropout:");
  }
  const auto x = tensor({4}, {1, -2, 3, -4});
  nn::Dropout half;
  half.eval();
  check(half.forward(x) == x, "Dropout in evaluation mode returns its input");
  check(nn::Dropout(0.0f).forward(x) == x && nn::dropout(x, 0.0f) == x && nn::dropout(x, 0.5f, false) == x,
        "p = 0 or no training returns the input");
  const auto zeroed =
      run_poisoned(Kernel::compile(nn::dropout(tensor({5}, {2, -3, -0.0f, inf, nan}), 1.0f), options), "p = 1");
  same_bits(std::vector<float>(zeroed.begin(), zeroed.begin() + 3), std::vector<float>{0.0f, -0.0f, -0.0f},
            "p = 1 multiplies by 0, keeping the sign");
  check(std::isnan(zeroed[3]) && std::isnan(zeroed[4]), "p = 1 gives NaN for infinities and NaN, as x * 0 does");

  constexpr int n = 1 << 20;
  std::vector<float> values(n);
  for (int i = 0; i < n; ++i) values[i] = static_cast<float>(i % 13) - 6.5f;
  const auto many = tensor({n}, values);
  for (const float p : {0.3f, 0.5f, 0.75f}) {
    nn::manual_seed(17);
    const auto dropout = nn::dropout(many, p);
    const auto y = Kernel::compile(dropout, options).run();
    const auto mask = host_dropout_mask(*host_draws(dropout).at(0), p);
    bool reference = true;
    for (int i = 0; i < n; ++i)
      reference = reference && std::bit_cast<std::uint32_t>(y[i]) ==
                                   std::bit_cast<std::uint32_t>(values[i] * mask[i]);
    check(reference, "dropout with p " + std::to_string(p) + " is x times its stateless_uniform mask");
    int dropped = 0;
    double worst = 0;
    bool exact = true;
    for (int i = 0; i < n; ++i) {
      if (y[i] == 0) {
        ++dropped;
        continue;
      }
      const double survivor = values[i] / (1.0 - p);
      worst = std::max(worst, std::abs(y[i] - survivor) / std::abs(survivor));
      exact = exact && y[i] == values[i] / (1.0f - p);
    }
    const std::string what = "dropout with p " + std::to_string(p);
    check(std::abs(dropped - static_cast<double>(n) * p) < 6144, what + " drops a fraction near p");
    check(worst <= 0x1p-22, what + " scales survivors by 1 / (1 - p)");
    check(exact || p == 0.3f, what + " gives survivors x / (1 - p) exactly when 1 / (1 - p) is a power of two");
  }

  const auto ones = tensor({64}, std::vector<float>(64, 1.0f));
  nn::manual_seed(23);
  const auto first = Kernel::compile(nn::dropout(ones), options).run();
  const auto second = Kernel::compile(nn::dropout(ones), options).run();
  nn::manual_seed(23);
  same_bits(Kernel::compile(nn::dropout(ones), options).run(), first, "manual_seed repeats a mask");
  check(first != second, "each call makes its own mask");

  nn::manual_seed(4);
  const auto hidden = std::make_shared<nn::Linear>(4, 8), out = std::make_shared<nn::Linear>(8, 3);
  const auto dropout = std::make_shared<nn::Dropout>(0.25f);
  nn::Sequential net{hidden, relu, dropout, out};
  check(keys(net.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "3.bias", "3.weight"},
        "Dropout has no parameters but takes its Sequential index, as in PyTorch");
  const auto input = tensor({2, 4}, {1, -2, 0.5f, 3, -1, 0.25f, 2, -0.5f});
  check(host_draws(net.forward(input)).size() == 1, "a training-mode Sequential masks its Dropout layer");
  net.eval();
  check(!dropout->is_training(), "Sequential's eval() reaches its Dropout layer");
  same_bits(Kernel::compile(net.forward(input), options).run(),
            Kernel::compile(out->forward(relu(hidden->forward(input))), options).run(),
            "an evaluation-mode Sequential skips its Dropout layer");
}

struct DropoutRun {
  std::vector<float> losses;
  std::vector<std::vector<float>> masks;
};

DropoutRun dropout_steps(bool resident, int accumulation) {
  const std::string what = std::string(resident ? "resident" : "host") + " dropout steps accumulating " +
                           std::to_string(accumulation);
  nn::manual_seed(29);
  std::vector<float> expected(64);
  for (int i = 0; i < 64; ++i) expected[i] = static_cast<float>(i + 1);
  const auto w = tensor({64}, expected);
  const auto loss = sum(nn::Dropout().forward(w));
  const auto seeds = resampled(loss), draws = host_draws(loss);
  check(seeds.size() == 1 && seeds[0]->shape.empty() && draws.size() == 1,
        what + ": a step refills one seed value, and the loss reads one draw");
  nn::SGD sgd({w}, 1.0f);
  sgd.accumulation_steps = accumulation;
  DropoutRun run;
  std::vector<float> summed(64, 0.0f);
  auto train = [&](auto &step, auto &&download) {
    for (int call = 1; call <= 4; ++call) {
      const float value = step();
      download();
      const auto mask = host_dropout_mask(*draws[0], 0.5f);
      float total = 0;
      for (int i = 0; i < 64; ++i) {
        total += expected[i] * mask[i];
        summed[i] += mask[i];
      }
      const std::string at = what + ", call " + std::to_string(call);
      check(value == total, at + ": the loss reads the mask the call leaves behind");
      if (call % accumulation == 0) {
        for (int i = 0; i < 64; ++i) expected[i] -= summed[i];
        std::fill(summed.begin(), summed.end(), 0.0f);
      }
      same_bits(w->values(), expected, at + ": the gradient reads the loss's mask");
      run.losses.push_back(value);
      run.masks.push_back(mask);
    }
  };
  if (resident) {
    auto step = nn::compile_resident(sgd, loss, options);
    train(step, [&] { step.download_state(); });
  } else {
    auto step = sgd.compile(loss, options);
    train(step, [] {});
  }
  return run;
}

void dropout_training() {
  const auto host = dropout_steps(false, 1);
  for (const auto &run : {host, dropout_steps(true, 1), dropout_steps(false, 2), dropout_steps(true, 2)}) {
    for (size_t call = 0; call < run.masks.size(); ++call) {
      const auto &mask = run.masks[call];
      const auto dropped = std::count(mask.begin(), mask.end(), 0.0f);
      const auto kept = std::count(mask.begin(), mask.end(), 2.0f);
      check(dropped > 0 && kept > 0 && dropped + kept == 64, "a mask holds 0 and 1 / (1 - p) = 2");
      check(call == 0 || mask != run.masks[call - 1], "each call draws a new mask");
    }
    check(run.masks == host.masks, "manual_seed repeats the masks of every step path");
  }
}

void linear_values() {
  nn::manual_seed(3);
  nn::Linear layer(4, 2);
  const float bound = 0.5f;
  for (const auto &tensor : {layer.weight, layer.bias})
    for (float value : tensor->values())
      check(-bound <= value && value <= bound, "Linear(4, 2) draws within 1/sqrt(4)");
  nn::Linear wide(4, 64);
  for (const auto &tensor : {wide.weight, wide.bias}) {
    float largest = 0;
    for (float value : tensor->values()) largest = std::max(largest, std::abs(value));
    check(largest <= bound && largest > 0.9f * bound, "Linear(4, 64)'s draws fill the range 1/sqrt(4)");
  }
  nn::manual_seed(3);
  nn::Linear again(4, 2);
  same_bits(again.weight->values(), layer.weight->values(), "manual_seed repeats Linear's weight");
  nn::Linear empty(0, 3);
  check(empty.weight->shape == std::vector<int>{3, 0}, "in_features 0 gives an empty weight");
  same_bits(empty.bias->values(), std::vector<float>{0, 0, 0}, "in_features 0 gives a +0 bias");
  rejects_exactly<std::invalid_argument>([] { nn::Linear(-1, 2); }, "negative in_features");

  layer.load_state_dict({{"weight", tensor({2, 4}, {1, 2, 3, 4, -1, 0, 0.5f, 2})},
                         {"bias", tensor({2}, {0.25f, -3})}});
  auto x = tensor({2, 4}, {1, 0, -1, 2, 0.5f, 0.5f, 0.5f, 0.5f});
  same_bits(Kernel::compile(layer.forward(x), options).run(),
            std::vector<float>{6.25f, -0.5f, 5.25f, -2.25f}, "Linear computes x @ weight^T + bias");
  same_bits(Kernel::compile(layer.forward(tensor({4}, {1, 1, 1, 1})), options).run(),
            std::vector<float>{10.25f, -1.5f}, "Linear maps a vector");
  nn::Linear plain(2, 1, false);
  plain.load_state_dict({{"weight", tensor({1, 2}, {2, -1})}});
  same_bits(Kernel::compile(plain.forward(tensor({1, 2}, {3, 4})), options).run(),
            std::vector<float>{2}, "Linear without bias");
}

std::vector<float> run(const TensorPtr &e) { return run_poisoned(Kernel::compile(e, options), "module kernel"); }

void conv2d_values() {
  nn::manual_seed(3);
  nn::Conv2d layer(4, 6, {3, 2}, 1, 0, 1, 2);
  check(keys(layer.state_dict()) == std::vector<std::string>{"bias", "weight"} &&
            layer.weight->shape == std::vector<int>{6, 2, 3, 2} && layer.bias->shape == std::vector<int>{6},
        "Conv2d(4, 6, {3, 2}, groups 2) has PyTorch's weight [6, 2, 3, 2] and bias [6]");
  const float bound = 1 / std::sqrt(12.0f);
  float largest = 0;
  for (const auto &tensor : {layer.weight, layer.bias})
    for (float value : tensor->values()) {
      check(-bound <= value && value <= bound, "Conv2d draws within 1/sqrt(4 / 2 * 3 * 2)");
      largest = std::max(largest, std::abs(value));
    }
  check(largest > 0.8f * bound, "Conv2d's draws reach toward its bound");
  nn::manual_seed(3);
  nn::Conv2d again(4, 6, {3, 2}, 1, 0, 1, 2);
  same_bits(again.weight->values(), layer.weight->values(), "manual_seed repeats Conv2d's weight");
  nn::Conv2d plain(2, 3, 1, 1, 0, 1, 1, false);
  check(!plain.bias && keys(plain.state_dict()) == std::vector<std::string>{"weight"}, "Conv2d without bias");
  nn::Conv2d empty(0, 3, 2);
  check(empty.weight->shape == std::vector<int>{3, 0, 2, 2}, "in_channels 0 gives an empty weight");
  same_bits(empty.bias->values(), std::vector<float>{0, 0, 0}, "in_channels 0 gives a +0 bias");
  rejects_exactly<std::invalid_argument>([] { nn::Conv2d(4, 6, 3, 1, 0, 1, 4); }, "groups not dividing the outputs",
                                         "Conv2d: ");
  rejects_exactly<std::invalid_argument>([] { nn::Conv2d(3, 6, 3, 1, 0, 1, 2); }, "groups not dividing the inputs",
                                         "Conv2d: ");
  rejects_exactly<std::invalid_argument>([] { nn::Conv2d(2, 2, 3, 1, 0, 1, 0); }, "groups 0", "Conv2d: ");

  nn::Conv2d padded(1, 1, 2, 1, 1);
  padded.load_state_dict({{"weight", tensor({1, 1, 2, 2}, {1, 2, 3, 4})}, {"bias", tensor({1}, {0.5f})}});
  same_bits(run(padded.forward(tensor({1, 1, 2, 2}, {1, 2, 3, 4}))),
            std::vector<float>{4.5f, 11.5f, 6.5f, 14.5f, 30.5f, 14.5f, 6.5f, 11.5f, 4.5f},
            "Conv2d applies its padding and bias");
  nn::Conv2d strided(1, 1, 1, {1, 2}, 0, 1, 1, false);
  strided.load_state_dict({{"weight", tensor({1, 1, 1, 1}, {2})}});
  same_bits(run(strided.forward(tensor({1, 1, 1, 5}, {1, 2, 3, 4, 5}))), std::vector<float>{2, 6, 10},
            "Conv2d applies its stride");
  nn::Sequential net{std::make_shared<nn::Conv2d>(1, 2, 3), relu,
                     [](const TensorPtr &x) { return nn::max_pool2d(x, 2); },
                     std::make_shared<nn::Conv2d>(2, 1, 1, 1, 0, 1, 1, false)};
  check(keys(net.state_dict()) == std::vector<std::string>{"0.bias", "0.weight", "3.weight"},
        "Sequential{Conv2d, relu, max_pool2d, Conv2d} has PyTorch's keys");
  check(net.forward(zeros({2, 1, 6, 6}))->shape == std::vector<int>{2, 1, 2, 2},
        "the pool in Sequential halves the convolution's 4 x 4");
}

void normal_values() {
  nn::manual_seed(5);
  const auto first = nn::normal({3, 4});
  nn::manual_seed(5);
  same_bits(nn::normal({3, 4})->values(), first->values(), "manual_seed repeats normal");
  check(first->op == Op::ARRAY && first->shape == std::vector<int>{3, 4}, "normal makes an ARRAY of its shape");
  nn::manual_seed(5);
  same_bits(nn::randn({3, 4})->values(), first->values(), "randn draws normal(shape, 0, 1)");

  constexpr int n = 200000;
  const float mean = 2.0f, std = 0.5f;
  const auto drawn = nn::normal({n}, mean, std);
  const auto sample = drawn->values();
  double total = 0, squares = 0;
  int within = 0, finite = 0;
  for (float v : sample) {
    finite += std::isfinite(v);
    total += v;
    within += std::abs(v - mean) < std;
  }
  check(finite == n, "normal draws finite values");
  const double sample_mean = total / n;
  for (float v : sample) squares += (v - sample_mean) * (v - sample_mean);
  const double sample_std = std::sqrt(squares / n), p = 0.682689492137;
  check(std::abs(sample_mean - mean) < 6 * std / std::sqrt(double(n)), "normal's sample mean");
  check(std::abs(sample_std - std) < 6 * std / std::sqrt(2.0 * n), "normal's sample std");
  check(std::abs(double(within) / n - p) < 6 * std::sqrt(p * (1 - p) / n), "normal's fraction within one std");

  same_bits(nn::normal({3}, -1.5f, 0.0f)->values(), std::vector<float>{-1.5f, -1.5f, -1.5f},
            "std 0 gives the mean");
  for (float bad : {-1.0f, std::numeric_limits<float>::quiet_NaN()})
    rejects_exactly<std::invalid_argument>([&] { nn::normal({2}, 0.0f, bad); }, "a negative or NaN std",
                                           "normal:");
}

void embedding_values() {
  nn::manual_seed(7);
  nn::Embedding table(1000, 16);
  check(keys(table.state_dict()) == std::vector<std::string>{"weight"} &&
            table.weight->shape == std::vector<int>{1000, 16},
        "Embedding has weight [num_embeddings, embedding_dim]");
  double total = 0, squares = 0;
  for (float v : table.weight->values()) total += v, squares += double(v) * v;
  const double n = 16000;
  check(std::abs(total / n) < 6 / std::sqrt(n) && std::abs(squares / n - 1) < 6 * std::sqrt(2 / n),
        "Embedding starts N(0, 1)");
  nn::manual_seed(7);
  same_bits(nn::Embedding(1000, 16).weight->values(), table.weight->values(), "manual_seed repeats Embedding");

  nn::Embedding small(3, 2);
  small.load_state_dict({{"weight", tensor({3, 2}, {1, 2, 3, 4, -0.0f, 6})}});
  const auto ids = tensor({2, 2}, {2, 0, 2, -0.0f});
  const auto rows = small.forward(ids);
  check(rows->shape == std::vector<int>{2, 2, 2}, "Embedding output is ids + [embedding_dim]");
  same_bits(run(rows), std::vector<float>{-0.0f, 6, 1, 2, -0.0f, 6, 1, 2}, "Embedding gathers rows by id");
  same_bits(run(small.forward(tensor(1.0f))), std::vector<float>{3, 4}, "a scalar id gives one row");
  const auto upstream = tensor({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
  same_bits(run(gradients(sum(rows * upstream), {small.weight})[0]), std::vector<float>{10, 12, 0, 0, 6, 8},
            "Embedding's weight gradient sums repeated ids");
  for (const float bad : run(small.forward(tensor({2}, {3, 0.5f}))))
    check(std::isnan(bad), "an id outside the table gives a NaN row");
  rejects_exactly<std::invalid_argument>([] { nn::Embedding(-1, 2); }, "negative num_embeddings");
}

void layer_norm_values() {
  check(keys(nn::LayerNorm(4).state_dict()) == std::vector<std::string>{"bias", "weight"} &&
            keys(nn::LayerNorm(4, 1e-5f, true, false).state_dict()) == std::vector<std::string>{"weight"} &&
            nn::LayerNorm(4, 1e-5f, false).state_dict().empty() &&
            nn::LayerNorm(4, 1e-5f, false, true).bias == nullptr,
        "LayerNorm's keys follow elementwise_affine and bias");
  nn::LayerNorm grid({2, 3});
  check(grid.normalized_shape == std::vector<int>{2, 3} && grid.eps == 1e-5f, "LayerNorm keeps its arguments");
  same_bits(grid.weight->values(), std::vector<float>(6, 1.0f), "LayerNorm's weight starts at ones");
  same_bits(grid.bias->values(), std::vector<float>(6, 0.0f), "LayerNorm's bias starts at +0");

  nn::LayerNorm exact(2, 0.0f);
  exact.load_state_dict({{"weight", tensor({2}, {2, 3})}, {"bias", tensor({2}, {0.5f, -1})}});
  same_bits(run(exact.forward(tensor({2, 2}, {1, 3, -4, -2}))), std::vector<float>{-1.5f, 2, -1.5f, 2},
            "LayerNorm divides by the biased standard deviation, then scales and shifts");
  same_bits(run(nn::LayerNorm(std::vector<int>{2, 2}, 0.0f, false).forward(
                tensor({2, 2, 2}, {1, 3, 1, 3, 5, 5, 7, 7}))),
            std::vector<float>{-1, 1, -1, 1, -1, -1, 1, 1}, "LayerNorm over two axes");

  nn::LayerNorm seven(7);
  const std::vector<float> bias{0.5f, -0.25f, 1, 0.75f, 2, 3, -4};
  seven.load_state_dict({{"weight", tensor({7}, std::vector<float>(7, 3))}, {"bias", tensor({7}, bias)}});
  same_bits(run(seven.forward(tensor({1, 7}, std::vector<float>(7, 0.1f)))), bias,
            "a constant row gives the bias");
  same_bits(run(seven.forward(tensor({1, 7}, std::vector<float>(7, 1e4f + 0.3f)))), bias,
            "a large constant row gives the bias");
  same_bits(run(nn::LayerNorm(1).forward(tensor({2, 1}, {3, -7}))), std::vector<float>{0, 0},
            "a single normalized element gives the bias");
  same_bits(run(nn::layer_norm(tensor({2}, {1, 3}), {2}, nullptr, nullptr, 3.0f)), std::vector<float>{-0.5f, 0.5f},
            "layer_norm adds eps to the variance under the square root");
  const auto unit = run(nn::LayerNorm(2).forward(tensor({2}, {1, 3})));
  const float spread = static_cast<float>(1 / std::sqrt(1 + 1e-5));
  check(std::abs(unit[0] + spread) < 1e-7f && std::abs(unit[1] - spread) < 1e-7f, "LayerNorm's default eps is 1e-5");
  nn::LayerNorm four(4);
  four.load_state_dict({{"weight", tensor({4}, {2, 2, 2, 2})}, {"bias", tensor({4}, {1, -1, 0.5f, 3})}});
  same_bits(run(four.forward(tensor({4}, {1e20f, -1e20f, 0, 0}))), std::vector<float>{1, -1, 0.5f, 3},
            "a row whose float32 variance overflows gives the bias");
  same_bits(run(four.forward(tensor({4}, {3e38f, -1e38f, 0, 0}))), std::vector<float>{1, -1, 0.5f, 3},
            "a row whose range exceeds FLT_MAX gives the bias");
  check(run(nn::LayerNorm(4).forward(zeros({0, 4}))).empty() &&
            run(nn::LayerNorm(0).forward(zeros({2, 0}))).empty(),
        "LayerNorm of an empty batch or an empty row is empty");

  rejects_exactly<std::invalid_argument>([] { nn::LayerNorm(4).forward(zeros({2, 5})); },
                                         "an input that does not end in normalized_shape", "layer_norm:");
  rejects_exactly<std::invalid_argument>([] { nn::LayerNorm(std::vector<int>{}).forward(zeros({2})); },
                                         "an empty normalized_shape", "layer_norm:");
  rejects_exactly<std::invalid_argument>([] { nn::layer_norm(zeros({2, 4}), {4}, nullptr, zeros({3})); },
                                         "a bias of the wrong shape", "layer_norm:");
}

void rms_norm_values() {
  check(keys(nn::RMSNorm(4).state_dict()) == std::vector<std::string>{"weight"} &&
            nn::RMSNorm(4, std::nullopt, false).state_dict().empty(),
        "RMSNorm's keys follow elementwise_affine");
  nn::RMSNorm grid({2, 3});
  check(grid.normalized_shape == std::vector<int>{2, 3} && !grid.eps, "RMSNorm keeps its arguments");
  same_bits(grid.weight->values(), std::vector<float>(6, 1.0f), "RMSNorm's weight starts at ones");

  nn::RMSNorm exact(4, 0.0f);
  exact.load_state_dict({{"weight", tensor({4}, {2, 3, -1, 0.5f})}});
  same_bits(run(exact.forward(tensor({4}, {1, -1, -1, 1}))), std::vector<float>{2, -3, 1, 0.5f},
            "RMSNorm divides by the root mean square, then scales");
  same_bits(run(nn::RMSNorm(4).forward(zeros({1, 4}))), std::vector<float>(4, 0.0f), "a zero row stays zero");
  same_bits(run(nn::rms_norm(tensor({2}, {3, 4}), {2}, nullptr, 3.5f)), std::vector<float>{0.75f, 1},
            "rms_norm adds eps to the mean square under the square root");
  same_bits(run(exact.forward(tensor({4}, {1e20f, -1e20f, 1, 0}))), std::vector<float>{0, -0.0f, -0.0f, 0},
            "a row whose float32 mean square overflows gives zeros");
  const auto x = tensor({1, 4}, {1e-4f, -3e-4f, 2e-4f, 0});
  same_bits(run(nn::RMSNorm(4).forward(x)), run(nn::rms_norm(x, {4}, nullptr, FLT_EPSILON)),
            "RMSNorm's default eps is float32's epsilon");
  check(run(nn::RMSNorm(4).forward(x)) != run(nn::rms_norm(x, {4}, nullptr, 1e-6f)), "eps changes small rows");
  same_bits(run(nn::RMSNorm(4, 1e-6f).forward(x)), run(nn::rms_norm(x, {4}, nullptr, 1e-6f)),
            "RMSNorm passes its eps");
  rejects_exactly<std::invalid_argument>([] { nn::RMSNorm(4).forward(zeros({4, 2})); },
                                         "an input that does not end in normalized_shape", "rms_norm:");
}

std::vector<float> dequantized(const std::vector<float> &codes, const std::vector<float> &scales,
                               const std::vector<float> &biases, int group) {
  std::vector<float> out;
  for (size_t i = 0; i < codes.size(); ++i) {
    const float scaled = codes[i] * scales[i / group];
    out.push_back(biases.empty() ? scaled : scaled + biases[i / group]);
  }
  return out;
}

void dequantize_values() {
  const std::vector<float> codes{0, 1, 2, 15, 7, 8, 9, 3, 14, 13, 12, 11, 4, 5, 6, 10};
  std::vector<std::uint8_t> bytes;
  for (size_t i = 0; i < codes.size(); i += 2)
    bytes.push_back(static_cast<std::uint8_t>(int(codes[i]) | int(codes[i + 1]) << 4));
  const auto q = packed({2, 8}, StorageType::U4, bytes);
  const std::vector<float> scales{0.1f, -3e-3f, 1.0f / 3, 2.5f}, biases{-0.7f, 1e-3f, 0.25f, -8.0f};
  const auto s = tensor({2, 2}, scales), b = tensor({2, 2}, biases);
  same_bits(run(nn::dequantize(q, s, b, 4)), dequantized(codes, scales, biases, 4),
            "dequantize multiplies each code by its group's scale, then adds its bias");
  same_bits(run(nn::dequantize(q, s, nullptr, 4)), dequantized(codes, scales, {}, 4), "null biases add nothing");
  check(nn::dequantize(q, s, b, 4)->shape == std::vector<int>{2, 8}, "dequantize keeps the codes' shape");

  std::vector<float> table_codes;
  std::vector<std::uint8_t> table_bytes;
  for (int i = 0; i < 80; ++i) table_codes.push_back(float((i * 7 + i / 16) % 16));
  for (int i = 0; i < 80; i += 2)
    table_bytes.push_back(static_cast<std::uint8_t>(int(table_codes[i]) | int(table_codes[i + 1]) << 4));
  std::vector<float> table_scales, table_biases;
  for (int i = 0; i < 10; ++i) table_scales.push_back(0.01f * float(i + 1)), table_biases.push_back(-0.03f * float(i));
  const auto table = packed({5, 16}, StorageType::U4, table_bytes);
  const auto ts = tensor({5, 2}, table_scales), tb = tensor({5, 2}, table_biases), ids = tensor({3}, {4, 0, 2});
  std::vector<float> want;
  for (const int row : {4, 0, 2}) {
    const auto rows = dequantized({table_codes.begin() + row * 16, table_codes.begin() + row * 16 + 16},
                                  {table_scales.begin() + row * 2, table_scales.begin() + row * 2 + 2},
                                  {table_biases.begin() + row * 2, table_biases.begin() + row * 2 + 2}, 8);
    want.insert(want.end(), rows.begin(), rows.end());
  }
  const auto gathered = nn::dequantize(gather(table, ids), gather(ts, ids), gather(tb, ids), 8);
  same_bits(run(gathered), want, "dequantizing gathered rows gives the dequantized table's rows");
  same_bits(run(gather(nn::dequantize(table, ts, tb, 8), ids)), want, "gathering the dequantized table agrees");
  auto largest_scratch = [](const TensorPtr &e) {
    size_t largest = 0;
    for (const auto &binding : generate(e, {genType::C}).bindings)
      if (binding.role == BufferRole::Scratch) largest = std::max(largest, binding.numel);
    return largest;
  };
  check(largest_scratch(gathered) < 80, "gathering codes first stores no float32 table");
  check(largest_scratch(sum(nn::dequantize(table, ts, tb, 8) * tensor({16}, std::vector<float>(16, 0.5f)), {1})) == 0,
        "a sum over dequantized codes reads them as it goes");
  check(largest_scratch(gather(nn::dequantize(table, ts, tb, 8), ids)) >= 80,
        "a dequantized gather table takes a stage that stores it in float32");

  rejects_exactly<std::invalid_argument>([&] { nn::dequantize(q, s, b, 3); }, "a group that does not divide a row",
                                         "dequantize: ");
  rejects_exactly<std::invalid_argument>([&] { nn::dequantize(q, tensor({2, 4}, std::vector<float>(8)), b, 4); },
                                         "scales of another shape", "dequantize: ");
  rejects_exactly<std::invalid_argument>([&] { nn::dequantize(q, s, tensor({2}, {0, 0}), 4); },
                                         "biases of another shape", "dequantize: ");
  rejects_exactly<std::invalid_argument>([&] { nn::dequantize(q, nullptr, b, 4); }, "null scales", "dequantize: ");
}

void dequantize_reads_loaded_codes() {
  const int rows = 32, columns = 1024, group = 64, groups = rows * columns / group;
  std::vector<std::uint8_t> codes(rows * columns / 2);
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<std::uint8_t>(i * 73 + i / 512);
  std::vector<std::uint16_t> scales(groups), biases(groups);
  for (int i = 0; i < groups; ++i) {
    scales[i] = static_cast<std::uint16_t>(0x3C00 + (i * 29) % 0x600);
    biases[i] = static_cast<std::uint16_t>(0xBC00 + (i * 13) % 0x700);
  }
  const nn::StateDict dict{{"q", packed({rows, columns}, StorageType::U4, codes)},
                           {"s", tensor({rows, columns / group}, StorageType::BF16, scales)},
                           {"b", tensor({rows, columns / group}, StorageType::BF16, biases)}};
  const auto path = files / "quantized.safetensors";
  nn::save(dict, path);
  const auto loaded = nn::load(path, nn::HalfFloats::Keep, nn::Float32s::Keep,
                               [](const std::string &) { return StorageType::U4; });
  if (std::endian::native == std::endian::little && pages_in_memory(loaded.at("q")->bytes()))
    for (const auto &[key, t] : loaded)
      check(tensor_detail::drops_host_pages(*t), "dequantize's operand " + key + " is the file's bytes");
  const auto from_file = nn::dequantize(loaded.at("q"), loaded.at("s"), loaded.at("b"), group);
  const auto wide = [&](const std::string &key) {
    const auto widened = widen(dict.at(key));
    return std::vector<float>(widened->values().begin(), widened->values().end());
  };
  const auto want = dequantized(wide("q"), wide("s"), wide("b"), group);
  same_bits(run(from_file), want, "dequantize over codes, scales and biases that load() mapped");
  for (const auto &[key, t] : loaded) tensor_detail::drop_host_pages(*t);
  same_bits(run(from_file), want, "dequantize over mapped operands whose pages went back");
}

TensorPtr rows_of(const TensorPtr &x, int begin, int end) {
  auto shape = x->shape;
  const auto width = x->values().size() / shape[0];
  shape[0] = end - begin;
  return tensor(shape, std::vector<float>(x->values().begin() + begin * width, x->values().begin() + end * width));
}

TensorPtr batch_of(const TensorPtr &x, int n, bool batch_first) {
  const int length = x->shape[batch_first ? 1 : 0], batch = x->shape[batch_first ? 0 : 1], width = x->shape[2];
  std::vector<float> values;
  for (int l = 0; l < length; ++l) {
    const auto row = x->values().begin() + ((batch_first ? n * length + l : l * batch + n) * width);
    values.insert(values.end(), row, row + width);
  }
  return tensor({length, width}, values);
}

void attention_values() {
  const float inf = std::numeric_limits<float>::infinity();
  nn::manual_seed(31);
  nn::MultiheadAttention wide(64, 4);
  check(names(wide.named_parameters()) ==
            std::vector<std::string>{"in_proj_weight", "in_proj_bias", "out_proj.weight", "out_proj.bias"},
        "MultiheadAttention's parameters in PyTorch's order");
  check(wide.in_proj_weight->shape == std::vector<int>{192, 64} && wide.in_proj_bias->shape == std::vector<int>{192} &&
            wide.out_proj->weight->shape == std::vector<int>{64, 64},
        "MultiheadAttention's shapes");
  check(wide.embed_dim == 64 && wide.num_heads == 4 && wide.dropout == 0 && !wide.batch_first,
        "MultiheadAttention keeps its arguments");
  same_bits(wide.in_proj_bias->values(), std::vector<float>(192, 0.0f), "in_proj_bias starts at +0");
  same_bits(wide.out_proj->bias->values(), std::vector<float>(64, 0.0f), "out_proj.bias starts at +0");
  auto largest = [](const TensorPtr &t) {
    float top = 0;
    for (const float value : t->values()) top = std::max(top, std::abs(value));
    return top;
  };
  const float xavier = std::sqrt(6.0f / (64 + 192));
  check(largest(wide.in_proj_weight) <= xavier && largest(wide.in_proj_weight) > 0.99f * xavier,
        "in_proj_weight is xavier-uniform over fan_in 64 and fan_out 192");
  check(largest(wide.out_proj->weight) <= 0.125f, "out_proj.weight starts as Linear(64, 64)'s");
  nn::manual_seed(31);
  same_bits(nn::MultiheadAttention(64, 4).in_proj_weight->values(), wide.in_proj_weight->values(),
            "manual_seed repeats in_proj_weight");
  nn::MultiheadAttention plain(4, 2, 0.0f, false);
  check(names(plain.named_parameters()) == std::vector<std::string>{"in_proj_weight", "out_proj.weight"} &&
            !plain.in_proj_bias && !plain.out_proj->bias,
        "without bias there are neither in_proj_bias nor out_proj.bias");

  for (const auto &[embed_dim, heads] : std::vector<std::pair<int, int>>{{6, 4}, {0, 1}, {4, 0}, {-4, 2}})
    rejects_exactly<std::invalid_argument>([&] { nn::MultiheadAttention(embed_dim, heads); },
                                           "embed_dim " + std::to_string(embed_dim) + " with " +
                                               std::to_string(heads) + " heads",
                                           "MultiheadAttention:");
  for (const float p : {-0.25f, 1.5f, std::numeric_limits<float>::quiet_NaN()})
    rejects_exactly<std::invalid_argument>([&] { nn::MultiheadAttention(4, 2, p); },
                                           "dropout " + std::to_string(p), "MultiheadAttention:");

  nn::MultiheadAttention mean(2, 2);
  mean.load_state_dict({{"in_proj_weight", tensor({6, 2}, {0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1})},
                        {"in_proj_bias", zeros({6})},
                        {"out_proj.weight", tensor({2, 2}, {1, 0, 0, 1})},
                        {"out_proj.bias", tensor({2}, {0.5f, -1})}});
  const auto query = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  const auto values = tensor({4, 2}, {1, 2, 3, -4, 5, 6, -1, 0});
  same_bits(run(mean.forward(query, values, values)), std::vector<float>{2.5f, 0, 2.5f, 0, 2.5f, 0},
            "equal scores average every value row");
  const auto mask = tensor({3, 4}, {0, -inf, -inf, -inf, 0, 0, -inf, -inf, -inf, -inf, -inf, -inf});
  same_bits(run(mean.forward(query, values, values, mask)), std::vector<float>{1.5f, 1, 2.5f, -2, 0.5f, -1},
            "attn_mask is added to the scores, and a query masked from every key gives out_proj.bias");
  same_bits(run(mean.forward(rows_of(query, 0, 2), values, values, nullptr, true)), std::vector<float>{1.5f, 1, 2.5f, -2},
            "is_causal lets query i see keys 0 to i");

  nn::MultiheadAttention scaled(4, 2);
  std::vector<float> identity(12 * 4, 0.0f);
  for (int row = 0; row < 12; ++row) identity[row * 4 + row % 4] = 1;
  scaled.load_state_dict({{"in_proj_weight", tensor({12, 4}, identity)},
                          {"in_proj_bias", zeros({12})},
                          {"out_proj.weight", tensor({4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1})},
                          {"out_proj.bias", zeros({4})}});
  const auto attended = run(scaled.forward(tensor({1, 4}, {1, 1, 0, 0}), tensor({2, 4}, {1, 0, 0, 0, 0, 0, 0, 0}),
                                           tensor({2, 4}, {1, 0, 2, 0, 0, 1, 0, 4})));
  const double first = 1 / (1 + std::exp(-1 / std::sqrt(2.0)));
  const std::vector<double> want{first, 1 - first, 1, 2};
  bool near = attended.size() == want.size();
  for (size_t i = 0; near && i < want.size(); ++i) near = std::abs(attended[i] - want[i]) < 1e-6;
  check(near, "each head scales its scores by 1/sqrt(head_dim)");

  nn::MultiheadAttention parts(2, 2);
  parts.load_state_dict({{"in_proj_weight", tensor({6, 2}, {1, 0, 0, 1, 100, 0, 0, 100, 0, 1, 1, 0})},
                         {"in_proj_bias", tensor({6}, {3, -3, 7, -7, 0.5f, -0.25f})},
                         {"out_proj.weight", tensor({2, 2}, {1, 0, 0, 1})},
                         {"out_proj.bias", zeros({2})}});
  same_bits(run(parts.forward(tensor({2, 2}, {1, 1, -5, 1}), tensor({3, 2}, {1, 0, 0, 1, -1, -1}),
                              tensor({3, 2}, {1, 2, 3, 4, 5, 6}))),
            std::vector<float>{2.5f, 4.75f, 6.5f, 4.75f},
            "query, key and value each use their own rows of in_proj_weight and in_proj_bias");

  nn::manual_seed(32);
  nn::MultiheadAttention causal(8, 2);
  const auto x = nn::normal({5, 8}), key = nn::normal({7, 8}), value = nn::normal({7, 8});
  const auto seen = run(causal.forward(x, key, value, nullptr, true));
  for (int i = 0; i < 5; ++i)
    same_bits(std::vector<float>(seen.begin() + i * 8, seen.begin() + (i + 1) * 8),
              run(causal.forward(rows_of(x, i, i + 1), rows_of(key, 0, i + 1), rows_of(value, 0, i + 1))),
              "causal query " + std::to_string(i) + " attends as if later keys did not exist");
  same_bits(run(causal.forward(x, key, value, zeros({5, 7}), true)), seen,
            "is_causal with a zero attn_mask is is_causal alone");
  auto mask_inputs = [&](const TensorPtr &attn_mask) {
    size_t found = 0;
    for (const auto &binding : generate(causal.forward(x, key, value, attn_mask, true)).bindings)
      found += binding.role == BufferRole::Input && binding.numel == 5 * 7;
    return found;
  };
  check(mask_inputs(nullptr) == 0 && mask_inputs(nn::normal({5, 7})) == 1,
        "is_causal binds no [L, S] input, and an attn_mask binds one");

  std::vector<float> blocked(5 * 7, 0.0f);
  std::fill(blocked.begin() + 3 * 7, blocked.begin() + 4 * 7, -inf);
  const auto grads = gradients(sum(causal.forward(x, key, value, tensor({5, 7}, blocked)) * nn::normal({5, 8})),
                               {x, key, value, causal.in_proj_weight});
  for (const auto &grad : grads)
    for (const float g : run(grad)) check(std::isfinite(g), "a fully masked query keeps every gradient finite");
  const auto x_grad = run(grads[0]);
  check(std::all_of(x_grad.begin() + 3 * 8, x_grad.begin() + 4 * 8, [](float g) { return g == 0; }) &&
            std::any_of(x_grad.begin(), x_grad.begin() + 3 * 8, [](float g) { return g != 0; }),
        "a fully masked query gets zero gradient, and the others do not");

  for (const bool batch_first : {false, true}) {
    nn::manual_seed(33);
    nn::MultiheadAttention batched(8, 4, 0.0f, true, batch_first);
    const auto q = nn::normal(batch_first ? std::vector<int>{2, 3, 8} : std::vector<int>{3, 2, 8});
    const auto kv = nn::normal(batch_first ? std::vector<int>{2, 5, 8} : std::vector<int>{5, 2, 8});
    const auto out = batched.forward(q, kv, kv);
    check(out->shape == q->shape, "batched output keeps the query's layout");
    const auto y = tensor(out->shape, run(out));
    for (int n = 0; n < 2; ++n)
      same_bits(batch_of(y, n, batch_first)->values(),
                run(batched.forward(batch_of(q, n, batch_first), batch_of(kv, n, batch_first),
                                    batch_of(kv, n, batch_first))),
                std::string(batch_first ? "batch_first" : "sequence-first") + " batch element " +
                    std::to_string(n) + " attends alone");
  }

  for (const bool is_causal : {false, true}) {
    const std::string mode = is_causal ? " with is_causal" : "";
    same_bits(run(mean.forward(query, zeros({0, 2}), zeros({0, 2}), nullptr, is_causal)),
              std::vector<float>{0.5f, -1, 0.5f, -1, 0.5f, -1}, "no keys gives out_proj.bias" + mode);
    const auto none = mean.forward(zeros({0, 2}), values, values, nullptr, is_causal);
    check(none->shape == std::vector<int>{0, 2} && run(none).empty(), "no queries gives an empty output" + mode);
  }

  nn::manual_seed(34);
  nn::MultiheadAttention dropped(4, 2, 0.5f);
  const auto heads = nn::normal({3, 2, 4}), keys_values = nn::normal({5, 2, 4});
  const auto trained = host_draws(dropped.forward(heads, keys_values, keys_values));
  check(trained.size() == 1 && trained[0]->shape == std::vector<int>{2, 2, 3, 5},
        "training-mode dropout masks the [N, heads, L, S] weights");
  nn::MultiheadAttention kept(4, 2);
  kept.load_state_dict(dropped.state_dict());
  check(host_draws(kept.forward(heads, keys_values, keys_values)).empty(), "dropout 0 draws no mask");
  dropped.eval();
  check(!dropped.out_proj->is_training(), "eval() reaches out_proj");
  same_bits(run(dropped.forward(heads, keys_values, keys_values)), run(kept.forward(heads, keys_values, keys_values)),
            "evaluation mode skips attention dropout");
  dropped.train();
  const auto loss = sum(dropped.forward(heads, keys_values, keys_values));
  nn::SGD sgd(dropped.parameters(), 0.01f);
  auto step = sgd.compile(loss, options);
  const auto draw = host_draws(loss).at(0);
  step();
  const auto first_mask = host_dropout_mask(*draw, 0.5f);
  step();
  check(host_dropout_mask(*draw, 0.5f) != first_mask, "each optimizer step draws a new attention mask");

  rejects_exactly<std::invalid_argument>([&] { mean.forward(nullptr, values, values); }, "a null query",
                                         "MultiheadAttention:");
  for (const auto &[q, k, v] : std::vector<std::tuple<TensorPtr, TensorPtr, TensorPtr>>{
           {zeros({2}), zeros({2}), zeros({2})},
           {zeros({1, 1, 3, 2}), zeros({1, 1, 3, 2}), zeros({1, 1, 3, 2})},
           {zeros({3, 4}), zeros({4, 4}), zeros({4, 4})},
           {query, zeros({4, 2}), zeros({5, 2})},
           {query, zeros({4, 2, 2}), zeros({4, 2, 2})},
           {zeros({3, 2, 2}), zeros({4, 1, 2}), zeros({4, 1, 2})}})
    rejects_exactly<std::invalid_argument>([&] { mean.forward(q, k, v); },
                                           "query " + shape_to_str(q->shape) + ", key " + shape_to_str(k->shape) +
                                               ", value " + shape_to_str(v->shape),
                                           "MultiheadAttention:");
  rejects_exactly<std::invalid_argument>([&] { mean.forward(query, values, values, zeros({4, 3})); },
                                         "an attn_mask that is not [L, S]", "MultiheadAttention:");
}

void module_round_trip() {
  const auto source = classifier(11), target = classifier(12);
  const float inf = std::numeric_limits<float>::infinity();
  source->state_dict().at("2.bias")->values()[0] = -0.0f;
  source->state_dict().at("2.bias")->values()[1] = std::numeric_limits<float>::quiet_NaN();
  source->state_dict().at("2.bias")->values()[2] = -inf;
  const auto path = files / "classifier.safetensors";
  nn::save(source->state_dict(), path);
  const auto before = target->parameters();
  const auto keys_back = target->load_state_dict(nn::load(path));
  check(keys_back.missing_keys.empty() && keys_back.unexpected_keys.empty(), "strict load reports nothing");
  check(target->parameters() == before, "loading keeps the parameter tensors");
  same_dicts(source->state_dict(), target->state_dict(), "model file round trip");
}

void load_is_in_place() {
  const auto model = classifier(21), reference = classifier(22);
  auto x = zeros({rows, 4}), y = zeros({rows});
  const auto [inputs, labels] = batch(0);
  std::copy(inputs.begin(), inputs.end(), x->values().begin());
  std::copy(labels.begin(), labels.end(), y->values().begin());
  nn::SGD optim(model->parameters(), 0.1f);
  auto step = optim.compile(nn::sparse_categorical_crossentropy(model->forward(x), y), options);
  const float expected = Kernel::compile(
      nn::sparse_categorical_crossentropy(reference->forward(x), y), options).run().at(0);
  model->load_state_dict(reference->state_dict());
  same_bits(std::vector<float>{step()}, std::vector<float>{expected},
            "a step compiled before the load trains the loaded values");
}

void strict_and_atomic_loads() {
  const auto model = classifier(31), other = classifier(32);
  const auto original = snapshot(model->state_dict());
  auto with = [&](const std::string &drop, const std::string &extra, const std::string &reshape) {
    nn::StateDict dict = snapshot(other->state_dict());
    if (!drop.empty()) dict.erase(drop);
    if (!extra.empty()) dict[extra] = scalar(1);
    if (!reshape.empty()) dict[reshape] = zeros({5});
    return dict;
  };
  auto unchanged = [&](const std::string &what) { same_dicts(original, model->state_dict(), what); };
  rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(with("2.bias", "", "")); },
                                         "strict load with a missing key", "Module::load_state_dict:");
  unchanged("a missing key leaves every parameter unchanged");
  rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(with("", "3.weight", "")); },
                                         "strict load with an unexpected key", "Module::load_state_dict:");
  unchanged("an unexpected key leaves every parameter unchanged");
  for (bool strict : {true, false}) {
    rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(with("", "", "2.bias"), strict); },
                                           "a shape mismatch", "Module::load_state_dict:");
    unchanged("a shape mismatch leaves every parameter unchanged");
  }
  auto expression = with("", "", "");
  expression["2.bias"] = expression["2.bias"] + scalar(0);
  rejects_exactly<std::invalid_argument>([&] { model->load_state_dict(expression); },
                                         "an expression value", "Module::load_state_dict:");
  unchanged("an expression value leaves every parameter unchanged");

  const auto result = model->load_state_dict(with("0.bias", "extra", ""), false);
  check(result.missing_keys == std::vector<std::string>{"0.bias"} &&
            result.unexpected_keys == std::vector<std::string>{"extra"},
        "non-strict load returns the missing and unexpected keys");
  same_bits(model->state_dict().at("0.bias")->values(), original.at("0.bias")->values(),
            "a missing key keeps its value");
  for (const std::string key : {"0.weight", "2.weight", "2.bias"})
    same_bits(model->state_dict().at(key)->values(), other->state_dict().at(key)->values(),
              "non-strict load copies " + key);
}

void load_swaps_shared_storage() {
  nn::manual_seed(91);
  auto l1 = std::make_shared<nn::Linear>(3, 3), l2 = std::make_shared<nn::Linear>(3, 3);
  nn::Sequential a{l1, relu, l2}, b{l2, relu, l1};
  const auto first = snapshot(l1->state_dict()), second = snapshot(l2->state_dict());
  a.load_state_dict(b.state_dict());
  same_dicts(l1->state_dict(), second, "the first layer takes the second's values");
  same_dicts(l2->state_dict(), first, "the second layer takes the first's values");
}

struct Config {
  std::string name, optimizer;
  float lr, momentum = 0, weight_decay = 0;
  bool nesterov = false;
  float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
  float alpha = 0.99f;
  bool centered = false;
};

const std::vector<Config> &configs() {
  static const std::vector<Config> all{
      {"sgd_momentum", "sgd", 0.1f, 0.9f, 0.01f},
      {"sgd_nesterov", "sgd", 0.1f, 0.9f, 0.0f, true},
      {"adam", "adam", 0.01f},
      {"adamw", "adamw", 0.01f, 0.0f, 0.1f},
      {"rmsprop", "rmsprop", 0.01f},
      {.name = "rmsprop_centered_momentum", .optimizer = "rmsprop", .lr = 0.01f, .momentum = 0.9f,
       .weight_decay = 0.01f, .centered = true},
  };
  return all;
}

std::unique_ptr<nn::Optimizer> make(const Config &c, std::vector<TensorPtr> parameters) {
  if (c.optimizer == "sgd")
    return std::make_unique<nn::SGD>(std::move(parameters), c.lr, c.momentum, c.weight_decay, c.nesterov);
  if (c.optimizer == "adam")
    return std::make_unique<nn::Adam>(std::move(parameters), c.lr, std::pair{c.b1, c.b2}, c.eps);
  if (c.optimizer == "rmsprop")
    return std::make_unique<nn::RMSprop>(std::move(parameters), c.lr, c.alpha, c.eps, c.weight_decay, c.momentum,
                                         c.centered);
  return std::make_unique<nn::AdamW>(std::move(parameters), c.lr, std::pair{c.b1, c.b2}, c.eps, c.weight_decay);
}

struct Session {
  std::unique_ptr<nn::Sequential> model;
  std::unique_ptr<nn::Optimizer> optim;
  TensorPtr x = zeros({rows, 4}), y = zeros({rows});
  TensorPtr loss;

  Session(const Config &c, std::uint64_t seed)
      : model(classifier(seed)), optim(make(c, model->parameters())),
        loss(nn::sparse_categorical_crossentropy(model->forward(x), y)) {}

  void feed(int step, const nn::StateDict *batches = nullptr) const {
    std::vector<float> inputs, labels;
    if (batches) {
      const auto all_x = batches->at("x")->values(), all_y = batches->at("y")->values();
      inputs.assign(all_x.begin() + step * rows * 4, all_x.begin() + (step + 1) * rows * 4);
      labels.assign(all_y.begin() + step * rows, all_y.begin() + (step + 1) * rows);
    } else {
      std::tie(inputs, labels) = batch(step);
    }
    std::copy(inputs.begin(), inputs.end(), x->values().begin());
    std::copy(labels.begin(), labels.end(), y->values().begin());
  }
  template <class Step>
  std::vector<float> train(Step &step, int first, int last, const nn::StateDict *batches = nullptr) const {
    std::vector<float> losses;
    for (int i = first; i < last; ++i) {
      feed(i, batches);
      losses.push_back(step());
    }
    return losses;
  }
  void save(const fs::path &prefix) const {
    nn::save(model->state_dict(), prefix.string() + ".model.safetensors");
    nn::save(optim->state_dict(), prefix.string() + ".optim.safetensors");
  }
  void load(const fs::path &model_file, const fs::path &optim_file) const {
    model->load_state_dict(nn::load(model_file));
    optim->load_state_dict(nn::load(optim_file));
  }
  void load(const fs::path &prefix) const {
    load(prefix.string() + ".model.safetensors", prefix.string() + ".optim.safetensors");
  }
};

void same_state(const Session &a, const Session &b, const std::string &what) {
  same_dicts(a.model->state_dict(), b.model->state_dict(), what + ": model");
  same_dicts(a.optim->state_dict(), b.optim->state_dict(), what + ": optimizer");
}

std::vector<float> joined(std::vector<float> a, const std::vector<float> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

constexpr int before_save = 3, after_save = 3;

void resume_host_exactly() {
  for (const auto &c : configs()) {
    Session whole(c, 41);
    auto whole_step = whole.optim->compile(whole.loss, options);
    const auto expected = whole.train(whole_step, 0, before_save + after_save);

    Session first(c, 41);
    auto first_step = first.optim->compile(first.loss, options);
    const auto losses = first.train(first_step, 0, before_save);
    first.save(files / (c.name + ".host"));
    Session resumed(c, 42);
    auto resumed_step = resumed.optim->compile(resumed.loss, options);
    resumed.load(files / (c.name + ".host"));
    const auto rest = resumed.train(resumed_step, before_save, before_save + after_save);
    same_bits(joined(losses, rest), expected, c.name + " host losses across a checkpoint");
    same_state(resumed, whole, c.name + " host state across a checkpoint");
  }
}

void resume_resident_exactly() {
  for (const auto &c : configs()) {
    Session whole(c, 51);
    std::vector<float> expected;
    {
      auto step = nn::compile_resident(*whole.optim, whole.loss, options);
      expected = whole.train(step, 0, before_save + after_save);
      step.download_state();
    }
    Session first(c, 51);
    std::vector<float> losses;
    {
      auto step = nn::compile_resident(*first.optim, first.loss, options);
      losses = first.train(step, 0, before_save);
      rejects_exactly<std::logic_error>([&] { first.optim->state_dict(); },
                                        c.name + " saving resident state before download_state()", "Optimizer:");
      step.download_state();
      first.save(files / (c.name + ".resident"));
    }
    Session resumed(c, 52);
    resumed.load(files / (c.name + ".resident"));
    std::vector<float> rest;
    {
      auto step = nn::compile_resident(*resumed.optim, resumed.loss, options);
      rest = resumed.train(step, before_save, before_save + after_save);
      step.download_state();
    }
    same_bits(joined(losses, rest), expected, c.name + " resident losses across a checkpoint");
    same_state(resumed, whole, c.name + " resident state across a checkpoint");
  }
}

struct ShuffledSession {
  std::unique_ptr<nn::Sequential> model;
  nn::Adam optim;
  TensorPtr x = zeros({rows, 4}), y = zeros({rows});
  TensorPtr loss = nn::sparse_categorical_crossentropy(model->forward(x), y);
  nn::Batches batches;

  explicit ShuffledSession(std::uint64_t seed)
      : model(dropout_classifier(seed)), optim(model->parameters(), 0.01f),
        batches({data(0), data(1)}, {x, y}) {}
  static std::unique_ptr<nn::Sequential> dropout_classifier(std::uint64_t seed) {
    nn::manual_seed(seed);
    return std::unique_ptr<nn::Sequential>(new nn::Sequential{std::make_shared<nn::Linear>(4, 8), relu,
                                                              std::make_shared<nn::Dropout>(0.5f),
                                                              std::make_shared<nn::Linear>(8, 3)});
  }
  static TensorPtr data(int which) {
    std::vector<float> all_x, all_y;
    for (int step = 0; step < 3; ++step) {
      const auto [x, y] = batch(step);
      all_x.insert(all_x.end(), x.begin(), x.end());
      all_y.insert(all_y.end(), y.begin(), y.end());
    }
    return which == 0 ? tensor({3 * rows, 4}, all_x) : tensor({3 * rows}, all_y);
  }
  template <class Step> std::vector<float> train(Step &step, int steps) {
    std::vector<float> losses;
    for (int i = 0; i < steps; ++i) {
      batches.next();
      losses.push_back(step());
    }
    return losses;
  }
  void save(const fs::path &prefix) const {
    nn::save(model->state_dict(), prefix.string() + ".model.safetensors");
    nn::save(optim.state_dict(), prefix.string() + ".optim.safetensors");
    nn::save(nn::default_generator().state_dict(), prefix.string() + ".generator.safetensors");
    nn::save(batches.state_dict(), prefix.string() + ".batches.safetensors");
  }
  void load(const fs::path &prefix) {
    model->load_state_dict(nn::load(prefix.string() + ".model.safetensors"));
    optim.load_state_dict(nn::load(prefix.string() + ".optim.safetensors"));
    nn::default_generator().load_state_dict(nn::load(prefix.string() + ".generator.safetensors"));
    batches.load_state_dict(nn::load(prefix.string() + ".batches.safetensors"));
  }
};

void resume_dropout_and_shuffles_exactly() {
  for (const bool resident : {false, true}) {
    const std::string what = resident ? "resident" : "host";
    auto run = [&](ShuffledSession &session, int steps) {
      if (!resident) {
        auto step = session.optim.compile(session.loss, options);
        return session.train(step, steps);
      }
      auto step = nn::compile_resident(session.optim, session.loss, options);
      auto losses = session.train(step, steps);
      step.download_state();
      return losses;
    };
    ShuffledSession whole(61);
    const auto expected = run(whole, 9);
    const auto whole_generator = nn::default_generator().state_dict();
    ShuffledSession first(61);
    const auto losses = run(first, 4);
    first.save(files / ("shuffled." + what));
    ShuffledSession resumed(62);
    std::vector<float> rest;
    if (resident) {
      resumed.load(files / ("shuffled." + what));
      rest = run(resumed, 5);
    } else {
      auto step = resumed.optim.compile(resumed.loss, options);
      resumed.load(files / ("shuffled." + what));
      rest = resumed.train(step, 5);
    }
    same_bits(joined(losses, rest), expected, what + " dropout losses across a checkpoint");
    same_dicts(resumed.model->state_dict(), whole.model->state_dict(), what + " dropout model across a checkpoint");
    same_dicts(nn::default_generator().state_dict(), whole_generator, what + " generator across a checkpoint");
    same_dicts(resumed.batches.state_dict(), whole.batches.state_dict(), what + " batches across a checkpoint");
  }
}

void generator_and_batches_dicts() {
  nn::Generator generator(0x123456789abcdefull);
  nn::uniform({5}, 0, 1, generator);
  const auto dict = generator.state_dict();
  same_bits(dict.at("seed")->values(), std::vector<float>{0xcdef, 0x89ab, 0x4567, 0x123},
            "a generator's seed is four 16-bit limbs, least significant first");
  same_bits(dict.at("offset")->values(), std::vector<float>{5, 0, 0, 0}, "the offset counts draws");
  nn::Generator copy(7);
  copy.load_state_dict(dict);
  same_bits(nn::uniform({4}, 0, 1, copy)->values(), nn::uniform({4}, 0, 1, generator)->values(),
            "a loaded generator continues the saved one's draws");
  copy.manual_seed(0x123456789abcdefull);
  same_dicts(copy.state_dict(), nn::Generator(0x123456789abcdefull).state_dict(), "manual_seed resets the offset");

  const auto before = copy.state_dict();
  auto limb = [](float value) { return tensor({4}, {0, 0, 0, value}); };
  for (const auto &[bad, message] : std::vector<std::pair<nn::StateDict, std::string>>{
           {{{"seed", limb(0)}}, "missing key offset"},
           {{{"seed", limb(0)}, {"offset", limb(0)}, {"extra", limb(0)}}, "unexpected key extra"},
           {{{"seed", zeros({3})}, {"offset", limb(0)}}, "'seed' has shape [3]"},
           {{{"seed", limb(65536)}, {"offset", limb(0)}}, "seed[3] is 65536.000000"},
           {{{"seed", limb(0)}, {"offset", limb(-1)}}, "offset[3] is -1.000000"},
           {{{"seed", limb(0)}, {"offset", limb(0.5f)}}, "offset[3] is 0.500000"}}) {
    const auto error = rejects_exactly<std::invalid_argument>([&] { copy.load_state_dict(bad); },
                                                              "a generator dict with " + message,
                                                              "Generator::load_state_dict:");
    check(error.find(message) != std::string::npos, "the generator rejection names " + message + ": " + error);
    same_dicts(copy.state_dict(), before, "a rejected generator load changes nothing");
  }

  const auto x = tensor({4, 1}, {0, 1, 2, 3}), into = zeros({2, 1});
  nn::Batches batches({x}, {into}, true, generator);
  batches.next();
  const auto saved = batches.state_dict();
  check(keys(saved) == std::vector<std::string>{"order", "position"} && saved.at("position")->values()[0] == 1,
        "Batches saves its order and how many batches the epoch has filled");
  nn::Batches loaded({x}, {into}, false);
  loaded.load_state_dict(saved);
  same_dicts(loaded.state_dict(), saved, "Batches loads its order and position");
  for (const auto &[bad, message] : std::vector<std::pair<nn::StateDict, std::string>>{
           {{{"order", tensor({4}, {0, 1, 1, 3})}, {"position", scalar(0)}}, "order is not a permutation"},
           {{{"order", tensor({4}, {0, 1, 2, 4})}, {"position", scalar(0)}}, "order is not a permutation"},
           {{{"order", tensor({4}, {0, 1, 2, 2.5f})}, {"position", scalar(0)}}, "order is not a permutation"},
           {{{"order", tensor({3}, {0, 1, 2})}, {"position", scalar(0)}}, "'order' has shape [3]"},
           {{{"order", tensor({4}, {0, 1, 2, 3})}, {"position", scalar(3)}}, "position 3.000000 is not"},
           {{{"order", tensor({4}, {0, 1, 2, 3})}}, "missing key position"}}) {
    const auto error = rejects_exactly<std::invalid_argument>([&] { loaded.load_state_dict(bad); },
                                                              "a Batches dict with " + message,
                                                              "Batches::load_state_dict:");
    check(error.find(message) != std::string::npos, "the Batches rejection names " + message + ": " + error);
    same_dicts(loaded.state_dict(), saved, "a rejected Batches load changes nothing");
  }
}

void reads_keep_versions() {
  nn::Linear layer(3, 2);
  nn::SGD sgd(layer.parameters(), 0.1f, 0.9f);
  const auto data = nn::rand({8, 3});
  nn::Batches batches({data}, {zeros({4, 3})}, false);
  const auto source = tensor({1, 1}, {1.0f});
  nn::Linear target(1, 1, false);
  const auto versions = [](const std::vector<TensorPtr> &arrays) {
    std::vector<std::uint64_t> out;
    for (const auto &array : arrays) out.push_back(array->version);
    return out;
  };
  const std::vector<TensorPtr> read{layer.weight, sgd.momentum_buffer()[0], data, source};
  const auto before = versions(read);
  nn::save(layer.state_dict(), files / "versions.safetensors");
  const auto saved = sgd.state_dict();
  batches.next();
  batches.next();
  target.load_state_dict({{"weight", source}});
  check(versions(read) == before, "save, state_dict, Batches::next and load_state_dict leave read arrays' versions");
  std::vector<TensorPtr> entries;
  for (const auto &[key, value] : saved) entries.push_back(value);
  const auto loaded = versions(entries);
  sgd.load_state_dict(saved);
  check(versions(entries) == loaded, "an optimizer load leaves the dict's versions");
}

nn::StateDict edited(const nn::StateDict &dict, const std::function<void(nn::StateDict &)> &change) {
  auto copy = snapshot(dict);
  change(copy);
  return copy;
}

void resident_session_rejects_optimizer_loads() {
  for (const auto &c : configs()) {
    Session s(c, 53);
    const auto dict = edited(s.optim->state_dict(), [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); });
    {
      auto step = nn::compile_resident(*s.optim, s.loss, options);
      s.train(step, 0, 2);
      step.download_state();
      const auto model = snapshot(s.model->state_dict());
      const auto optim = s.optim->state_dict();
      rejects_exactly<std::logic_error>([&] { s.optim->load_state_dict(dict); },
                                        c.name + " loading into a live session", "Optimizer:");
      same_dicts(model, s.model->state_dict(), c.name + " a rejected load leaves the parameters");
      same_dicts(optim, s.optim->state_dict(), c.name + " a rejected load leaves lr, step and every array");
    }
    s.optim->load_state_dict(dict);
    same_bits(s.optim->state_dict().at("param_groups.0.lr")->values(), std::vector<float>{0.5f},
              c.name + " loading after the session ends");
  }
}

std::vector<std::string> sorted(std::vector<std::string> names) {
  std::sort(names.begin(), names.end());
  return names;
}

void optimizer_dict_format() {
  Session adam(configs()[2], 61);
  auto step = adam.optim->compile(adam.loss, options);
  const auto fresh = adam.optim->state_dict();
  std::vector<std::string> expected{"param_groups.0.params", "param_groups.0.lr", "param_groups.0.betas",
                                    "param_groups.0.eps", "param_groups.0.weight_decay"};
  for (int i = 0; i < 4; ++i)
    for (const std::string name : {"step", "exp_avg", "exp_avg_sq"})
      expected.push_back("state." + std::to_string(i) + "." + name);
  check(keys(fresh) == sorted(expected), "Adam's flattened torch.optim keys");
  same_bits(fresh.at("param_groups.0.params")->values(), std::vector<float>{0, 1, 2, 3},
            "params lists the parameter indices");
  for (int i = 0; i < 4; ++i) {
    const auto prefix = "state." + std::to_string(i) + ".";
    same_bits(fresh.at(prefix + "step")->values(), std::vector<float>{0}, "step 0 before the first update");
    check(fresh.at(prefix + "step")->shape.empty(), "the step is rank 0");
    for (const std::string name : {"exp_avg", "exp_avg_sq"})
      same_bits(fresh.at(prefix + name)->values(), std::vector<float>(fresh.at(prefix + name)->values().size(), 0.0f),
                "zero moments before the first update");
  }
  same_bits(fresh.at("param_groups.0.betas")->values(), std::vector<float>{0.9f, 0.999f}, "betas");
  same_bits(fresh.at("param_groups.0.eps")->values(), std::vector<float>{1e-8f}, "eps");
  same_bits(fresh.at("param_groups.0.lr")->values(), std::vector<float>{0.01f}, "lr");
  same_bits(fresh.at("param_groups.0.weight_decay")->values(), std::vector<float>{0}, "Adam's weight decay");
  adam.train(step, 0, 1);
  const auto saved = adam.optim->state_dict(), at_save = snapshot(saved);
  same_bits(saved.at("state.3.step")->values(), std::vector<float>{1}, "the step count after one update");
  adam.train(step, 1, 2);
  same_dicts(at_save, saved, "a saved dict holds copies that later updates leave alone");

  Session adamw(configs()[3], 62);
  same_bits(adamw.optim->state_dict().at("param_groups.0.weight_decay")->values(), std::vector<float>{0.1f},
            "AdamW's weight decay");
  Session nesterov(configs()[1], 63);
  const auto sgd = nesterov.optim->state_dict();
  expected = {"param_groups.0.params", "param_groups.0.lr", "param_groups.0.momentum", "param_groups.0.dampening",
              "param_groups.0.weight_decay", "param_groups.0.nesterov"};
  const auto groups = expected;
  for (int i = 0; i < 4; ++i)
    expected.push_back("state." + std::to_string(i) + ".momentum_buffer");
  check(keys(sgd) == sorted(expected), "SGD's flattened torch.optim keys");
  same_bits(sgd.at("param_groups.0.nesterov")->values(), std::vector<float>{1}, "nesterov is 1");
  same_bits(sgd.at("param_groups.0.dampening")->values(), std::vector<float>{0}, "dampening is 0");
  same_bits(sgd.at("param_groups.0.momentum")->values(), std::vector<float>{0.9f}, "momentum");
  nn::SGD plain(nesterov.model->parameters(), 0.1f);
  check(keys(plain.state_dict()) == sorted(groups), "SGD without momentum has no state");

  const std::vector<std::string> rmsprop_groups{
      "param_groups.0.params", "param_groups.0.lr", "param_groups.0.alpha", "param_groups.0.eps",
      "param_groups.0.weight_decay", "param_groups.0.momentum", "param_groups.0.centered"};
  auto rmsprop_keys = [&](const std::vector<std::string> &names) {
    auto all = rmsprop_groups;
    for (int i = 0; i < 4; ++i)
      for (const auto &name : names)
        all.push_back("state." + std::to_string(i) + "." + name);
    return sorted(all);
  };
  Session rmsprop(configs()[4], 64);
  auto rmsprop_step = rmsprop.optim->compile(rmsprop.loss, options);
  const auto rmsprop_fresh = rmsprop.optim->state_dict();
  check(keys(rmsprop_fresh) == rmsprop_keys({"step", "square_avg"}), "RMSprop's flattened torch.optim keys");
  for (int i = 0; i < 4; ++i) {
    const auto prefix = "state." + std::to_string(i) + ".";
    same_bits(rmsprop_fresh.at(prefix + "step")->values(), std::vector<float>{0},
              "RMSprop's step 0 before the first update");
    check(rmsprop_fresh.at(prefix + "step")->shape.empty(), "RMSprop's step is rank 0");
    const auto square_avg = rmsprop_fresh.at(prefix + "square_avg")->values();
    same_bits(square_avg, std::vector<float>(square_avg.size(), 0.0f), "zero square_avg before the first update");
  }
  same_bits(rmsprop_fresh.at("param_groups.0.lr")->values(), std::vector<float>{0.01f}, "RMSprop's lr");
  same_bits(rmsprop_fresh.at("param_groups.0.alpha")->values(), std::vector<float>{0.99f}, "alpha");
  same_bits(rmsprop_fresh.at("param_groups.0.eps")->values(), std::vector<float>{1e-8f}, "RMSprop's eps");
  same_bits(rmsprop_fresh.at("param_groups.0.centered")->values(), std::vector<float>{0}, "centered is 0");
  rmsprop.train(rmsprop_step, 0, 1);
  same_bits(rmsprop.optim->state_dict().at("state.3.step")->values(), std::vector<float>{1},
            "RMSprop's step count after one update");

  Session centered(configs()[5], 65);
  const auto full = centered.optim->state_dict();
  check(keys(full) == rmsprop_keys({"step", "square_avg", "momentum_buffer", "grad_avg"}),
        "centered RMSprop with momentum adds momentum_buffer and grad_avg");
  same_bits(full.at("param_groups.0.centered")->values(), std::vector<float>{1}, "centered is 1");
  same_bits(full.at("param_groups.0.momentum")->values(), std::vector<float>{0.9f}, "RMSprop's momentum");
  same_bits(full.at("param_groups.0.weight_decay")->values(), std::vector<float>{0.01f}, "RMSprop's weight decay");
}

void rejected_load(nn::Optimizer &optim, const nn::StateDict &before, const nn::StateDict &dict,
                   const std::string &what) {
  rejects_exactly<std::invalid_argument>([&] { optim.load_state_dict(dict); }, what,
                                         "Optimizer::load_state_dict:");
  same_dicts(before, optim.state_dict(), what + " leaves the state unchanged");
}

void optimizer_load_rejections() {
  Session s(configs()[2], 71);
  auto step = s.optim->compile(s.loss, options);
  s.train(step, 0, 1);
  const auto older = s.optim->state_dict();
  s.train(step, 1, 2);
  const auto before = s.optim->state_dict();
  auto rejected = [&](const nn::StateDict &dict, const std::string &what) {
    rejected_load(*s.optim, before, dict, what);
  };
  auto parameters = s.model->parameters();
  parameters.pop_back();
  rejected(nn::Adam(parameters, 0.01f).state_dict(), "a dict for three parameters");
  parameters = s.model->parameters();
  parameters.push_back(zeros({2}));
  rejected(nn::Adam(parameters, 0.01f).state_dict(), "a dict for five parameters");
  auto stateless = nn::Adam(parameters, 0.01f).state_dict();
  std::erase_if(stateless, [](const auto &entry) { return entry.first.starts_with("state."); });
  rejected(stateless, "a dict without state for five parameters");
  rejected(edited(older, [](auto &d) { d["param_groups.0.params"] = tensor({4}, {0, 1, 3, 2}); }),
           "parameter indices out of order");
  rejected(edited(older, [](auto &d) { d["state.2.exp_avg"] = zeros({3, 2}); }), "a state array of the wrong shape");
  rejected(edited(older, [](auto &d) { d["param_groups.0.betas"] = tensor({2}, {0.8f, 0.999f}); }),
           "different betas");
  rejected(edited(older, [](auto &d) { d["param_groups.0.betas"] = scalar(0.9f); }), "betas of the wrong shape");
  rejected(edited(older, [](auto &d) { d["param_groups.0.eps"] = scalar(1e-7f); }), "a different eps");
  rejected(edited(older, [](auto &d) { d["param_groups.0.weight_decay"] = scalar(0.01f); }),
           "a weight decay this Adam lacks");
  rejected(edited(older, [](auto &d) { d["state.1.step"] = scalar(2); }), "unequal step counts");
  for (float step_count : {2.5f, -1.0f, 0x1p63f, std::numeric_limits<float>::infinity()})
    rejected(edited(older, [&](auto &d) {
               for (int i = 0; i < 4; ++i) d["state." + std::to_string(i) + ".step"] = scalar(step_count);
             }),
             "step " + std::to_string(step_count));
  rejected(edited(older, [](auto &d) { d.erase("state.1.exp_avg_sq"); }), "partial state");
  rejected(edited(older, [](auto &d) { d.erase("param_groups.0.eps"); }), "a missing hyperparameter");
  rejected(edited(older, [](auto &d) { d["state.0.exp_avg"] = d["state.0.exp_avg"] + scalar(0); }),
           "an expression value");
  rejected(nn::SGD(s.model->parameters(), 0.01f, 0.9f).state_dict(), "an SGD dict into Adam");

  auto &adam = static_cast<nn::Adam &>(*s.optim);
  s.optim->load_state_dict(edited(older, [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); }));
  check(adam.lr == 0.5f && adam.steps() == 1, "load_state_dict restores lr and the step count");
  same_dicts(edited(older, [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); }), s.optim->state_dict(),
             "load_state_dict restores every state array");
  const auto large = edited(older, [](auto &d) {
    for (int i = 0; i < 4; ++i) d["state." + std::to_string(i) + ".step"] = scalar(0x1p32f);
  });
  s.optim->load_state_dict(large);
  check(adam.steps() == std::int64_t{1} << 32, "a step count above INT_MAX loads");
  same_dicts(large, s.optim->state_dict(), "a step count above INT_MAX saves as it loaded");

  auto empty = before;
  std::erase_if(empty, [](const auto &entry) { return entry.first.starts_with("state."); });
  s.optim->load_state_dict(empty);
  same_dicts(nn::Adam(s.model->parameters(), 0.01f).state_dict(), s.optim->state_dict(),
             "a dict without state loads as fresh state");
  check(adam.steps() == 0, "fresh state has step count 0");
  Session fresh(configs()[2], 71);
  fresh.model->load_state_dict(s.model->state_dict());
  auto fresh_step = fresh.optim->compile(fresh.loss, options);
  same_bits(s.train(step, 2, 4), fresh.train(fresh_step, 2, 4), "training from loaded fresh state");
  same_state(s, fresh, "state after training from loaded fresh state");

  Session g(configs()[1], 72);
  auto sgd_step = g.optim->compile(g.loss, options);
  g.train(sgd_step, 0, 1);
  const auto sgd_older = g.optim->state_dict();
  g.train(sgd_step, 1, 2);
  const auto sgd_before = g.optim->state_dict();
  auto sgd_rejected = [&](const std::string &key, float value) {
    rejected_load(*g.optim, sgd_before, edited(sgd_older, [&](auto &d) { d[key] = scalar(value); }),
                  "SGD with a different " + key);
  };
  sgd_rejected("param_groups.0.momentum", 0.8f);
  sgd_rejected("param_groups.0.nesterov", 0.0f);
  sgd_rejected("param_groups.0.dampening", 0.5f);
  sgd_rejected("param_groups.0.weight_decay", 0.01f);
  rejected_load(*g.optim, sgd_before, older, "an Adam dict into SGD");
  auto sgd_empty = sgd_before;
  std::erase_if(sgd_empty, [](const auto &entry) { return entry.first.starts_with("state."); });
  g.optim->load_state_dict(sgd_empty);
  for (const auto &buffer : static_cast<nn::SGD &>(*g.optim).momentum_buffer())
    same_bits(buffer->values(), std::vector<float>(buffer->values().size(), 0.0f),
              "a dict without state zeroes the momentum buffers");

  Session r(configs()[5], 73);
  auto rmsprop_step = r.optim->compile(r.loss, options);
  r.train(rmsprop_step, 0, 1);
  const auto rmsprop_older = r.optim->state_dict();
  r.train(rmsprop_step, 1, 2);
  const auto rmsprop_before = r.optim->state_dict();
  auto rmsprop_rejected = [&](const std::string &key, float value) {
    rejected_load(*r.optim, rmsprop_before, edited(rmsprop_older, [&](auto &d) { d[key] = scalar(value); }),
                  "RMSprop with a different " + key);
  };
  rmsprop_rejected("param_groups.0.alpha", 0.9f);
  rmsprop_rejected("param_groups.0.eps", 1e-7f);
  rmsprop_rejected("param_groups.0.weight_decay", 0.0f);
  rmsprop_rejected("param_groups.0.momentum", 0.8f);
  rmsprop_rejected("param_groups.0.centered", 0.0f);
  rejected_load(*r.optim, rmsprop_before, make(configs()[4], r.model->parameters())->state_dict(),
                "a plain RMSprop dict into centered RMSprop with momentum");
  rejected_load(*r.optim, rmsprop_before, older, "an Adam dict into RMSprop");

  const auto rmsprop_loaded = edited(rmsprop_older, [](auto &d) { d["param_groups.0.lr"] = scalar(0.5f); });
  r.optim->load_state_dict(rmsprop_loaded);
  check(static_cast<nn::RMSprop &>(*r.optim).lr == 0.5f, "RMSprop's load_state_dict restores lr");
  same_bits(r.optim->state_dict().at("state.0.step")->values(), std::vector<float>{1},
            "RMSprop's load_state_dict restores the step count");
  same_dicts(rmsprop_loaded, r.optim->state_dict(), "RMSprop's load_state_dict restores every state array");
  auto rmsprop_empty = rmsprop_before;
  std::erase_if(rmsprop_empty, [](const auto &entry) { return entry.first.starts_with("state."); });
  r.optim->load_state_dict(rmsprop_empty);
  same_dicts(make(configs()[5], r.model->parameters())->state_dict(), r.optim->state_dict(),
             "a dict without state loads RMSprop as fresh state: step 0 and zero buffers");
}

void fill(const TensorPtr &array, float value) {
  std::fill(array->values().begin(), array->values().end(), value);
}

void optimizer_loads_its_own_arrays() {
  auto p = tensor({2}, {1, 2}), q = tensor({2}, {3, 4}), r = scalar(5);
  nn::RMSprop rms({p, q, r}, 0.01f, 0.99f, 1e-8f, 0.0f, 0.9f, true);
  const std::vector<std::pair<std::string, const std::vector<TensorPtr> *>> arrays{
      {"square_avg", &rms.square_avg()}, {"momentum_buffer", &rms.momentum_buffer()}, {"grad_avg", &rms.grad_avg()}};
  for (size_t a = 0; a < arrays.size(); ++a)
    for (size_t i = 0; i < 3; ++i)
      fill((*arrays[a].second)[i], 10.0f * a + i);
  auto dict = rms.state_dict();
  for (const auto &[name, live] : arrays) {
    dict["state.0." + name] = (*live)[1];
    dict["state.1." + name] = (*live)[0];
  }
  dict["param_groups.0.lr"] = rms.square_avg()[2];
  dict["state.2.square_avg"] = scalar(7);
  rms.load_state_dict(dict);
  for (size_t a = 0; a < arrays.size(); ++a) {
    const float zero = 10.0f * a, one = zero + 1;
    same_bits((*arrays[a].second)[0]->values(), std::vector<float>{one, one},
              "RMSprop loads parameter 1's live " + arrays[a].first + " into parameter 0");
    same_bits((*arrays[a].second)[1]->values(), std::vector<float>{zero, zero},
              "RMSprop loads parameter 0's live " + arrays[a].first + " into parameter 1");
  }
  check(rms.lr == 2.0f, "an lr entry that is a state array loads the value it held before the call");
  same_bits(rms.square_avg()[2]->values(), std::vector<float>{7}, "the state array behind that lr entry loads");

  nn::Adam adam({p, q});
  fill(adam.exp_avg()[0], 4);
  fill(adam.exp_avg()[1], 9);
  auto adam_dict = adam.state_dict();
  adam_dict["state.0.exp_avg"] = adam.exp_avg()[1];
  adam_dict["state.1.exp_avg"] = adam.exp_avg()[0];
  adam.load_state_dict(adam_dict);
  same_bits(adam.exp_avg()[0]->values(), std::vector<float>{9, 9}, "Adam swaps its live exp_avg arrays");
  same_bits(adam.exp_avg()[1]->values(), std::vector<float>{4, 4}, "Adam swaps its live exp_avg arrays back");
}

void optimizer_load_names_the_setting() {
  auto p = tensor({2}, {1, 2});
  auto names = [](nn::Optimizer &into, const nn::StateDict &dict, const std::string &key, const std::string &what) {
    rejects_exactly<std::invalid_argument>([&] { into.load_state_dict(dict); }, what,
                                           "Optimizer::load_state_dict: param_groups.0." + key + " is ");
  };
  nn::RMSprop plain({p}), momentum({p}, 0.01f, 0.99f, 1e-8f, 0.0f, 0.9f),
      both({p}, 0.01f, 0.99f, 1e-8f, 0.0f, 0.9f, true);
  names(both, plain.state_dict(), "centered", "a plain RMSprop dict into centered RMSprop with momentum");
  names(momentum, plain.state_dict(), "momentum", "a plain RMSprop dict into RMSprop with momentum");
  names(plain, both.state_dict(), "centered", "a centered RMSprop dict with momentum into plain RMSprop");
  nn::SGD sgd({p}, 0.1f), sgd_momentum({p}, 0.1f, 0.9f);
  names(sgd, sgd_momentum.state_dict(), "momentum", "an SGD dict with momentum into SGD without it");
}

class Plain : public nn::Optimizer {
public:
  using Optimizer::Optimizer;

protected:
  std::vector<Assignment> assignments(const TensorPtr &p, const TensorPtr &g) override {
    return {{p, p - g}};
  }
};

void optimizer_state_dict_timing() {
  Session s(configs()[2], 81);
  s.optim->accumulation_steps = 2;
  auto step = s.optim->compile(s.loss, options);
  const auto between = s.optim->state_dict();
  s.train(step, 0, 1);
  rejects_exactly<std::logic_error>([&] { s.optim->state_dict(); }, "saving mid-accumulation", "Optimizer:");
  const auto partial = snapshot({{"sum", s.optim->accumulated_gradients().at(0)}});
  rejects_exactly<std::logic_error>([&] { s.optim->load_state_dict(between); }, "loading mid-accumulation",
                                    "Optimizer:");
  check(s.optim->microsteps() == 1, "a rejected load keeps the microstep count");
  same_dicts(partial, {{"sum", s.optim->accumulated_gradients()[0]}}, "a rejected load keeps the partial sum");
  s.train(step, 1, 2);
  same_bits(s.optim->state_dict().at("state.0.step")->values(), std::vector<float>{1},
            "saving after the accumulated update");

  Plain plain(s.model->parameters());
  rejects_exactly<std::logic_error>([&] { plain.state_dict(); }, "a custom optimizer's state_dict", "Optimizer:");
  rejects_exactly<std::logic_error>([&] { plain.load_state_dict({}); }, "a custom optimizer's load_state_dict",
                                    "Optimizer:");

  const auto ps = s.model->parameters();
  nn::Adam grouped({{ps[0]}, std::vector<TensorPtr>(ps.begin() + 1, ps.end())}, {0.1f, 0.01f});
  const auto fresh = s.optim->state_dict();
  rejects_exactly<std::logic_error>([&] { grouped.state_dict(); }, "saving several parameter groups",
                                    "Optimizer:");
  rejects_exactly<std::logic_error>([&] { grouped.load_state_dict(fresh); }, "loading several parameter groups",
                                    "Optimizer:");
}

void describe(std::ostream &out, const Config &c) {
  out << std::setprecision(std::numeric_limits<float>::max_digits10) << "{\"name\":\"" << c.name << "\",\"optimizer\":\"" << c.optimizer
      << "\",\"lr\":" << c.lr << ",\"momentum\":" << c.momentum << ",\"weight_decay\":" << c.weight_decay
      << ",\"nesterov\":" << (c.nesterov ? "true" : "false") << ",\"b1\":" << c.b1 << ",\"b2\":" << c.b2
      << ",\"eps\":" << c.eps << ",\"alpha\":" << c.alpha
      << ",\"centered\":" << (c.centered ? "true" : "false") << '}';
}

void pytorch_worker(const std::string &name, const fs::path &dir, int resume_at, int steps) {
  const auto found = std::find_if(configs().begin(), configs().end(),
                                  [&](const Config &c) { return c.name == name; });
  if (found == configs().end()) throw std::invalid_argument("unknown case: " + name);
  const auto batches = nn::load(dir / "batches.safetensors");
  const int total = resume_at + 2 * steps;
  check(batches.at("x")->shape == std::vector<int>{total, rows, 4} &&
            batches.at("y")->shape == std::vector<int>{total, rows},
        "batches.safetensors holds x [steps, rows, 4] and y [steps, rows]");

  Session resumed(*found, 1001);
  auto step = resumed.optim->compile(resumed.loss, options);
  resumed.load(dir / "torch.model.safetensors", dir / "torch.optim.safetensors");
  const auto resume = resumed.train(step, resume_at, resume_at + steps, &batches);
  resumed.save(dir / "intellect");
  const auto more = resumed.train(step, resume_at + steps, total, &batches);
  resumed.save(dir / "continued");

  Session fresh(*found, 1002);
  auto fresh_step = fresh.optim->compile(fresh.loss, options);
  fresh.train(fresh_step, 0, 2, &batches);
  fresh.load(dir / "initial.model.safetensors", dir / "torch.fresh.optim.safetensors");
  const auto from_start = fresh.train(fresh_step, 0, steps, &batches);
  fresh.save(dir / "fresh");
  nn::save({{"resume", tensor({steps}, resume)}, {"continue", tensor({steps}, more)},
            {"fresh", tensor({steps}, from_start)}},
           dir / "losses.safetensors");
}

struct BuiltModule {
  std::shared_ptr<nn::Module> module;
  std::function<TensorPtr(const nn::StateDict &)> forward;
};

template <class M, class... Args> BuiltModule built(Args &&...args) {
  auto module = std::make_shared<M>(std::forward<Args>(args)...);
  return {module, [module](const nn::StateDict &in) {
            return module->forward(in.at(in.contains("ids") ? "ids" : "input"));
          }};
}

BuiltModule attention(std::shared_ptr<nn::MultiheadAttention> module, bool is_causal = false) {
  return {module, [module, is_causal](const nn::StateDict &in) {
            const bool self = in.contains("input");
            return module->forward(in.at(self ? "input" : "query"), in.at(self ? "input" : "key"),
                                   in.at(self ? "input" : "value"),
                                   in.contains("attn_mask") ? in.at("attn_mask") : nullptr, is_causal);
          }};
}

const std::vector<std::pair<std::string, std::function<BuiltModule()>>> &module_cases() {
  static const std::vector<std::pair<std::string, std::function<BuiltModule()>>> cases{
      {"embedding", [] { return built<nn::Embedding>(1000, 64); }},
      {"layer_norm", [] { return built<nn::LayerNorm>(8); }},
      {"layer_norm_two_axes", [] { return built<nn::LayerNorm>(std::vector<int>{4, 5}, 1e-3f); }},
      {"layer_norm_no_bias", [] { return built<nn::LayerNorm>(6, 1e-5f, true, false); }},
      {"layer_norm_no_affine", [] { return built<nn::LayerNorm>(6, 1e-5f, false); }},
      {"rms_norm", [] { return built<nn::RMSNorm>(8); }},
      {"rms_norm_two_axes", [] { return built<nn::RMSNorm>(std::vector<int>{4, 5}, 1e-3f); }},
      {"rms_norm_no_affine", [] { return built<nn::RMSNorm>(6, std::nullopt, false); }},
      {"sequential", [] {
         return built<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
             std::make_shared<nn::Embedding>(50, 8), std::make_shared<nn::LayerNorm>(8),
             std::make_shared<nn::Linear>(8, 8), std::make_shared<nn::RMSNorm>(8)});
       }},
      {"activations", [] {
         return built<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
             std::make_shared<nn::Linear>(4, 8), [](const TensorPtr &x) { return nn::leaky_relu(x, 0.2f); },
             std::make_shared<nn::Linear>(8, 8), nn::gelu, std::make_shared<nn::Linear>(8, 3)});
       }},
      {"conv2d", [] { return built<nn::Conv2d>(3, 4, 3, 1, 1); }},
      {"conv2d_groups", [] {
         return built<nn::Conv2d>(4, 6, nn::Size2{3, 2}, nn::Size2{2, 1}, nn::Size2{1, 0}, nn::Size2{1, 2}, 2,
                                  false);
       }},
      {"cnn", [] {
         return built<nn::Sequential>(std::initializer_list<nn::Sequential::Layer>{
             std::make_shared<nn::Conv2d>(1, 4, 3, 1, 1), relu,
             [](const TensorPtr &x) { return nn::max_pool2d(x, 2); }, std::make_shared<nn::Conv2d>(4, 2, 3),
             [](const TensorPtr &x) { return nn::avg_pool2d(x, 2, 2, 0, true); }});
       }},
      {"attention", [] { return attention(std::make_shared<nn::MultiheadAttention>(32, 4)); }},
      {"attention_cross", [] { return attention(std::make_shared<nn::MultiheadAttention>(8, 4)); }},
      {"attention_batch_first_mask",
       [] { return attention(std::make_shared<nn::MultiheadAttention>(8, 2, 0.0f, true, true)); }},
      {"attention_causal", [] { return attention(std::make_shared<nn::MultiheadAttention>(8, 2), true); }},
      {"attention_no_bias", [] { return attention(std::make_shared<nn::MultiheadAttention>(8, 2, 0.0f, false)); }},
      {"attention_eval", [] {
         auto module = std::make_shared<nn::MultiheadAttention>(8, 2, 0.5f);
         module->eval();
         return attention(module);
       }},
      {"attention_no_keys", [] { return attention(std::make_shared<nn::MultiheadAttention>(8, 2)); }},
      {"attention_no_queries", [] { return attention(std::make_shared<nn::MultiheadAttention>(8, 2)); }},
  };
  return cases;
}

void module_worker(const fs::path &dir) {
  std::uint64_t seed = 100;
  for (const auto &[name, make] : module_cases()) {
    nn::manual_seed(seed++);
    const auto [module, forward] = make();
    const auto in = nn::load(dir / (name + ".in.safetensors"));
    nn::StateDict out, parameters;
    for (const auto &[key, value] : snapshot(module->state_dict())) out["init." + key] = value;
    for (const auto &[key, value] : in)
      if (key.starts_with("param.")) parameters[key.substr(6)] = value;
    module->load_state_dict(parameters);
    const auto y = forward(in);
    auto named = module->named_parameters();
    for (const std::string input : {"input", "query", "key", "value"})
      if (in.contains(input)) named.emplace_back(input, in.at(input));
    std::vector<TensorPtr> wanted;
    for (const auto &[key, tensor] : named) wanted.push_back(tensor);
    const auto grads = gradients(sum(y * in.at("upstream")), wanted);
    out["output"] = tensor(y->shape, run(y));
    for (size_t i = 0; i < named.size(); ++i)
      out["grad." + named[i].first] = tensor(named[i].second->shape, run(grads[i]));
    nn::save(out, dir / (name + ".out.safetensors"));
  }
}

void dropout_worker(const fs::path &dir, float p, float lr, int steps) {
  const auto batches = nn::load(dir / "batches.safetensors");
  check(batches.at("x")->shape == std::vector<int>{steps, rows, 4} &&
            batches.at("y")->shape == std::vector<int>{steps, rows},
        "batches.safetensors holds x [steps, rows, 4] and y [steps, rows]");
  nn::manual_seed(71);
  nn::Sequential model{std::make_shared<nn::Linear>(4, 8), relu, std::make_shared<nn::Dropout>(p),
                       std::make_shared<nn::Linear>(8, 3)};
  const auto initial = snapshot(model.state_dict());
  nn::save(initial, dir / "initial.model.safetensors");
  auto x = zeros({rows, 4}), y = zeros({rows});
  auto feed = [&](int step) {
    const auto all_x = batches.at("x")->values(), all_y = batches.at("y")->values();
    std::copy(all_x.begin() + step * rows * 4, all_x.begin() + (step + 1) * rows * 4, x->values().begin());
    std::copy(all_y.begin() + step * rows, all_y.begin() + (step + 1) * rows, y->values().begin());
  };
  auto draw_of = [](const TensorPtr &root) {
    const auto draws = host_draws(root);
    check(draws.size() == 1, "the model reads one dropout mask");
    return draws[0];
  };
  auto mask_of = [p](const TensorPtr &draw) { return tensor(draw->shape, host_dropout_mask(*draw, p)); };
  auto computed = [](const TensorPtr &value) {
    return tensor(value->shape, Kernel::compile(value, options).run());
  };

  feed(0);
  const auto logits = model.forward(x);
  const auto loss = nn::sparse_categorical_crossentropy(logits, y);
  nn::StateDict forward{{"logits", computed(logits)}, {"mask", mask_of(draw_of(logits))}};
  const auto named = model.named_parameters();
  const auto grads = gradients(loss, model.parameters());
  for (size_t i = 0; i < named.size(); ++i)
    forward["grad." + named[i].first] = computed(grads[i]);
  nn::save(forward, dir / "forward.safetensors");

  for (const bool resident : {false, true}) {
    model.load_state_dict(initial);
    const auto step_loss = nn::sparse_categorical_crossentropy(model.forward(x), y);
    const auto step_draw = draw_of(step_loss);
    nn::SGD sgd(model.parameters(), lr);
    std::vector<float> losses, masks;
    auto train = [&](auto &step) {
      for (int k = 0; k < steps; ++k) {
        feed(k);
        losses.push_back(step());
        const auto used = host_dropout_mask(*step_draw, p);
        masks.insert(masks.end(), used.begin(), used.end());
      }
    };
    if (resident) {
      auto step = nn::compile_resident(sgd, step_loss, options);
      train(step);
      step.download_state();
    } else {
      auto step = sgd.compile(step_loss, options);
      train(step);
    }
    const std::string name = resident ? "resident" : "host";
    nn::save({{"loss", tensor({steps}, losses)}, {"mask", tensor({steps, rows, 8}, masks)}},
             dir / (name + ".safetensors"));
    nn::save(model.state_dict(), dir / (name + ".model.safetensors"));
  }

  model.load_state_dict(initial);
  model.eval();
  feed(0);
  nn::save({{"logits", computed(model.forward(x))}}, dir / "eval.safetensors");

  nn::manual_seed(72);
  nn::MultiheadAttention attention(8, 2, p);
  nn::save(snapshot(attention.state_dict()), dir / "attention.model.safetensors");
  const auto in = nn::load(dir / "attention.in.safetensors");
  const auto input = in.at("input");
  const auto attended = attention.forward(input, input, input);
  nn::StateDict result{{"output", computed(attended)}, {"mask", mask_of(draw_of(attended))}};
  auto wanted = attention.named_parameters();
  wanted.emplace_back("input", input);
  std::vector<TensorPtr> targets;
  for (const auto &[name, target] : wanted) targets.push_back(target);
  const auto attention_grads = gradients(sum(attended * in.at("upstream")), targets);
  for (size_t i = 0; i < wanted.size(); ++i)
    result["grad." + wanted[i].first] = computed(attention_grads[i]);
  nn::save(result, dir / "attention.safetensors");
}
}

int main(int argc, char **argv) {
  try {
    fs::path root, dir, dropout_dir;
    std::string compiler, worker;
    int resume_at = 0, steps = 0;
    bool list = false, module_list = false, modules = false;
    float p = -1, lr = 0;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") compiler = argv[++i];
      else if (i + 1 < argc && arg == "--pytorch-worker") worker = argv[++i];
      else if (i + 1 < argc && arg == "--dir") dir = argv[++i];
      else if (i + 1 < argc && arg == "--resume-at") resume_at = std::stoi(argv[++i]);
      else if (i + 1 < argc && arg == "--steps") steps = std::stoi(argv[++i]);
      else if (i + 1 < argc && arg == "--dropout-worker") dropout_dir = argv[++i];
      else if (i + 1 < argc && arg == "--p") p = std::stof(argv[++i]);
      else if (i + 1 < argc && arg == "--lr") lr = std::stof(argv[++i]);
      else if (arg == "--list") list = true;
      else if (arg == "--module-list") module_list = true;
      else if (arg == "--module-worker") modules = true;
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    if (list) {
      std::cout << '[';
      for (size_t i = 0; i < configs().size(); ++i) {
        if (i) std::cout << ',';
        describe(std::cout, configs()[i]);
      }
      std::cout << ']' << std::endl;
      return 0;
    }
    if (module_list) {
      std::cout << '[';
      for (size_t i = 0; i < module_cases().size(); ++i)
        std::cout << (i ? "," : "") << '"' << module_cases()[i].first << '"';
      std::cout << ']' << std::endl;
      return 0;
    }
    check(!root.empty() && !compiler.empty(), "required test arguments --work-root and --cc");
    root = fs::absolute(root);
    fs::remove_all(root);
    files = root / "files";
    fs::create_directories(files);
    options = CompileOptions{Device::cpu()};
    options.native.compiler = compiler;
    options.native.work_root = root / "jit";
    if (modules) {
      check(!dir.empty(), "--module-worker needs --dir");
      module_worker(dir);
      fs::remove_all(root);
      return 0;
    }
    if (!worker.empty()) {
      check(!dir.empty() && resume_at > 0 && steps > 0, "--pytorch-worker needs --dir, --resume-at and --steps");
      pytorch_worker(worker, dir, resume_at, steps);
      fs::remove_all(root);
      return 0;
    }
    if (!dropout_dir.empty()) {
      check(p >= 0 && lr > 0 && steps > 0, "--dropout-worker needs --p, --lr and --steps");
      dropout_worker(dropout_dir, p, lr, steps);
      fs::remove_all(root);
      return 0;
    }
    file_round_trip();
    file_accepts_valid_layouts();
    file_widens_other_dtypes();
    file_keeps_half_floats();
    file_rounds_float32_to_bf16();
    file_keeps_packed_integers();
    file_keeps_microscaling_codes();
    file_rejections();
    files_stream_their_data();
    loaded_tensors_read_the_file();
    loaded_codes_read_the_file();
    failed_save_keeps_the_old_file();
    key_names_and_order();
    sequential_callables();
    training_modes();
    resampled_inputs();
    dropout_values();
    dropout_training();
    linear_values();
    conv2d_values();
    normal_values();
    embedding_values();
    layer_norm_values();
    rms_norm_values();
    dequantize_values();
    dequantize_reads_loaded_codes();
    attention_values();
    module_round_trip();
    load_is_in_place();
    strict_and_atomic_loads();
    load_swaps_shared_storage();
    optimizer_dict_format();
    optimizer_load_rejections();
    optimizer_loads_its_own_arrays();
    optimizer_load_names_the_setting();
    optimizer_state_dict_timing();
    resume_host_exactly();
    resume_resident_exactly();
    resume_dropout_and_shuffles_exactly();
    generator_and_batches_dicts();
    reads_keep_versions();
    resident_session_rejects_optimizer_loads();
    fs::remove_all(root);
    std::cout << "Modules and state dicts: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Module failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
