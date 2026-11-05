// Exact checks (tolerance 0) for state dicts and their safetensors files.
#include "intellect.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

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

// A safetensors file written byte by byte: the u64 header length, the header
// and the data, with `length` overriding the true header length.
fs::path raw_file(const std::string &name, const std::string &header,
                  const std::vector<float> &data, std::uint64_t length = UINT64_MAX) {
  if (length == UINT64_MAX) length = header.size();
  std::string bytes;
  for (int b = 0; b < 8; ++b) bytes += static_cast<char>(length >> (8 * b));
  bytes += header;
  for (float value : data) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (int b = 0; b < 4; ++b) bytes += static_cast<char>(bits >> (8 * b));
  }
  const auto path = files / name;
  std::ofstream(path, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
  return path;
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
      {"quote \"and\" unicode \xc3\xa9", tensor({1}, {7})}};
  const auto path = files / "round_trip.safetensors";
  nn::save(dict, path);
  same_dicts(dict, nn::load(path), "file round trip");
  nn::save({}, path);
  check(nn::load(path).empty(), "an empty state dict round-trips");
}

void file_accepts_valid_layouts() {
  // Space padding, ignored metadata, a header listing tensors in a different
  // order from their data, and zero-size tensors sharing an offset.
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

void file_rejections() {
  auto rejected = [](const fs::path &path, const std::string &what) {
    return rejects_exactly<std::invalid_argument>([&] { nn::load(path); }, what, "load: ");
  };
  const auto dtype = rejected(
      raw_file("f16.safetensors", "{\"half\":" + info("F16", "[2]", 0, 4) + "}", {0}),
      "a non-F32 dtype");
  check(dtype.find("half") != std::string::npos && dtype.find("F16") != std::string::npos &&
            dtype.find("float32") != std::string::npos,
        "the dtype error names the tensor and dtype and asks for float32: " + dtype);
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
  // Valid but for the repeated name, so only the duplicate check can reject it.
  rejected(raw_file("duplicate.safetensors",
                    "{\"a\":" + info("F32", "[1]", 0, 4) + ",\"a\":" + info("F32", "[1]", 4, 8) + "}",
                    {1, 2}),
           "a duplicate name");
  // Without the length check the parser would read past the buffer, so the
  // diagnosis, not just the rejection, shows the check ran.
  check(rejected(raw_file("past_eof.safetensors", "{}", {}, 1000),
                 "a header length past the end of the file").find("header length") != std::string::npos,
        "the error names the header length");
  rejected(raw_file("not_json.safetensors", "{\"a\":", {}), "a malformed header");
  rejected(raw_file("array.safetensors", "[]", {}), "a header that is not an object");
  rejected(raw_file("fraction.safetensors", "{\"a\":" + info("F32", "[1.5]", 0, 4) + "}", {1}),
           "a fractional dimension");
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
  rejects_exactly<std::runtime_error>(
      [&] { nn::save({}, files / "no-such-directory" / "x.safetensors"); },
      "saving into a missing directory", "save: ");
}
} // namespace

int main(int argc, char **argv) {
  try {
    fs::path root;
    std::string compiler;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") compiler = argv[++i];
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    check(!root.empty() && !compiler.empty(), "required test arguments --work-root and --cc");
    root = fs::absolute(root);
    fs::remove_all(root);
    files = root / "files";
    fs::create_directories(files);
    options = CompileOptions{Device::cpu()};
    options.native.compiler = compiler;
    options.native.work_root = root / "jit";
    file_round_trip();
    file_accepts_valid_layouts();
    file_rejections();
    fs::remove_all(root);
    std::cout << "Modules and state dicts: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Module failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
