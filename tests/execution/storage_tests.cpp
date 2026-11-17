#include "intellect.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {
struct Config {
  fs::path root;
  std::string cc, clang;
  bool required_llvm = false;
} config;

constexpr StorageType narrow_types[] = {StorageType::F16, StorageType::BF16};

std::string name(StorageType type) { return storage_name(type); }

std::vector<std::uint16_t> all_patterns() {
  std::vector<std::uint16_t> bits(65536);
  for (size_t i = 0; i < bits.size(); ++i)
    bits[i] = static_cast<std::uint16_t>(i);
  return bits;
}

std::shared_ptr<Tensor> every_pattern(StorageType type) { return tensor({65536}, type, all_patterns()); }

std::uint32_t bits_of(float value) { return std::bit_cast<std::uint32_t>(value); }

std::uint32_t defined_bits(std::uint16_t h, StorageType type) {
  const int mantissa_bits = type == StorageType::F16 ? 10 : 7;
  const int exponent_bits = 15 - mantissa_bits, bias = (1 << (exponent_bits - 1)) - 1;
  const std::uint32_t sign = h >> 15, exponent = (h >> mantissa_bits) & ((1u << exponent_bits) - 1),
                      mantissa = h & ((1u << mantissa_bits) - 1);
  if (exponent == (1u << exponent_bits) - 1)
    return sign << 31 | 0x7F800000u | mantissa << (23 - mantissa_bits);
  const double magnitude =
      exponent == 0 ? std::ldexp(double(mantissa), 1 - bias - mantissa_bits)
                    : std::ldexp(double(mantissa + (1u << mantissa_bits)), int(exponent) - bias - mantissa_bits);
  return bits_of(static_cast<float>(sign ? -magnitude : magnitude));
}

void widen_matches_definition() {
  for (const StorageType type : narrow_types) {
    const auto wide = widen(every_pattern(type));
    check(wide->storage_type() == StorageType::F32 && wide->shape == std::vector<int>{65536},
          name(type) + " widens to a float32 ARRAY of its shape");
    const auto values = wide->values();
    for (size_t i = 0; i < values.size(); ++i)
      check(bits_of(values[i]) == defined_bits(static_cast<std::uint16_t>(i), type),
            name(type) + " pattern " + std::to_string(i) + " widens to its defined value");
  }
  check(defined_bits(0x0001, StorageType::F16) == bits_of(0x1p-24f) &&
            defined_bits(0x7C01, StorageType::F16) == 0x7F802000u &&
            defined_bits(0x8001, StorageType::BF16) == 0x80010000u,
        "the definition itself gives known values");
}

void tensors() {
  const auto h = tensor({2, 2}, StorageType::BF16, {0x3F80, 0x4000, 0xBF80, 0x7FC1});
  check(h->op == Op::ARRAY && h->has_storage() && h->storage_type() == StorageType::BF16,
        "a bf16 tensor is an ARRAY holding its patterns");
  const auto bytes = h->bytes();
  std::vector<std::uint16_t> back(4);
  check(bytes.size() == 8, "a bf16 tensor holds 2 bytes per element");
  std::memcpy(back.data(), bytes.data(), bytes.size());
  check(back == std::vector<std::uint16_t>{0x3F80, 0x4000, 0xBF80, 0x7FC1},
        "bytes() returns the patterns as given");
  const auto f = tensor({3}, {1, 2, 3});
  check(f->storage_type() == StorageType::F32 && f->bytes().size() == 12 &&
            f->bytes().data() == reinterpret_cast<const std::byte *>(f->values().data()),
        "a float32 tensor's bytes() are its values");
  check(widen(f) == f, "widen of a float32 tensor returns it");
  check(zeros({2})->storage_type() == StorageType::F32 && (h * h)->storage_type() == StorageType::F32 &&
            std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2})->storage_type() == StorageType::F32,
        "constants, placeholders and every operation are float32");

  for (const StorageType type : narrow_types) {
    const auto t = tensor({2}, type, {1, 2});
    const auto message = rejects<std::logic_error>([&] { t->values(); }, "values() of " + name(type));
    check(message.find(name(type)) != std::string::npos && message.find("widen") != std::string::npos,
          "values() names the storage and widen(): " + message);
    rejects<std::logic_error>([&] { std::as_const(*t).values(); }, "const values() of " + name(type));
    check(t->version == 0, name(type) + " tensors stay at version 0");
  }
  rejects_exactly<std::invalid_argument>([] { tensor({2}, StorageType::F32, {1, 2}); },
                                         "f32 storage from 16-bit patterns");
  rejects_exactly<std::invalid_argument>([] { tensor({3}, StorageType::F16, {1, 2}); },
                                         "a pattern count that differs from the shape");
  rejects_exactly<std::invalid_argument>([] { widen(nullptr); }, "widen of null");
  rejects_exactly<std::invalid_argument>([&] { widen(h + h); }, "widen of an operation");
  rejects_exactly<std::invalid_argument>(
      [] { widen(std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{2})); }, "widen of a placeholder");
  rejects<std::logic_error>([&] { (h + h)->bytes(); }, "bytes() of an operation");
  const auto empty = tensor({0, 3}, StorageType::F16, {});
  check(empty->has_storage() && empty->bytes().empty() && widen(empty)->shape == std::vector<int>{0, 3},
        "an empty f16 tensor widens to an empty float32 tensor");
}

enum class Expect { Converts, Refuses };

// What generate() does with a narrow input on each backend. The inventory
// below fails for a backend missing here, so a new backend is classified
// before it ships.
const std::map<Backend, Expect> expected{{Backend::C, Expect::Refuses},
                                         {Backend::LLVM, Expect::Refuses},
                                         {Backend::ASM, Expect::Refuses},
                                         {Backend::CUDA, Expect::Refuses},
                                         {Backend::WGSL, Expect::Refuses}};

std::vector<Backend> generated_backends() {
  std::vector<Backend> found;
  for (int i = 0;; ++i) {
    const auto backend = static_cast<Backend>(i);
    try {
      generate(tensor({2}, {1, 2}) * tensor(2.0f), {backend});
    } catch (const std::invalid_argument &e) {
      check(std::string(e.what()).find("unsupported backend") != std::string::npos,
            "backend " + std::to_string(i) + " fails only as unsupported: " + e.what());
      return found;
    }
    found.push_back(backend);
  }
}

void backend_inventory() {
  const auto backends = generated_backends();
  check(backends.size() == expected.size(), "every backend generate() accepts is classified");
  for (const Backend backend : backends) {
    const auto row = expected.find(backend);
    check(row != expected.end(), "backend " + std::to_string(int(backend)) + " is classified");
    for (const StorageType type : narrow_types) {
      const auto w = tensor({2, 3}, type, {1, 2, 3, 4, 5, 6});
      const auto graph = w * tensor({3}, {1, 2, 3});
      const std::string what = "backend " + std::to_string(int(backend)) + " with a " + name(type) + " input";
      if (row->second == Expect::Refuses) {
        const auto message = rejects_exactly<std::invalid_argument>([&] { generate(graph, {backend}); }, what,
                                                                    "generate: ");
        check(message.find(name(type)) != std::string::npos && message.find("[2,3]") != std::string::npos,
              what + " names the storage and shape: " + message);
        continue;
      }
      const auto k = generate(graph, {backend});
      check(k.bindings[0].input == w && k.bindings[0].storage == type &&
                k.bindings[0].byte_size == 6 * storage_bytes(type),
            what + " declares its storage");
    }
  }
}
}

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--require-llvm") config.required_llvm = true;
      else if (i + 1 < argc && a == "--work-root") config.root = argv[++i];
      else if (i + 1 < argc && a == "--cc") config.cc = argv[++i];
      else if (i + 1 < argc && a == "--clang") config.clang = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    check(!config.root.empty() && !config.cc.empty(), "required test arguments");
    if (config.clang.empty()) check(!config.required_llvm, "required LLVM compiler absent");
    fs::remove_all(config.root);
    fs::create_directories(config.root);
    widen_matches_definition();
    tensors();
    backend_inventory();
    fs::remove_all(config.root);
    std::cout << "Storage: " << checks << " checks passed (LLVM "
              << (config.clang.empty() ? "absent" : "on") << ")\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Storage failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
