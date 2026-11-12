#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include "support/numeric_cases.hpp"
#include "aa_diagnostics.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Options {
  int device = 0, warmups = 3, samples = 15;
  size_t batch_launches = 100;
  std::optional<int> cpu_core;
  uint32_t seed = 20261017;
  bool required = false, corpus = false, smoke = false, list = false;
  bool aa_diagnostics = false, diagnostics_self_test = false, batch_explicit = false;
  std::string mode = "both", selected;
  std::vector<std::string> schedules{"baseline"};
  std::filesystem::path directory, cache_directory;
};
class BenchmarkOptions {
public:
  static CudaJitOptions jit(const Options &options, bool reuse) {
    CudaJitOptions result;
    result.device = options.device;
    result.reuse_device_buffers = reuse;
    result.compile_cache_directory = options.cache_directory;
    return result;
  }
};
struct Workload {
  NumericCase numeric;
  std::string kind, size, expression, reference;
  uint32_t seed;
};
struct Variant {
  std::string policy;
  GeneratedKernel g;
  double codegen_ms = 0;
  size_t forced = 0, tiled = 0, fused = 0, reduced = 0, rows = 0;
  // 0 when the plan keeps every sum's scalar order, so results must match the
  // strict reference bit for bit. Else 2 n u for the most terms n of a sum the
  // plan reorders (u = 2^-24): see check().
  double reorder = 0;
};
struct Sample {
  double wall;
  CudaTimings times;
};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
uint32_t number(std::string_view text, uint32_t minimum, uint32_t maximum) {
  uint32_t value = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      value < minimum || value > maximum)
    throw std::invalid_argument("invalid numeric argument: " + std::string(text));
  return value;
}
const std::vector<std::string> policies{"baseline", "default", "tile16",
                                        "scalar-reduction", "staged32-reduction"};
std::vector<std::string> schedule_list(const std::string &text) {
  if (text == "all") return {"baseline", "default", "tile16"};
  if (text == "reductions") return {"default", "scalar-reduction", "staged32-reduction"};
  std::vector<std::string> result;
  for (size_t start = 0, end = 0; end != std::string::npos; start = end + 1) {
    end = text.find(',', start);
    std::string name = text.substr(start, end == std::string::npos ? end : end - start);
    if (std::find(policies.begin(), policies.end(), name) == policies.end())
      throw std::invalid_argument("invalid schedule: " + text);
    if (std::find(result.begin(), result.end(), name) != result.end())
      throw std::invalid_argument("duplicate schedule: " + name);
    result.push_back(std::move(name));
  }
  return result;
}
std::string joined(const std::vector<std::string> &names, const std::string &quote) {
  std::string result;
  for (const auto &name : names) result += (result.empty() ? "" : ",") + quote + name + quote;
  return result;
}
std::string shape_text(const std::vector<int> &shape) {
  std::string result = "[";
  for (size_t i = 0; i < shape.size(); ++i)
    result += (i ? "," : "") + std::to_string(shape[i]);
  return result + "]";
}
std::string input_shapes(const NumericCase &c) {
  std::string result;
  for (const auto &h : c.inputs)
    result += (result.empty() ? "" : ";") + shape_text(h.shape);
  return result;
}
std::string json_string(const std::string &value) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') out << '\\' << c;
    else if (c < 32)
      out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
    else out << c;
  }
  out << '"';
  return out.str();
}
std::string csv_string(const std::string &value) {
  std::string result = "\"";
  for (char c : value) {
    if (c == '"') result += '"';
    result += c;
  }
  return result + '"';
}
std::ofstream file(const std::filesystem::path &path) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path, std::ios::binary);
  out << std::fixed << std::setprecision(9);
  return out;
}
// expected holds the strict host reference. With reorder, the plan adds a sum
// in another order, and an element also passes within reorder of the larger of
// its reference and the largest magnitude in the output: the rounding bound of
// two orders of a sum of terms of one sign. Sums whose terms cancel throughout
// can exceed it; no workload here does.
void check(const std::vector<float> &actual, const std::vector<float> &expected,
           const std::string &name, float tolerance = 0, double reorder = 0) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name + ": incorrect output size");
  double scale = 0;
  if (reorder > 0)
    for (float value : expected)
      if (std::isfinite(value)) scale = std::max(scale, std::abs(double(value)));
  for (size_t i = 0; i < actual.size(); ++i)
    if (!host_matches(actual[i], expected[i], tolerance) &&
        !(reorder > 0 && std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
          std::abs(double(actual[i]) - double(expected[i])) <=
              reorder * std::max(std::abs(double(expected[i])), scale))) {
      std::ostringstream message;
      message << name << (tolerance ? ": mismatch beyond tolerance at " : ": bitwise mismatch at ")
              << i << ", actual=0x" << std::hex
              << std::bit_cast<uint32_t>(actual[i]) << ", expected=0x"
              << std::bit_cast<uint32_t>(expected[i]);
      throw std::runtime_error(message.str());
    }
}
// Same order and rounding as host_matmul (+0 then ascending K, product rounded
// before the add), but cheap enough to check 1024-cubed outputs in full.
HostTensor strict_matmul(const HostTensor &a, const HostTensor &b) {
  if (a.shape.size() < 2 || b.shape.size() < 2 ||
      a.shape.back() != b.shape[b.shape.size() - 2])
    throw std::invalid_argument("strict matmul reference needs matching rank >= 2 operands");
  const size_t m = a.shape[a.shape.size() - 2], k = a.shape.back(), n = b.shape.back();
  const std::vector<int> a_batch(a.shape.begin(), a.shape.end() - 2),
      b_batch(b.shape.begin(), b.shape.end() - 2);
  HostTensor out{host_broadcast_shape(a_batch, b_batch), {}};
  const auto batch = out.shape;
  out.shape.push_back(static_cast<int>(m));
  out.shape.push_back(static_cast<int>(n));
  out.values.assign(host_count(out.shape), 0.0f);
  float *z = out.values.data();
  host_each(batch, [&](const std::vector<int> &coord) {
    auto offset = [&](const std::vector<int> &shape) {
      size_t skip = coord.size() - shape.size(), result = 0;
      for (size_t i = 0; i < shape.size(); ++i)
        result = result * shape[i] + (shape[i] == 1 ? 0 : coord[skip + i]);
      return result;
    };
    const float *x = a.values.data() + offset(a_batch) * m * k;
    const float *y = b.values.data() + offset(b_batch) * k * n;
    for (size_t i = 0; i < m; ++i)
      for (size_t p = 0; p < k; ++p) {
        const float lhs = x[i * k + p];
        for (size_t j = 0; j < n; ++j) {
          const float product = lhs * y[p * n + j];
          z[i * n + j] = z[i * n + j] + product;
        }
      }
    z += m * n;
  });
  return out;
}

class ReductionPrologueCases {
public:
  static NumericCase mse(HostRandom &rng, int count) {
    return {"mse-" + std::to_string(count) + "-all",
            {host_random(rng, {count}), host_random(rng, {count})},
            [](const Tensors &t) {
              auto difference = t[0] - t[1];
              return mean(difference * difference);
            },
            [](const Hosts &h) {
              auto difference = host_binary('-', h[0], h[1]);
              return host_reduce_all(host_binary('*', difference, difference), ReduceKind::Mean);
            }};
  }

  static NumericCase row_product(HostRandom &rng, int rows, int columns) {
    const std::vector<int> shape{rows, columns};
    return {"product-sum-" + std::to_string(rows) + "x" + std::to_string(columns) + "-axis1",
            {host_random(rng, shape), host_random(rng, shape)},
            [](const Tensors &t) { return sum(t[0] * t[1], {1}); },
            [](const Hosts &h) {
              return host_reduce(host_binary('*', h[0], h[1]), ReduceKind::Sum, {1}, false);
            }};
  }
};

// inject names one deliberately wrong expectation, proving that a failing
// self-test reports its diagnostic and exits nonzero.
void self_test(std::string_view inject) {
  if (inject == "checker")
    check({1.0f}, {std::bit_cast<float>(0x3f800001u)}, "checker injected failure");
  check({-0.0f, 1.25f, std::bit_cast<float>(0x7fc00001u)},
        {-0.0f, 1.25f, std::bit_cast<float>(0xffc00002u)}, "checker");
  const auto rejects = [](std::vector<float> a, std::vector<float> b, double reorder = 0) {
    bool rejected = false;
    try { check(a, b, "checker negative control", 0, reorder); }
    catch (const std::runtime_error &) { rejected = true; }
    if (!rejected) throw std::runtime_error("checker accepted an incorrect result");
  };
  rejects({-0.0f}, {0.0f});
  rejects({1.0f}, {std::bit_cast<float>(0x3f800001u)});
  rejects({std::numeric_limits<float>::quiet_NaN()}, {1.0f});
  // A reordered sum of 4 terms may round 8 u = 2^-21 of the output's scale, 2.
  const double four_terms = 2.0 * 4 * 0x1p-24;
  check({1.0f + 0x1p-21f, 2.0f}, {1.0f, 2.0f}, "checker reordered sum", 0, four_terms);
  rejects({1.0f + 0x1p-19f, 2.0f}, {1.0f, 2.0f}, four_terms);
  rejects({std::numeric_limits<float>::quiet_NaN(), 2.0f}, {1.0f, 2.0f}, four_terms);
  rejects({std::numeric_limits<float>::infinity(), 2.0f}, {1.0f, 2.0f}, four_terms);
  rejects({}, {0.0f});
  HostRandom rng(7);
  for (auto [a, b] : {std::pair<std::vector<int>, std::vector<int>>{{9, 21}, {21, 5}},
                      {{2, 1, 5, 7}, {1, 3, 7, 4}}, {{3, 6, 2}, {2, 4}}, {{4, 0}, {0, 3}}}) {
    Hosts h{host_random(rng, a), host_random(rng, b)};
    check(strict_matmul(h[0], h[1]).values, host_matmul(h[0], h[1]).values, "strict reference");
  }
  // An FMA would keep the -2^-46 residue that separate rounding cancels to +0.
  const float up = std::bit_cast<float>(0x3f800001u), down = std::bit_cast<float>(0x3f7ffffeu);
  HostTensor fa{{2, 2}, {-1.0f, up, -1.0f, up}}, fb{{2, 2}, {1.0f, 1.0f, down, down}};
  check(strict_matmul(fa, fb).values, {0.0f, 0.0f, 0.0f, 0.0f}, "strict reference no-FMA");
  check(host_matmul(fa, fb).values, {0.0f, 0.0f, 0.0f, 0.0f}, "host reference no-FMA");
  auto mse = ReductionPrologueCases::mse(rng, 4);
  mse.inputs = {{{4}, {1, 2, 4, 8}}, {{4}, {0, 0, 0, 0}}};
  check(mse.ref(mse.inputs).values, {21.25f}, "MSE reference");
  auto product = ReductionPrologueCases::row_product(rng, 2, 3);
  product.inputs = {{{2, 3}, {1, 2, 3, 4, 5, 6}}, {{2, 3}, {2, -3, 4, 5, -6, 7}}};
  check(product.ref(product.inputs).values, {8, 32}, "row product reference");
  std::cout << "CUDA benchmark checker self-test passed\n";
}

NumericCase matrix(std::string name, HostRandom &rng, std::vector<int> a,
                   std::vector<int> b, int composition = 0) {
  Hosts inputs{host_random(rng, a), host_random(rng, b)};
  if (composition) inputs.push_back(host_random(rng, {b.back()}));
  return {std::move(name), std::move(inputs),
          [composition](const Tensors &t) {
            auto product = matmul(t[0], t[1]);
            if (!composition) return product;
            auto biased = product + t[2];
            return composition == 1 ? biased : sum(biased, {-1});
          },
          [composition](const Hosts &h) {
            auto product = host_matmul(h[0], h[1]);
            if (!composition) return product;
            auto biased = host_binary('+', product, h[2]);
            return composition == 1 ? biased : host_reduce(
                biased, ReduceKind::Sum, {static_cast<int>(biased.shape.size()) - 1}, false);
          }};
}
NumericCase elementwise(std::string name, HostRandom &rng, int n) {
  return {std::move(name), {host_random(rng, {n}), host_random(rng, {n})},
          [](const Tensors &t) { return t[0] * t[1] + t[0]; },
          [](const Hosts &h) { return host_binary('+', host_binary('*', h[0], h[1]), h[0]); }};
}
NumericCase broadcast(std::string name, HostRandom &rng, std::vector<int> a,
                      std::vector<int> b, std::vector<int> bias) {
  return {std::move(name), {host_random(rng, a), host_random(rng, b), host_random(rng, bias)},
          [](const Tensors &t) { return t[0] * t[1] + t[2]; },
          [](const Hosts &h) { return host_binary('+', host_binary('*', h[0], h[1]), h[2]); }};
}
NumericCase reduction(std::string name, HostRandom &rng, std::vector<int> shape,
                      ReduceKind kind, std::vector<int> axes, bool keep = false) {
  return {std::move(name), {host_random(rng, shape)},
          [=](const Tensors &t) { return reduce(t[0], kind, axes, keep); },
          [=](const Hosts &h) { return host_reduce(h[0], kind, axes, keep); }};
}
NumericCase strict_product(std::string name, HostRandom &rng, std::vector<int> a,
                           std::vector<int> b, std::vector<int> bias = {}) {
  Hosts inputs{host_random(rng, a), host_random(rng, b)};
  const bool biased = !bias.empty();
  if (biased) inputs.push_back(host_random(rng, bias));
  return {std::move(name), std::move(inputs),
          [biased](const Tensors &t) {
            auto product = matmul(t[0], t[1]);
            return biased ? product + t[2] : product;
          },
          [biased](const Hosts &h) {
            auto product = strict_matmul(h[0], h[1]);
            return biased ? host_binary('+', product, h[2]) : product;
          }};
}
std::vector<Workload> workloads(const Options &o) {
  std::vector<Workload> cases;
  uint32_t ordinal = 0;
  auto add = [&](std::string name, std::string kind, std::string size, std::string expression, auto make,
                 std::string reference = "host") {
    uint32_t seed = o.seed + ordinal++;
    if (!o.selected.empty() && name != o.selected) return;
    HostRandom rng(seed);
    // Enumeration and one-case repetitions do not allocate unrelated inputs.
    auto numeric = o.list ? NumericCase{name, {}, {}, {}} : make(rng, name);
    if (numeric.name != name) throw std::logic_error("workload catalog name differs from generated case");
    cases.push_back({std::move(numeric), std::move(kind), std::move(size), std::move(expression),
                     std::move(reference), seed});
  };
  auto strict = [&](std::string kind, std::string size, std::string name, std::vector<int> a,
                    std::vector<int> b, std::vector<int> bias = {}) {
    std::string expression = bias.empty() ? "matmul(a,b)" : "matmul(a,b)+bias";
    add(std::move(name), std::move(kind), std::move(size), std::move(expression), [&](auto &r, const auto &label) {
      return strict_product(label, r, a, b, bias);
    }, "strict_matmul");
  };
  add("elementwise-256", "elementwise", "small", "a*b+a", [](auto &r, const auto &name) {
    return elementwise(name, r, 256);
  });
  add("matmul-7x13x11", "matmul", "small", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {7, 13}, {13, 11});
  });
  add("batched-2x5x7x3", "batched_matmul", "small", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {2, 5, 7}, {2, 7, 3});
  });
  add("batch-broadcast-2x3x5x7x3", "broadcast_matmul", "small", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {2, 1, 5, 7}, {1, 3, 7, 3});
  });
  add("matmul-bias-sum-7x13x11", "composed", "small", "sum(matmul(a,b)+bias,axis=-1)", [](auto &r, const auto &name) {
    return matrix(name, r, {7, 13}, {13, 11}, 2);
  });
  add("broadcast-31x47", "broadcast", "small", "a*b+bias", [](auto &r, const auto &name) {
    return broadcast(name, r, {31, 1}, {1, 47}, {47});
  });
  for (int axis : {0, 1})
    add("sum-17x31-axis" + std::to_string(axis), "reduction", "small", "sum(a,axis=" + std::to_string(axis) + ")",
        [axis](auto &r, const auto &name) {
      return reduction(name, r, {17, 31}, ReduceKind::Sum, {axis});
    });
  // Smoke changes the sampling budget in the adaptive driver, never coverage.
  for (int n : {65537, 1048576})
    add("elementwise-" + std::to_string(n), "elementwise", n == 65537 ? "medium" : "large", "a*b+a",
        [n](auto &r, const auto &name) {
      return elementwise(name, r, n);
    });
  add("matmul-63x127x95", "matmul", "medium", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {63, 127}, {127, 95});
  });
  add("matmul-192x257x160", "matmul", "large", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {192, 257}, {257, 160});
  });
  add("batched-4x31x47x29", "batched_matmul", "medium", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {4, 31, 47}, {4, 47, 29});
  });
  add("batch-broadcast-2x3x23x37x19", "broadcast_matmul", "medium", "matmul(a,b)", [](auto &r, const auto &name) {
    return matrix(name, r, {2, 1, 23, 37}, {1, 3, 37, 19});
  });
  add("matmul-bias-65x97x81", "matmul_bias", "medium", "matmul(a,b)+bias", [](auto &r, const auto &name) {
    return matrix(name, r, {65, 97}, {97, 81}, 1);
  });
  add("matmul-bias-sum-67x43x59", "composed", "medium", "sum(matmul(a,b)+bias,axis=-1)", [](auto &r, const auto &name) {
    return matrix(name, r, {67, 43}, {43, 59}, 2);
  });
  add("broadcast-17x13x257", "broadcast", "medium", "a*b+bias", [](auto &r, const auto &name) {
    return broadcast(name, r, {17, 1, 257}, {1, 13, 1}, {257});
  });
  add("broadcast-513x1025", "broadcast", "large", "a*b+bias", [](auto &r, const auto &name) {
    return broadcast(name, r, {513, 1}, {1, 1025}, {1025});
  });
  for (int axis : {0, 1})
    add("sum-257x513-axis" + std::to_string(axis), "reduction", "medium", "sum(a,axis=" + std::to_string(axis) + ")",
        [axis](auto &r, const auto &name) {
      return reduction(name, r, {257, 513}, ReduceKind::Sum, {axis});
    });
  add("mean-31x37x41-axis1", "reduction", "medium", "mean(a,axis=1,keepdims=true)", [](auto &r, const auto &name) {
    return reduction(name, r, {31, 37, 41}, ReduceKind::Mean, {1}, true);
  });
  add("max-33x65x17-axes02", "reduction", "medium", "max(a,axes=[0,2])", [](auto &r, const auto &name) {
    return reduction(name, r, {33, 65, 17}, ReduceKind::Max, {0, 2});
  });
  add("sum-1024x1024-axis1", "reduction", "large", "sum(a,axis=1)", [](auto &r, const auto &name) {
    return reduction(name, r, {1024, 1024}, ReduceKind::Sum, {1});
  });
  add("sum-1023x1025-all", "reduction", "large", "sum(a,axes=[0,1])", [](auto &r, const auto &name) {
    return reduction(name, r, {1023, 1025}, ReduceKind::Sum, {0, 1});
  });
  // Appended so the earlier workloads keep their seeds.
  strict("matmul", "medium", "matmul-127x129x65", {127, 129}, {129, 65});
  strict("matmul", "medium", "matmul-256x256x256", {256, 256}, {256, 256});
  strict("matmul", "large", "matmul-512x512x512", {512, 512}, {512, 512});
  strict("matmul_bias", "large", "matmul-bias-512x512x512", {512, 512}, {512, 512}, {512});
  strict("matmul", "large", "matmul-1024x1024x1024", {1024, 1024}, {1024, 1024});
  strict("matmul_bias", "large", "matmul-bias-1024x1024x1024", {1024, 1024}, {1024, 1024}, {1024});
  strict("batched_matmul", "large", "batched-4x256x256x256", {4, 256, 256}, {4, 256, 256});
  strict("broadcast_matmul", "large", "batch-broadcast-2x3x256x256x256",
         {2, 1, 256, 256}, {3, 256, 256});
  strict("broadcast_matmul_bias", "medium", "batch-broadcast-bias-2x3x64x96x80",
         {2, 1, 64, 96}, {1, 3, 96, 80}, {1, 3, 1, 80});
  // Step 5 reduction layouts: suffix (staging target), prefix and middle.
  const auto reduce_case = [&](std::string size, std::string expression, std::string name,
                               std::vector<int> shape, ReduceKind kind, std::vector<int> axes) {
    add(std::move(name), "reduction", std::move(size), std::move(expression), [&](auto &r, const auto &label) {
      return reduction(label, r, shape, kind, axes);
    });
  };
  reduce_case("large", "sum(a,axis=1)", "sum-64x8192-axis1", {64, 8192}, ReduceKind::Sum, {1});
  reduce_case("large", "sum(a,axis=1)", "sum-4096x256-axis1", {4096, 256}, ReduceKind::Sum, {1});
  reduce_case("large", "sum(a,axis=0)", "sum-2048x512-axis0", {2048, 512}, ReduceKind::Sum, {0});
  reduce_case("medium", "sum(a,axis=1)", "sum-16x256x128-axis1", {16, 256, 128}, ReduceKind::Sum, {1});
  reduce_case("large", "min(a,axis=0)", "min-2048x512-axis0", {2048, 512}, ReduceKind::Min, {0});
  reduce_case("large", "mean(a,axis=1)", "mean-1024x1024-axis1", {1024, 1024}, ReduceKind::Mean, {1});
  reduce_case("large", "max(a,axis=1)", "max-1024x1024-axis1", {1024, 1024}, ReduceKind::Max, {1});
  // Keep these few-output reductions in the nightly representative suite:
  // serializing their elementwise inputs in Default can double GPU time.
  // Append new cases so all existing workload seeds remain stable.
  add("mse-4194304-all", "reduction", "large", "mean((p-t)*(p-t))", [](auto &r, const auto &) {
    return ReductionPrologueCases::mse(r, 4194304);
  });
  add("product-sum-64x65536-axis1", "reduction", "large", "sum(r*r2,axis=1)", [](auto &r, const auto &) {
    return ReductionPrologueCases::row_product(r, 64, 65536);
  });
  return cases;
}

Tensors tensors(const NumericCase &c) {
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  return inputs;
}
std::vector<bool> modes(const Options &o) {
  if (o.mode == "allocate") return {false};
  if (o.mode == "reuse") return {true};
  return {false, true};
}
size_t scratch_bytes(const GeneratedKernel &g) {
  size_t bytes = 0;
  for (const auto &b : g.bindings) if (b.role == BufferRole::Scratch) bytes += b.byte_size;
  return bytes;
}
bool launched(const StagePlan &s) { return checked_numel(s.value->shape) > 0; }
bool fused(const StagePlan &s) { return s.compute && s.compute != s.value; }
// How the report names a schedule. Its schema calls a reduction whose nest
// has Group axes, a tree on CUDA, "cuda_tree_reduction" and gives the tree in
// the reduction fields: outputs per block, threads per output and blocks per
// output.
struct ReportedSchedule {
  std::string name;
  int output_block, reduction_chunk, reduction_blocks;
};
// The tile of a stage whose schedule is what shared_tile writes: Local digits
// of 16 rows and 16 columns, `edge / 16` lanes above each and shared chunks
// of `steps`. The report calls it "cuda_matmul" with tile [edge, edge,
// steps], as it does the handwritten tile. All 0 for any other schedule,
// other blocks of Local axes among them.
struct RecipeTile {
  int edge = 0, steps = 0;
};
RecipeTile recipe_tile(const StagePlan &stage) {
  if (!block_local(stage.schedule))
    return {};
  int steps = 0;
  for (const Transform &t : stage.schedule.transforms)
    if (t.kind == TransformKind::Share) steps = t.amount;
  StagePlan scalar = stage;
  scalar.schedule = {};
  for (int lanes = 1; steps && lanes <= 8; lanes++) {
    try {
      if (stage.schedule == shared_tile(scalar, lanes, steps))
        return {16 * lanes, steps};
    } catch (const std::invalid_argument &) {
    }
  }
  return {};
}
ReportedSchedule reported(const StagePlan &stage) {
  const StageSchedule &s = stage.schedule;
  if (const auto tree = cuda_tree(s))
    return {"cuda_tree_reduction", tree->outputs_per_block(), tree->threads, tree->blocks};
  if (recipe_tile(stage).edge)
    return {schedule_name(ScheduleKind::CudaMatmul), 0, 0, 0};
  return {schedule_name(s.kind), s.output_block, s.reduction_chunk, 0};
}
std::string stage_schedules(const KernelPlan &plan) {
  std::string result;
  for (const auto &s : plan.stages) {
    const ReportedSchedule r = reported(s);
    result += (result.empty() ? "" : ";") + r.name;
    if (s.schedule.kind == ScheduleKind::CudaReduction)
      result += std::to_string(s.schedule.output_block) + "x" +
                std::to_string(s.schedule.reduction_chunk);
    else if (groups_steps(s.schedule))
      result += std::to_string(r.output_block) + "x" + std::to_string(r.reduction_chunk) + "x" +
                std::to_string(r.reduction_blocks);
    else if (s.schedule.kind == ScheduleKind::CudaTreeRow)
      result += std::to_string(s.schedule.reduction_chunk);
    else if (const RecipeTile tile = recipe_tile(s); tile.edge)
      result += std::to_string(tile.edge) + "x" + std::to_string(tile.edge) + "x" + std::to_string(tile.steps);
    else if (s.schedule.kind != ScheduleKind::Scalar)
      result += std::to_string(s.schedule.tile_m) + "x" + std::to_string(s.schedule.tile_n) +
                "x" + std::to_string(s.schedule.tile_k);
    if (fused(s)) result += "+epilogue";
    if (!launched(s)) result += "(empty)";
  }
  return result;
}
std::string tile_text(const StagePlan &stage) {
  if (const RecipeTile tile = recipe_tile(stage); tile.edge)
    return shape_text({tile.edge, tile.edge, tile.steps});
  return shape_text({stage.schedule.tile_m, stage.schedule.tile_n, stage.schedule.tile_k});
}
std::string index_text(const std::vector<size_t> &values) {
  std::string result = "[";
  for (size_t i = 0; i < values.size(); ++i)
    result += (i ? "," : "") + std::to_string(values[i]);
  return result + "]";
}

// Narrow copy of the test-only force_test_tiles: an explicit legal tile below
// the measured automatic threshold, for small and batched crossover runs.
size_t force_tile16(GeneratedKernel &g) {
  size_t forced = 0;
  for (auto &stage : g.plan.stages) {
    const auto &m = stage.compute;
    if (!m || m->op != Op::MATMUL) continue;
    const auto &a = m->src[0]->shape, &b = m->src[1]->shape;
    const char *illegal = a.size() < 2 || b.size() < 2 ? "vector operand"
                          : a.back() == 0 ? "zero K"
                          : checked_numel(m->shape) == 0 ? "empty output" : nullptr;
    if (illegal) {
      stage.reason += std::string("; tile16 not legal: ") + illegal;
      continue;
    }
    stage.schedule = {ScheduleKind::CudaMatmul, 16, 16, 16};
    stage.reason = fused(stage) ? "forced strict 16x16x16 tile; fused matmul epilogue"
                                : "forced strict 16x16x16 tile";
    ++forced;
  }
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return forced;
}
// Same rule as the 32x32 tile renderer: each output reads one contiguous run.
bool suffix_reduction(const IOp &r) {
  const auto &shape = r.src[0]->shape;
  const auto &axes = r.reduction.axes;
  for (size_t i = 1; i < axes.size(); ++i)
    if (axes[i] != axes[i - 1] + 1) return false;
  for (size_t d = axes.back() + 1; d < shape.size(); ++d)
    if (shape[d] != 1) return false;
  return true;
}
// Default plan with every REDUCE stage forced to the scalar schedule, or every
// legal one to the 32x32 tile. A stage the tile does not take keeps its
// Default schedule with a reason; a planner or renderer rejection of any other
// stage is a contract disagreement, not a skip.
class ReductionPolicy {
public:
  static bool prologue(const KernelPlan &plan, const StagePlan &stage) {
    const auto &r = stage.compute;
    return r && r->op == Op::REDUCE && r->src[0]->op != Op::CONST &&
        std::none_of(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                     [&](const auto &buffer) { return buffer.source == r->src[0]; });
  }
  static size_t force(GeneratedKernel &g, const std::string &policy) {
    const bool scalar = policy == "scalar-reduction";
    size_t forced = 0;
    for (auto &stage : g.plan.stages) {
      const auto &r = stage.compute;
      if (!r || r->op != Op::REDUCE) continue;
      if (scalar) {
        stage.schedule = {};
        stage.reason = "forced strict 256-thread scalar reduction";
        forced += launched(stage);
        continue;
      }
      const char *illegal = fused(stage) ? "fused stage"
                            : prologue(g.plan, stage) ? "fused prologue"
                            : checked_numel(r->shape) == 0 ? "empty output"
                            : reduction_size(r->src[0]->shape, r->reduction.axes) == 0 ? "empty reduction"
                            : !suffix_reduction(*r) ? "not a contiguous suffix reduction" : nullptr;
      if (illegal) {
        // The stage keeps the schedule Default gave it.
        stage.reason += "; " + policy + " not legal: " + illegal;
        continue;
      }
      stage.schedule = {ScheduleKind::CudaReduction, 0, 0, 0, 32, 32};
      stage.reason = "forced strict 32x32 staged suffix reduction";
      ++forced;
    }
    try {
      validate_plan(g.plan, genType::CUDA);
      auto code = generate_cuda(g.plan, g.kernel_name);
      g.source = std::move(code.source);
      g.launches = std::move(code.launches);
    } catch (const std::invalid_argument &e) {
      throw std::runtime_error(policy + " was rejected for a contract-legal stage: " + e.what());
    }
    return forced;
  }
};
// Launches must carry exactly the schedules the plan reports, so a tile or
// reduction label cannot survive a silent scalar fallback.
void launched_stages(Variant &v, const std::string &name) {
  const auto &g = v.g;
  size_t next = 0;
  for (const auto &stage : g.plan.stages) {
    if (!launched(stage)) continue;
    if (next == g.launches.size()) throw std::runtime_error(name + ": missing stage launch");
    const auto &l = g.launches[next++];
    if (l.destination_buffer != stage.destination_buffer || l.read_buffers != stage.read_buffers ||
        l.schedule != stage.schedule)
      throw std::runtime_error(name + ": launch differs from its stage schedule");
    const auto &s = stage.schedule;
    const uint64_t n = l.output_numel;
    // A tile of transformations: a block of 256 threads per tile, with both
    // operand tiles of each chunk in shared memory.
    const RecipeTile tile = recipe_tile(stage);
    if (tile.edge &&
        (l.block_x != 256 || l.grid_x != n / (uint64_t(tile.edge) * tile.edge) ||
         l.shared_bytes != 2ull * tile.edge * tile.steps * sizeof(float)))
      throw std::runtime_error(name + ": tile launch geometry is not canonical");
    // One thread per iteration of the stage's nest, an output per lane.
    if (s.kind == ScheduleKind::Scalar && !groups_steps(s) && !block_local(s) &&
        (l.block_x != 256 ||
         l.grid_x != (n / static_cast<uint64_t>(loop_nest(stage).lanes()) + 255) / 256 ||
         l.shared_bytes))
      throw std::runtime_error(name + ": scalar launch geometry is not canonical");
    if (s.kind == ScheduleKind::CudaReduction) {
      // Written out rather than read from the planner's table, so a wrong table
      // row cannot also pass this check.
      if (s.output_block != 32 || s.reduction_chunk != 32 || l.block_x != 256 ||
          l.shared_bytes != 4224 || l.grid_x != (n + 31) / 32 || l.lhs_buffer || l.rhs_buffer)
        throw std::runtime_error(name + ": reduction launch geometry is not canonical");
    }
    // The scalar path in blocks of 32 threads: Local(0, 32) on a reduction.
    if (block_local(s) && !tile.edge &&
        (s.transforms != std::vector<Transform>{{TransformKind::Local, 0, 32}} || !stage.compute ||
         stage.compute->op != Op::REDUCE || l.block_x != 32 || l.grid_x != n / 32 || n % 32 ||
         l.shared_bytes || l.lhs_buffer || l.rhs_buffer))
      throw std::runtime_error(name + ": 32-thread block launch geometry is not canonical");
    const ReportedSchedule tree = reported(stage);
    if (groups_steps(s) &&
        (l.block_x != uint64_t(tree.output_block) * tree.reduction_chunk ||
         l.grid_x != (n + tree.output_block - 1) / tree.output_block * tree.reduction_blocks ||
         l.shared_bytes || l.lhs_buffer || l.rhs_buffer))
      throw std::runtime_error(name + ": tree reduction launch geometry is not canonical");
    // One block per row; a row stage writes full rows or one value per row.
    if (s.kind == ScheduleKind::CudaTreeRow &&
        (l.block_x != uint64_t(s.reduction_chunk) || l.grid_x != n / stage.value->shape.back() ||
         l.shared_bytes || l.lhs_buffer || l.rhs_buffer))
      throw std::runtime_error(name + ": row launch geometry is not canonical");
    v.tiled += s.kind == ScheduleKind::CudaMatmul || tile.edge;
    v.reduced += s.kind == ScheduleKind::CudaReduction;
    v.rows += s.kind == ScheduleKind::CudaTreeRow;
  }
  if (next != g.launches.size()) throw std::runtime_error(name + ": launch without a stage");
}
Variant variant(const NumericCase &c, const std::string &policy, bool optimize,
                const HostTensor &expected) {
  GenerateOptions options{genType::CUDA};
  options.optimize = optimize;
  options.schedule = policy == "baseline" ? ScheduleMode::Baseline : ScheduleMode::Default;
  auto output = c.build(tensors(c));
  Variant v{policy};
  auto start = Clock::now();
  v.g = generate(output, options);
  if (policy == "tile16") v.forced = force_tile16(v.g);
  else if (policy.ends_with("-reduction")) v.forced = ReductionPolicy::force(v.g, policy);
  v.codegen_ms = elapsed(start);
  if (output->shape != expected.shape || v.g.bindings.back().shape != expected.shape)
    throw std::runtime_error(c.name + ": reference shape mismatch");
  const std::string name = c.name + "/" + policy;
  launched_stages(v, name);
  for (const auto &s : v.g.plan.stages) v.fused += fused(s);
  std::uint64_t terms = 0;
  for (size_t i = 0; i < v.g.plan.stages.size(); ++i)
    terms = std::max(terms, reordered_terms(v.g.plan, i));
  v.reorder = 2.0 * double(terms) * 0x1p-24;
  if (policy == "baseline" && (v.tiled || v.fused || v.reduced || v.rows || terms))
    throw std::runtime_error(name + ": baseline selected a tile, fusion, reduction, row or reordering schedule");
  if (policy == "tile16" && v.tiled != v.forced)
    throw std::runtime_error(name + ": a forced tile was not launched");
  if (policy == "scalar-reduction") {
    size_t scalar = 0;
    for (const auto &stage : v.g.plan.stages) {
      if (!stage.compute || stage.compute->op != Op::REDUCE) continue;
      if (stage.schedule.kind != ScheduleKind::Scalar)
        throw std::runtime_error(name + ": a forced scalar reduction was not scalar");
      scalar += launched(stage);
    }
    if (scalar != v.forced)
      throw std::runtime_error(name + ": a forced scalar reduction was not launched");
  } else if (policy.ends_with("-reduction") && v.reduced != v.forced)
    throw std::runtime_error(name + ": reduction schedules differ from the policy");
  return v;
}
void schedule_self_test(std::string_view inject) {
  if (schedule_list("reductions") !=
          std::vector<std::string>{"default", "scalar-reduction", "staged32-reduction"} ||
      schedule_list("all") != std::vector<std::string>{"baseline", "default", "tile16"})
    throw std::runtime_error("schedule self-test: schedule groups");
  {
    // A tile of transformations is recognized by its whole recipe: other
    // blocks of Local axes, such as 16 rows by 64 columns, are no tile.
    auto t = [](std::vector<int> shape) {
      return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
    };
    GenerateOptions options{genType::CUDA};
    options.schedule = ScheduleMode::Baseline;
    StagePlan stage = generate(matmul(t({64, 40}), t({40, 64})), options).plan.stages.at(0);
    auto tile_of = [&](StageSchedule schedule) {
      stage.schedule = std::move(schedule);
      const RecipeTile tile = recipe_tile(stage);
      return std::pair{tile.edge, tile.steps};
    };
    using T = TransformKind;
    StageSchedule rows_by_columns;
    rows_by_columns.transforms = {{T::Split, 0, 64}, {T::Local, 0, 16}, {T::Local, 2, 16}, {T::Unroll, 2, 4},
                                  {T::Share, 4, 16}};
    StageSchedule whole_rows;
    whole_rows.transforms = {{T::Local, 0, 256}, {T::Share, 2, 16}};
    if (tile_of(shared_tile(stage, 1)) != std::pair{16, 16} || tile_of(shared_tile(stage, 4)) != std::pair{64, 16} ||
        tile_of(shared_tile(stage, 2, 8)) != std::pair{32, 8} || tile_of(rows_by_columns) != std::pair{0, 0} ||
        tile_of(whole_rows) != std::pair{0, 0} || tile_of({}) != std::pair{0, 0} ||
        tile_of({ScheduleKind::CudaMatmul, 64, 64, 16}) != std::pair{0, 0})
      throw std::runtime_error("schedule self-test: tiles of transformations");
    stage.schedule = rows_by_columns;
    if (reported(stage).name != "scalar" || tile_text(stage) != "[0,0,0]")
      throw std::runtime_error("schedule self-test: a block that is no tile is reported as one");
    stage.schedule = shared_tile(stage, 4);
    if (reported(stage).name != "cuda_matmul" || tile_text(stage) != "[64,64,16]")
      throw std::runtime_error("schedule self-test: a tile of transformations is not reported as a tile");
  }
  HostRandom rng(11);
  auto biased = strict_product("bias", rng, {17, 31}, {31, 33}, {33});
  auto vector = matrix("vector", rng, {31}, {31, 33});
  auto suffix = reduction("suffix", rng, {33, 70}, ReduceKind::Sum, {1});
  auto prefix = reduction("prefix", rng, {70, 33}, ReduceKind::Sum, {0});
  auto extrema = reduction("max", rng, {70, 33}, ReduceKind::Max, {0});
  auto middle = reduction("middle", rng, {3, 70, 11}, ReduceKind::Mean, {1});
  auto keep = reduction("keepdims", rng, {5, 6, 7}, ReduceKind::Mean, {1, 2}, true);
  auto empty = reduction("empty", rng, {0, 3}, ReduceKind::Sum, {1});
  auto empty_domain = reduction("empty-domain", rng, {33, 0}, ReduceKind::Sum, {1});
  NumericCase epilogue{"epilogue", {host_random(rng, {33, 70}), host_random(rng, {33})},
      [](const Tensors &t) { return sum(t[0], {1}) + t[1]; },
      [](const Hosts &h) { return host_binary('+', host_reduce(h[0], ReduceKind::Sum, {1}, false), h[1]); }};
  auto composed = matrix("composed", rng, {7, 13}, {13, 11}, 2);
  // Stage index is the stage whose reason must match.
  const auto expect = [](const NumericCase &c, const std::string &policy, size_t launches,
                         size_t tiled, size_t fused, const std::string &reason,
                         size_t reduced = 0, size_t index = 0) {
    auto v = variant(c, policy, true, c.ref(c.inputs));
    const auto &stage = v.g.plan.stages.at(index);
    if (v.g.launches.size() != launches || v.tiled != tiled || v.fused != fused ||
        v.reduced != reduced || stage.reason.find(reason) == std::string::npos)
      throw std::runtime_error("schedule self-test: " + c.name + "/" + policy + " selected " +
                               stage_schedules(v.g.plan) + " (" + stage.reason + ")");
    return v;
  };
  const auto expect_tree_fallback = [](const NumericCase &c, const std::string &reason) {
    const auto expected = c.ref(c.inputs);
    for (bool optimize : {false, true}) {
      auto automatic = variant(c, "default", optimize, expected);
      auto fallback = variant(c, "staged32-reduction", optimize, expected);
      if (automatic.g.launches.size() != 1 || fallback.g.launches.size() != 1)
        throw std::runtime_error("schedule self-test: " + c.name + " tree fallback launch count");
      const auto &tree = automatic.g.launches[0], &actual = fallback.g.launches[0];
      if (!groups_steps(tree.schedule) || actual.schedule != tree.schedule ||
          actual.block_x != tree.block_x || actual.grid_x != tree.grid_x ||
          actual.shared_bytes != tree.shared_bytes || fallback.g.source != automatic.g.source ||
          fallback.forced || fallback.reduced ||
          fallback.g.plan.stages[0].reason.find("staged32-reduction not legal: " + reason) == std::string::npos)
        throw std::runtime_error("schedule self-test: " + c.name + " staged32 fallback differs from Default tree");
    }
  };
  expect(biased, "baseline", 2, 0, 0, "baseline scalar");
  expect(biased, "default", 1, 0, 1, "below measured");
  expect(biased, "tile16", 1, inject == "schedule" ? 0 : 1, 1, "forced strict 16x16x16");
  expect(vector, "tile16", 1, 0, 0, "tile16 not legal: vector operand");
  // 33 sums of 70 terms are one warp each, eight to a block.
  auto automatic = expect(suffix, "default", 1, 0, 0, "reassociated tree sum");
  auto scalar256 = expect(suffix, "scalar-reduction", 1, 0, 0, "forced strict 256-thread");
  auto staged = expect(suffix, "staged32-reduction", 1, 0, 0, "forced strict 32x32 staged", 1);
  const auto &t = automatic.g.launches[0], &s = staged.g.launches[0];
  if (t.schedule != tree_reduction_schedule(32) || t.block_x != 256 || t.grid_x != 5 || t.shared_bytes ||
      !automatic.reorder || scalar256.reorder || staged.reorder ||
      s.block_x != 256 || s.grid_x != 2 || s.shared_bytes != 4224 ||
      staged.g.plan.stages[0].schedule.reduction_chunk != 32 ||
      automatic.forced || scalar256.forced != 1 || scalar256.g.launches[0].block_x != 256)
    throw std::runtime_error("schedule self-test: reduction launch geometry");
  expect(prefix, "default", 1, 0, 0, "reassociated tree sum");
  expect_tree_fallback(prefix, "not a contiguous suffix");
  expect(extrema, "scalar-reduction", 1, 0, 0, "forced strict 256-thread");
  expect_tree_fallback(extrema, "not a contiguous suffix");
  expect(middle, "default", 1, 0, 0, "reassociated tree sum");
  expect_tree_fallback(middle, "not a contiguous suffix");
  expect(keep, "staged32-reduction", 1, 0, 0, "forced strict 32x32 staged", 1);
  expect(empty, "staged32-reduction", 0, 0, 0, "staged32-reduction not legal: empty output");
  expect(empty_domain, "staged32-reduction", 1, 0, 0, "staged32-reduction not legal: empty reduction");
  // Below 32 terms a sum keeps the scalar path, in 32-thread blocks.
  auto short_rows = reduction("short", rng, {64, 16}, ReduceKind::Sum, {1});
  auto blocks = expect(short_rows, "default", 1, 0, 0, "reduction below tree threshold, in 32-thread blocks");
  if (blocks.reorder || blocks.g.launches[0].block_x != 32 || blocks.g.launches[0].grid_x != 2)
    throw std::runtime_error("schedule self-test: 32-thread block launch geometry");
  auto forced_empty = expect(empty, "scalar-reduction", 0, 0, 0, "forced strict 256-thread");
  if (forced_empty.forced)
    throw std::runtime_error("schedule self-test: empty scalar reduction counted as launched");
  expect(empty_domain, "scalar-reduction", 1, 0, 0, "forced strict 256-thread");
  expect(epilogue, "default", 1, 0, 1, "fused reduction epilogue");
  expect(epilogue, "scalar-reduction", 1, 0, 1, "forced strict 256-thread");
  expect(epilogue, "staged32-reduction", 1, 0, 1, "staged32-reduction not legal: fused stage");
  NumericCase max_epilogue{"max-epilogue", epilogue.inputs,
      [](const Tensors &t) { return max(t[0], {1}) + t[1]; },
      [](const Hosts &h) { return host_binary('+', host_reduce(h[0], ReduceKind::Max, {1}, false), h[1]); }};
  NumericCase min_prologue{"min-prologue", suffix.inputs,
      [](const Tensors &t) { return min(t[0] + t[0], {1}); },
      [](const Hosts &h) { return host_reduce(host_binary('+', h[0], h[0]), ReduceKind::Min, {1}, false); }};
  expect_tree_fallback(max_epilogue, "fused stage");
  expect_tree_fallback(min_prologue, "fused prologue");
  // Matmul fusion and partition stay those of the default plan.
  expect(composed, "scalar-reduction", 2, 0, 1, "forced strict 256-thread", 0, 1);
  expect(composed, "staged32-reduction", 2, 0, 1, "forced strict 32x32 staged", 1, 1);
  auto prologue = ReductionPrologueCases::row_product(rng, 1025, 37);
  expect(prologue, "default", 1, 0, 0, "fused reduction prologue");
  expect(prologue, "scalar-reduction", 1, 0, 0, "forced strict 256-thread");
  expect(prologue, "staged32-reduction", 1, 0, 0, "staged32-reduction not legal: fused prologue");
  // Check the actual representative inventory, not just detached fixture builders.
  auto representative = workloads(Options{});
  for (const auto &name : {"min-2048x512-axis0", "max-33x65x17-axes02"}) {
    auto found = std::find_if(representative.begin(), representative.end(), [&](const auto &c) {
      return c.numeric.name == name;
    });
    if (found == representative.end())
      throw std::runtime_error(std::string("schedule self-test: missing min/max fallback case ") + name);
    expect_tree_fallback(found->numeric, "not a contiguous suffix");
  }
  for (const auto &name : {"mse-4194304-all", "product-sum-64x65536-axis1"}) {
    auto found = std::find_if(representative.begin(), representative.end(), [&](const auto &c) {
      return c.numeric.name == name;
    });
    if (found == representative.end())
      throw std::runtime_error(std::string("schedule self-test: missing reduction regression case ") + name);
    const auto &c = found->numeric;
    const std::vector<int> shape = std::string_view(name) == "mse-4194304-all"
                                      ? std::vector<int>{4194304} : std::vector<int>{64, 65536};
    if (c.inputs.size() != 2 || c.inputs[0].shape != shape || c.inputs[1].shape != shape)
      throw std::runtime_error(std::string("schedule self-test: wrong regression input shape ") + name);
    expect(c, "baseline", 2, 0, 0, "baseline scalar");
    // Default fuses the producer into a tree of 1024 lanes: 4M terms split
    // over 32 blocks, and each of 64 sums of 65,536 terms takes one block.
    const bool one_output = std::string_view(name) == "mse-4194304-all";
    auto automatic = expect(c, "default", 1, 0, 0, "reassociated tree sum; fused reduction prologue");
    const auto &l = automatic.g.launches.at(0);
    if (l.schedule != tree_reduction_schedule(1024, one_output ? 32 : 1) || l.block_x != 1024 ||
        l.grid_x != (one_output ? 32u : 64u) || l.shared_bytes)
      throw std::runtime_error(std::string("schedule self-test: Default reduction launch for ") + name);
  }
  std::cout << "CUDA benchmark schedule self-test passed\n";
}

Sample run(const CudaJitKernel &kernel, std::vector<float> &output) {
  auto start = Clock::now();
  kernel.run_into(output);
  double wall = elapsed(start);
  return {wall, kernel.timings()};
}
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  size_t middle = values.size() / 2;
  return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}
Sample medians(const std::vector<Sample> &samples) {
  Sample result{};
  auto get = [&](auto value) {
    std::vector<double> values;
    for (const auto &s : samples) values.push_back(value(s));
    return median(std::move(values));
  };
  result.wall = get([](const auto &s) { return s.wall; });
  result.times.allocation_ms = get([](const auto &s) { return s.times.allocation_ms; });
  result.times.upload_ms = get([](const auto &s) { return s.times.upload_ms; });
  result.times.execution_ms = get([](const auto &s) { return s.times.execution_ms; });
  result.times.download_ms = get([](const auto &s) { return s.times.download_ms; });
  return result;
}
void timing_csv(std::ostream &out, const Sample &s) {
  out << s.times.allocation_ms << ',' << s.times.upload_ms << ','
      << s.times.execution_ms << ',' << s.times.download_ms << ',' << s.wall;
}
std::string source_file(const Workload &c, const Variant &v) {
  return c.numeric.name + "." + v.policy + ".cu";
}
void plan_json(std::ostream &out, const Variant &v, const std::string &source) {
  const auto &g = v.g;
  out << json_string(v.policy) << ":{\"source_file\":" << json_string(source)
      << ",\"launch_count\":" << g.launches.size() << ",\"logical_scratch_bytes\":" << scratch_bytes(g)
      << ",\"tiled_stages\":" << v.tiled << ",\"fused_stages\":" << v.fused
      << ",\"reduction_stages\":" << v.reduced
      << ",\"stage_schedules\":" << json_string(stage_schedules(g.plan)) << ",\"bindings\":[";
  for (size_t i = 0; i < g.bindings.size(); ++i) {
    const auto &b = g.bindings[i];
    const char *role = b.role == BufferRole::Input ? "input" : b.role == BufferRole::Scratch ? "scratch" : "output";
    out << (i ? "," : "") << "{\"argument\":" << b.argument_index << ",\"role\":\"" << role
        << "\",\"shape\":" << shape_text(b.shape) << ",\"bytes\":" << b.byte_size << '}';
  }
  out << "],\"stages\":[";
  for (size_t i = 0; i < g.plan.stages.size(); ++i) {
    const auto &s = g.plan.stages[i];
    const auto &m = s.compute;
    out << (i ? "," : "") << "{\"destination\":" << s.destination_buffer
        << ",\"value_op\":" << json_string(op_to_str(s.value->op))
        << ",\"output_shape\":" << shape_text(s.value->shape)
        << ",\"compute_op\":" << (m ? json_string(op_to_str(m->op)) : "null")
        << ",\"fused\":" << (fused(s) ? "true" : "false");
    if (m && m->op == Op::MATMUL)
      out << ",\"lhs_shape\":" << shape_text(m->src[0]->shape)
          << ",\"rhs_shape\":" << shape_text(m->src[1]->shape);
    if (m && m->op == Op::REDUCE)
      out << ",\"reduce_kind\":" << int(m->reduction.kind)
          << ",\"prologue\":" << (ReductionPolicy::prologue(g.plan, s) ? "true" : "false")
          << ",\"input_shape\":" << shape_text(m->src[0]->shape)
          << ",\"axes\":" << shape_text(m->reduction.axes);
    const ReportedSchedule schedule = reported(s);
    out << ",\"schedule\":" << json_string(schedule.name)
        << ",\"tile\":" << tile_text(s) << ",\"output_block\":" << schedule.output_block
        << ",\"reduction_chunk\":" << schedule.reduction_chunk
        << ",\"reduction_blocks\":" << schedule.reduction_blocks << ",\"reads\":" << index_text(s.read_buffers)
        << ",\"launched\":" << (launched(s) ? "true" : "false")
        << ",\"reason\":" << json_string(s.reason) << '}';
  }
  // A tile of transformations names no operand buffers in its launch; the
  // report gives the matmul's, as a handwritten tile's launch does.
  std::vector<const StagePlan *> launched_stages;
  for (const auto &s : g.plan.stages)
    if (launched(s)) launched_stages.push_back(&s);
  auto operand = [&](size_t launch, size_t side, size_t named) {
    const StagePlan &s = *launched_stages.at(launch);
    if (!recipe_tile(s).edge) return named;
    const auto source = matmul_operand(g.plan.buffer_specs, s.compute->src[side]).source;
    for (size_t b = 0; b < g.plan.buffer_specs.size(); ++b)
      if (g.plan.buffer_specs[b].source == source) return b;
    throw std::runtime_error("a tile's operand has no buffer");
  };
  out << "],\"launches\":[";
  for (size_t i = 0; i < g.launches.size(); ++i) {
    const auto &l = g.launches[i];
    out << (i ? "," : "") << "{\"entry\":" << json_string(l.entry_name)
        << ",\"grid_x\":" << l.grid_x << ",\"block_x\":" << l.block_x
        << ",\"output_numel\":" << l.output_numel << ",\"destination\":" << l.destination_buffer
        << ",\"reads\":" << index_text(l.read_buffers)
        << ",\"schedule\":" << json_string(reported(*launched_stages.at(i)).name)
        << ",\"tile\":" << tile_text(*launched_stages.at(i))
        << ",\"output_block\":" << reported(*launched_stages.at(i)).output_block
        << ",\"reduction_chunk\":" << reported(*launched_stages.at(i)).reduction_chunk
        << ",\"reduction_blocks\":" << reported(*launched_stages.at(i)).reduction_blocks
        << ",\"lhs\":" << operand(i, 0, l.lhs_buffer) << ",\"rhs\":" << operand(i, 1, l.rhs_buffer)
        << ",\"shared_bytes\":" << l.shared_bytes << '}';
  }
  out << "]}";
}
void case_json(std::ostream &out, const Workload &c, const HostTensor &expected,
               const std::vector<Variant> &variants) {
  out << "{\"name\":" << json_string(c.numeric.name) << ",\"kind\":" << json_string(c.kind)
      << ",\"size_class\":" << json_string(c.size) << ",\"seed\":" << c.seed
      << ",\"expression\":" << json_string(c.expression)
      << ",\"reference\":" << json_string(c.reference) << ",\"inputs\":[";
  for (size_t i = 0; i < c.numeric.inputs.size(); ++i)
    out << (i ? "," : "") << shape_text(c.numeric.inputs[i].shape);
  out << "],\"output\":" << shape_text(expected.shape) << ",\"plans\":{";
  for (size_t i = 0; i < variants.size(); ++i) {
    out << (i ? "," : "");
    plan_json(out, variants[i], source_file(c, variants[i]));
  }
  out << "}}";
}

void measure(const Workload &c, const std::vector<Variant> &variants, const HostTensor &expected,
             double reference_ms, bool reuse, const Options &o,
             std::ostream &summary, std::ostream *raw, bool publish_stdout = true,
             AaDiagnostics *diagnostics = nullptr, const char *position = "normal") {
  const std::string mode = reuse ? "reuse" : "allocate";
  const size_t count = variants.size();
  std::vector<CudaJitKernel> kernels;
  std::vector<double> compile_ms;
  std::vector<CudaTimings> compile;
  for (const auto &v : variants) {
    auto start = Clock::now();
    kernels.push_back(CudaJitKernel::compile(v.g, BenchmarkOptions::jit(o, reuse)));
    compile_ms.push_back(elapsed(start));
    compile.push_back(kernels.back().timings());
  }
  std::vector<float> output(expected.values.size());
  // Poisoned before every call so one variant cannot pass on another's output.
  auto call = [&](size_t k, const char *phase) {
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    auto sample = run(kernels[k], output);
    check(output, expected.values, c.numeric.name + "/" + variants[k].policy + "/" + mode + "/" + phase, 0,
          variants[k].reorder);
    return sample;
  };
  std::vector<Sample> first;
  std::vector<AaDiagnostics::Stamp> starts(count), ends(count);
  for (size_t k = 0; k < count; ++k) {
    if (diagnostics) starts[k] = AaDiagnostics::stamp();
    first.push_back(call(k, "first"));
  }
  // Rotating the order pairs each sample index across variants without a fixed position.
  for (size_t i = 0; i < size_t(o.warmups); ++i)
    for (size_t p = 0; p < count; ++p) call((i + p) % count, "warmup");
  std::vector<std::vector<Sample>> samples(count);
  for (size_t i = 0; i < size_t(o.samples); ++i) {
    for (size_t p = 0; p < count; ++p) {
      const size_t k = (i + p) % count;
      samples[k].push_back(call(k, "sample"));
      if (diagnostics && i + 1 == size_t(o.samples)) ends[k] = AaDiagnostics::stamp();
    }
  }
  for (size_t k = 0; k < count; ++k) {
    const auto &v = variants[k];
    if (diagnostics) diagnostics->case_span(c.numeric.name, v.policy, mode, position, starts[k], ends[k]);
    if (raw) for (size_t i = 0; i < samples[k].size(); ++i) {
      *raw << c.numeric.name << ',' << v.policy << ',' << mode << ',' << i << ',';
      timing_csv(*raw, samples[k][i]);
      *raw << ',' << (k + count - i % count) % count << '\n';
    }
    std::ostringstream row;
    row << std::fixed << std::setprecision(9)
        << c.numeric.name << ',' << c.kind << ',' << c.size << ',' << v.policy << ',' << mode << ','
        << c.seed << ',' << csv_string(input_shapes(c.numeric)) << ','
        << csv_string(shape_text(expected.shape)) << ',' << o.warmups << ',' << o.samples << ','
        << expected.values.size() << ',' << v.g.launches.size() << ',' << scratch_bytes(v.g) << ','
        << v.g.source.size() << ',' << reference_ms << ',' << v.codegen_ms << ',' << compile_ms[k] << ','
        << compile[k].nvrtc_ms << ',' << compile[k].module_load_ms << ',';
    timing_csv(row, first[k]);
    row << ',';
    timing_csv(row, medians(samples[k]));
    row << ",passed," << csv_string(stage_schedules(v.g.plan)) << ',' << v.tiled << ',' << v.fused
        << ',' << v.reduced << ',' << (compile[k].nvrtc_cache_hit ? 1 : 0) << '\n';
    summary << row.str();
    if (publish_stdout && &summary != &std::cout) std::cout << row.str();
  }
}

class TinyDiagnostics {
public:
  static bool selected(const Workload &c) {
    return c.numeric.name == "elementwise-256" || c.numeric.name == "matmul-7x13x11";
  }

  static void batch(const Workload &c, const std::vector<Variant> &variants, const HostTensor &expected,
                    const Options &o, std::ostream &raw, AaDiagnostics &diagnostics) {
    if (o.mode == "allocate") return;
    std::vector<CudaJitKernel> kernels;
    for (const auto &v : variants)
      kernels.push_back(CudaJitKernel::compile(v.g, BenchmarkOptions::jit(o, true)));
    std::vector<float> output(expected.values.size());
    auto call = [&](size_t k) {
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      const auto start = Clock::now();
      kernels[k].run_batched_into(output, o.batch_launches);
      const double wall = elapsed(start);
      check(output, expected.values, c.numeric.name + "/" + variants[k].policy + "/batched", 0,
            variants[k].reorder);
      return Sample{wall, kernels[k].timings()};
    };
    const size_t count = kernels.size();
    std::vector<AaDiagnostics::Stamp> starts(count), ends(count);
    for (size_t k = 0; k < count; ++k) {
      starts[k] = AaDiagnostics::stamp();
      call(k);
    }
    for (size_t i = 0; i < size_t(o.warmups); ++i)
      for (size_t p = 0; p < count; ++p) call((i + p) % count);
    for (size_t i = 0; i < size_t(o.samples); ++i) {
      for (size_t p = 0; p < count; ++p) {
        const size_t k = (i + p) % count;
        const auto sample = call(k);
        if (i + 1 == size_t(o.samples)) ends[k] = AaDiagnostics::stamp();
        raw << c.numeric.name << ',' << variants[k].policy << ",reuse,after_late," << i << ','
            << o.batch_launches << ',' << sample.times.execution_ms << ',' << sample.wall << ','
            << sample.times.execution_ms / o.batch_launches << ',' << sample.wall / o.batch_launches
            << ",passed\n";
      }
    }
    for (size_t k = 0; k < count; ++k)
      diagnostics.case_span(c.numeric.name, variants[k].policy, "reuse", "after_late", starts[k], ends[k]);
  }
};
size_t verify_corpus(const Options &o, std::ostream *report) {
  size_t configurations = 0;
  std::vector<size_t> forced(o.schedules.size());
  for (const auto &c : numeric_cases()) {
    auto expected = c.ref(c.inputs);
    for (bool optimize : {false, true})
      for (size_t p = 0; p < o.schedules.size(); ++p) {
        const auto &policy = o.schedules[p];
        auto v = variant(c, policy, optimize, expected);
        forced[p] += v.forced;
        for (bool reuse : modes(o)) {
          auto kernel = CudaJitKernel::compile(v.g, BenchmarkOptions::jit(o, reuse));
          for (int i = 0; i < 2; ++i)
            check(kernel.run(), expected.values, "corpus/" + c.name + "/" + policy, c.tolerance(), v.reorder);
          if (report)
            *report << c.name << ',' << policy << ',' << optimize << ',' << (reuse ? "reuse" : "allocate")
                    << ',' << expected.values.size() << ",2," << v.tiled << ",passed," << v.reduced << '\n';
          ++configurations;
        }
      }
  }
  std::cerr << "Corpus: " << configurations << " configurations, two checked runs each";
  for (size_t p = 0; p < o.schedules.size(); ++p) {
    const auto &policy = o.schedules[p];
    if ((policy == "tile16" || policy.ends_with("-reduction")) && !forced[p])
      throw std::runtime_error("corpus never launched a forced " + policy + " stage");
    if (forced[p]) std::cerr << ", " << forced[p] << " forced " << policy << " stages";
  }
  std::cerr << '\n';
  return configurations;
}
} // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--self-test") {
    const std::string_view inject =
        argc == 4 && std::string_view(argv[2]) == "--inject-failure" ? argv[3] : "";
    if (argc != 2 && inject != "checker" && inject != "schedule") {
      std::cerr << "cuda_bench: --self-test accepts only --inject-failure checker|schedule (see --help)\n";
      return 2;
    }
    try {
      self_test(inject);
      schedule_self_test(inject);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "cuda_bench: self-test failed: " << e.what() << '\n';
      return 1;
    }
  }
  Options o;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      if (option == "--help") {
        std::cout << "usage: cuda_bench [--require] [--device N] [--warmups N] [--samples N]\n"
                     "                  [--seed N] [--mode both|allocate|reuse] [--suite representative|smoke]\n"
                     "                  [--schedule baseline|default|tile16|scalar-reduction|\n"
                     "                              staged32-reduction|all|reductions|LIST]\n"
                     "                  [--case NAME] [--verify-corpus] [--output-dir NEW_DIR] [--cache-dir DIR]\n"
                     "                  [--aa-diagnostics [--batch-launches N] [--cpu-core N]]\n"
                     "       cuda_bench --list [--suite representative|smoke] [--case NAME]\n"
                     "       cuda_bench --self-test [--inject-failure checker|schedule]\n"
                     "       cuda_bench --diagnostics-self-test --output-dir NEW_DIR [--cpu-core N]\n"
                     "Finite by default: representative suite, seed 20261017, 3 warmups, 15 samples, both modes,\n"
                     "baseline schedule. LIST is comma-separated; schedules are measured in rotating paired order.\n"
                     "default: automatic tiles, reduction launches and fusion. tile16: default plan with every\n"
                     "legal matmul stage forced to the strict 16x16x16 tile; illegal stages stay scalar with a reason.\n"
                     "scalar-reduction: default plan with every REDUCE stage forced to ordinary 256-thread scalar.\n"
                     "staged32-reduction: default plan with every legal REDUCE stage forced to the strict 32x32\n"
                     "shared-staged suffix schedule; matmul choices unchanged. It requires an unfused suffix\n"
                     "reduction with a nonempty output and domain; any other stage keeps its Default schedule\n"
                     "with a reason. Scalar permits all shapes and fusion.\n"
                     "default reorders sums and means (tree reductions); such a result is checked within the\n"
                     "rounding bound of the reordered sum instead of bit for bit.\n"
                     "all = baseline,default,tile16; reductions = default,scalar-reduction,staged32-reduction.\n"
                     "--inject-failure makes one self-test expectation wrong to prove failures exit 1.\n"
                     "Graph optimization stays on for timed rows; corpus checks both settings for every schedule.\n"
                     "Bounds: warmups 0..100, samples 1..1000, seed 0..4294967295.\n"
                     "One checked first call precedes warmups; every result is checked outside timing.\n"
                     "CSV medians in ms; compilation and first-call costs are separate.\n"
                     "Artifacts: config.json, generated .cu sources, summary.csv, samples.csv, optional corpus.csv.\n"
                     "Corpus verification is untimed and separate from performance rows.\n"
                     "--list emits the workload catalog as JSON without initializing CUDA.\n"
                     "Smoke retains every workload. Use --warmups and --samples to reduce its budget.\n"
                     "--cache-dir reuses NVRTC PTX across processes; CUDA_CACHE_PATH controls the driver cache.\n"
                     "--aa-diagnostics requires --output-dir; adds late tiny cases, separately labelled batched\n"
                     "launch samples, case timestamps, observed CPU cores, and background CPU load telemetry.\n"
                     "--batch-launches is 1..1000000, default 100, and never changes the original timing metric.\n"
                     "--cpu-core optionally pins the worker process/thread to one plain core index; off by default.\n"
                     "--diagnostics-self-test checks telemetry and affinity without initializing CUDA.\n"
                     "Unavailable CUDA exits 77, or 1 with --require.\n";
        return 0;
      }
      if (option == "--require") { o.required = true; continue; }
      if (option == "--verify-corpus") { o.corpus = true; continue; }
      if (option == "--list") { o.list = true; continue; }
      if (option == "--aa-diagnostics") { o.aa_diagnostics = true; continue; }
      if (option == "--diagnostics-self-test") { o.diagnostics_self_test = true; continue; }
      if (option != "--device" && option != "--warmups" && option != "--samples" &&
          option != "--seed" && option != "--mode" && option != "--suite" &&
          option != "--case" && option != "--output-dir" && option != "--schedule" && option != "--cache-dir" &&
          option != "--batch-launches" && option != "--cpu-core")
        throw std::invalid_argument("unknown option: " + std::string(option));
      if (++i == argc) throw std::invalid_argument("missing value for " + std::string(option));
      const std::string value = argv[i];
      if (option == "--device") o.device = static_cast<int>(number(value, 0, std::numeric_limits<int>::max()));
      else if (option == "--warmups") o.warmups = static_cast<int>(number(value, 0, 100));
      else if (option == "--samples") o.samples = static_cast<int>(number(value, 1, 1000));
      else if (option == "--batch-launches") {
        o.batch_launches = number(value, 1, 1000000);
        o.batch_explicit = true;
      }
      else if (option == "--cpu-core") o.cpu_core = static_cast<int>(number(value, 0, 1023));
      else if (option == "--seed") o.seed = number(value, 0, std::numeric_limits<uint32_t>::max());
      else if (option == "--mode") {
        if (value != "both" && value != "allocate" && value != "reuse")
          throw std::invalid_argument("invalid mode: " + value);
        o.mode = value;
      } else if (option == "--suite") {
        if (value != "representative" && value != "smoke")
          throw std::invalid_argument("invalid suite: " + value);
        o.smoke = value == "smoke";
      } else if (option == "--schedule") o.schedules = schedule_list(value);
      else if (option == "--case") o.selected = value;
      else if (option == "--cache-dir") {
        if (value.empty()) throw std::invalid_argument("cache directory must not be empty");
        o.cache_directory = std::filesystem::absolute(value);
      }
      else o.directory = value;
    }
    if ((o.aa_diagnostics || o.diagnostics_self_test) && (o.directory.empty() || o.list))
      throw std::invalid_argument("diagnostics requires --output-dir and cannot be combined with --list");
    if ((o.cpu_core || o.batch_explicit) && !o.aa_diagnostics && !o.diagnostics_self_test)
      throw std::invalid_argument("--cpu-core and --batch-launches require diagnostics");
  } catch (const std::invalid_argument &e) {
    std::cerr << "cuda_bench: " << e.what() << " (see --help)\n";
    return 2;
  }
  std::unique_ptr<AaDiagnostics> diagnostics;
  try {
    if (!o.directory.empty() && std::filesystem::exists(o.directory) &&
        !std::filesystem::is_empty(o.directory))
      throw std::invalid_argument("output directory must be new or empty");
    if (o.aa_diagnostics || o.diagnostics_self_test) {
      std::filesystem::create_directories(o.directory);
      diagnostics = std::make_unique<AaDiagnostics>(o.directory, o.cpu_core);
    }
    if (o.diagnostics_self_test) {
      diagnostics->event("diagnostics-self-test", "normal", "start");
      const auto self_start = AaDiagnostics::stamp();
      diagnostics->case_span("diagnostics-self-test", "baseline", "reuse", "normal", self_start, AaDiagnostics::stamp());
      diagnostics->event("diagnostics-self-test", "normal", "end");
      diagnostics->finish("self_test");
      std::cout << "CUDA benchmark diagnostics self-test passed\n";
      return 0;
    }
    auto cases = workloads(o);
    if (!o.selected.empty()) {
      std::erase_if(cases, [&](const auto &c) { return c.numeric.name != o.selected; });
      if (cases.empty()) throw std::invalid_argument("unknown case: " + o.selected);
    }
    if (o.list) {
      std::cout << '[';
      for (size_t i = 0; i < cases.size(); ++i) {
        const auto &c = cases[i];
        std::cout << (i ? "," : "") << "{\"name\":" << json_string(c.numeric.name)
                  << ",\"kind\":" << json_string(c.kind) << ",\"size_class\":" << json_string(c.size)
                  << ",\"seed\":" << c.seed << '}';
      }
      std::cout << "]\n";
      return 0;
    }
    const auto available = CudaJitKernel::availability(o.device);
    if (!available.available) {
      std::cerr << "CUDA unavailable: " << available.reason << '\n';
      if (diagnostics) diagnostics->finish("failed");
      return o.required ? 1 : 77;
    }
    const char *header = "case,kind,size_class,path,mode,seed,input_shapes,output_shape,warmups,samples,output_elements,launch_count,logical_scratch_bytes,source_bytes,reference_ms,codegen_ms,compile_wall_ms,nvrtc_ms,module_load_ms,first_allocation_ms,first_upload_ms,first_gpu_ms,first_download_ms,first_wall_ms,allocation_ms,upload_ms,gpu_ms,download_ms,wall_ms,correctness,stage_schedules,tiled_stages,fused_stages,reduction_stages,nvrtc_cache_hit\n";
    std::ofstream summary, raw, config, corpus, late_summary, late_raw, batch_raw;
    if (!o.directory.empty()) {
      std::filesystem::create_directories(o.directory);
      summary = file(o.directory / "summary.csv");
      raw = file(o.directory / "samples.csv");
      config = file(o.directory / "config.json");
      summary << header;
      raw << "case,path,mode,sample,allocation_ms,upload_ms,gpu_ms,download_ms,wall_ms,order\n";
      if (diagnostics) {
        late_summary = file(o.directory / "late-summary.csv");
        late_raw = file(o.directory / "late-samples.csv");
        batch_raw = file(o.directory / "batch-samples.csv");
        late_summary << header;
        late_raw << "case,path,mode,sample,allocation_ms,upload_ms,gpu_ms,download_ms,wall_ms,order\n";
        batch_raw << "case,path,mode,position,sample,launch_repetitions,gpu_total_ms,wall_total_ms,gpu_per_launch_ms,wall_per_launch_ms,correctness\n";
      }
      config << "{\"schema_version\":5,\"schedule\":" << json_string(joined(o.schedules, ""))
             << ",\"schedules\":[" << joined(o.schedules, "\"") << "],\"schedule_policies\":{"
                "\"baseline\":\"ScheduleMode::Baseline; scalar stages, reduction prologues only\","
                "\"default\":\"ScheduleMode::Default; automatic tiles, tree reductions (exact min/max, "
                "reassociated sum/mean), 32-thread blocks for short or strided sums, "
                "matmul and reduction fusion\","
                "\"tile16\":\"Default plan with every legal matmul stage forced to strict cuda_matmul 16x16x16; "
                "illegal matmuls stay scalar with a reason; non-matmul stages retain Default schedules\","
                "\"scalar-reduction\":\"Default plan with every REDUCE stage forced to ordinary scalar: "
                "256 threads, grid ceil(outputs/256); supports all shapes and fusion, empty outputs do not launch\","
                "\"staged32-reduction\":\"Default plan with every legal contiguous-suffix REDUCE stage forced to "
                "strict cuda_reduction 32x32: 256 loader threads, 32 owners, 4224 shared bytes; other REDUCE "
                "stages keep their Default schedule, with a recorded reason\"},"
                "\"pairing\":\"per case and mode: compile each schedule, one checked first call each, then "
                "warmups and samples rotate so sample i runs schedule (i+p)%S at position p\","
                "\"references\":{\"host\":\"shared HostTensor reference\",\"strict_matmul\":"
                "\"same-order matmul checked bitwise against host_matmul by --self-test\"},"
                "\"backend\":\"CUDA\",\"optimize\":true,"
                "\"dtype\":\"float32\",\"comparison\":\"exact bits except NaN equivalence; a schedule that reorders a sum of n terms "
                "may differ by 2n*2^-24 of the larger of the element and the output's largest magnitude\","
                "\"input_generator\":\"HostRandom LCG; float(int(next()%2001)-1000)/7\","
                "\"summary_statistic\":\"median; even sample counts average middle pair\","
                "\"timing_scope\":\"run_into only; preallocated host output; checks and reporting excluded\","
                "\"first_call_before_warmups\":true,\"device\":" << o.device << ",\"seed\":" << o.seed
             << ",\"warmups\":" << o.warmups << ",\"samples\":" << o.samples
             << ",\"suite\":\"" << (o.smoke ? "smoke" : "representative") << "\",\"mode\":" << json_string(o.mode)
             << ",\"compile_cache_directory\":" << json_string(o.cache_directory.string())
             << ",\"aa_diagnostics\":" << (o.aa_diagnostics ? "true" : "false")
             << ",\"diagnostic_batch_launches\":" << o.batch_launches
             << ",\"verify_corpus\":" << (o.corpus ? "true" : "false") << ",\"cases\":[";
      if (o.corpus) {
        corpus = file(o.directory / "corpus.csv");
        corpus << "case,schedule,optimize,mode,output_elements,checked_runs,tiled_stages,correctness,reduction_stages\n";
      }
    }
    std::cout << header;
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto &c = cases[i];
      if (diagnostics) diagnostics->event(c.numeric.name, "normal", "start");
      auto start = Clock::now();
      auto expected = c.numeric.ref(c.numeric.inputs);
      const double reference_ms = elapsed(start);
      std::vector<Variant> variants;
      for (const auto &policy : o.schedules)
        variants.push_back(variant(c.numeric, policy, true, expected));
      if (config.is_open()) {
        config << (i ? "," : "");
        case_json(config, c, expected, variants);
        for (const auto &v : variants) {
          auto source = file(o.directory / source_file(c, v));
          source << v.g.source;
        }
      }
      for (bool reuse : modes(o))
        measure(c, variants, expected, reference_ms, reuse, o,
                summary.is_open() ? summary : std::cout, raw.is_open() ? &raw : nullptr, true, diagnostics.get());
      if (diagnostics) diagnostics->event(c.numeric.name, "normal", "end");
    }
    if (diagnostics) {
      for (const auto &c : cases) {
        if (!TinyDiagnostics::selected(c)) continue;
        diagnostics->event(c.numeric.name, "late", "start");
        const auto start = Clock::now();
        const auto expected = c.numeric.ref(c.numeric.inputs);
        const double reference_ms = elapsed(start);
        std::vector<Variant> variants;
        for (const auto &policy : o.schedules) variants.push_back(variant(c.numeric, policy, true, expected));
        for (bool reuse : modes(o))
          measure(c, variants, expected, reference_ms, reuse, o, late_summary, &late_raw, false, diagnostics.get(), "late");
        diagnostics->event(c.numeric.name, "late", "end");
      }
      // Batched launches run last so they cannot affect either single-launch position.
      for (const auto &c : cases) {
        if (!TinyDiagnostics::selected(c) || o.mode == "allocate") continue;
        diagnostics->event(c.numeric.name, "after_late", "start");
        const auto expected = c.numeric.ref(c.numeric.inputs);
        std::vector<Variant> variants;
        for (const auto &policy : o.schedules) variants.push_back(variant(c.numeric, policy, true, expected));
        TinyDiagnostics::batch(c, variants, expected, o, batch_raw, *diagnostics);
        diagnostics->event(c.numeric.name, "after_late", "end");
      }
    }
    size_t verified = o.corpus ? verify_corpus(o, corpus.is_open() ? &corpus : nullptr) : 0;
    if (config.is_open()) config << "],\"corpus_configurations\":" << verified << ",\"status\":\"passed\"}\n";
    std::cerr << "Benchmark: " << cases.size() << " workloads, " << o.samples
              << " checked samples per mode and schedule, schedules " << joined(o.schedules, "") << '\n';
    if (diagnostics) diagnostics->finish("completed");
  } catch (const std::exception &e) {
    std::cerr << "cuda_bench: " << e.what() << '\n';
    if (diagnostics) {
      try { diagnostics->finish("failed"); }
      catch (const std::exception &telemetry_error) { std::cerr << "diagnostics: " << telemetry_error.what() << '\n'; }
    }
    return 1;
  }
  return 0;
}
