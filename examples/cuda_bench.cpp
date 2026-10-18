#include "intellect.hpp"
#include "render/cuda.hpp"
#include "tests/numeric_cases.hpp"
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
  uint32_t seed = 20261017;
  bool required = false, corpus = false, smoke = false;
  std::string mode = "both", selected;
  std::vector<std::string> schedules{"baseline"};
  std::filesystem::path directory;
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
  size_t forced = 0, tiled = 0, fused = 0;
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
std::vector<std::string> schedule_list(const std::string &text) {
  if (text == "all") return {"baseline", "default", "tile16"};
  std::vector<std::string> result;
  for (size_t start = 0, end = 0; end != std::string::npos; start = end + 1) {
    end = text.find(',', start);
    std::string name = text.substr(start, end == std::string::npos ? end : end - start);
    if (name != "baseline" && name != "default" && name != "tile16")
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
void check(const std::vector<float> &actual, const std::vector<float> &expected,
           const std::string &name) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name + ": incorrect output size");
  for (size_t i = 0; i < actual.size(); ++i)
    if (!(std::isnan(actual[i]) && std::isnan(expected[i])) &&
        std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i])) {
      std::ostringstream message;
      message << name << ": bitwise mismatch at " << i << ", actual=0x" << std::hex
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

void self_test() {
  check({-0.0f, 1.25f, std::bit_cast<float>(0x7fc00001u)},
        {-0.0f, 1.25f, std::bit_cast<float>(0xffc00002u)}, "checker");
  const auto rejects = [](std::vector<float> a, std::vector<float> b) {
    bool rejected = false;
    try { check(a, b, "checker negative control"); }
    catch (const std::runtime_error &) { rejected = true; }
    if (!rejected) throw std::runtime_error("checker accepted an incorrect result");
  };
  rejects({-0.0f}, {0.0f});
  rejects({1.0f}, {std::bit_cast<float>(0x3f800001u)});
  rejects({std::numeric_limits<float>::quiet_NaN()}, {1.0f});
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
  auto add = [&](std::string kind, std::string size, std::string expression, auto make,
                 std::string reference = "host") {
    uint32_t seed = o.seed + static_cast<uint32_t>(cases.size());
    HostRandom rng(seed);
    cases.push_back({make(rng), std::move(kind), std::move(size), std::move(expression),
                     std::move(reference), seed});
  };
  auto strict = [&](std::string kind, std::string size, std::string name, std::vector<int> a,
                    std::vector<int> b, std::vector<int> bias = {}) {
    std::string expression = bias.empty() ? "matmul(a,b)" : "matmul(a,b)+bias";
    add(std::move(kind), std::move(size), std::move(expression), [&](auto &r) {
      return strict_product(name, r, a, b, bias);
    }, "strict_matmul");
  };
  add("elementwise", "small", "a*b+a", [](auto &r) { return elementwise("elementwise-256", r, 256); });
  add("matmul", "small", "matmul(a,b)", [](auto &r) {
    return matrix("matmul-7x13x11", r, {7, 13}, {13, 11});
  });
  add("batched_matmul", "small", "matmul(a,b)", [](auto &r) {
    return matrix("batched-2x5x7x3", r, {2, 5, 7}, {2, 7, 3});
  });
  add("broadcast_matmul", "small", "matmul(a,b)", [](auto &r) {
    return matrix("batch-broadcast-2x3x5x7x3", r, {2, 1, 5, 7}, {1, 3, 7, 3});
  });
  add("composed", "small", "sum(matmul(a,b)+bias,axis=-1)", [](auto &r) {
    return matrix("matmul-bias-sum-7x13x11", r, {7, 13}, {13, 11}, 2);
  });
  add("broadcast", "small", "a*b+bias", [](auto &r) {
    return broadcast("broadcast-31x47", r, {31, 1}, {1, 47}, {47});
  });
  for (int axis : {0, 1})
    add("reduction", "small", "sum(a,axis=" + std::to_string(axis) + ")", [axis](auto &r) {
      return reduction("sum-17x31-axis" + std::to_string(axis), r, {17, 31}, ReduceKind::Sum, {axis});
    });
  if (o.smoke) return cases;
  for (int n : {65537, 1048576})
    add("elementwise", n == 65537 ? "medium" : "large", "a*b+a", [n](auto &r) {
      return elementwise("elementwise-" + std::to_string(n), r, n);
    });
  add("matmul", "medium", "matmul(a,b)", [](auto &r) {
    return matrix("matmul-63x127x95", r, {63, 127}, {127, 95});
  });
  add("matmul", "large", "matmul(a,b)", [](auto &r) {
    return matrix("matmul-192x257x160", r, {192, 257}, {257, 160});
  });
  add("batched_matmul", "medium", "matmul(a,b)", [](auto &r) {
    return matrix("batched-4x31x47x29", r, {4, 31, 47}, {4, 47, 29});
  });
  add("broadcast_matmul", "medium", "matmul(a,b)", [](auto &r) {
    return matrix("batch-broadcast-2x3x23x37x19", r, {2, 1, 23, 37}, {1, 3, 37, 19});
  });
  add("matmul_bias", "medium", "matmul(a,b)+bias", [](auto &r) {
    return matrix("matmul-bias-65x97x81", r, {65, 97}, {97, 81}, 1);
  });
  add("composed", "medium", "sum(matmul(a,b)+bias,axis=-1)", [](auto &r) {
    return matrix("matmul-bias-sum-67x43x59", r, {67, 43}, {43, 59}, 2);
  });
  add("broadcast", "medium", "a*b+bias", [](auto &r) {
    return broadcast("broadcast-17x13x257", r, {17, 1, 257}, {1, 13, 1}, {257});
  });
  add("broadcast", "large", "a*b+bias", [](auto &r) {
    return broadcast("broadcast-513x1025", r, {513, 1}, {1, 1025}, {1025});
  });
  for (int axis : {0, 1})
    add("reduction", "medium", "sum(a,axis=" + std::to_string(axis) + ")", [axis](auto &r) {
      return reduction("sum-257x513-axis" + std::to_string(axis), r, {257, 513}, ReduceKind::Sum, {axis});
    });
  add("reduction", "medium", "mean(a,axis=1,keepdims=true)", [](auto &r) {
    return reduction("mean-31x37x41-axis1", r, {31, 37, 41}, ReduceKind::Mean, {1}, true);
  });
  add("reduction", "medium", "max(a,axes=[0,2])", [](auto &r) {
    return reduction("max-33x65x17-axes02", r, {33, 65, 17}, ReduceKind::Max, {0, 2});
  });
  add("reduction", "large", "sum(a,axis=1)", [](auto &r) {
    return reduction("sum-1024x1024-axis1", r, {1024, 1024}, ReduceKind::Sum, {1});
  });
  add("reduction", "large", "sum(a,axes=[0,1])", [](auto &r) {
    return reduction("sum-1023x1025-all", r, {1023, 1025}, ReduceKind::Sum, {0, 1});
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
std::string stage_schedules(const KernelPlan &plan) {
  std::string result;
  for (const auto &s : plan.stages) {
    result += (result.empty() ? "" : ";") + schedule_name(s.schedule.kind);
    if (s.schedule.kind != ScheduleKind::Scalar)
      result += std::to_string(s.schedule.tile_m) + "x" + std::to_string(s.schedule.tile_n) +
                "x" + std::to_string(s.schedule.tile_k);
    if (fused(s)) result += "+bias";
    if (!launched(s)) result += "(empty)";
  }
  return result;
}
std::string tile_text(const StageSchedule &s) {
  return shape_text({s.tile_m, s.tile_n, s.tile_k});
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
    stage.reason = fused(stage) ? "forced strict 16x16x16 tile; fused matmul bias"
                                : "forced strict 16x16x16 tile";
    ++forced;
  }
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source);
  g.launches = std::move(code.launches);
  return forced;
}
// Launches must carry exactly the schedules the plan reports, so a tile label
// cannot survive a silent scalar fallback.
size_t launched_tiles(const GeneratedKernel &g, const std::string &name) {
  size_t next = 0, tiled = 0;
  for (const auto &stage : g.plan.stages) {
    if (!launched(stage)) continue;
    if (next == g.launches.size()) throw std::runtime_error(name + ": missing stage launch");
    const auto &l = g.launches[next++];
    const auto &want = stage.schedule, &got = l.schedule;
    if (l.destination_buffer != stage.destination_buffer || l.read_buffers != stage.read_buffers ||
        got.kind != want.kind || got.tile_m != want.tile_m || got.tile_n != want.tile_n ||
        got.tile_k != want.tile_k)
      throw std::runtime_error(name + ": launch differs from its stage schedule");
    tiled += want.kind == ScheduleKind::CudaMatmul;
  }
  if (next != g.launches.size()) throw std::runtime_error(name + ": launch without a stage");
  return tiled;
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
  v.codegen_ms = elapsed(start);
  if (output->shape != expected.shape || v.g.bindings.back().shape != expected.shape)
    throw std::runtime_error(c.name + ": reference shape mismatch");
  const std::string name = c.name + "/" + policy;
  v.tiled = launched_tiles(v.g, name);
  for (const auto &s : v.g.plan.stages) v.fused += fused(s);
  if (policy == "baseline" && (v.tiled || v.fused))
    throw std::runtime_error(name + ": baseline selected a tile or fusion");
  if (policy == "tile16" && v.tiled != v.forced)
    throw std::runtime_error(name + ": a forced tile was not launched");
  return v;
}
void schedule_self_test() {
  HostRandom rng(11);
  auto biased = strict_product("bias", rng, {17, 31}, {31, 33}, {33});
  auto vector = matrix("vector", rng, {31}, {31, 33});
  const auto expect = [](const NumericCase &c, const std::string &policy, size_t launches,
                         size_t tiled, size_t fused, const std::string &reason) {
    auto v = variant(c, policy, true, c.ref(c.inputs));
    const auto &stage = v.g.plan.stages.front();
    if (v.g.launches.size() != launches || v.tiled != tiled || v.fused != fused ||
        stage.reason.find(reason) == std::string::npos)
      throw std::runtime_error("schedule self-test: " + c.name + "/" + policy + " selected " +
                               stage_schedules(v.g.plan) + " (" + stage.reason + ")");
  };
  expect(biased, "baseline", 2, 0, 0, "baseline scalar");
  expect(biased, "default", 1, 0, 1, "below measured");
  expect(biased, "tile16", 1, 1, 1, "forced strict 16x16x16");
  expect(vector, "tile16", 1, 0, 0, "tile16 not legal: vector operand");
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
    out << ",\"schedule\":" << json_string(schedule_name(s.schedule.kind))
        << ",\"tile\":" << tile_text(s.schedule) << ",\"reads\":" << index_text(s.read_buffers)
        << ",\"launched\":" << (launched(s) ? "true" : "false")
        << ",\"reason\":" << json_string(s.reason) << '}';
  }
  out << "],\"launches\":[";
  for (size_t i = 0; i < g.launches.size(); ++i) {
    const auto &l = g.launches[i];
    out << (i ? "," : "") << "{\"entry\":" << json_string(l.entry_name)
        << ",\"grid_x\":" << l.grid_x << ",\"block_x\":" << l.block_x
        << ",\"output_numel\":" << l.output_numel << ",\"destination\":" << l.destination_buffer
        << ",\"reads\":" << index_text(l.read_buffers)
        << ",\"schedule\":" << json_string(schedule_name(l.schedule.kind))
        << ",\"tile\":" << tile_text(l.schedule) << ",\"lhs\":" << l.lhs_buffer
        << ",\"rhs\":" << l.rhs_buffer << ",\"shared_bytes\":" << l.shared_bytes << '}';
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
             std::ostream &summary, std::ostream *raw) {
  const std::string mode = reuse ? "reuse" : "allocate";
  const size_t count = variants.size();
  std::vector<CudaJitKernel> kernels;
  std::vector<double> compile_ms;
  std::vector<CudaTimings> compile;
  for (const auto &v : variants) {
    auto start = Clock::now();
    kernels.push_back(CudaJitKernel::compile(v.g, {o.device, reuse}));
    compile_ms.push_back(elapsed(start));
    compile.push_back(kernels.back().timings());
  }
  std::vector<float> output(expected.values.size());
  // Poisoned before every call so one variant cannot pass on another's output.
  auto call = [&](size_t k, const char *phase) {
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    auto sample = run(kernels[k], output);
    check(output, expected.values, c.numeric.name + "/" + variants[k].policy + "/" + mode + "/" + phase);
    return sample;
  };
  std::vector<Sample> first;
  for (size_t k = 0; k < count; ++k) first.push_back(call(k, "first"));
  // Rotating the order pairs each sample index across variants without a fixed position.
  for (size_t i = 0; i < size_t(o.warmups); ++i)
    for (size_t p = 0; p < count; ++p) call((i + p) % count, "warmup");
  std::vector<std::vector<Sample>> samples(count);
  for (size_t i = 0; i < size_t(o.samples); ++i)
    for (size_t p = 0; p < count; ++p) samples[(i + p) % count].push_back(call((i + p) % count, "sample"));
  for (size_t k = 0; k < count; ++k) {
    const auto &v = variants[k];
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
    row << ",passed," << csv_string(stage_schedules(v.g.plan)) << ',' << v.tiled << ',' << v.fused << '\n';
    summary << row.str();
    if (&summary != &std::cout) std::cout << row.str();
  }
}
size_t verify_corpus(const Options &o, std::ostream *report) {
  size_t configurations = 0, forced = 0;
  for (const auto &c : numeric_cases()) {
    auto expected = c.ref(c.inputs);
    for (bool optimize : {false, true})
      for (const auto &policy : o.schedules) {
        auto v = variant(c, policy, optimize, expected);
        forced += v.forced;
        for (bool reuse : modes(o)) {
          auto kernel = CudaJitKernel::compile(v.g, {o.device, reuse});
          for (int i = 0; i < 2; ++i)
            check(kernel.run(), expected.values, "corpus/" + c.name + "/" + policy);
          if (report)
            *report << c.name << ',' << policy << ',' << optimize << ',' << (reuse ? "reuse" : "allocate")
                    << ',' << expected.values.size() << ",2," << v.tiled << ",passed\n";
          ++configurations;
        }
      }
  }
  if (std::find(o.schedules.begin(), o.schedules.end(), "tile16") != o.schedules.end() && !forced)
    throw std::runtime_error("corpus never launched a forced tile16 stage");
  std::cerr << "Corpus: " << configurations << " configurations, two checked runs each, "
            << forced << " forced tile16 stages\n";
  return configurations;
}
} // namespace

int main(int argc, char **argv) {
  Options o;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      if (option == "--help") {
        std::cout << "usage: cuda_bench [--require] [--device N] [--warmups N] [--samples N]\n"
                     "                  [--seed N] [--mode both|allocate|reuse] [--suite representative|smoke]\n"
                     "                  [--schedule baseline|default|tile16|all|LIST]\n"
                     "                  [--case NAME] [--verify-corpus] [--output-dir NEW_DIR]\n"
                     "       cuda_bench --self-test\n"
                     "Finite by default: representative suite, seed 20261017, 3 warmups, 15 samples, both modes,\n"
                     "baseline schedule. LIST is comma-separated; schedules are measured in rotating paired order.\n"
                     "default: measured automatic tiles and matmul bias fusion. tile16: default plan with every\n"
                     "legal matmul stage forced to the strict 16x16x16 tile; illegal stages stay scalar with a reason.\n"
                     "Graph optimization stays on for timed rows; corpus checks both settings for every schedule.\n"
                     "Bounds: warmups 0..100, samples 1..1000, seed 0..4294967295.\n"
                     "One checked first call precedes warmups; every result is checked outside timing.\n"
                     "CSV medians in ms; compilation and first-call costs are separate.\n"
                     "Artifacts: config.json, generated .cu sources, summary.csv, samples.csv, optional corpus.csv.\n"
                     "Corpus verification is untimed and separate from performance rows.\n"
                     "Unavailable CUDA exits 77, or 1 with --require.\n";
        return 0;
      }
      if (option == "--self-test" && argc == 2) {
        self_test();
        schedule_self_test();
        return 0;
      }
      if (option == "--require") { o.required = true; continue; }
      if (option == "--verify-corpus") { o.corpus = true; continue; }
      if (option != "--device" && option != "--warmups" && option != "--samples" &&
          option != "--seed" && option != "--mode" && option != "--suite" &&
          option != "--case" && option != "--output-dir" && option != "--schedule")
        throw std::invalid_argument("unknown option: " + std::string(option));
      if (++i == argc) throw std::invalid_argument("missing value for " + std::string(option));
      const std::string value = argv[i];
      if (option == "--device") o.device = static_cast<int>(number(value, 0, std::numeric_limits<int>::max()));
      else if (option == "--warmups") o.warmups = static_cast<int>(number(value, 0, 100));
      else if (option == "--samples") o.samples = static_cast<int>(number(value, 1, 1000));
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
      else o.directory = value;
    }
  } catch (const std::invalid_argument &e) {
    std::cerr << "cuda_bench: " << e.what() << " (see --help)\n";
    return 2;
  }
  try {
    auto cases = workloads(o);
    if (!o.selected.empty()) {
      std::erase_if(cases, [&](const auto &c) { return c.numeric.name != o.selected; });
      if (cases.empty()) throw std::invalid_argument("unknown case: " + o.selected);
    }
    if (!o.directory.empty() && std::filesystem::exists(o.directory) &&
        !std::filesystem::is_empty(o.directory))
      throw std::invalid_argument("output directory must be new or empty");
    const auto available = CudaJitKernel::availability(o.device);
    if (!available.available) {
      std::cerr << "CUDA unavailable: " << available.reason << '\n';
      return o.required ? 1 : 77;
    }
    const char *header = "case,kind,size_class,path,mode,seed,input_shapes,output_shape,warmups,samples,output_elements,launch_count,logical_scratch_bytes,source_bytes,reference_ms,codegen_ms,compile_wall_ms,nvrtc_ms,module_load_ms,first_allocation_ms,first_upload_ms,first_gpu_ms,first_download_ms,first_wall_ms,allocation_ms,upload_ms,gpu_ms,download_ms,wall_ms,correctness,stage_schedules,tiled_stages,fused_stages\n";
    std::ofstream summary, raw, config, corpus;
    if (!o.directory.empty()) {
      std::filesystem::create_directories(o.directory);
      summary = file(o.directory / "summary.csv");
      raw = file(o.directory / "samples.csv");
      config = file(o.directory / "config.json");
      summary << header;
      raw << "case,path,mode,sample,allocation_ms,upload_ms,gpu_ms,download_ms,wall_ms,order\n";
      config << "{\"schema_version\":2,\"schedule\":" << json_string(joined(o.schedules, ""))
             << ",\"schedules\":[" << joined(o.schedules, "\"") << "],\"schedule_policies\":{"
                "\"baseline\":\"ScheduleMode::Baseline; scalar stages, no fusion\","
                "\"default\":\"ScheduleMode::Default; measured automatic tile threshold and direct matmul bias fusion\","
                "\"tile16\":\"Default plan with every legal matmul stage forced to strict cuda_matmul 16x16x16; "
                "other stages keep scalar with a recorded reason\"},"
                "\"pairing\":\"per case and mode: compile each schedule, one checked first call each, then "
                "warmups and samples rotate so sample i runs schedule (i+p)%S at position p\","
                "\"references\":{\"host\":\"shared HostTensor reference\",\"strict_matmul\":"
                "\"same-order matmul checked bitwise against host_matmul by --self-test\"},"
                "\"backend\":\"CUDA\",\"optimize\":true,"
                "\"dtype\":\"float32\",\"comparison\":\"exact bits except NaN equivalence\","
                "\"input_generator\":\"HostRandom LCG; float(int(next()%2001)-1000)/7\","
                "\"summary_statistic\":\"median; even sample counts average middle pair\","
                "\"timing_scope\":\"run_into only; preallocated host output; checks and reporting excluded\","
                "\"first_call_before_warmups\":true,\"device\":" << o.device << ",\"seed\":" << o.seed
             << ",\"warmups\":" << o.warmups << ",\"samples\":" << o.samples
             << ",\"suite\":\"" << (o.smoke ? "smoke" : "representative") << "\",\"mode\":" << json_string(o.mode)
             << ",\"verify_corpus\":" << (o.corpus ? "true" : "false") << ",\"cases\":[";
      if (o.corpus) {
        corpus = file(o.directory / "corpus.csv");
        corpus << "case,schedule,optimize,mode,output_elements,checked_runs,tiled_stages,correctness\n";
      }
    }
    std::cout << header;
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto &c = cases[i];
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
                summary.is_open() ? summary : std::cout, raw.is_open() ? &raw : nullptr);
    }
    size_t verified = o.corpus ? verify_corpus(o, corpus.is_open() ? &corpus : nullptr) : 0;
    if (config.is_open()) config << "],\"corpus_configurations\":" << verified << ",\"status\":\"passed\"}\n";
    std::cerr << "Benchmark: " << cases.size() << " workloads, " << o.samples
              << " checked samples per mode and schedule, schedules " << joined(o.schedules, "") << '\n';
  } catch (const std::exception &e) {
    std::cerr << "cuda_bench: " << e.what() << '\n';
    return 1;
  }
}
