#include "intellect.hpp"
#include "support/numeric_cases.hpp"
#include <algorithm>
#include <array>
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
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t max_batch = 4096;
const std::vector<std::string> schedules{"scalar", "block4", "block8"};

struct Options {
  int warmups = 3, samples = 15, batch_ms = 10;
  uint32_t seed = 20261018;
  bool smoke = false, corpus = false;
  std::vector<genType> backends{genType::C, genType::LLVM};
  std::filesystem::path cc, clang, work_root, directory;
  std::string selected;
  std::optional<std::array<int, 3>> matmul;
};
struct Workload {
  NumericCase numeric;
  std::string kind, size, expression;
  uint32_t seed;
};
struct Variant {
  std::string schedule;
  GeneratedKernel g;
  double codegen_ms = 0;
  size_t blocked = 0;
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
std::array<int, 3> matmul_shape(std::string_view text) {
  std::array<int, 3> shape;
  for (size_t i = 0; i < shape.size(); ++i) {
    auto end = text.find('x');
    if ((i < 2) != (end != std::string_view::npos))
      throw std::invalid_argument("--matmul needs MxKxN");
    shape[i] = static_cast<int>(number(text.substr(0, end), 1, std::numeric_limits<int>::max()));
    if (i < 2) text.remove_prefix(end + 1);
  }
  for (auto [a, b] : {std::pair{0, 1}, {1, 2}, {0, 2}})
    if (int64_t(shape[a]) * shape[b] > std::numeric_limits<int>::max())
      throw std::invalid_argument("--matmul input or output exceeds INT_MAX elements");
  return shape;
}
std::string backend_name(genType backend) { return backend == genType::C ? "c" : "llvm"; }
std::string shape_text(const std::vector<int> &shape) {
  std::string result = "[";
  for (size_t i = 0; i < shape.size(); ++i)
    result += (i ? "," : "") + std::to_string(shape[i]);
  return result + "]";
}
std::string index_text(const std::vector<size_t> &values) {
  std::string result = "[";
  for (size_t i = 0; i < values.size(); ++i)
    result += (i ? "," : "") + std::to_string(values[i]);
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
// exact also distinguishes NaN payloads: Min/Max must select the same element as scalar.
void check(const std::vector<float> &actual, const std::vector<float> &expected,
           const std::string &name, bool exact = false, float tolerance = 0) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name + ": incorrect output size");
  for (size_t i = 0; i < actual.size(); ++i)
    if (exact ? std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i])
              : !host_matches(actual[i], expected[i], tolerance)) {
      std::ostringstream message;
      message << name << (tolerance ? ": mismatch beyond tolerance at " : ": bitwise mismatch at ")
              << i << ", actual=0x" << std::hex
              << std::bit_cast<uint32_t>(actual[i]) << ", expected=0x"
              << std::bit_cast<uint32_t>(expected[i]);
      throw std::runtime_error(message.str());
    }
}
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  size_t middle = values.size() / 2;
  return values.size() % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

bool fused(const StagePlan &s) { return s.compute && s.compute != s.value; }
bool nonempty(const StagePlan &s) { return checked_numel(s.value->shape) > 0; }
bool selects(const KernelPlan &plan) {
  return std::any_of(plan.stages.begin(), plan.stages.end(), [](const StagePlan &s) {
    return s.compute && s.compute->op == Op::REDUCE &&
           (s.compute->reduction.kind == ReduceKind::Min || s.compute->reduction.kind == ReduceKind::Max);
  });
}
// Contract shapes for CpuOutputBlock: ordinary 2D matmul or unfused
// adjacent-axis REDUCE of a stored operand, nonempty output and positive K or R.
const char *block_illegal(const KernelPlan &plan, const StagePlan &s) {
  const auto &m = s.compute;
  if (fused(s) && m->op == Op::REDUCE) return "fused reduction epilogue";
  if (checked_numel(m->shape) == 0) return "empty output";
  if (m->op == Op::MATMUL) {
    const auto &a = m->src[0]->shape, &b = m->src[1]->shape;
    if (a.size() != 2 || b.size() != 2) return "batched or vector matmul";
    return a.back() == 0 ? "zero K" : nullptr;
  }
  if (m->op != Op::REDUCE) return "not a matmul or reduction";
  const auto &axes = m->reduction.axes;
  for (size_t i = 1; i < axes.size(); ++i)
    if (axes[i] != axes[i - 1] + 1) return "nonadjacent reduction axes";
  if (reduction_size(m->src[0]->shape, axes) == 0) return "empty reduction";
  const bool stored = m->src[0]->op == Op::CONST ||
                      std::any_of(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                                  [&](const auto &b) { return b.source == m->src[0]; });
  return stored ? nullptr : "fused prologue";
}
// Forces every legal stage to an explicit output block, then renders the plan.
// Planner or renderer rejection of a contract-legal stage is a disagreement,
// never a silent scalar fallback.
size_t force_block(GeneratedKernel &g, int width) {
  const std::string label = "block" + std::to_string(width);
  size_t blocked = 0;
  for (auto &stage : g.plan.stages) {
    if (!stage.compute) continue;
    if (const char *illegal = block_illegal(g.plan, stage)) {
      stage.reason += "; " + label + " not legal: " + illegal;
      continue;
    }
    stage.schedule = {ScheduleKind::CpuOutputBlock, 0, 0, 0, width, 0};
    stage.reason = "forced strict " + std::to_string(width) + "-output block";
    ++blocked;
  }
  try {
    validate_plan(g.plan, g.backend);
    if (g.backend == genType::C) {
      auto code = generate_c(g.plan, g.kernel_name);
      g.source = std::move(code.source);
      g.cpu_stages = std::move(code.stages);
    } else {
      g.source = generate_llvm(g.plan, g.kernel_name);
    }
  } catch (const std::invalid_argument &e) {
    throw std::runtime_error(label + " was rejected for a contract-legal stage: " + e.what());
  }
  return blocked;
}
std::string stage_schedules(const KernelPlan &plan) {
  std::string result;
  for (const auto &s : plan.stages) {
    result += (result.empty() ? "" : ";") + schedule_name(s.schedule.kind);
    if (s.schedule.kind == ScheduleKind::CpuOutputBlock) result += std::to_string(s.schedule.output_block);
    if (fused(s)) result += "+epilogue";
    if (!nonempty(s)) result += "(empty)";
  }
  return result;
}
size_t scratch_bytes(const GeneratedKernel &g) {
  size_t bytes = 0;
  for (const auto &b : g.bindings) if (b.role == BufferRole::Scratch) bytes += b.byte_size;
  return bytes;
}
Tensors tensors(const NumericCase &c) {
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  return inputs;
}
Variant variant(const NumericCase &c, genType backend, const std::string &schedule, bool optimize,
                const HostTensor &expected) {
  GenerateOptions options{backend};
  options.optimize = optimize;
  auto output = c.build(tensors(c));
  Variant v{schedule};
  auto start = Clock::now();
  v.g = generate(output, options);
  const std::string scalar = v.g.source;
  if (schedule != "scalar") v.blocked = force_block(v.g, schedule == "block4" ? 4 : 8);
  v.codegen_ms = elapsed(start);
  const std::string name = c.name + "/" + backend_name(backend) + "/" + schedule;
  if (output->shape != expected.shape || v.g.bindings.back().shape != expected.shape)
    throw std::runtime_error(name + ": reference shape mismatch");
  size_t counted = 0;
  bool full_block = false;
  for (const auto &s : v.g.plan.stages) {
    const bool block = s.schedule.kind == ScheduleKind::CpuOutputBlock;
    if (block && (s.schedule.output_block != (schedule == "block4" ? 4 : 8) || s.schedule.reduction_chunk ||
                  s.schedule.tile_m || s.schedule.tile_n || s.schedule.tile_k))
      throw std::runtime_error(name + ": block schedule fields differ from the policy");
    if (!block && s.schedule.kind != ScheduleKind::Scalar)
      throw std::runtime_error(name + ": unexpected stage schedule");
    counted += block;
    full_block |= block && checked_numel(s.value->shape) >= size_t(s.schedule.output_block);
  }
  if (counted != v.blocked) throw std::runtime_error(name + ": blocked stage count mismatch");
  // All-tail stages legitimately render the same scalar source.
  if (full_block && v.g.source == scalar)
    throw std::runtime_error(name + ": blocked plan rendered the scalar source");
  return v;
}

NumericCase matrix(std::string name, HostRandom &rng, std::vector<int> a, std::vector<int> b) {
  return {std::move(name), {host_random(rng, a), host_random(rng, b)},
          [](const Tensors &t) { return matmul(t[0], t[1]); },
          [](const Hosts &h) { return host_matmul(h[0], h[1]); }};
}
NumericCase reduction(std::string name, HostRandom &rng, std::vector<int> shape, ReduceKind kind,
                      std::vector<int> axes, bool keep = false) {
  return {std::move(name), {host_random(rng, shape)},
          [=](const Tensors &t) { return reduce(t[0], kind, axes, keep); },
          [=](const Hosts &h) { return host_reduce(h[0], kind, axes, keep); }};
}
std::vector<Workload> workloads(const Options &o) {
  std::vector<Workload> cases;
  auto add = [&](std::string kind, std::string size, std::string expression, auto make) {
    uint32_t seed = o.seed + static_cast<uint32_t>(cases.size());
    HostRandom rng(seed);
    cases.push_back({make(rng), std::move(kind), std::move(size), std::move(expression), seed});
  };
  auto mm = [&](std::string size, std::vector<int> a, std::vector<int> b) {
    std::string name = "matmul";
    for (int d : a) name += (name.size() == 6 ? "-" : "x") + std::to_string(d);
    name += "x" + std::to_string(b.back());
    add(a.size() == 2 ? "matmul" : "batched_matmul", std::move(size), "matmul(a,b)",
        [&](auto &r) { return matrix(name, r, a, b); });
  };
  auto red = [&](std::string size, std::string op, ReduceKind kind, std::vector<int> shape,
                 std::vector<int> axes) {
    std::string name = op, list;
    for (size_t i = 0; i < shape.size(); ++i) name += (i ? "x" : "-") + std::to_string(shape[i]);
    for (int axis : axes) list += (list.empty() ? "" : ",") + std::to_string(axis);
    name += axes.size() == 1 ? "-axis" + list : "-axes" + list;
    std::erase(name, ',');
    add("reduction", std::move(size), op + "(a,axes=[" + list + "])",
        [&](auto &r) { return reduction(name, r, shape, kind, axes); });
  };
  if (o.matmul) {
    const auto [m, k, n] = *o.matmul;
    mm("custom", {m, k}, {k, n});
    return cases;
  }
  if (o.smoke) {
    mm("small", {9, 21}, {21, 13});
    mm("small", {16, 8}, {8, 24});
    mm("small", {2, 3, 4}, {2, 4, 5});
    red("small", "sum", ReduceKind::Sum, {17, 33}, {1});
    red("small", "sum", ReduceKind::Sum, {33, 17}, {0});
    red("small", "min", ReduceKind::Min, {3, 37, 5}, {1});
    red("small", "max", ReduceKind::Max, {5, 6, 7}, {0, 2});
    return cases;
  }
  mm("large", {64, 256}, {256, 512});
  mm("large", {512, 128}, {128, 32});
  mm("medium", {63, 257}, {257, 65});
  mm("small", {9, 21}, {21, 13});
  mm("medium", {4, 31, 47}, {4, 47, 29});
  red("large", "sum", ReduceKind::Sum, {1024, 1024}, {1});
  red("large", "sum", ReduceKind::Sum, {64, 8192}, {1});
  red("large", "sum", ReduceKind::Sum, {4096, 256}, {1});
  red("large", "sum", ReduceKind::Sum, {2048, 512}, {0});
  red("medium", "sum", ReduceKind::Sum, {16, 256, 128}, {1});
  red("large", "min", ReduceKind::Min, {2048, 512}, {0});
  red("large", "mean", ReduceKind::Mean, {1024, 1024}, {1});
  red("large", "max", ReduceKind::Max, {1024, 1024}, {1});
  red("small", "sum", ReduceKind::Sum, {17, 33}, {1});
  red("medium", "max", ReduceKind::Max, {33, 65, 17}, {0, 2});
  return cases;
}

// Untimed special-value cases: block tails, NaN payload selection, signed
// zeros, subnormals, infinities, FMA cancellation and summation order.
std::vector<NumericCase> special_cases(bool smoke) {
  std::vector<NumericCase> cases;
  HostRandom rng(2026101805u);
  const uint32_t pattern[] = {0x80000000u, 0u, 1u, 0x80000001u, 0x007fffffu, 0x807fffffu,
                              0x3f800001u, 0x7f800000u, 0xff800000u};
  for (ReduceKind kind : {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Min, ReduceKind::Max})
    for (int axis : {0, 1}) {
      const char *names[] = {"sum", "mean", "min", "max"};
      auto c = reduction(std::string("tail-") + names[int(kind)] + "-37x37-axis" + std::to_string(axis),
                         rng, {37, 37}, kind, {axis});
      auto &v = c.inputs[0].values;
      // Infinities only in the first rows/columns so most outputs stay finite.
      for (size_t i = 0; i < v.size(); ++i) v[i] = std::bit_cast<float>(pattern[i % (i < 74 ? 9 : 7)]);
      for (auto [at, bits] : {std::pair<size_t, uint32_t>{0, 0x7fc00011u}, {18, 0x7fc00022u},
                              {2 * 37 + 18, 0x7fc00033u}, {4 * 37 + 36, 0xffc00044u}})
        v[at] = std::bit_cast<float>(bits);
      cases.push_back(std::move(c));
    }
  auto specials = matrix("matmul-specials-37x37x37", rng, {37, 37}, {37, 37});
  for (size_t i = 0; i < 37; ++i) {
    specials.inputs[0].values[i * 37 + i % 5] = std::bit_cast<float>(pattern[i % 9]);
    specials.inputs[1].values[i * 37 + 36] = std::bit_cast<float>(pattern[(i + 3) % 9]);
  }
  specials.inputs[1].values[5 * 37 + 7] = std::numeric_limits<float>::quiet_NaN();
  cases.push_back(std::move(specials));
  // A fused multiply-add keeps the -2^-46 residue that separate rounding cancels.
  auto fma = matrix("matmul-no-fma-1x2x8", rng, {1, 2}, {2, 8});
  fma.inputs[0].values = {-1.0f, std::bit_cast<float>(0x3f800001u)};
  for (int j = 0; j < 8; ++j) {
    fma.inputs[1].values[j] = 1.0f;
    fma.inputs[1].values[8 + j] = std::bit_cast<float>(0x3f7ffffeu);
  }
  cases.push_back(std::move(fma));
  // Ascending order gives (2^24 + 1) - 2^24 = 0; any reordering gives 1.
  auto order = reduction("sum-order-8x3-axis1", rng, {8, 3}, ReduceKind::Sum, {1});
  for (int j = 0; j < 8; ++j) {
    auto &v = order.inputs[0].values;
    v[j * 3] = 16777216.0f;
    v[j * 3 + 1] = 1.0f;
    v[j * 3 + 2] = -16777216.0f;
  }
  cases.push_back(std::move(order));
  if (smoke) return cases;
  std::vector<std::string> names{"matmul_no_fma", "matmul_specials", "matmul_long_k"};
  for (std::string kind : {"sum", "mean", "min", "max"})
    for (std::string suffix : {"specials", "signed_zero_columns", "long_rows", "empty_output", "middle_rank4"})
      names.push_back("reduce_" + kind + "_" + suffix);
  for (std::string kind : {"sum", "mean"}) names.push_back("reduce_" + kind + "_empty_domain");
  auto all = numeric_cases();
  for (const auto &name : names) {
    auto it = std::find_if(all.begin(), all.end(), [&](const auto &c) { return c.name == name; });
    if (it == all.end()) throw std::runtime_error("special case missing from the shared corpus: " + name);
    cases.push_back(std::move(*it));
  }
  return cases;
}

JitOptions jit(const Options &o, genType backend) {
  JitOptions options;
  options.compiler = backend == genType::C ? o.cc : o.clang;
  options.work_root = o.work_root;
  return options;
}
// Compiles scalar and every schedule that blocks a stage, runs each twice and
// checks both results. corpus skips cases no schedule blocks: the existing
// suites already cover their scalar kernels.
size_t verify(const std::vector<NumericCase> &cases, const Options &o, bool corpus,
              std::ostream *report, std::vector<size_t> &blocked) {
  size_t configurations = 0;
  for (const auto &c : cases) {
    auto expected = c.ref(c.inputs);
    for (bool optimize : {true, false}) {
      if (!optimize && !corpus) continue;
      for (auto backend : o.backends) {
        std::vector<Variant> variants;
        for (const auto &s : schedules) variants.push_back(variant(c, backend, s, optimize, expected));
        if (corpus && !variants[1].blocked && !variants[2].blocked) continue;
        std::vector<float> scalar;
        for (size_t s = 0; s < schedules.size(); ++s) {
          const auto &v = variants[s];
          if (s && !v.blocked) continue;
          const std::string name = c.name + "/" + backend_name(backend) + "/" + schedules[s];
          auto kernel = JitKernel::compile(v.g, jit(o, backend));
          const bool exact = s && selects(v.g.plan);
          for (int run = 0; run < 2; ++run) {
            auto output = kernel.run();
            check(output, expected.values, name, false, c.tolerance());
            if (exact) check(output, scalar, name + " against scalar", true);
            if (!s) scalar = std::move(output);
          }
          blocked[s] += v.blocked;
          if (report)
            *report << c.name << ',' << backend_name(backend) << ',' << schedules[s] << ',' << optimize << ','
                    << expected.values.size() << ',' << v.blocked << ",2," << (exact ? "true" : "false")
                    << ",passed\n";
          ++configurations;
        }
      }
    }
  }
  return configurations;
}

void self_test(std::string_view inject) {
  if (inject == "checker")
    check({1.0f}, {std::bit_cast<float>(0x3f800001u)}, "checker injected failure");
  const float a = std::bit_cast<float>(0x7fc00001u), b = std::bit_cast<float>(0xffc00002u);
  check({-0.0f, 1.25f, a}, {-0.0f, 1.25f, b}, "checker");
  const auto rejects = [](std::vector<float> x, std::vector<float> y, bool exact) {
    bool rejected = false;
    try { check(x, y, "checker negative control", exact); }
    catch (const std::runtime_error &) { rejected = true; }
    if (!rejected) throw std::runtime_error("checker accepted an incorrect result");
  };
  rejects({-0.0f}, {0.0f}, false);
  rejects({1.0f}, {std::bit_cast<float>(0x3f800001u)}, false);
  rejects({std::numeric_limits<float>::quiet_NaN()}, {1.0f}, false);
  rejects({}, {0.0f}, false);
  rejects({a}, {b}, true);
  std::cout << "CPU schedule benchmark checker self-test passed\n";

  HostRandom rng(11);
  auto odd = matrix("odd", rng, {9, 21}, {21, 13});
  auto batched = matrix("batched", rng, {2, 3, 4}, {2, 4, 5});
  auto suffix = reduction("suffix", rng, {17, 33}, ReduceKind::Sum, {1});
  auto middle = reduction("middle", rng, {3, 5, 7, 2}, ReduceKind::Mean, {1, 2}, true);
  auto apart = reduction("apart", rng, {5, 6, 7}, ReduceKind::Max, {0, 2});
  auto empty = reduction("empty", rng, {0, 3}, ReduceKind::Sum, {1});
  auto zero_k = matrix("zero-k", rng, {3, 0}, {0, 4});
  NumericCase squares{"squares", {host_random(rng, {17, 33})},
                      [](const Tensors &t) { return sum(t[0] * t[0], {1}); },
                      [](const Hosts &h) {
                        return host_reduce(host_binary('*', h[0], h[0]), ReduceKind::Sum, {1}, false);
                      }};
  const auto expect = [](const NumericCase &c, genType backend, const std::string &schedule,
                         size_t blocked, const std::string &reason) {
    auto v = variant(c, backend, schedule, true, c.ref(c.inputs));
    const auto &stage = v.g.plan.stages.front();
    if (v.blocked != blocked || stage.reason.find(reason) == std::string::npos)
      throw std::runtime_error("schedule self-test: " + c.name + "/" + backend_name(backend) + "/" +
                               schedule + " selected " + stage_schedules(v.g.plan) + " (" + stage.reason + ")");
  };
  expect(odd, genType::C, "scalar", 0, "baseline scalar");
  expect(odd, genType::C, "block4", inject == "schedule" ? 0 : 1, "forced strict 4-output block");
  expect(odd, genType::LLVM, "block8", 1, "forced strict 8-output block");
  expect(suffix, genType::LLVM, "block4", 1, "forced strict 4-output block");
  expect(middle, genType::C, "block8", 1, "forced strict 8-output block");
  expect(middle, genType::LLVM, "block8", 1, "forced strict 8-output block");
  expect(batched, genType::C, "block4", 0, "block4 not legal: batched or vector matmul");
  expect(apart, genType::LLVM, "block8", 0, "block8 not legal: nonadjacent reduction axes");
  expect(empty, genType::C, "block4", 0, "block4 not legal: empty output");
  expect(zero_k, genType::LLVM, "block4", 0, "block4 not legal: zero K");
  expect(squares, genType::C, "block8", 0, "block8 not legal: fused prologue");
  Options custom;
  custom.matmul = matmul_shape("9x21x13");
  auto cases = workloads(custom);
  if (cases.size() != 1 || cases[0].numeric.name != "matmul-9x21x13" ||
      cases[0].numeric.inputs[0].shape != std::vector<int>{9, 21} ||
      cases[0].numeric.inputs[1].shape != std::vector<int>{21, 13})
    throw std::runtime_error("custom matmul shape differs from MxKxN");
  for (auto backend : {genType::C, genType::LLVM}) {
    expect(cases[0].numeric, backend, "scalar", 0, "baseline scalar");
    expect(cases[0].numeric, backend, "block4", 1, "forced strict 4-output block");
    expect(cases[0].numeric, backend, "block8", 1, "forced strict 8-output block");
  }
  std::cout << "CPU schedule benchmark schedule self-test passed\n";
}

void plan_json(std::ostream &out, const Variant &v, const std::string &source) {
  const auto &g = v.g;
  out << json_string(v.schedule) << ":{\"source_file\":" << json_string(source)
      << ",\"stage_count\":" << g.plan.stages.size() << ",\"logical_scratch_bytes\":" << scratch_bytes(g)
      << ",\"blocked_stages\":" << v.blocked << ",\"stage_schedules\":" << json_string(stage_schedules(g.plan))
      << ",\"bindings\":[";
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
          << ",\"input_shape\":" << shape_text(m->src[0]->shape)
          << ",\"axes\":" << shape_text(m->reduction.axes);
    out << ",\"schedule\":" << json_string(schedule_name(s.schedule.kind))
        << ",\"output_block\":" << s.schedule.output_block << ",\"reads\":" << index_text(s.read_buffers)
        << ",\"nonempty\":" << (nonempty(s) ? "true" : "false")
        << ",\"reason\":" << json_string(s.reason) << '}';
  }
  out << "]}";
}
std::string source_file(const Workload &c, genType backend, const std::string &schedule) {
  return c.numeric.name + "." + backend_name(backend) + "." + schedule +
         (backend == genType::C ? ".c" : ".ll");
}

struct Timing {
  double compile_ms = 0, first_ms = 0;
  std::vector<double> calls;
};
// One case and backend: compile every schedule, check one first call each,
// then rotate warmups and samples so sample i runs schedule (i+p)%S at position p.
void measure(const Workload &c, genType backend, const std::vector<Variant> &variants,
             const HostTensor &expected, double reference_ms, const Options &o,
             std::ostream &summary, std::ostream *raw) {
  const size_t count = variants.size();
  const std::string tag = c.numeric.name + "/" + backend_name(backend) + "/";
  std::vector<JitKernel> kernels;
  std::vector<Timing> timing(count);
  for (size_t k = 0; k < count; ++k) {
    auto start = Clock::now();
    kernels.push_back(JitKernel::compile(variants[k].g, jit(o, backend)));
    timing[k].compile_ms = elapsed(start);
  }
  std::vector<float> output(expected.values.size()), scalar;
  const bool exact = selects(variants.front().g.plan);
  // Poisoned before every batch so no schedule can pass on another's output.
  auto batch = [&](size_t k, size_t calls, const char *phase) {
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    auto start = Clock::now();
    for (size_t i = 0; i < calls; ++i) kernels[k].run_into(output);
    double ms = elapsed(start);
    const std::string name = tag + variants[k].schedule + "/" + phase;
    check(output, expected.values, name);
    if (exact && k) check(output, scalar, name + " against scalar", true);
    return ms;
  };
  for (size_t k = 0; k < count; ++k) {
    timing[k].first_ms = batch(k, 1, "first");
    if (!k) scalar = output;
  }
  std::vector<double> probe;
  for (int i = 0; i < 3; ++i) probe.push_back(batch(0, 1, "calibration"));
  const double scalar_ms = *std::min_element(probe.begin(), probe.end());
  const size_t calls = std::clamp<size_t>(
      static_cast<size_t>(std::ceil(o.batch_ms / std::max(scalar_ms, 1e-6))), 1, max_batch);
  for (size_t i = 0; i < size_t(o.warmups); ++i)
    for (size_t p = 0; p < count; ++p) batch((i + p) % count, calls, "warmup");
  for (size_t i = 0; i < size_t(o.samples); ++i)
    for (size_t p = 0; p < count; ++p) {
      const size_t k = (i + p) % count;
      const double ms = batch(k, calls, "sample");
      timing[k].calls.push_back(ms / calls);
      if (raw)
        *raw << c.numeric.name << ',' << backend_name(backend) << ',' << variants[k].schedule << ','
             << i << ',' << calls << ',' << ms << ',' << ms / calls << ',' << p << '\n';
    }
  for (size_t k = 0; k < count; ++k) {
    const auto &v = variants[k];
    const auto &t = timing[k];
    std::ostringstream row;
    row << std::fixed << std::setprecision(9)
        << c.numeric.name << ',' << c.kind << ',' << c.size << ',' << backend_name(backend) << ','
        << v.schedule << ',' << c.seed << ',' << csv_string(input_shapes(c.numeric)) << ','
        << csv_string(shape_text(expected.shape)) << ',' << o.warmups << ',' << o.samples << ','
        << calls << ',' << expected.values.size() << ',' << v.g.plan.stages.size() << ','
        << scratch_bytes(v.g) << ',' << v.g.source.size() << ',' << reference_ms << ',' << v.codegen_ms << ','
        << t.compile_ms << ',' << t.first_ms << ',' << median(t.calls) << ','
        << *std::min_element(t.calls.begin(), t.calls.end()) << ','
        << *std::max_element(t.calls.begin(), t.calls.end()) << ",passed,"
        << csv_string(stage_schedules(v.g.plan)) << ',' << v.blocked << '\n';
    summary << row.str();
    if (&summary != &std::cout) std::cout << row.str();
  }
}

std::string host_compiler() {
#if defined(__clang__)
  return "clang " __clang_version__;
#elif defined(__GNUC__)
  return "gcc " __VERSION__;
#elif defined(_MSC_VER)
  return "msvc " + std::to_string(_MSC_FULL_VER);
#else
  return "unknown";
#endif
}
} // namespace

int main(int argc, char **argv) {
  // Schedules are compared, and were calibrated, one call per thread.
  set_cpu_threads(1);
  if (argc > 1 && std::string_view(argv[1]) == "--self-test") {
    const std::string_view inject =
        argc == 4 && std::string_view(argv[2]) == "--inject-failure" ? argv[3] : "";
    if (argc != 2 && inject != "checker" && inject != "schedule") {
      std::cerr << "cpu_schedule_bench: --self-test accepts only --inject-failure checker|schedule (see --help)\n";
      return 2;
    }
    try {
      self_test(inject);
      return 0;
    } catch (const std::exception &e) {
      std::cerr << "cpu_schedule_bench: self-test failed: " << e.what() << '\n';
      return 1;
    }
  }
  Options o;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      if (option == "--help") {
        std::cout << "usage: cpu_schedule_bench [--backend c|llvm|both] [--cc FILE] [--clang FILE]\n"
                     "                          [--warmups N] [--samples N] [--seed N] [--batch-ms N]\n"
                     "                          [--suite representative|smoke] [--case NAME] [--verify-corpus]\n"
                     "                          [--matmul MxKxN]\n"
                     "                          [--work-root DIR] [--output-dir NEW_DIR]\n"
                     "       cpu_schedule_bench --self-test [--inject-failure checker|schedule]\n"
                     "Compares scalar, block4 and block8 schedules through generate_c / generate_llvm and the\n"
                     "native JitKernel. block4/block8 force every legal stage (2D matmul or adjacent-axis REDUCE\n"
                     "of a stored operand, nonempty, positive K/R) to CpuOutputBlock 4/8; other stages stay\n"
                     "scalar with a reason.\n"
                     "--matmul replaces the measured workloads with [M,K] * [K,N], using all three schedules.\n"
                     "Dimensions must be positive. It cannot be combined with --case. --suite still selects\n"
                     "the untimed special-value checks. These forced policies ignore automatic thresholds.\n"
                     "Finite by default: representative suite, both backends, seed 20261018, 3 warmups,\n"
                     "15 samples, schedules rotated in paired order. Each sample times a batch of public\n"
                     "run_into calls sized from the scalar schedule (about N ms, at most 4096 calls); results are\n"
                     "checked after every batch. This is public whole-call latency, not kernel-only time.\n"
                     "Special-value cases are compiled and checked untimed; --verify-corpus adds the shared\n"
                     "corpus with both optimize settings. --cc/--clang default to JitKernel discovery.\n"
                     "Bounds: warmups 0..100, samples 1..1000, batch-ms 1..1000, seed 0..4294967295.\n"
                     "Artifacts: config.json, generated sources, summary.csv, samples.csv, special.csv,\n"
                     "optional corpus.csv. --inject-failure makes one self-test expectation wrong.\n";
        return 0;
      }
      if (option == "--verify-corpus") { o.corpus = true; continue; }
      if (option != "--backend" && option != "--cc" && option != "--clang" && option != "--warmups" &&
          option != "--samples" && option != "--seed" && option != "--batch-ms" && option != "--suite" &&
          option != "--case" && option != "--matmul" && option != "--work-root" && option != "--output-dir")
        throw std::invalid_argument("unknown option: " + std::string(option));
      if (++i == argc) throw std::invalid_argument("missing value for " + std::string(option));
      const std::string value = argv[i];
      if (option == "--backend") {
        if (value == "c") o.backends = {genType::C};
        else if (value == "llvm") o.backends = {genType::LLVM};
        else if (value != "both") throw std::invalid_argument("invalid backend: " + value);
      } else if (option == "--cc") o.cc = value;
      else if (option == "--clang") o.clang = value;
      else if (option == "--warmups") o.warmups = static_cast<int>(number(value, 0, 100));
      else if (option == "--samples") o.samples = static_cast<int>(number(value, 1, 1000));
      else if (option == "--seed") o.seed = number(value, 0, std::numeric_limits<uint32_t>::max());
      else if (option == "--batch-ms") o.batch_ms = static_cast<int>(number(value, 1, 1000));
      else if (option == "--suite") {
        if (value != "representative" && value != "smoke")
          throw std::invalid_argument("invalid suite: " + value);
        o.smoke = value == "smoke";
      } else if (option == "--case") o.selected = value;
      else if (option == "--matmul") o.matmul = matmul_shape(value);
      else if (option == "--work-root") o.work_root = value;
      else o.directory = value;
    }
    if (o.matmul && !o.selected.empty())
      throw std::invalid_argument("--matmul cannot be combined with --case");
  } catch (const std::invalid_argument &e) {
    std::cerr << "cpu_schedule_bench: " << e.what() << " (see --help)\n";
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
    const char *header = "case,kind,size_class,backend,schedule,seed,input_shapes,output_shape,warmups,samples,batch_calls,output_elements,stage_count,logical_scratch_bytes,source_bytes,reference_ms,codegen_ms,compile_wall_ms,first_call_ms,call_ms,min_call_ms,max_call_ms,correctness,stage_schedules,blocked_stages\n";
    const char *checks = "case,backend,schedule,optimize,output_elements,blocked_stages,checked_runs,exact_scalar_bits,correctness\n";
    std::ofstream summary, raw, config, special, corpus;
    std::string backends;
    for (auto b : o.backends) backends += (backends.empty() ? "\"" : ",\"") + backend_name(b) + "\"";
    if (!o.directory.empty()) {
      std::filesystem::create_directories(o.directory);
      summary = file(o.directory / "summary.csv");
      raw = file(o.directory / "samples.csv");
      config = file(o.directory / "config.json");
      special = file(o.directory / "special.csv");
      summary << header;
      raw << "case,backend,schedule,sample,batch_calls,batch_ms,call_ms,order\n";
      special << checks;
      if (o.corpus) {
        corpus = file(o.directory / "corpus.csv");
        corpus << checks;
      }
      config << "{\"schema_version\":1,\"benchmark\":\"cpu_schedule\",\"schedules\":[\"scalar\",\"block4\",\"block8\"],"
                "\"backends\":[" << backends << "],\"schedule_policies\":{"
                "\"scalar\":\"generate() with ScheduleMode::Baseline; production scalar source\","
                "\"block4\":\"same plan with every legal stage forced to CpuOutputBlock output_block 4, rendered by "
                "generate_c/generate_llvm; illegal stages keep scalar with a recorded reason\","
                "\"block8\":\"as block4 with output_block 8\"},"
                "\"compilers\":{\"c\":" << json_string(o.cc.string()) << ",\"llvm\":" << json_string(o.clang.string())
             << "},\"compiler_note\":\"empty means JitKernel discovery (configured INTELLECT_JIT_CC/CLANG, then PATH)\","
                "\"host_compiler\":" << json_string(host_compiler()) << ",\"affinity\":\"not pinned\","
                "\"pairing\":\"per case and backend: compile each schedule, one checked first call each, then "
                "warmups and samples rotate so sample i runs schedule (i+p)%S at position p\","
                "\"reference\":\"shared HostTensor reference (host_matmul/host_reduce)\","
                "\"comparison\":\"exact bits except NaN equivalence; Min/Max also exact bits against scalar\","
                "\"input_generator\":\"HostRandom LCG; float(int(next()%2001)-1000)/7\","
                "\"summary_statistic\":\"median per-call time over samples; even counts average middle pair\","
                "\"timing_scope\":\"public JitKernel::run_into whole-call latency averaged over a batch: input "
                "validation, per-call scratch allocation and the native call; not kernel-only\","
                "\"optimize\":true,\"dtype\":\"float32\",\"seed\":" << o.seed << ",\"warmups\":" << o.warmups
             << ",\"samples\":" << o.samples << ",\"batch_ms\":" << o.batch_ms << ",\"max_batch_calls\":" << max_batch
             << ",\"suite\":\"" << (o.smoke ? "smoke" : "representative") << "\",\"verify_corpus\":"
             << (o.corpus ? "true" : "false") << ",\"cases\":[";
    }
    std::cout << header;
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto &c = cases[i];
      auto start = Clock::now();
      auto expected = c.numeric.ref(c.numeric.inputs);
      const double reference_ms = elapsed(start);
      std::vector<std::vector<Variant>> variants;
      for (auto backend : o.backends) {
        variants.emplace_back();
        for (const auto &s : schedules) variants.back().push_back(variant(c.numeric, backend, s, true, expected));
      }
      if (config.is_open()) {
        config << (i ? "," : "") << "{\"name\":" << json_string(c.numeric.name) << ",\"kind\":"
               << json_string(c.kind) << ",\"size_class\":" << json_string(c.size) << ",\"seed\":" << c.seed
               << ",\"expression\":" << json_string(c.expression) << ",\"inputs\":[";
        for (size_t j = 0; j < c.numeric.inputs.size(); ++j)
          config << (j ? "," : "") << shape_text(c.numeric.inputs[j].shape);
        config << "],\"output\":" << shape_text(expected.shape) << ",\"plans\":{";
        for (size_t b = 0; b < o.backends.size(); ++b) {
          config << (b ? "," : "") << json_string(backend_name(o.backends[b])) << ":{";
          for (size_t s = 0; s < schedules.size(); ++s) {
            const auto name = source_file(c, o.backends[b], schedules[s]);
            config << (s ? "," : "");
            plan_json(config, variants[b][s], name);
            auto source = file(o.directory / name);
            source << variants[b][s].g.source;
          }
          config << '}';
        }
        config << "}}";
      }
      for (size_t b = 0; b < o.backends.size(); ++b)
        measure(c, o.backends[b], variants[b], expected, reference_ms, o,
                summary.is_open() ? summary : std::cout, raw.is_open() ? &raw : nullptr);
    }
    std::vector<size_t> blocked(schedules.size()), corpus_blocked(schedules.size());
    const size_t specials = verify(special_cases(o.smoke), o, false, special.is_open() ? &special : nullptr, blocked);
    size_t verified = 0;
    if (o.corpus) verified = verify(numeric_cases(), o, true, corpus.is_open() ? &corpus : nullptr, corpus_blocked);
    for (size_t s = 1; s < schedules.size(); ++s)
      if (!blocked[s] || (o.corpus && !corpus_blocked[s]))
        throw std::runtime_error("special or corpus checks never ran a " + schedules[s] + " stage");
    if (config.is_open())
      config << "],\"special_configurations\":" << specials << ",\"corpus_configurations\":" << verified
             << ",\"status\":\"passed\"}\n";
    std::cerr << "CPU schedule benchmark: " << cases.size() << " workloads, " << o.samples
              << " checked samples per backend and schedule; " << specials << " special and " << verified
              << " corpus configurations, two checked runs each\n";
  } catch (const std::exception &e) {
    std::cerr << "cpu_schedule_bench: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
