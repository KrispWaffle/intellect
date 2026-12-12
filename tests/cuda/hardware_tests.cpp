#include "support/check.hpp"
#include "support/slow_nvrtc_kernel.hpp"
#include "support/equal_bits.hpp"
#include "support/numeric_cases.hpp"
#include "support/cuda_division_cases.hpp"
#include "backends/cuda/jit.hpp"
#include "runtime/execution.hpp"
#include "support/schedule_cases.hpp"
#include "support/strict_sums.hpp"
#include "support/cuda_contexts.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "compiler/kernel_internal.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>

static const GenerateOptions scalar_cuda = [] {
  GenerateOptions o{genType::CUDA};
  o.schedule = ScheduleMode::Baseline;
  return o;
}();
static std::filesystem::path nvrtc_cache;
static CudaJitOptions shared_options(bool reuse) {
  static const CudaContext context = CudaContext::create();
  CudaJitOptions options;
  options.reuse_device_buffers = reuse;
  options.context = context;
  options.compile_cache_directory = nvrtc_cache;
  return options;
}

class ConstantDivisionHardwareTests {
  static void exact(const std::vector<float> &actual, const std::vector<float> &expected,
                    const std::string &name) {
    check(actual.size() == expected.size(), name + " size");
    for (size_t i = 0; i < actual.size(); ++i)
      check(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]),
            name + " exact bits at " + std::to_string(i));
  }
public:
  static void run() {
    for (bool optimize : {false, true}) {
      for (const auto &divisor : CudaDivisionCases::divisors()) {
        auto reference = CudaDivisionCases::division(divisor, optimize, ScheduleMode::Baseline, true);
        check(reference.source.find("__fdiv_rn(") != std::string::npos,
              "scalar reference must execute division");
        auto expected = CudaJitKernel::compile(std::move(reference), shared_options(true)).run();
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto generated = CudaDivisionCases::division(divisor, optimize, mode);
          exact(CudaJitKernel::compile(std::move(generated), shared_options(true)).run(), expected,
                std::string(divisor.name) + (optimize ? " optimized" : " unoptimized") +
                " schedule " + std::to_string(static_cast<int>(mode)));
        }
      }
      for (int columns : {3, 10, 32, 64}) {
        auto reference = CudaDivisionCases::mean(columns, {}, optimize, false, true);
        check(reference.source.find("__fdiv_rn(") != std::string::npos,
              "scalar mean reference must divide by runtime count");
        auto expected = CudaJitKernel::compile(std::move(reference), shared_options(true)).run();
        for (const auto &schedule : CudaDivisionCases::schedules()) {
          auto generated = CudaDivisionCases::mean(columns, schedule, optimize);
          exact(CudaJitKernel::compile(std::move(generated), shared_options(true)).run(), expected,
                "mean " + std::to_string(columns) + " " + schedule_text(schedule));
        }
        auto fused_reference = CudaDivisionCases::mean(columns, {}, optimize, true, true);
        auto fused_expected = CudaJitKernel::compile(std::move(fused_reference), shared_options(true)).run();
        for (const auto &schedule : {StageSchedule{}, tree_reduction_schedule(64)}) {
          auto fused = CudaDivisionCases::mean(columns, schedule, optimize, true);
          exact(CudaJitKernel::compile(std::move(fused), shared_options(true)).run(), fused_expected,
                "fused mean " + std::to_string(columns) + " " + schedule_text(schedule));
        }
      }
    }
  }
};

// #245: ptxas folds add.rn.f32 and sub.rn.f32 of two constants and rounds an
// exact tie of an effective subtraction toward zero. NVRTC turns each operand
// below into a constant even though the graph does not.
class ConstantTieHardwareTests {
  static float f(uint32_t bits) { return std::bit_cast<float>(bits); }
  static void same(const std::shared_ptr<Tensor> &expr, bool optimize, const std::string &name,
                   const std::vector<float> &expected = {},
                   std::optional<ScheduleKind> kind = std::nullopt) {
    CompileOptions c;
    c.backend = Backend::C;
    c.graph.emplace();
    c.graph->optimize = optimize;
    const auto reference = Kernel::compile(expr, c).run();
    if (!expected.empty())
      equal_bits(reference, expected, name + " C reference");
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions o{genType::CUDA};
      o.optimize = optimize;
      o.schedule = mode;
      auto generated = generate(expr, o);
      if (kind && mode == ScheduleMode::Default)
        check(std::any_of(generated.launches.begin(), generated.launches.end(),
                          [&](const auto &l) { return l.schedule.kind == *kind; }),
              name + " runs its expected schedule");
      const std::string label = name + (optimize ? " optimized" : " unoptimized") +
                                (mode == ScheduleMode::Baseline ? " baseline" : " default");
      const auto actual = CudaJitKernel::compile(std::move(generated), shared_options(true)).run();
      if (!expected.empty())
        equal_bits(actual, expected, label + " IEEE bits");
      equal_bits(actual, reference, label + " against C");
    }
  }
public:
  static void run() {
    const float a = f(0x3fd6e74au), b = f(0xbf0f3c25u), tie = f(0x3f8f4938u);
    const float a2 = f(0x3eaaaaabu), b2 = f(0x3f7fffffu), tie2 = f(0xbf2aaaaau);
    const auto A = [&] { return tensor(a); };
    const auto B = [&] { return tensor(b); };
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto arr = tensor({4}, {1.0f, nan, -0.0f, -2.0f});
    const std::vector<float> ties(4, tie);

    same(maximum(A(), A()) + B(), true, "maximum(a, a) + b", {tie});
    same(abs(A()) + B(), true, "abs(a) + b", {tie});
    same(where(tensor(1.0f), A(), arr) + B(), true, "where(1, a, x) + b", ties);
    same(where(arr, A(), A()) + B(), true, "where(x, a, a) + b", ties);
    same((less(arr, arr) + A()) + B(), true, "((x < x) + a) + b", ties);
    same((less(abs(arr), tensor(0.0f)) + A()) + B(), true, "((|x| < 0) + a) + b", ties);
    same(sum(concat({reshape(A(), {1}), reshape(B(), {1})}, 0)), true, "sum(concat(a, b))", {tie});
    const auto rows = tensor({2, 32}, std::vector<float>(64, 0.0f));
    const auto row = ScheduleKind::CudaTreeRow;
    same((rows - sum(rows, {1}, true)) + (maximum(A(), A()) + B()), true, "row stage",
         std::vector<float>(64, tie), row);
    same(scatter_add(expand(A(), {2, 2}), expand(tensor(0.0f), {1}), expand(B(), {1, 2})), true,
         "scatter_add", {tie, tie, a, a});
    same(slice(pad(tensor({1}, {1.0f}), {{1, 1}}, a), 0, 0, 1) + B(), true, "slice(pad) + b", {tie});
    same((log(tensor(1.0f)) + A()) + B(), true, "(log(1) + a) + b", {tie});
    same(maximum(tensor(a2), tensor(a2)) - tensor(b2), true, "maximum(a2, a2) - b2", {tie2});

    const float y = f(0xcb800002u);
    for (bool optimize : {false, true}) {
      same(pow(arr, less(arr, arr)) * A() + B(), optimize, "pow(x, x < x) * a + b", ties);
      same(pow(arr, abs(tensor(0.0f))) * A() + B(), optimize, "pow(x, |0|) * a + b", ties);
      same(pow(abs(tensor(-1.0f)), arr) * A() + B(), optimize, "pow(|-1|, x) * a + b", ties);
      same(pow(maximum(tensor(1.0f), tensor(1.0f)), arr) + tensor(y), optimize,
           "pow(maximum(1, 1), x) + y", std::vector<float>(4, y));
    }
    same((rows - sum(rows, {1}, true)) + (pow(rows, less(rows, rows)) * A() + B()), true,
         "row stage pow", std::vector<float>(64, tie), row);

    const float neg_tie = f(0xbf8f4938u);
    const auto finite = tensor({4}, {0.0f, 1.0f, -2.0f, 3.0f});
    const auto u8 = [] { return packed({4}, StorageType::U8, {0, 1, 100, 255}); };
    const auto u4 = packed({4}, StorageType::U4, {0x10, 0xf5});
    const auto u8_rows = packed({2, 32}, StorageType::U8, std::vector<std::uint8_t>(64, 0));
    for (bool optimize : {false, true}) {
      same(minimum(tensor(-a), abs(finite)) - B(), optimize, "minimum(-a, |x|) - b",
           std::vector<float>(4, neg_tie));
      same(minimum(u8(), B()) + A(), optimize, "minimum(u8, b) + a", ties);
      same(minimum(u8(), tensor(-a)) - B(), optimize, "minimum(u8, -a) - b", std::vector<float>(4, neg_tie));
      same(maximum(tensor(a * 256.0f), u8()) + tensor(b * 256.0f), optimize, "maximum(256a, u8) + 256b",
           std::vector<float>(4, f(0x438f4938u)));
      same(maximum(tensor(a * 16.0f), u4) + tensor(b * 16.0f), optimize, "maximum(16a, u4) + 16b",
           std::vector<float>(4, f(0x418f4938u)));
    }
    same((rows - sum(rows, {1}, true)) + (minimum(tensor(-a), abs(rows)) - B()), true,
         "row stage minimum(-a, |x|)", std::vector<float>(64, neg_tie), row);
    same((u8_rows - sum(u8_rows, {1}, true)) + (minimum(u8_rows, tensor(-a)) - B()), true,
         "row stage minimum(u8, -a)", std::vector<float>(64, neg_tie), row);

    for (bool optimize : {false, true})
      same(scatter_add(expand(A(), {8192, 8}), expand(tensor(0.0f), {4}), expand(B(), {4, 8})), optimize,
           "walked scatter_add", {}, ScheduleKind::CudaWalk);

    const auto arr2 = tensor({4}, {5.0f, -3.0f, 2.0f, 4.0f});
    const auto e8m0 = packed({4}, StorageType::E8M0, {0, 1, 127, 255});
    const auto e8m0_rows = packed({2, 32}, StorageType::E8M0, std::vector<std::uint8_t>(64, 127));
    for (bool optimize : {false, true}) {
      same(where(arr, A(), where(arr, arr2, A())) + B(), optimize, "where(x, a, where(x, z, a)) + b", ties);
      same(where(arr, tensor(a2), where(arr, arr2, tensor(a2))) - tensor(b2), optimize,
           "where(x, a2, where(x, z, a2)) - b2", std::vector<float>(4, tie2));
      same(where(e8m0, A(), arr) + B(), optimize, "where(e8m0, a, x) + b", ties);
      same(where(e8m0, tensor(a2), arr) - tensor(b2), optimize, "where(e8m0, a2, x) - b2",
           std::vector<float>(4, tie2));
    }
    same(where(arr, where(arr, A(), arr2), A()) + B(), true, "where(x, where(x, a, z), a) + b", ties);
    same((rows - sum(rows, {1}, true)) + (where(rows, A(), where(rows, rows, A())) + B()), true,
         "row stage nested where", std::vector<float>(64, tie), row);
    same((rows - sum(rows, {1}, true)) + (where(e8m0_rows, A(), rows) + B()), true,
         "row stage e8m0 where", std::vector<float>(64, tie), row);

    const auto zeros_1024 = tensor({1024}, std::vector<float>(1024, 0.0f));
    const auto zeros_4096 = tensor({4096}, std::vector<float>(4096, 0.0f));
    for (bool optimize : {false, true}) {
      const auto tree_min = min((maximum(A(), A()) + B()) + zeros_1024);
      const auto tree_sum = sum(zeros_4096);
      const auto tree_epilogue = (less(tree_sum, tree_sum) + A()) + B();
      GenerateOptions check_tree{genType::CUDA};
      check_tree.optimize = optimize;
      check_tree.schedule = ScheduleMode::Default;
      for (const auto &[label, expr] :
           {std::pair{"one-output tree min", tree_min}, {"one-output tree epilogue", tree_epilogue}}) {
        const auto gen = generate(expr, check_tree);
        check(gen.source.find("unsigned long long tid = blockIdx.x;") != std::string::npos &&
                  gen.source.find("if (tid >= 1ull) return;") != std::string::npos,
              std::string(label) + " runs an unsplit one-output tree");
        same(expr, optimize, label, {tie});
      }
    }

    const auto x24 = tensor({2, 4}, {a, 0, 0, 0, a, 0, 0, 0});
    const auto yb24 = tensor({2, 4}, {b, 1, 1, 1, b, 1, 1, 1});
    const auto ones24 = tensor({2, 4}, {1, 1, 1, 1, 1, 1, 1, 1});
    const auto zeros24 = tensor({2, 4}, {0, 0, 0, 0, 0, 0, 0, 0});
    const auto x24_sub = tensor({2, 4}, {a2, 0, 0, 0, a2, 0, 0, 0});
    for (bool optimize : {false, true}) {
      const auto ca = equal(x24, A());
      const auto w_mul = where(ca, x24 + B(), x24);
      same(sum(where(ca, w_mul * ones24, w_mul), {1}), optimize, "where(x == a, x + b, x)", {tie, tie});
      const auto cxy = where(equal(x24, A()), equal(yb24, B()), tensor(0.0f));
      const auto w_both = where(cxy, x24 + yb24, x24);
      same(sum(where(cxy, w_both / ones24, w_both), {1}), optimize, "where(x == a & y == b, x + y, x)",
           {tie, tie});
      const auto ca2 = equal(x24_sub, tensor(a2));
      const auto w_sub = where(ca2, x24_sub - tensor(b2), x24_sub);
      same(sum(where(ca2, w_sub / ones24, w_sub), {1}), optimize, "where(x == a2, x - b2, x)",
           {tie2, tie2});
      const auto w_sink = where(ca, x24 + B(), zeros24);
      same(sum(where(ca, w_sink / ones24, w_sink), {1}), optimize, "where(x == a, x + b, 0) sink",
           {tie, tie});
    }

    CompileOptions c;
    c.backend = Backend::C;
    const auto uniform = [] { return stateless_uniform(tensor(3.0f), {1}, 0); };
    const float u = Kernel::compile(uniform(), c).run()[0];
    const float hi = (std::bit_cast<uint32_t>(u) & 1u) ? std::nextafter(u, 0.0f) : u;
    const double midpoint = (double(hi) + std::nextafter(hi, 0.0f)) / 2;
    const float h = static_cast<float>(double(u) - midpoint);
    check(u >= 0.25f && double(h) == double(u) - midpoint, "the uniform draw gives an exact tie");
    same(uniform() - tensor(h), true, "stateless_uniform - half ulp", {hi});

    for (bool optimize : {false, true}) {
      same(A() + B(), optimize, "a + b", {tie});
      same(tensor(a2) - tensor(b2), optimize, "a2 - b2", {tie2});
      same(where(tensor({2}, {1.0f, 0.0f}), A() + B(), tensor({2}, {5.0f, 6.0f})), optimize,
           "where(c, a + b, x)", {tie, 6.0f});
    }
    const float max = std::numeric_limits<float>::max(), inf = std::numeric_limits<float>::infinity();
    const float denorm = std::numeric_limits<float>::denorm_min();
    const struct {
      float x, y;
      bool subtract;
      const char *name;
    } edges[] = {{max, 0x1p103f, false, "FLT_MAX + 2^103"},
                 {max, f(0x72ffffffu), false, "FLT_MAX + below 2^103"},
                 {-max, 0x1p103f, true, "-FLT_MAX - 2^103"},
                 {0.0f, 0.0f, false, "+0 + +0"},
                 {-0.0f, -0.0f, false, "-0 + -0"},
                 {-0.0f, 0.0f, false, "-0 + +0"},
                 {-0.0f, 0.0f, true, "-0 - +0"},
                 {-0.0f, -0.0f, true, "-0 - -0"},
                 {f(0x00800001u), denorm, true, "subnormal difference"},
                 {denorm, denorm, false, "subnormal sum"},
                 {inf, -inf, false, "inf + -inf"},
                 {inf, inf, true, "inf - inf"},
                 {-inf, 1.0f, false, "-inf + 1"},
                 {nan, 1.0f, false, "NaN + 1"},
                 {1.0f, nan, true, "1 - NaN"}};
    for (const auto &e : edges) {
      volatile float x = e.x, y = e.y;
      const float host = e.subtract ? x - y : x + y;
      for (bool optimize : {false, true})
        same(e.subtract ? tensor(e.x) - tensor(e.y) : tensor(e.x) + tensor(e.y), optimize, e.name,
             {host});
    }
    std::cout << "CUDA constant ties: " << checks << " checks passed\n";
  }
};

class NanAndSignedZeroHardwareTests {
  static float f(uint32_t bits) { return std::bit_cast<float>(bits); }
  static void same(const std::shared_ptr<Tensor> &expr, bool optimize, const std::string &name,
                   std::optional<ScheduleKind> kind = std::nullopt) {
    CompileOptions c;
    c.backend = Backend::C;
    c.graph.emplace();
    c.graph->optimize = optimize;
    const auto reference = Kernel::compile(expr, c).run();
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions o{genType::CUDA};
      o.optimize = optimize;
      o.schedule = mode;
      auto generated = generate(expr, o);
      if (kind && mode == ScheduleMode::Default)
        check(std::any_of(generated.launches.begin(), generated.launches.end(),
                          [&](const auto &l) { return l.schedule.kind == *kind; }),
              name + " runs its expected schedule");
      const std::string label = name + (optimize ? " optimized" : " unoptimized") +
                                (mode == ScheduleMode::Baseline ? " baseline" : " default");
      const auto actual = CudaJitKernel::compile(std::move(generated), shared_options(true)).run();
      equal_bits(actual, reference, label + " against C");
    }
  }
public:
  static void run() {
    const float a = f(0x3fd6e74au);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float nqnan = f(0xffc00001u);
    const float snan = f(0x7f800001u);
    const float inf = std::numeric_limits<float>::infinity();
    const auto x = tensor({10}, {qnan, nqnan, snan, -0.0f, +0.0f, -1.0f, +1.0f, -5.0f, -inf, +inf});
    const auto x4 = tensor({4}, {qnan, nqnan, +0.0f, -0.0f});
    const auto u8 = packed({8}, StorageType::U8, {0, 1, 2, 0, 10, 255, 0, 5});
    const auto u4 = packed({8}, StorageType::U4, {0x10, 0x02, 0xfa, 0x50});
    const auto e8m0 = packed({8}, StorageType::E8M0, {255, 0, 1, 127, 128, 254, 255, 127});
    const auto e4m3 = packed({8}, StorageType::E4M3, {0x7f, 0xff, 0x00, 0x80, 0x38, 0xb8, 0x7e, 0xfe});
    const auto e2m1 = packed({8}, StorageType::E2M1, {0x80, 0x91, 0xa2, 0xf7});
    const auto finite_rows = tensor({2, 64}, std::vector<float>(128, 1.0f));
    const auto zero_rows = tensor({4, 8}, std::vector<float>(32, 0.0f));
    const auto x_rows = tensor({4, 4}, {-1.0f, -2.0f, -3.0f, -4.0f, 1.0f, 2.0f, 3.0f, 4.0f,
                                        -0.0f, +0.0f, -0.5f, 0.5f, qnan, -1.0f, 1.0f, 0.0f});
    const auto u8_4x4 = packed({4, 4}, StorageType::U8, std::vector<std::uint8_t>(16, 1));
    std::vector<float> nan_row_values(128, 2.0f);
    nan_row_values[5] = qnan;
    nan_row_values[67] = nqnan;
    const auto nan_rows = tensor({2, 64}, nan_row_values);
    const auto u8_rows = packed({2, 64}, StorageType::U8, std::vector<std::uint8_t>(128, 0));
    std::vector<float> big_values(1024, 2.0f);
    big_values[513] = qnan;
    const auto big = tensor({1024}, big_values);
    const auto row = ScheduleKind::CudaTreeRow;

    for (bool optimize : {false, true}) {
      same(minimum(tensor(-a), abs(x)), optimize, "minimum(-a, abs(x))");
      same(minimum(abs(x), tensor(-a)), optimize, "minimum(abs(x), -a)");
      same(minimum(abs(x), tensor(0.0f)), optimize, "minimum(abs(x), +0)");
      same(minimum(abs(x), tensor(-0.0f)), optimize, "minimum(abs(x), -0)");
      same(maximum(tensor(a), -abs(x)), optimize, "maximum(a, -abs(x))");
      same(less(tensor(-a), abs(x)), optimize, "less(-a, abs(x))");
      same(where(less(tensor(-a), abs(x)), tensor(2.0f), tensor(3.0f)), optimize,
           "where(less(-a, abs(x)), 2, 3)");
      same(min(pad(abs(x4), {{1, 0}}, -a)), optimize, "min(pad(abs(x), -a))");
      same(min(pad(abs(x4), {{0, 1}}, 0.0f)), optimize, "min(pad(abs(x), +0))");
      same(min(minimum(tensor(-a), abs(big))), optimize, "tree min(minimum(-a, abs(big)))");
      same(minimum(tensor(-a), sqrt(x)), optimize, "minimum(-a, sqrt(x))");
      same(minimum(tensor(-a), exp(x)), optimize, "minimum(-a, exp(x))");
      same(minimum(tensor(-a), x * x), optimize, "minimum(-a, x * x)");
      same(minimum(tensor(-a), e8m0), optimize, "minimum(-a, e8m0)");
      same(minimum(tensor(-1000.0f), e4m3), optimize, "minimum(-1000, e4m3)");
      same(maximum(e2m1, tensor(-0.0f)), optimize, "maximum(e2m1, -0)");
      same(minimum(e2m1, tensor(0.0f)), optimize, "minimum(e2m1, +0)");
      same(maximum(u8, tensor(-0.0f)), optimize, "maximum(u8, -0)");
      same(maximum(u4, tensor(-0.0f)), optimize, "maximum(u4, -0)");
      same(where(u8_rows, u8_rows - sum(u8_rows, {1}, true), maximum(u8_rows, tensor(-0.0f))),
           optimize, "row where(u8, u8 - sum, maximum(u8, -0))", row);
      same(maximum(less(x, tensor(0.0f)), tensor(-0.0f)), optimize, "maximum(less(x, 0), -0)");
      same(where(less(x, tensor(0.0f)), tensor(1.0f), tensor(-0.0f)), optimize, "where(less(x, 0), 1, -0)");
      same(where(less(x, tensor(0.0f)), tensor(-0.0f), tensor(1.0f)), optimize, "where(less(x, 0), -0, 1)");
      same(where(less(x, tensor(0.0f)), x, tensor(0.0f)), optimize, "where(less(x, +0), x, +0)");
      const auto doubled = minimum(x, tensor(1.0f)) * tensor(2.0f);
      const auto halved = minimum(x, tensor(1.0f)) / tensor(2.0f);
      same(where(less(doubled, tensor(0.0f)), doubled, tensor(0.0f)), optimize,
           "where after minimum * 2");
      same(tensor(1.0f) / where(less(halved, tensor(0.0f)), halved, tensor(0.0f)), optimize,
           "reciprocal of where after minimum / 2");
      same(where(less(x, tensor(-0.0f)), x, tensor(0.0f)), optimize, "where(less(x, -0), x, +0)");
      same(where(less(x, tensor(0.0f)), tensor(0.0f), x), optimize, "where(less(x, +0), +0, x)");
      same(where(less(tensor(0.0f), x), x, tensor(-0.0f)), optimize, "where(less(+0, x), x, -0)");
      same(where(equal(equal(less(x, tensor(0.0f)), tensor(0.0f)), tensor(0.0f)), x, tensor(0.0f)),
           optimize, "where(!!less(x, +0), x, +0)");
      auto deep_lt = less(x, tensor(0.0f));
      for (int i = 0; i < 8; ++i)
        deep_lt = equal(deep_lt, tensor(0.0f));
      same(where(deep_lt, x, tensor(0.0f)), optimize, "where(equal^8(less(x, +0), +0), x, +0)");
      same(where(where(tensor(1.0f), less(x, tensor(0.0f)), tensor(0.0f)), x, tensor(0.0f)),
           optimize, "where(where(1, less(x, +0), +0), x, +0)");
      same(where(where(x, less(x, tensor(0.0f)), less(x, tensor(0.0f))), x, tensor(0.0f)),
           optimize, "where(where(x, less(x, +0), less(x, +0)), x, +0)");
      same(where(minimum(less(x, tensor(0.0f)), tensor(2.0f)), x, tensor(0.0f)), optimize,
           "where(minimum(less(x, +0), 2), x, +0)");
      same(where(maximum(tensor(-3.0f), less(x, tensor(0.0f))), x, tensor(0.0f)), optimize,
           "where(maximum(-3, less(x, +0)), x, +0)");
      same(where(maximum(tensor(-1.0f), less(tensor(-0.0f), x)), x, tensor(-0.0f)), optimize,
           "where(maximum(-1, less(-0, x)), x, -0)");
      same(where(less(tensor(2.5f), where(less(x, tensor(0.0f)), tensor(3.0f), tensor(2.0f))), x,
                 tensor(0.0f)),
           optimize, "where(less(2.5, where(less(x, +0), 3, 2)), x, +0)");
      same(where(pow(less(x, tensor(0.0f)), tensor(2.0f)), x, tensor(0.0f)), optimize,
           "where(pow(less(x, +0), 2), x, +0)");
      same(where(minimum(less(e4m3, tensor(0.0f)), tensor(2.0f)), e4m3, tensor(0.0f)), optimize,
           "where(minimum(less(e4m3, +0), 2), e4m3, +0)");
      same(where(less(x, less(x, x)), x, tensor(0.0f)), optimize,
           "where(less(x, less(x, x)), x, +0)");
      same(where(less(x, relu(x)), x, tensor(0.0f)), optimize, "where(less(x, relu(x)), x, +0)");
      same(where(less(x, where(x, tensor(0.0f), x)), x, tensor(0.0f)), optimize,
           "where(less(x, where(x, +0, x)), x, +0)");
      const auto x8 = tensor({8}, {qnan, nqnan, -0.0f, +0.0f, -1.0f, +1.0f, -5.0f, 2.0f});
      same(where(less(x8, equal(u8, tensor(0.5f))), x8, tensor(0.0f)), optimize,
           "where(less(x, equal(u8, 0.5)), x, +0)");
      same(where(less(x8, less(u8, tensor(-1.0f))), x8, tensor(0.0f)), optimize,
           "where(less(x, less(u8, -1)), x, +0)");
      same(where(less(x8, minimum(tensor(0.0f), u8)), x8, tensor(0.0f)), optimize,
           "where(less(x, minimum(+0, u8)), x, +0)");
      same(where(less(x8, minimum(tensor(0.0f), u4)), x8, tensor(0.0f)), optimize,
           "where(less(x, minimum(+0, u4)), x, +0)");
      same(where(less(x8, where(u8, tensor(0.0f), u8)), x8, tensor(0.0f)), optimize,
           "where(less(x, where(u8, +0, u8)), x, +0)");
      same(where(less(minimum(u8, tensor(-0.0f)), x8), x8, tensor(-0.0f)), optimize,
           "where(less(minimum(u8, -0), x), x, -0)");
      same(where(less(x8, minimum(u8, tensor(-0.0f))), x8, tensor(0.0f)), optimize,
           "where(less(x, minimum(u8, -0)), x, +0)");
      same(where(equal(u8, tensor(1.0f)), -u8, tensor(-0.0f)), optimize,
           "where(equal(u8, 1), -u8, -0)");
      same(where(equal(u4, tensor(1.0f)), -u4, tensor(-0.0f)), optimize,
           "where(equal(u4, 1), -u4, -0)");
      same(where(equal(u8, tensor(2.0f)), u8 * tensor(-0.5f), tensor(-0.0f)), optimize,
           "where(equal(u8, 2), u8 * -0.5, -0)");
      same(where(equal(u8, tensor(2.0f)), u8 / tensor(-2.0f), tensor(-0.0f)), optimize,
           "where(equal(u8, 2), u8 / -2, -0)");
      same(where(less(tensor(0.5f), equal(u8, tensor(1.0f))), -u8, tensor(-0.0f)), optimize,
           "where(less(0.5, equal(u8, 1)), -u8, -0)");
      const auto scatter_ids = tensor({8}, {0, 2, 4, 6, 8, 10, 12, 14});
      same(scatter(expand(tensor(-0.0f), {64, 64}), scatter_ids, expand(tensor(-1.0f), {8, 64})),
           optimize, "scatter(-0, ids, -1)", ScheduleKind::CudaScatter);
      same(scatter(expand(tensor(-1.0f), {64, 64}), scatter_ids, expand(tensor(-0.0f), {8, 64})),
           optimize, "scatter(-1, ids, -0)", ScheduleKind::CudaScatter);
      same(where(less(e2m1, tensor(0.0f)), e2m1, tensor(0.0f)), optimize, "where(less(e2m1, +0), e2m1, +0)");
      const auto neg_abs = tensor(-1.0f) * abs(x);
      same(where(less(neg_abs, tensor(0.0f)), neg_abs, tensor(0.0f)), optimize,
           "where(less(-abs(x), +0), -abs(x), +0)");
      same(where(tensor(1.0f) * tensor(-1.0f), -less(x, tensor(0.0f)), tensor(0.0f) * tensor(-1.0f)),
           optimize, "where(1 * -1, -less(x, +0), 0 * -1)");
      same(where(tensor(1.0f) * tensor(-1.0f), -equal(x, tensor(0.0f)), tensor(0.0f) * tensor(-1.0f)),
           optimize, "where(1 * -1, -equal(x, +0), 0 * -1)");
      same(where(tensor(2.0f) * tensor(-0.5f),
                 where(x, tensor(2.0f), tensor(0.0f)) * tensor(-0.5f),
                 tensor(0.0f) * tensor(-0.5f)),
           optimize, "where(2 * -0.5, where(x, 2, 0) * -0.5, 0 * -0.5)");
      same(where(tensor(1e30f) * tensor(-1e-30f),
                 where(x, tensor(1e30f), tensor(1e-30f)) * tensor(-1e-30f),
                 tensor(1e-30f) * tensor(-1e-30f)),
           optimize, "where(1e30 * -1e-30, where(x, 1e30, 1e-30) * -1e-30, 1e-30 * -1e-30)");
      same(max(tensor(1.0f) / where(where(x_rows, less(x_rows, tensor(0.0f)),
                                          less(x_rows, tensor(0.0f))),
                                    x_rows, tensor(0.0f)),
               {1}),
           optimize, "max(1 / where(where(x, less(x, 0), less(x, 0)), x, +0))");
      same(where(equal(x, tensor(0.0f)), tensor(1.0f), tensor(-0.0f)), optimize, "where(equal(x, 0), 1, -0)");
      same(where(x, tensor(1.0f), tensor(-0.0f)), optimize, "where(x, 1, -0)");
      same(where(x, tensor(-1.0f), tensor(-0.0f)), optimize, "where(x, -1, -0)");
      same(where(x, tensor(-0.0f), tensor(-1.0f)), optimize, "where(x, -0, -1)");
      same(where(less(x, tensor(0.0f)), tensor(1.0f), tensor(0.0f) * tensor(-1.0f)), optimize,
           "where(less(x, 0), 1, 0 * -1)");
      same(max(where(zero_rows, tensor(1.0f), tensor(1.0f) * tensor(-0.0f)), {1}), optimize,
           "max(where(mask, 1, 1 * -0))");
      const auto k1 = maximum(tensor(1.0f), tensor(1.0f));
      same(max(tensor(1.0f) / where(less(x_rows, tensor(0.0f)), k1 * tensor(-0.0f), k1), {1}),
           optimize, "max(1 / where(x < 0, k1 * -0, k1))");
      const auto eq_u8 = equal(u8_4x4, u8_4x4);
      same(min(where(less(x_rows, tensor(0.0f)), eq_u8 * tensor(-0.0f), eq_u8) * tensor(1.0f), {1}),
           optimize, "min(where(x < 0, eq(u8) * -0, eq(u8)) * 1)");
      same(minimum(where(less(x, tensor(0.0f)), tensor(-0.0f), tensor(5.0f)), tensor(1.0f)), optimize,
           "minimum(where(less(x, 0), -0, 5), 1)");
      same(maximum(where(less(x, tensor(0.0f)), tensor(-0.0f), tensor(-5.0f)), tensor(-1.0f)), optimize,
           "maximum(where(less(x, 0), -0, -5), -1)");
      same(minimum(tensor(-a), abs(zeros({0}))), optimize, "empty minimum(-a, abs(empty))");
    }
    same((finite_rows - sum(finite_rows, {1}, true)) + minimum(tensor(-a), abs(nan_rows)), true,
         "row stage minimum(-a, abs(x))", row);
    same((finite_rows - sum(finite_rows, {1}, true)) + minimum(abs(nan_rows), tensor(0.0f)), true,
         "row stage minimum(abs(x), +0)", row);
    same((finite_rows - sum(finite_rows, {1}, true)) + less(tensor(-a), abs(nan_rows)), true,
         "row stage less(-a, abs(x))", row);
    std::vector<float> zero_sign_rows(128, 0.0f);
    for (size_t i = 0; i < zero_sign_rows.size(); i += 2)
      zero_sign_rows[i] = -0.0f;
    const auto zrows = tensor({2, 64}, zero_sign_rows);
    const auto zbase = zrows - sum(zrows, {1}, true);
    same(where(zbase, zbase, where(less(zrows, tensor(0.0f)), zrows, tensor(0.0f))), true,
         "row stage where(less(x, +0), x, +0)", row);
    same(where(zbase, zbase, where(minimum(less(zrows, tensor(0.0f)), tensor(2.0f)), zrows, tensor(0.0f))),
         true, "row stage where(minimum(less(x, +0), 2), x, +0)", row);
    same(where(zbase, zbase, where(less(zrows, less(zrows, zrows)), zrows, tensor(0.0f))), true,
         "row stage where(less(x, less(x, x)), x, +0)", row);
    same(minimum(where(equal(u8_rows, tensor(1.0f)), -u8_rows, tensor(-0.0f)), zbase + tensor(10.0f)),
         true, "row stage where(equal(u8, 1), -u8, -0)", row);
    std::cout << "CUDA NaN and signed-zero comparisons: " << checks << " checks passed\n";
  }
};

static void matches(const std::vector<float> &got, const std::vector<float> &want, float tolerance,
                    const std::string &name, double reorder = 0) {
  check(got.size() == want.size(), name + " size");
  double scale = 0;
  for (float value : want) if (std::isfinite(value)) scale = std::max(scale, std::fabs(double(value)));
  for (size_t i = 0; i < got.size(); ++i)
    check(host_matches(got[i], want[i], tolerance) ||
              (std::isfinite(got[i]) && std::isfinite(want[i]) &&
               std::fabs(double(got[i]) - want[i]) <= reorder * scale),
          name + " element " + std::to_string(i));
}
template<class F> static void fails_with(F f, const std::string &api) {
  try { f(); } catch(const std::exception &e) {
    check(std::string(e.what()).find(api)!=std::string::npos,"expected "+api+": "+e.what());
    return;
  }
  throw std::runtime_error("accepted "+api+" failure");
}
static void contexts(bool reuse) {
  CudaJitOptions options; options.reuse_device_buffers=reuse;
  auto generated=generate(tensor({3},{1,2,3})+tensor(2.0f),{genType::CUDA});
  check(current_context()==nullptr,"context test starts without a current context");
  {
    CallerContexts caller;
    {
      auto k=CudaJitKernel::compile(generated,options);
      caller.preserved("compile");
      for(int i=0;i<2;++i) {
        equal_bits(k.run(),{3,4,5},"context run");
        caller.preserved("run");
      }
      rejects([&]{k.run_into({});},"context short output");
      caller.preserved("run validation failure");
      auto moved=std::move(k);
      caller.preserved("move construction");
      auto other=CudaJitKernel::compile(generated,options);
      other=std::move(moved);
      caller.preserved("move assignment destroys destination");
      equal_bits(other.run(),{3,4,5},"context moved run");
      caller.preserved("moved run");
    }
    caller.preserved("destruction");
    {
      auto bad=generated; bad.launches[0].grid_x++;
      rejects([&]{CudaJitKernel::compile(bad,options);},"context metadata failure");
      caller.preserved("compile validation failure");
      bad=generated; bad.source="invalid CUDA source !!!";
      fails_with([&]{CudaJitKernel::compile(bad,options);},"nvrtcCompileProgram");
      caller.preserved("NVRTC compile failure");
      bad.source="extern \"C\" __global__ void unrelated() {}";
      fails_with([&]{CudaJitKernel::compile(bad,options);},"cuModuleGetFunction");
      caller.preserved("module entry failure");
    }
    {
      auto limited=generated;
      auto pos=limited.source.find("__global__ void");
      check(pos!=std::string::npos,"context launch failure fixture");
      limited.source.replace(pos,15,"__global__ __launch_bounds__(128) void");
      for(int i=0;i<2;++i) {
        fails_with([&]{CudaJitKernel::compile(limited,options);},"loaded-function limits");
        caller.preserved("loaded-function limit failure");
      }
    }
    caller.preserved("after loaded-function limit failure");
    {
      auto empty=generate(tensor({0},{})+tensor(2.0f),{genType::CUDA});
      auto k=CudaJitKernel::compile(empty,options);
      caller.preserved("empty compile");
      check(k.run().empty(),"empty context run");
      caller.preserved("empty run");
    }
    caller.preserved("empty destruction");
    {
      auto k=CudaJitKernel::compile(generated,options);
      caller.preserved("compile before cross-thread move");
      std::exception_ptr error;
      std::thread worker([k=std::move(k),&generated,&options,&error]() mutable {
        try {
          CallerContexts nested;
          {
            auto moved=std::move(k);
            equal_bits(moved.run(),{3,4,5},"cross-thread run");
            nested.preserved("cross-thread run");
            auto other=CudaJitKernel::compile(generated,options);
            other=std::move(moved);
            nested.preserved("cross-thread move assignment");
            equal_bits(other.run(),{3,4,5},"cross-thread assigned run");
            nested.preserved("cross-thread assigned run");
          }
          nested.preserved("cross-thread destruction");
        } catch(...) { error=std::current_exception(); }
      });
      worker.join();
      if(error) std::rethrow_exception(error);
      caller.preserved("origin after cross-thread move");
    }
    caller.preserved("moved-from destruction");
  }
  check(current_context()==nullptr,"caller contexts released");
  {
    std::optional<CudaJitKernel> k(CudaJitKernel::compile(generated,options));
    check(current_context()==nullptr,"compile without caller");
    CallerContexts caller;
    equal_bits(k->run(),{3,4,5},"run under later caller contexts");
    caller.preserved("run under later caller contexts");
    k.reset();
    caller.preserved("destruction under later caller contexts");
  }
  check(current_context()==nullptr,"context test leaves no current context");
}
static void api(bool reuse) {
  CudaJitOptions options; options.reuse_device_buffers=reuse;
  auto a=tensor({3},{1,2,3}); auto graph=a+tensor(2.0f);
  auto k=CudaJitKernel::compile(graph,{genType::CUDA},options);
  size_t idx=0;
  for(const auto &b:k.generated().bindings) if(b.input==a) idx=b.argument_index;
  std::vector<float> values{7,8,9};
  k.bind_input(idx,std::span<const float>(values)); equal_bits(k.run(),{9,10,11},"borrow");
  values[1]=20; equal_bits(k.run(),{9,22,11},"fresh upload");
  rejects([&]{k.run_into(values);},"alias");
  std::vector<float> overlapping{1,2,3,4};
  k.bind_input(idx,std::span<const float>(overlapping.data(),3));
  rejects([&]{k.run_into(std::span<float>(overlapping.data()+1,3));},"partial alias");
  k.bind_input(idx,std::span<const float>(values));
  rejects([&]{k.run_into(std::span<float>(values.data(),2));},"short output");
  rejects([&]{k.bind_input(idx,std::span<const float>(values.data(),2));},"short input");
  rejects([&]{k.bind_input(k.generated().bindings.size(),values);},"invalid input index");
  rejects([&]{k.bind_input(idx,tensor({1,3},{1,2,3}));},"input shape");
  rejects([&]{k.bind_input(idx,std::shared_ptr<const Tensor>{});},"null input");
  auto replacement=tensor({3},{4,5,6}); std::weak_ptr<Tensor> weak=replacement;
  k.bind_input(idx,replacement); replacement.reset(); check(!weak.expired(),"binding retained");
  equal_bits(k.run(),{6,7,8},"owned binding");
  {auto owner=weak.lock(); owner->shape={1,3}; rejects([&]{k.run();},"mutated owner"); owner->shape={3};}
  k.reset_inputs(); check(weak.expired(),"binding released"); equal_bits(k.run(),{3,4,5},"reset");
  auto moved=std::move(k); equal_bits(moved.run(),{3,4,5},"move");
  rejects([&]{k.run();},"moved run"); rejects([&]{k.generated();},"moved generated");
  rejects([&]{k.timings();},"moved timings"); rejects([&]{k.reset_inputs();},"moved reset");
  auto other=CudaJitKernel::compile(graph,{genType::CUDA},options);
  other=std::move(moved); equal_bits(other.run(),{3,4,5},"move assignment");
  auto aliased=CudaJitKernel::compile(a+tensor({3},{4,5,6}),{genType::CUDA},options);
  for(const auto &binding:aliased.generated().bindings)
    if(binding.role==BufferRole::Input) aliased.bind_input(binding.argument_index,std::span<const float>(values));
  equal_bits(aliased.run(),{14,40,18},"input-input alias");
  rejects([&]{CudaJitKernel::compile(generate(graph),options);},"native backend rejected");
  const auto &timing=other.timings();
  check(std::isfinite(timing.execution_ms) && timing.execution_ms>=0 &&
        std::isfinite(timing.upload_ms) && timing.upload_ms>=0 &&
        std::isfinite(timing.allocation_ms) && timing.allocation_ms>=0 &&
        std::isfinite(timing.download_ms) && timing.download_ms>=0 &&
        std::isfinite(timing.nvrtc_ms) && timing.nvrtc_ms>0 &&
        std::isfinite(timing.module_load_ms) && timing.module_load_ms>=0,"finite timings");
  auto staged=generate(sum(a)+mean(a),scalar_cuda);
  check(staged.launches.size()>=3,"runtime staged plan");
  staged.launches.front().read_buffers={staged.launches[1].destination_buffer};
  rejects([&]{CudaJitKernel::compile(staged,options);},"runtime forward scratch producer");
  auto generated=generate(graph,{genType::CUDA});
  { auto bad=generated; bad.source="invalid CUDA source !!!";
    rejects([&]{CudaJitKernel::compile(bad,options);},"NVRTC compile failure"); }

  for(int mutation=0;mutation<7;++mutation) {
    auto bad=generated;
    if(mutation==0) bad.bindings[0].numel++;
    if(mutation==1) bad.bindings[0].byte_size++;
    if(mutation==2) bad.launches[0].grid_x++;
    if(mutation==3) bad.launches[0].output_numel++;
    if(mutation==4) bad.launches[0].destination_buffer=0;
    if(mutation==5) bad.launches[0].read_buffers={bad.bindings.size()};
    if(mutation==6) bad.launches.clear();
    rejects([&]{CudaJitKernel::compile(bad,options);},"launch metadata "+std::to_string(mutation));
  }
  std::weak_ptr<Tensor> lifetime;
  {auto input=tensor({1},{8}); lifetime=input;
   auto retained=CudaJitKernel::compile(input+tensor(1.0f),{genType::CUDA},options);
   input.reset(); check(!lifetime.expired(),"original retained"); equal_bits(retained.run(),{9},"lifetime");}
  check(lifetime.expired(),"original released");
}
static void scheduled_case(const ScheduleCase &test, bool optimize, ScheduleMode mode, bool reuse,
                           int tile) {
  const auto &c = test.numeric;
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = mode; go.kernel_name = "test_" + c.name;
  auto generated = force_test_tiles(generate(c.build(inputs), go), tile);
  size_t tiles = 0;
  for (const auto &launch : generated.launches) tiles += tiled_schedule(launch.schedule);
  check(tiles == test.tiled_stages, c.name + " actual tile dispatch");
  if (test.fewer_stages && mode == ScheduleMode::Default) {
    auto baseline_options = go; baseline_options.schedule = ScheduleMode::Baseline;
    auto baseline = generate(c.build(inputs), baseline_options);
    check(generated.launches.size() < baseline.launches.size(), c.name + " fused launch count");
    auto scratch = [](const auto &g) {
      size_t count = 0;
      for (const auto &binding : g.bindings) count += binding.role == BufferRole::Scratch;
      return count;
    };
    check(scratch(generated) < scratch(baseline), c.name + " fused scratch count");
  }
  auto options = shared_options(reuse);
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  exercise_inputs(kernel, c, inputs, equal_bits, check);
}
static size_t strict_case(const StrictCase &test, bool optimize, bool reuse) {
  const auto &c = test.numeric;
  auto inputs = host_inputs(c);
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = optimize ? ScheduleMode::Default : ScheduleMode::Baseline;
  go.kernel_name = "strict_tile";
  auto generated = generate(c.build(inputs), go);
  scalar_reductions(generated);
  const auto tile = cuda_reduction_tile();
  size_t forced = force_test_schedule(generated, tile);
  size_t expected = test.cuda_tiles;
  for (const auto &actual : generated.plan.stages)
    if (actual.compute && actual.compute->op == Op::REDUCE) {
      auto stage = actual;
      stage.value = stage.compute;
      if (strict_schedule_legal(stage, genType::CUDA, tile) &&
          !strict_schedule_legal(actual, genType::CUDA, tile, &generated.plan)) {
        check(expected > 0, c.name + " fused reduction is in the Baseline inventory");
        --expected;
      }
    }
  check(forced == expected, c.name + " forced reductions");
  size_t dispatched = 0;
  for (const auto &launch : generated.launches) {
    const auto geometry = expected_reduction_geometry(launch.output_numel);
    dispatched += launch.schedule == cuda_tile_transforms(static_cast<int>(launch.output_numel)) &&
                  launch.block_x == geometry.block_x && launch.shared_bytes == geometry.shared_bytes &&
                  launch.grid_x == geometry.grid_x;
  }
  check(dispatched == forced, c.name + " actual reduction dispatch");
  auto options = shared_options(reuse);
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  exercise_inputs(kernel, c, inputs, equal_bits, check);
  return forced;
}
struct Planned {
  enum Layout { Scalar256, Blocks32, Tree, Tile } layout;
  int threads = 0, blocks = 1;
};
static std::vector<double> reorder_bound(const HostTensor &x, ReduceKind kind, const std::vector<int> &axes) {
  auto magnitude = x;
  for (float &v : magnitude.values) v = std::fabs(v);
  const auto total = host_reduce(magnitude, ReduceKind::Sum, axes, false);
  const double n = static_cast<double>(x.values.size()) / static_cast<double>(total.values.size());
  std::vector<double> moved;
  for (float t : total.values)
    moved.push_back(2.0 * n * 0x1p-24 * t / (kind == ReduceKind::Mean ? n : 1.0));
  return moved;
}
static void automatic_reduction_case(const NumericCase &c, bool reuse, const Planned &planned,
                                     const std::vector<double> &moved = {}, bool rebind = false) {
  auto inputs = host_inputs(c);
  auto root = c.build(inputs);
  auto expected = c.ref(c.inputs);
  auto runtime = shared_options(reuse);
  GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Baseline;
  auto baseline = CudaJitKernel::compile(root, options, runtime);
  for (const auto &launch : baseline.generated().launches)
    check(launch.schedule.kind == ScheduleKind::Scalar && launch.block_x == 256 &&
          launch.shared_bytes == 0, c.name + " Baseline scalar256 dispatch");
  auto baseline_values = baseline.run();
  equal_bits(baseline_values, expected.values, c.name + " Baseline host reference");

  options.schedule = ScheduleMode::Default;
  auto kernel = CudaJitKernel::compile(root, options, runtime);
  const auto &generated = kernel.generated();
  check(generated.plan.stages.size() == 1 && generated.launches.size() == 1,
        c.name + " Default one reduction launch including epilogue");
  const auto &stage = generated.plan.stages[0];
  const auto &launch = generated.launches[0];
  const size_t outputs = expected.values.size();
  check(stage.compute && stage.compute->op == Op::REDUCE &&
        stage.value->shape == expected.shape && launch.output_numel == outputs,
        c.name + " reduction output shape");
  const bool tree = planned.layout == Planned::Tree;
  check(stage.schedule == (tree ? tree_reduction_schedule(planned.threads, planned.blocks)
                           : planned.layout == Planned::Blocks32 ? cuda_thread_blocks()
                           : planned.layout == Planned::Tile     ? reduction_tile(stage)
                                                                 : StageSchedule{}) &&
        launch.schedule == stage.schedule, c.name + " Default plans " + schedule_text(stage.schedule));
  const bool tile = planned.layout == Planned::Tile;
  const unsigned threads = planned.layout == Planned::Blocks32 ? 32u
                           : tile                              ? unsigned(reduction_tile_outputs)
                           : tree && planned.threads != 32     ? static_cast<unsigned>(planned.threads)
                                                               : 256u;
  const size_t grid = !tree                 ? (outputs + threads - 1) / threads
                      : planned.threads == 32 ? (outputs + 7) / 8
                                              : outputs * static_cast<size_t>(planned.blocks);
  check(launch.block_x == threads && (launch.shared_bytes != 0) == tile && launch.grid_x == grid,
        c.name + " Default actual dispatch");
  auto first = kernel.run();
  if (!tree) {
    equal_bits(first, baseline_values, c.name + " Default versus Baseline");
    equal_bits(first, expected.values, c.name + " Default host reference");
    if (rebind) {
      exercise_inputs(baseline, c, inputs, equal_bits, check);
      exercise_inputs(kernel, c, inputs, equal_bits, check);
    } else {
      equal_bits(kernel.run(), first, c.name + " Default repeat");
    }
    return;
  }
  equal_bits(kernel.run(), first, c.name + " Default repeat");
  if (!moved.empty()) {
    check(moved.size() == outputs && first.size() == outputs, c.name + " reordering bound per output");
    for (size_t i = 0; i < outputs; ++i) {
      const double want = baseline_values[i];
      const bool ok = moved[i] == 0 || !std::isfinite(want)
                          ? (std::isnan(first[i]) && std::isnan(want)) ||
                                std::bit_cast<uint32_t>(first[i]) == std::bit_cast<uint32_t>(baseline_values[i])
                          : std::fabs(first[i] - want) <= moved[i] + 4 * 0x1p-24 * std::fabs(want);
      check(ok, c.name + " Default within its reordering bound of Baseline at " + std::to_string(i));
    }
  }
  auto strict = CudaJitKernel::compile(strict_sums(generated), runtime);
  equal_bits(strict.run(), baseline_values, c.name + " strict sums versus Baseline");
  if (rebind) {
    exercise_inputs(baseline, c, inputs, equal_bits, check);
    exercise_inputs(strict, c, inputs, equal_bits, check);
  }
}
static size_t automatic_reductions(bool reuse) {
  HostRandom rng(20261029);
  struct ReductionCase {
    const char *name;
    std::vector<int> shape;
    ReduceKind kind;
    std::vector<int> axes;
    bool keepdims;
    Planned planned;
  };
  using K = ReduceKind;
  using P = Planned;
  const ReductionCase cases[] = {
    {"odd row sum keepdims", {257, 513}, K::Sum, {1}, true, {P::Tree, 64}},
    {"odd row mean", {257, 513}, K::Mean, {1}, false, {P::Tree, 64}},
    {"square row sum", {1024, 1024}, K::Sum, {1}, false, {P::Tree, 64}},
    {"square row mean", {1024, 1024}, K::Mean, {1}, true, {P::Tree, 64}},
    {"short row sum", {1023, 33}, K::Sum, {1}, false, {P::Tree, 32}},
    {"short row mean", {1025, 33}, K::Mean, {1}, true, {P::Tree, 32}},
    {"row sum of 65,536 outputs", {65536, 64}, K::Sum, {1}, false, {P::Tile}},
    {"row max of 4,096 outputs", {4096, 32}, K::Max, {1}, false, {P::Tile}},
    {"row min of 8,192 outputs keepdims", {8192, 64}, K::Min, {1}, true, {P::Tile}},
    {"row sum of 8,128 outputs", {8128, 64}, K::Sum, {1}, false, {P::Tree, 32}},
    {"row mean of 65,537 outputs", {65537, 64}, K::Mean, {1}, true, {P::Tree, 32}},
    {"odd column sum", {257, 513}, K::Sum, {0}, false, {P::Tree, 32}},
    {"odd column mean keepdims", {257, 513}, K::Mean, {0}, true, {P::Tree, 32}},
    {"square column sum", {1024, 1024}, K::Sum, {0}, false, {P::Tree, 32}},
    {"column mean of 1,023 outputs", {33, 1023}, K::Mean, {0}, true, {P::Tree, 32}},
    {"column sum of 1,025 outputs", {33, 1025}, K::Sum, {0}, false, {P::Scalar256}},
    {"column sum of 64 terms", {64, 1024}, K::Sum, {0}, false, {P::Blocks32}},
    {"column mean of 127 terms keepdims", {127, 512}, K::Mean, {0}, true, {P::Blocks32}},
    {"column max of 64 terms", {64, 1024}, K::Max, {0}, false, {P::Tree, 32}},
    {"column sum of 4,096 outputs", {64, 4096}, K::Sum, {0}, false, {P::Blocks32}},
    {"column mean of 4,097 outputs", {64, 4097}, K::Mean, {0}, true, {P::Scalar256}},
    {"16-term row sum", {1024, 16}, K::Sum, {1}, false, {P::Blocks32}},
    {"16-term row mean of 1,025 outputs", {1025, 16}, K::Mean, {1}, true, {P::Scalar256}},
    {"nonadjacent mean keepdims", {3, 33, 5}, K::Mean, {0, 2}, true, {P::Scalar256}},
  };
  size_t runs = 0;
  for (const auto &c : cases) {
    auto x = host_random(rng, c.shape);
    const auto moved = reorder_bound(x, c.kind, c.axes);
    NumericCase numeric{c.name, {std::move(x)},
      [=](const Tensors &t) { return reduce(t[0], c.kind, c.axes, c.keepdims); },
      [=](const Hosts &h) { return host_reduce(h[0], c.kind, c.axes, c.keepdims); }};
    automatic_reduction_case(numeric, reuse, c.planned, moved);
    ++runs;
  }

  auto columns = host_random(rng, {37, 33});
  auto bias = host_random(rng, {1, 33});
  auto specials = strict_special_rows();
  for (size_t o = 0; o < specials.size(); ++o) {
    bias.values[o] = -0.0f;
    for (size_t r = 0; r < specials[o].size(); ++r)
      columns.values[r * 33 + o] = specials[o][r];
  }
  NumericCase column_epilogue{"column sum noncommutative epilogue",
    {std::move(columns), std::move(bias)},
    [](const Tensors &t) { return tensor(3.0f) / (t[1] - sum(t[0], {0}, true)); },
    [](const Hosts &h) {
      return host_binary('/', host_scalar(3.0f),
                         host_binary('-', h[1], host_reduce(h[0], K::Sum, {0}, true)));
    }};
  automatic_reduction_case(column_epilogue, reuse, {P::Tree, 32}, {}, true);
  ++runs;

  auto positive = host_random(rng, {33, 65});
  for (float &v : positive.values) v = std::fabs(v) + 0.25f;
  const auto positive_moved = reorder_bound(positive, K::Mean, {1});
  NumericCase row_epilogue{"row mean sqrt epilogue", {std::move(positive)},
    [](const Tensors &t) { return sqrt(mean(t[0], {1}, true) + tensor(0.25f)); },
    [](const Hosts &h) {
      auto result = host_reduce(h[0], K::Mean, {1}, true);
      for (float &v : result.values) v = std::sqrt(v + 0.25f);
      return result;
    }};
  automatic_reduction_case(row_epilogue, reuse, {P::Tree, 32}, positive_moved, true);
  return runs + 1;
}
static void thread_block_reductions(bool reuse, bool silent = false) {
  HostRandom rng(331);
  struct Case { const char *name; std::vector<int> shape; int axis; };
  const Case cases[] = {{"16-term rows", {1024, 16}, 1}, {"2,048 columns", {64, 2048}, 0}};
  for (const auto &c : cases)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Mean}) for (bool epilogue : {false, true}) {
      const std::string name = std::string("32-thread blocks, ") + c.name +
                               (kind == ReduceKind::Mean ? " mean" : " sum") + (epilogue ? " under an epilogue" : "");
      const HostTensor hosts[2] = {host_random(rng, c.shape), host_random(rng, c.shape)};
      const std::shared_ptr<const Tensor> sets[2] = {std::make_shared<Tensor>(hosts[0].shape, hosts[0].values),
                                                     std::make_shared<Tensor>(hosts[1].shape, hosts[1].values)};
      auto x = std::make_shared<Tensor>(hosts[0].shape, hosts[0].values);
      TensorPtr root = reduce(x, kind, std::vector<int>{c.axis}, false);
      if (epilogue) root = tensor(3.0f) / (root - tensor(0.5f));
      std::vector<float> expected[2];
      for (int set : {0, 1}) {
        auto reduced = host_reduce(hosts[set], kind, {c.axis}, false);
        if (epilogue)
          reduced = host_binary('/', host_scalar(3.0f), host_binary('-', reduced, host_scalar(0.5f)));
        expected[set] = std::move(reduced.values);
      }
      check(expected[0] != expected[1], name + " sets differ");
      auto generated = generate(root, {genType::CUDA});
      const size_t outputs = expected[0].size();
      check(generated.plan.stages.size() == 1 && generated.launches.size() == 1 &&
            generated.plan.stages[0].schedule == cuda_thread_blocks() &&
            (generated.plan.stages[0].compute != generated.plan.stages[0].value) == epilogue &&
            generated.launches[0].block_x == 32 && generated.launches[0].grid_x == outputs / 32 &&
            generated.launches[0].shared_bytes == 0, name + " planned by Default");
      if (silent) {
        const auto body = generated.source.find('{', generated.source.find("__global__ void"));
        check(body != std::string::npos, name + " silent fixture");
        generated.source.insert(body + 1, " return; ");
      }
      auto baseline = CudaJitKernel::compile(root, scalar_cuda, shared_options(reuse));
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      auto bind = [&](CudaJitKernel &k, int set) {
        const auto &binding = k.generated().bindings.at(0);
        check(binding.role == BufferRole::Input, name + " input binding");
        k.bind_input(binding.argument_index, sets[set]);
      };
      for (int call = 0; call < 4; ++call) {
        bind(kernel, call % 2);
        bind(baseline, call % 2);
        const auto got = kernel.run();
        equal_bits(got, expected[call % 2], name + " host reference call " + std::to_string(call));
        equal_bits(got, baseline.run(), name + " versus Baseline call " + std::to_string(call));
      }
    }
}
static size_t corpus_reductions(const std::vector<NumericCase> &cases, bool reuse) {
  size_t runs = 0;
  for (const auto &c : cases) {
    auto inputs = host_inputs(c);
    GenerateOptions go{genType::CUDA}; go.kernel_name = "corpus"; go.schedule = ScheduleMode::Baseline;
    auto generated = generate(c.build(inputs), go);
    if (!force_test_schedule(generated, cuda_reduction_tile())) continue;
    auto options = shared_options(reuse);
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    auto expected = c.ref(c.inputs).values;
    matches(kernel.run(), expected, c.tolerance(), c.name + " forced reduction");
    matches(kernel.run(), expected, c.tolerance(), c.name + " forced reduction repeat");
    ++runs;
  }
  return runs;
}
static GeneratedKernel mixed_reductions() {
  HostRandom rng(77);
  auto x = host_random(rng, {64, 40}), z = host_random(rng, {3, 64, 5});
  auto graph = sum(std::make_shared<Tensor>(x.shape, x.values), {1}) +
               (max)(std::make_shared<Tensor>(z.shape, z.values), {0, 2});
  auto generated = generate(graph, scalar_cuda);
  for (auto &stage : generated.plan.stages)
    if (stage.compute && stage.compute->op == Op::REDUCE)
      stage.schedule = stage.compute->reduction.kind == ReduceKind::Sum ? cuda_tile_transforms(64)
                                                                        : cuda_thread_blocks();
  render_test_plan(generated);
  return generated;
}
static void reduction_metadata() {
  auto generated = mixed_reductions();
  check(generated.launches.size() == 3 && generated.launches[0].shared_bytes == 8192 &&
        generated.launches[0].block_x == 64 &&
        generated.launches[0].grid_x == 1 && generated.launches[1].schedule == cuda_thread_blocks() &&
        generated.launches[1].block_x == 32 && generated.launches[1].grid_x == 2 &&
        generated.launches[2].schedule == StageSchedule{}, "mixed reduction fixture");
  {
    auto kernel = CudaJitKernel::compile(generated, shared_options(true));
    HostRandom rng(77);
    auto x = host_random(rng, {64, 40}), z = host_random(rng, {3, 64, 5});
    equal_bits(kernel.run(), host_binary('+', host_reduce(x, ReduceKind::Sum, {1}, false),
                                         host_reduce(z, ReduceKind::Max, {0, 2}, false)).values,
               "mixed reduction fixture values");
  }
  using Mutation = std::function<void(GeneratedKernel &)>;
  auto &tiled = generated.launches[0];
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"missing reduction plan", [](auto &g) { g.plan = {}; }},
    {"plan schedule cleared", [](auto &g) { g.plan.stages[0].schedule = {}; }},
    {"plan tiled nonadjacent", [](auto &g) {
       g.plan.stages[1].schedule = g.launches[1].schedule = cuda_tile_transforms(64);
       g.launches[1].block_x = 64; g.launches[1].grid_x = 1; g.launches[1].shared_bytes = 8192; }},
    {"launch kind row", [](auto &g) { g.launches[0].schedule.kind = ScheduleKind::CudaTreeRow; }},
    {"launch kind CPU", [](auto &g) { g.launches[1].schedule.kind = ScheduleKind::CpuScatter; }},
    {"launch fields zero", [](auto &g) { g.launches[0].schedule = {}; }},
    {"tile row threads", [](auto &g) { g.launches[0].schedule.row_threads = 32; }},
    {"tile chunks of 16 beside the plan's 32", [](auto &g) { g.launches[0].schedule.transforms.back().amount = 16; }},
    {"tile launch without its shared chunk", [](auto &g) {
       g.launches[0].schedule.transforms.pop_back(); g.launches[0].shared_bytes = 0; }},
    {"thread blocks with 32 row threads", [](auto &g) { g.launches[1].schedule.row_threads = 32; }},
    {"scalar row threads", [](auto &g) { g.launches[2].schedule.row_threads = 32; }},
    {"tile grid +1", [](auto &g) { ++g.launches[0].grid_x; }},
    {"tile grid -1", [](auto &g) { --g.launches[0].grid_x; }},
    {"thread blocks grid of 256-thread blocks", [](auto &g) { g.launches[1].grid_x = 1; }},
    {"tile block 32", [](auto &g) { g.launches[0].block_x = 32; }},
    {"tile block 128", [](auto &g) { g.launches[0].block_x = 128; }},
    {"thread blocks block 256", [](auto &g) { g.launches[1].block_x = 256; }},
    {"tile shared 0", [](auto &g) { g.launches[0].shared_bytes = 0; }},
    {"tile shared 8196", [](auto &g) { g.launches[0].shared_bytes = 8196; }},
    {"thread blocks shared", [](auto &g) { g.launches[1].shared_bytes = 8192; }},
    {"tile missing read", [](auto &g) { g.launches[0].read_buffers.clear(); }},
    {"thread blocks extra read", [](auto &g) { g.launches[1].read_buffers.insert(g.launches[1].read_buffers.begin(), 0); }},
    {"tile destination", [](auto &g) { g.launches[0].destination_buffer = g.launches[1].destination_buffer; }},
    {"tile output count", [](auto &g) { ++g.launches[0].output_numel; }},
    {"plan and launch reads", [](auto &g) { g.plan.stages[0].read_buffers.clear(); g.launches[0].read_buffers.clear(); }},
    {"thread blocks of 64 beside the plan's 32", [](auto &g) {
       g.launches[1].schedule.transforms[0].amount = 64; g.launches[1].block_x = 64; g.launches[1].grid_x = 1; }},
    {"thread blocks without their plan's transformation", [](auto &g) {
       g.launches[1].schedule = {}; g.launches[1].block_x = 256; g.launches[1].grid_x = 1; }},
  };
  check(tiled.read_buffers.size() == 1 && generated.launches[1].read_buffers.size() == 1 &&
        tiled.read_buffers != generated.launches[1].read_buffers, "reduction fixture read sets");
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad, shared_options(true)); }, name);
  }
  {
    auto a = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
    auto legacy = force_test_tiles(generate(matmul(a, a) + tensor(0.5f), scalar_cuda));
    check(legacy.launches.size() == 2 && tiled_schedule(legacy.launches[0].schedule) &&
          legacy.launches[1].schedule.kind == ScheduleKind::Scalar, "legacy metadata fixture");
    legacy.plan = {};
    rejects([&] { CudaJitKernel::compile(legacy, shared_options(true)); }, "metadata-only tiled launch");
  }
  auto limited = [&](size_t launch, const std::string &insert, const std::string &after_anchor) {
    auto bad = generated;
    const auto &entry = bad.launches[launch].entry_name;
    auto pos = bad.source.find("__global__ void " + entry + "(");
    check(pos != std::string::npos, entry + " limit fixture");
    if (after_anchor.empty()) bad.source.insert(pos + 11, insert);
    else {
      auto at = bad.source.find(after_anchor, pos);
      check(at != std::string::npos, entry + " limit anchor");
      bad.source.insert(at + after_anchor.size(), insert);
    }
    fails_with([&] { CudaJitKernel::compile(bad, shared_options(true)); }, "loaded-function limits");
  };
  limited(0, "__launch_bounds__(32) ", "");
  limited(1, "__launch_bounds__(16) ", "");
  limited(0, "  __shared__ float pad[11264];\n  ((volatile float *)pad)[threadIdx.x] = 0.0f;\n",
          "extern __shared__ float shared[];\n");
}
static void reduction_negative_controls() {
  struct Mutant { const char *name, *pattern, *replacement; };
  const Mutant mutants[] = {
    {"strict_sum_specials_suffix", R"(for \(int (i\d+) = 0; \1 < (\d+); \1\+\+\) \{)",
                                   "for (int r$1 = 0; r$1 < $2; r$1++) { const int $1 = $2 - 1 - r$1;"},
    {"strict_sum_specials_suffix", R"(__uint_as_float\(0x00000000u\))", "__uint_as_float(0x80000000u)"},
    {"strict_sum_specials_suffix", R"(__fadd_rn\()", "test_ftz_add("},
    {"strict_sum_specials_suffix", R"(output\[)", "if (false) output["},
    {"strict_max_specials_suffix", R"( \|\| (v\d+) != \1\) \?)", ") ?"},
    {"strict_min_specials_suffix", R"(\((v\d+) < (v\d+) \|\|)", "($1 <= $2 ||"},
    {"strict_min_specials_suffix", R"(= buf0\[v\d+\];(\n\s*float v\d+ = v\d+;))", "= __uint_as_float(0x00000000u);$1"},
    {"strict_mean_suffix_keepdims", R"(__uint_as_float\(0x42140000u\))", "__uint_as_float(0x42100000u)"},
  };
  for (const auto &m : mutants) {
    bool found = false;
    for (const auto &c : strict_schedule_cases()) if (c.numeric.name == m.name) {
      found = true;
      auto inputs = host_inputs(c.numeric);
      auto generated = generate(c.numeric.build(inputs), scalar_cuda);
      check(force_test_schedule(generated, cuda_reduction_tile()) == 1, c.numeric.name + " tiled mutant fixture");
      const std::string mutated = std::regex_replace(generated.source, std::regex(m.pattern), m.replacement);
      check(mutated != generated.source, c.numeric.name + " mutant anchor " + m.pattern);
      generated.source = "__device__ float test_ftz(float x) { unsigned b = __float_as_uint(x); "
                         "return __uint_as_float((b & 0x7f800000u) ? b : b & 0x80000000u); }\n"
                         "__device__ float test_ftz_add(float a, float b) { return __fadd_rn(a, test_ftz(b)); }\n" +
                         mutated;
      auto wrong = CudaJitKernel::compile(std::move(generated), shared_options(true));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " mutant"); },
                 c.numeric.name + " mutant element");
    }
    check(found, std::string(m.name) + " reduction negative case found");
  }
}
static size_t reduction_tiles(bool reuse, bool silent = false) {
  HostRandom rng(641);
  using T = TransformKind;
  struct Case {
    const char *name;
    std::vector<int> shape, axes;
    bool keepdims;
    std::vector<Transform> transforms;
    uint32_t grid;
  };
  const std::vector<Transform> one_block{{T::Local, 0, 64}, {T::Share, 1, 32}},
      blocks{{T::Local, 0, 64}, {T::Share, 2, 32}},
      padded_block{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}},
      padded_blocks{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 2, 32}};
  const Case cases[] = {
    {"128 rows of 10 terms", {128, 10}, {1}, false, blocks, 2},
    {"64 rows of 32 terms", {64, 32}, {1}, false, one_block, 1},
    {"128 rows of 33 terms", {128, 33}, {1}, false, blocks, 2},
    {"192 rows of 64 terms", {192, 64}, {1}, false, blocks, 3},
    {"64 rows of 100 terms", {64, 100}, {1}, false, one_block, 1},
    {"1 row of 70 terms", {1, 70}, {1}, false, padded_block, 1},
    {"all 77 terms", {7, 11}, {0, 1}, false, padded_block, 1},
    {"33 rows of 70 terms", {33, 70}, {1}, false, padded_block, 1},
    {"65 rows of 32 terms", {65, 32}, {1}, false, padded_blocks, 2},
    {"257 rows of 40 terms, kept", {257, 40}, {1}, true, padded_blocks, 5},
    {"rank 3 over the last axis", {4, 32, 40}, {2}, false, blocks, 2},
    {"rank 3 over the last axis, ragged", {5, 13, 34}, {2}, false, padded_blocks, 2},
    {"rank 3 over the last two axes", {70, 5, 9}, {1, 2}, false, padded_blocks, 2},
    {"rank 3 over the last two axes, kept", {64, 8, 8}, {1, 2}, true, one_block, 1},
    {"rank 3 before an axis of 1", {3, 44, 1}, {1}, false, padded_block, 1},
  };
  size_t runs = 0;
  for (const auto &c : cases)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Min, ReduceKind::Max}) {
      const char *kinds[] = {"sum", "mean", "min", "max"};
      const std::string name = std::string("reduction tile, ") + c.name + ", " + kinds[static_cast<int>(kind)];
      HostTensor hosts[2] = {host_random(rng, c.shape), host_random(rng, c.shape)};
      size_t terms = 1;
      for (int axis : c.axes) terms *= static_cast<size_t>(c.shape[axis]);
      const size_t rows = hosts[0].values.size() / terms;
      auto term = [&](size_t row, size_t at) -> float & { return hosts[0].values[row * terms + at]; };
      constexpr float inf = std::numeric_limits<float>::infinity();
      term(0, 0) = std::bit_cast<float>(0x7fc01234u);
      if (rows > 1) term(1, terms / 2) = std::bit_cast<float>(0xffc00042u);
      if (rows > 2) term(2, terms - 1) = std::bit_cast<float>(0x7fc0beefu);
      if (rows > 3) { term(3, 1) = std::bit_cast<float>(0x7fd00001u); term(3, 2) = std::bit_cast<float>(0xffe00002u); }
      if (rows > 4) { term(4, 0) = inf; term(4, terms - 1) = -inf; }
      if (rows > 5) for (size_t at = 0; at < terms; ++at) term(5, at) = at % 2 ? -0.0f : 0.0f;
      const std::shared_ptr<const Tensor> sets[2] = {std::make_shared<Tensor>(hosts[0].shape, hosts[0].values),
                                                     std::make_shared<Tensor>(hosts[1].shape, hosts[1].values)};
      auto x = std::make_shared<Tensor>(hosts[0].shape, hosts[0].values);
      TensorPtr root = reduce(x, kind, c.axes, c.keepdims);
      std::vector<float> expected[2];
      for (int set : {0, 1}) expected[set] = host_reduce(hosts[set], kind, c.axes, c.keepdims).values;
      check(expected[0] != expected[1], name + " sets differ");
      auto generated = generate(root, scalar_cuda);
      check(generated.plan.stages.size() == 1, name + " is one stage");
      generated.plan.stages[0].schedule = reduction_tile(generated.plan.stages[0]);
      render_test_plan(generated);
      const size_t outputs = expected[0].size();
      check(generated.plan.stages[0].schedule.transforms == c.transforms &&
            generated.plan.stages[0].schedule.kind == ScheduleKind::Scalar &&
            generated.launches.size() == 1 && generated.launches[0].block_x == 64 &&
            generated.launches[0].grid_x == c.grid && generated.launches[0].shared_bytes == 8192 &&
            generated.launches[0].output_numel == outputs,
            name + " plans " + schedule_text(generated.plan.stages[0].schedule));
      if (silent) {
        const std::string stored = std::regex_replace(generated.source, std::regex(R"(output\[)"), "if (false) output[");
        check(stored != generated.source, name + " silent fixture");
        generated.source = stored;
      }
      auto baseline = CudaJitKernel::compile(root, scalar_cuda, shared_options(reuse));
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      auto bind = [&](CudaJitKernel &k, int set) {
        const auto &binding = k.generated().bindings.at(0);
        check(binding.role == BufferRole::Input, name + " input binding");
        k.bind_input(binding.argument_index, sets[set]);
      };
      for (int call = 0; call < 4; ++call) {
        bind(kernel, call % 2);
        bind(baseline, call % 2);
        const auto got = kernel.run(), strict = baseline.run();
        equal_bits(got, expected[call % 2], name + " host reference call " + std::to_string(call));
        equal_bits(got, strict, name + " versus Baseline call " + std::to_string(call));
        if (kind == ReduceKind::Min || kind == ReduceKind::Max)
          for (size_t i = 0; i < got.size(); ++i)
            check(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(strict[i]),
                  name + " Baseline's bits at " + std::to_string(i) + " call " + std::to_string(call));
      }
      ++runs;
    }
  for (int terms : {17, 31})
    for (auto kind : {ReduceKind::Min, ReduceKind::Max}) {
      const std::string name = "reduction tile, a NaN before " + std::to_string(terms - 1) + " ones, " +
                               (kind == ReduceKind::Min ? "min" : "max");
      std::vector<float> values(static_cast<size_t>(terms), 1.0f);
      values[0] = std::bit_cast<float>(0x7fc00000u);
      TensorPtr root = reduce(std::make_shared<Tensor>(std::vector<int>{1, terms}, values), kind, std::vector<int>{1}, false);
      auto generated = generate(root, scalar_cuda);
      generated.plan.stages.at(0).schedule = reduction_tile(generated.plan.stages[0]);
      render_test_plan(generated);
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      const auto got = kernel.run();
      const auto strict = CudaJitKernel::compile(root, scalar_cuda, shared_options(reuse)).run();
      check(got.size() == 1 && strict.size() == 1 && std::bit_cast<uint32_t>(strict[0]) == 0x7fc00000u &&
                std::bit_cast<uint32_t>(got[0]) == 0x7fc00000u,
            name + " keeps the NaN's bits");
      ++runs;
    }
  return runs;
}
static const StageSchedule tree_configs[] = {
  tree_reduction_schedule(32), tree_reduction_schedule(64), tree_reduction_schedule(1024),
  tree_reduction_schedule(128, 4), tree_reduction_schedule(1024, 32)};
static std::string tree_label(const StageSchedule &s) {
  return "tree " + std::to_string(cuda_tree(s)->threads) + "x" + std::to_string(cuda_tree(s)->blocks);
}
static size_t force_tree(GeneratedKernel &generated, const StageSchedule &s, bool exact_only) {
  size_t forced = 0;
  for (auto &stage : generated.plan.stages) {
    if (!strict_schedule_legal(stage, generated.backend, s, &generated.plan)) continue;
    auto kind = stage.compute->reduction.kind;
    if (exact_only && kind != ReduceKind::Min && kind != ReduceKind::Max) continue;
    stage.schedule = s;
    stage.reason = "test-selected " + tree_label(s);
    ++forced;
  }
  if (forced) render_test_plan(generated);
  return forced;
}
static constexpr size_t expected_laned_stages = 111;
static size_t lanes_exact(bool reuse) {
  auto cases = numeric_cases();
  for (const auto &c : schedule_cases()) cases.push_back(c.numeric);
  for (const auto &c : strict_schedule_cases()) cases.push_back(c.numeric);
  for (const auto &c : lane_cases()) cases.push_back(c.numeric);
  size_t forced = 0;
  for (const auto &c : cases) for (int width : {4, 8}) {
    auto inputs = host_inputs(c);
    auto generated = generate(c.build(inputs), scalar_cuda);
    const auto scalar_source = generated.source;
    size_t n = force_test_lanes(generated, width);
    if (!n) continue;
    forced += n;
    const std::string name = c.name + " " + std::to_string(width) + " lanes";
    check(generated.source != scalar_source, name + " change the source");
    for (size_t k = 0, launch = 0; k < generated.plan.stages.size(); ++k) {
      const auto &stage = generated.plan.stages[k];
      const size_t numel = static_cast<size_t>(checked_numel(stage.value->shape));
      if (!numel) continue;
      const size_t lanes = static_cast<size_t>(loop_nest(stage).lanes());
      if (lanes > 1)
        check(generated.launches.at(launch).grid_x == (numel / lanes + 255) / 256,
              name + " launch one thread per group of lanes");
      ++launch;
    }
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    auto expected = c.ref(c.inputs).values;
    for (int call = 0; call < 2; ++call)
      matches(kernel.run(), expected, c.tolerance(), name + " call " + std::to_string(call));
  }
  return forced;
}
static void automatic_output_blocks(bool reuse) {
  HostRandom rng(93);
  auto input = [&](std::vector<int> shape) {
    const auto h = host_random(rng, std::move(shape));
    return std::make_shared<Tensor>(h.shape, h.values);
  };
  const auto x = input({2, 8, 128, 128}), w = input({16, 8, 3, 3}), bias = input({16});
  const auto grouped_x = input({1, 16, 96, 96}), grouped_w = input({32, 8, 3, 3});
  const auto left = input({4, 128, 256, 1}), right = input({4, 1, 256, 128});
  const std::pair<const char *, TensorPtr> cases[] = {
    {"3x3 convolution", nn::conv2d(x, w, bias, 1, 1)},
    {"strided grouped convolution", nn::conv2d(grouped_x, grouped_w, nullptr, 2, 1, 1, 2)},
    {"batched products", sum(left * right, {2})},
  };
  for (const auto &[name, out] : cases) {
    GenerateOptions selected{genType::CUDA}, reference{genType::CUDA};
    reference.schedule = ScheduleMode::Baseline;
    auto generated = generate(out, selected);
    size_t blocks = 0;
    for (const auto &stage : generated.plan.stages) blocks += !stage.schedule.transforms.empty();
    check(blocks == 1, std::string(name) + " takes one output block");
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    auto baseline = CudaJitKernel::compile(generate(out, reference), shared_options(reuse));
    const auto expected = baseline.run();
    for (int call = 0; call < 2; ++call)
      equal_bits(kernel.run(), expected, std::string(name) + " output block call " + std::to_string(call));
  }
  const auto no_rows = input({4, 128, 0, 1}), no_columns = input({4, 1, 0, 128});
  const std::pair<const char *, TensorPtr> empty[] = {
    {"sum over no terms", sum(no_rows * no_columns, {2})},
    {"mean over no terms", mean(no_rows * no_columns, {2})},
  };
  for (const auto &[name, out] : empty) {
    auto kernel = CudaJitKernel::compile(generate(out, {genType::CUDA}), shared_options(reuse));
    const float fill = name[0] == 's' ? 0.0f : std::numeric_limits<float>::quiet_NaN();
    equal_bits(kernel.run(), std::vector<float>(4 * 128 * 128, fill), name);
  }
}
static void tree_sum_order(bool reuse) {
  HostRandom rng(193);
  const HostTensor hosts[2] = {host_random(rng, {5, 3000}), host_random(rng, {5, 3000})};
  const std::shared_ptr<const Tensor> sets[2] = {std::make_shared<Tensor>(hosts[0].shape, hosts[0].values),
                                                 std::make_shared<Tensor>(hosts[1].shape, hosts[1].values)};
  auto x = std::make_shared<Tensor>(hosts[0].shape, hosts[0].values);
  for (const auto &s : tree_configs)
    for (bool mean_of : {false, true}) {
      auto generated = generate(mean_of ? mean(x, {1}) : sum(x, {1}), scalar_cuda);
      check(force_tree(generated, s, false) == 1, tree_label(s) + " sum order fixture");
      std::vector<size_t> groups;
      for (const Transform &t : s.transforms) groups.push_back(static_cast<size_t>(t.amount));
      std::vector<float> expected[2];
      for (int set : {0, 1})
        for (size_t row = 0; row < 5; ++row) {
          const auto first = hosts[set].values.begin() + row * 3000;
          const float total = host_group_sum(std::vector<float>(first, first + 3000), groups);
          expected[set].push_back(mean_of ? total / 3000.0f : total);
        }
      check(expected[0] != expected[1], tree_label(s) + " sum order sets differ");
      const size_t argument = generated.bindings.at(0).argument_index;
      check(generated.bindings.at(0).role == BufferRole::Input, tree_label(s) + " sum order input binding");
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      for (int call = 0; call < 3; ++call) {
        kernel.bind_input(argument, sets[call % 2]);
        equal_bits(kernel.run(), expected[call % 2],
                   tree_label(s) + (mean_of ? " mean" : " sum") + " order call " + std::to_string(call));
      }
    }
}
static void shared_tiles(bool reuse) {
  HostRandom rng(293);
  auto random = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  struct Case { const char *name; std::vector<int> a, b; int lanes, steps; uint32_t blocks; bool epilogue = false; };
  const Case cases[] = {
    {"16x16 tile", {32, 48}, {48, 64}, 1, 16, 8},
    {"16x16 tile, K below one chunk", {16, 5}, {5, 32}, 1, 16, 2},
    {"16x16 tile, ragged K", {48, 37}, {37, 16}, 1, 16, 3},
    {"32x32 register tile", {64, 40}, {40, 96}, 2, 16, 6},
    {"64x64 register tile", {128, 50}, {50, 64}, 4, 16, 2},
    {"64x64 register tile, chunks of 5", {64, 23}, {23, 128}, 4, 5, 2},
    {"64x64 register tile, chunks of 64", {64, 100}, {100, 64}, 4, 64, 1},
    {"batched 32x32 register tile", {3, 64, 24}, {3, 24, 32}, 2, 16, 6},
    {"batch broadcast over one matrix", {5, 32, 20}, {20, 48}, 1, 8, 30},
    {"tile under bias and relu", {64, 30}, {30, 64}, 4, 16, 1, true},
    {"16x16 tile, ragged M", {20, 48}, {48, 32}, 1, 16, 4},
    {"64x64 register tile, ragged N", {64, 40}, {40, 70}, 4, 16, 2},
    {"64x64 register tile, ragged M and N", {100, 50}, {50, 130}, 4, 16, 6},
    {"16x16 tile, ragged M and N, K below one chunk", {33, 5}, {5, 17}, 1, 16, 6},
    {"32x32 register tile, ragged M, N and K", {65, 37}, {37, 81}, 2, 16, 9},
    {"16x16 tile, ragged, one step in the last chunk", {65, 65}, {65, 81}, 1, 16, 30},
    {"16x16 tile, ragged, K of one step", {65, 1}, {1, 81}, 1, 16, 30},
    {"32x32 register tile, ragged, chunks of 5", {40, 23}, {23, 70}, 2, 5, 6},
    {"64x64 register tile, output smaller than one tile", {5, 3}, {3, 2}, 4, 16, 1},
    {"3 lanes, ragged", {50, 20}, {20, 100}, 3, 16, 6},
    {"5 lanes, ragged", {70, 9}, {9, 90}, 5, 16, 2},
    {"6 lanes, ragged", {100, 9}, {9, 200}, 6, 16, 6},
    {"7 lanes, ragged", {113, 9}, {9, 112}, 7, 16, 2},
    {"8 lanes, an output of 2 rows", {2, 40}, {40, 300}, 8, 16, 3},
    {"ragged batch", {3, 20, 7}, {3, 7, 70}, 1, 16, 30},
    {"ragged batch broadcast over one matrix", {4, 33, 20}, {20, 50}, 2, 16, 16},
    {"ragged tile under bias and relu", {65, 30}, {30, 81}, 4, 16, 4, true},
  };
  using T = TransformKind;
  struct Free { const char *name; std::vector<int> a, b; std::vector<Transform> transforms; uint32_t grid, block, shared; };
  const Free free_blocks[] = {
    {"blocks of two rows", {64, 40}, {40, 128}, {{T::Local, 0, 256}, {T::Share, 2, 16}}, 32, 256, 4 * (32 + 2048)},
    {"blocks across row ends", {48, 40}, {40, 100}, {{T::Local, 0, 16}}, 300, 16, 0},
    {"padded blocks of 16 columns", {48, 40}, {40, 100}, {{T::Split, 0, 100}, {T::Pad, 1, 16}, {T::Local, 1, 16}},
     336, 16, 0},
    {"lanes along padded columns", {5, 7}, {7, 6}, {{T::Split, 0, 6}, {T::Pad, 1, 4}, {T::Unroll, 1, 4}}, 1, 256, 0},
    {"a pad alone", {5, 7}, {7, 6}, {{T::Pad, 0, 256}}, 1, 256, 0},
    {"a shared chunk with lanes along padded columns", {32, 40}, {40, 50},
     {{T::Split, 0, 50}, {T::Pad, 1, 32}, {T::Local, 0, 16}, {T::Local, 2, 16}, {T::Unroll, 2, 2}, {T::Share, 5, 16}},
     4, 256, 4 * (256 + 512)},
  };
  for (const auto &c : free_blocks) {
    auto x = std::make_shared<Tensor>(c.a, random(c.a).values), y = std::make_shared<Tensor>(c.b, random(c.b).values);
    auto generated = generate(matmul(x, y), scalar_cuda), scalar = generated;
    generated.plan.stages.at(0).schedule.transforms = c.transforms;
    render_test_plan(generated);
    const auto &launch = generated.launches.at(0);
    check(launch.grid_x == c.grid && launch.block_x == c.block && launch.shared_bytes == c.shared,
          std::string(c.name) + " launch");
    equal_bits(CudaJitKernel::compile(generated, shared_options(reuse)).run(),
               CudaJitKernel::compile(scalar, shared_options(reuse)).run(), c.name);
  }
  {
    auto u = std::make_shared<Tensor>(std::vector<int>{6, 10}, random({6, 10}).values);
    auto v = std::make_shared<Tensor>(std::vector<int>{6, 10}, random({6, 10}).values);
    auto w = std::make_shared<Tensor>(std::vector<int>{7, 9, 5}, random({7, 9, 5}).values);
    auto z = std::make_shared<Tensor>(std::vector<int>{32, 20}, random({32, 20}).values);
    struct Padded { const char *name; TensorPtr out; std::vector<Transform> transforms; uint32_t grid, block; };
    const Padded padded[] = {
      {"padded elementwise blocks", u * v + u,
       {{T::Split, 0, 10}, {T::Pad, 1, 16}, {T::Pad, 0, 4}, {T::Local, 0, 4}, {T::Local, 2, 16}}, 2, 64},
      {"sum lanes along padded columns", sum(w, {2}), {{T::Split, 0, 9}, {T::Pad, 1, 4}, {T::Unroll, 1, 4}}, 1, 256},
      {"sums in padded blocks of 5", sum(z, {1}), {{T::Pad, 0, 5}, {T::Local, 0, 5}}, 7, 5},
    };
    for (const auto &c : padded) {
      auto generated = generate(c.out, scalar_cuda), scalar = generated;
      check(generated.plan.stages.size() == 1, std::string(c.name) + " is one stage");
      generated.plan.stages.at(0).schedule.transforms = c.transforms;
      render_test_plan(generated);
      const auto &launch = generated.launches.at(0);
      check(launch.grid_x == c.grid && launch.block_x == c.block && launch.shared_bytes == 0,
            std::string(c.name) + " launch");
      equal_bits(CudaJitKernel::compile(generated, shared_options(reuse)).run(),
                 CudaJitKernel::compile(scalar, shared_options(reuse)).run(), c.name);
    }
  }
  for (const auto &c : cases) {
    const HostTensor a[2] = {random(c.a), random(c.a)}, b[2] = {random(c.b), random(c.b)};
    const HostTensor bias = random({c.b.back()});
    const std::shared_ptr<const Tensor> sets[2][2] = {
      {std::make_shared<Tensor>(a[0].shape, a[0].values), std::make_shared<Tensor>(b[0].shape, b[0].values)},
      {std::make_shared<Tensor>(a[1].shape, a[1].values), std::make_shared<Tensor>(b[1].shape, b[1].values)}};
    auto x = std::make_shared<Tensor>(a[0].shape, a[0].values), y = std::make_shared<Tensor>(b[0].shape, b[0].values);
    TensorPtr out = matmul(x, y);
    if (c.epilogue) out = relu(out + std::make_shared<Tensor>(bias.shape, bias.values));
    GenerateOptions tiled{genType::CUDA};
    auto generated = generate(out, tiled), scalar = generated;
    size_t matmuls = 0;
    for (size_t k = 0; k < generated.plan.stages.size(); ++k) {
      auto &stage = generated.plan.stages[k];
      if (!stage.compute || stage.compute->op != Op::MATMUL) continue;
      ++matmuls;
      scalar.plan.stages[k].schedule = {};
      stage.schedule = shared_tile(stage, c.lanes, c.steps);
      check(c.epilogue == (stage.compute != stage.value), std::string(c.name) + " epilogue fusion");
    }
    check(matmuls == 1, std::string(c.name) + " has one matmul stage");
    render_test_plan(generated);
    render_test_plan(scalar);
    const auto &launch = generated.launches.at(0);
    check(launch.block_x == 256 && launch.shared_bytes != 0 && launch.grid_x == c.blocks,
          std::string(c.name) + " launches one block of 256 threads per tile");
    auto kernel = CudaJitKernel::compile(generated, shared_options(reuse));
    auto reference = CudaJitKernel::compile(scalar, shared_options(reuse));
    auto bind = [&](CudaJitKernel &k, int set) {
      for (const auto &binding : generated.bindings) {
        if (binding.role != BufferRole::Input || (binding.input != x && binding.input != y)) continue;
        k.bind_input(binding.argument_index, sets[set][binding.input == y]);
      }
    };
    std::vector<float> expected[2];
    for (int set : {0, 1}) {
      bind(reference, set);
      expected[set] = reference.run();
    }
    check(expected[0] != expected[1], std::string(c.name) + " input sets differ");
    for (int call = 0; call < 3; ++call) {
      bind(kernel, call % 2);
      equal_bits(kernel.run(), expected[call % 2], std::string(c.name) + " call " + std::to_string(call));
    }
  }
  struct View { const char *name; std::vector<int> a, b; bool left, right; int lanes, steps; };
  const View views[] = {
    {"transposed right operand, 64x64 tile", {128, 40}, {64, 40}, false, true, 4, 16},
    {"transposed right operand, 16x16 tile, ragged K", {32, 21}, {48, 21}, false, true, 1, 16},
    {"transposed right operand, chunks of 5", {64, 23}, {64, 23}, false, true, 2, 5},
    {"transposed left operand, 64x64 tile", {40, 128}, {40, 64}, true, false, 4, 16},
    {"both operands transposed", {37, 64}, {64, 37}, true, true, 4, 16},
    {"permuted right operand of a batch", {4, 256, 64}, {4, 256, 64}, false, true, 4, 16},
    {"transposed right operand, ragged 64x64 tile", {100, 40}, {70, 40}, false, true, 4, 16},
    {"transposed left operand, ragged 16x16 tile", {40, 33}, {40, 50}, true, false, 1, 16},
    {"both operands transposed, ragged 32x32 tile", {37, 65}, {70, 37}, true, true, 2, 16},
    {"permuted right operand of a ragged batch", {4, 250, 64}, {4, 270, 64}, false, true, 4, 16},
  };
  for (const auto &c : views) {
    const HostTensor a[2] = {random(c.a), random(c.a)}, b[2] = {random(c.b), random(c.b)};
    const std::shared_ptr<const Tensor> sets[2][2] = {
      {std::make_shared<Tensor>(a[0].shape, a[0].values), std::make_shared<Tensor>(b[0].shape, b[0].values)},
      {std::make_shared<Tensor>(a[1].shape, a[1].values), std::make_shared<Tensor>(b[1].shape, b[1].values)}};
    auto x = std::make_shared<Tensor>(a[0].shape, a[0].values), y = std::make_shared<Tensor>(b[0].shape, b[0].values);
    auto turned = [](const TensorPtr &t) { return t->shape.size() == 3 ? permute(t, {0, 2, 1}) : transpose(t); };
    const TensorPtr out = matmul(c.left ? turned(x) : x, c.right ? turned(y) : y);
    GenerateOptions in_place{genType::CUDA};
    auto generated = generate(out, in_place);
    check(generated.plan.stages.size() == 1 && generated.plan.stages[0].read_buffers == std::vector<size_t>{0, 1},
          std::string(c.name) + " reads its views in place");
    generated.plan.stages[0].schedule = {};
    generated.plan.stages[0].schedule = shared_tile(generated.plan.stages[0], c.lanes, c.steps);
    render_test_plan(generated);
    auto kernel = CudaJitKernel::compile(generated, shared_options(reuse));
    auto reference = CudaJitKernel::compile(generate(out, scalar_cuda), shared_options(reuse));
    auto bind = [&](CudaJitKernel &k) { return [&](int set) {
      for (const auto &binding : k.generated().bindings) {
        if (binding.role != BufferRole::Input || (binding.input != x && binding.input != y)) continue;
        k.bind_input(binding.argument_index, sets[set][binding.input == y]);
      }
    }; };
    std::vector<float> expected[2];
    for (int set : {0, 1}) {
      bind(reference)(set);
      expected[set] = reference.run();
    }
    check(expected[0] != expected[1], std::string(c.name) + " input sets differ");
    for (int call = 0; call < 3; ++call) {
      bind(kernel)(call % 2);
      equal_bits(kernel.run(), expected[call % 2], std::string(c.name) + " call " + std::to_string(call));
    }
  }
  auto x = std::make_shared<Tensor>(std::vector<int>{32, 20}, random({32, 20}).values);
  auto y = std::make_shared<Tensor>(std::vector<int>{20, 64}, random({20, 64}).values);
  for (const TensorPtr &out : {matmul(x, y), sum(matmul(x, y), {1})}) {
    auto generated = generate(out, scalar_cuda), scalar = generated;
    auto &stage = generated.plan.stages.back();
    const int outputs = checked_numel(stage.value->shape);
    stage.schedule.transforms = {{TransformKind::Local, 0, 16}};
    if (outputs > 32) stage.schedule.transforms = {{TransformKind::Split, 0, 64}, {TransformKind::Local, 0, 8},
                                                   {TransformKind::Local, 2, 32}};
    render_test_plan(generated);
    const auto &launch = generated.launches.back();
    check(launch.shared_bytes == 0 && launch.block_x * launch.grid_x == static_cast<size_t>(outputs),
          "a block-local stage launches a thread per output");
    equal_bits(CudaJitKernel::compile(generated, shared_options(reuse)).run(),
               CudaJitKernel::compile(scalar, shared_options(reuse)).run(), "block-local stage without shared tiles");
  }
}
static void padded_tile_lanes(bool reuse) {
  HostRandom rng(211);
  using T = TransformKind;
  struct Shapes { std::vector<int> a, b; };
  const Shapes matmuls[] = {{{4, 17, 17}, {4, 17, 17}}, {{4, 32, 32}, {4, 32, 32}}, {{8, 20, 9}, {8, 9, 40}},
                            {{4, 17, 20}, {20, 33}}, {{4, 32, 2}, {4, 2, 16}}};
  size_t ran = 0;
  std::set<std::string> card;
  for (const auto &s : matmuls)
    for (int lanes : {1, 2}) {
      const auto a = host_random(rng, s.a), b = host_random(rng, s.b);
      const auto expected = host_matmul(a, b).values;
      auto generated = generate(matmul(std::make_shared<Tensor>(a.shape, a.values),
                                       std::make_shared<Tensor>(b.shape, b.values)), scalar_cuda);
      auto &stage = generated.plan.stages.at(0);
      stage.schedule = shared_tile(stage, lanes);
      const auto tile = stage.schedule;
      std::vector<StageSchedule> accepted;
      for (size_t axis = 0; axis < loop_nest(stage).axes.size(); ++axis)
        for (int amount : {2, 3, 4, 8}) {
          auto unrolled = generated;
          unrolled.plan.stages[0].schedule.transforms.push_back({T::Unroll, static_cast<int>(axis), amount});
          try {
            validate_plan(unrolled.plan, genType::CUDA);
            render_test_plan(unrolled);
          } catch (const std::invalid_argument &) {
            continue;
          }
          const std::string tag = "lanes of a " + std::to_string(16 * lanes) + " tile over " +
                                  std::to_string(s.a[0]) + "x" + std::to_string(s.a[1]) + "x" + std::to_string(s.a[2]) +
                                  " as " + schedule_text(unrolled.plan.stages[0].schedule);
          equal_bits(run_poisoned(CudaJitKernel::compile(unrolled, shared_options(reuse)), tag), expected, tag);
          accepted.push_back(unrolled.plan.stages[0].schedule);
          if (s.a == std::vector<int>{4, 17, 17} && lanes == 1 && axis == 0) card.insert(schedule_text(unrolled.plan.stages[0].schedule));
          ++ran;
        }
      for (const auto &move : schedule_moves(generated.plan, 0, genType::CUDA))
        if (move.transforms.size() == tile.transforms.size() + 1 && move.transforms.back().kind == T::Unroll)
          check(std::find(accepted.begin(), accepted.end(), move) != accepted.end(),
                "the move " + schedule_text(move) + " is a checked plan");
    }
  check(ran == 22, "unrolled padded and unpadded tiles: " + std::to_string(ran) + " plans ran, expected 22");
  check(card.size() == 2, "the batch of a padded 16x16 tile unrolls by 2 and by 4");
  struct Reduction { const char *name; std::vector<int> shape; std::vector<Transform> transforms; };
  const Reduction reductions[] = {
    {"lanes above a padded reduction tile", {6, 9, 40},
     {{T::Split, 0, 9}, {T::Pad, 1, 16}, {T::Local, 1, 16}, {T::Share, 2, 16}, {T::Unroll, 0, 3}}},
    {"lanes below a padded reduction tile", {4, 6, 30},
     {{T::Split, 0, 6}, {T::Split, 0, 2}, {T::Pad, 0, 4}, {T::Local, 0, 4}, {T::Share, 3, 16}, {T::Unroll, 2, 3}}},
  };
  for (const auto &c : reductions)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Max}) {
      const auto x = host_random(rng, c.shape);
      const std::string tag = std::string(c.name) + (kind == ReduceKind::Sum ? ", sum" : ", max");
      auto generated = generate(reduce(std::make_shared<Tensor>(x.shape, x.values), kind, std::vector<int>{2}, false), scalar_cuda);
      generated.plan.stages.at(0).schedule.transforms = c.transforms;
      render_test_plan(generated);
      equal_bits(run_poisoned(CudaJitKernel::compile(generated, shared_options(reuse)), tag),
                 host_reduce(x, kind, {2}, false).values, tag);
    }
}
static size_t tree_exact(bool reuse) {
  auto cases = numeric_cases();
  for (const auto &c : strict_schedule_cases()) cases.push_back(c.numeric);
  size_t forced = 0;
  for (const auto &c : cases) for (const auto &s : tree_configs) {
    auto inputs = host_inputs(c);
    auto generated = generate(c.build(inputs), scalar_cuda);
    size_t n = force_tree(generated, s, true);
    if (!n) continue;
    forced += n;
    auto options = shared_options(reuse);
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    auto expected = c.ref(c.inputs).values;
    for (int call = 0; call < 3; ++call)
      matches(kernel.run(), expected, c.tolerance(),
              c.name + " " + tree_label(s) + " call " + std::to_string(call));
  }
  return forced;
}
static HostTensor integer_values(HostRandom &rng, std::vector<int> shape) {
  HostTensor t{std::move(shape), {}};
  t.values.resize(host_count(t.shape));
  for (float &v : t.values) v = static_cast<float>(rng.below(17) - 8);
  return t;
}
static size_t tree_sums(bool reuse) {
  HostRandom rng(20261027);
  struct SumCase {
    const char *name; HostTensor x; ReduceKind kind; std::vector<int> axes; bool keepdims, tree;
  };
  using K = ReduceKind;
  const SumCase cases[] = {
    {"suffix sum", integer_values(rng, {33, 70}), K::Sum, {1}, false, true},
    {"prefix sum", integer_values(rng, {70, 33}), K::Sum, {0}, false, true},
    {"wide prefix sum", integer_values(rng, {40, 2048}), K::Sum, {0}, false, false},
    {"middle mean", integer_values(rng, {3, 70, 5}), K::Mean, {1}, true, true},
    {"nonadjacent sum", integer_values(rng, {4, 70, 9}), K::Sum, {0, 2}, false, true},
    {"full sum", integer_values(rng, {700, 900}), K::Sum, {0, 1}, false, true},
    {"long-row mean", integer_values(rng, {4, 65536}), K::Mean, {1}, false, true},
  };
  size_t forced = 0;
  for (const auto &c : cases) {
    auto x = std::make_shared<Tensor>(c.x.shape, c.x.values);
    auto expected = host_reduce(c.x, c.kind, c.axes, c.keepdims).values;
    auto automatic = generate(reduce(x, c.kind, c.axes, c.keepdims), {genType::CUDA});
    check(automatic.launches.size() == 1, std::string(c.name) + " one launch");
    check((groups_steps(automatic.launches[0].schedule)) == c.tree,
          std::string(c.name) + " tree policy");
    std::vector<std::pair<std::string, GeneratedKernel>> variants{{"automatic", automatic}};
    for (const auto &s : tree_configs) {
      auto g = generate(reduce(x, c.kind, c.axes, c.keepdims), scalar_cuda);
      if (!force_tree(g, s, false)) continue;
      ++forced;
      variants.emplace_back(tree_label(s), std::move(g));
    }
    for (auto &[label, g] : variants) {
      auto options = shared_options(reuse);
      auto kernel = CudaJitKernel::compile(std::move(g), options);
      for (int call = 0; call < 3; ++call)
        equal_bits(kernel.run(), expected, std::string(c.name) + " " + label + " call " + std::to_string(call));
    }
  }
  auto values = host_random(rng, {1000, 1000});
  auto x = std::make_shared<Tensor>(values.shape, values.values);
  auto kernel = CudaJitKernel::compile(sum(x), {genType::CUDA}, shared_options(true));
  check(cuda_tree(kernel.generated().plan.stages[0].schedule).value_or(CudaTree{}).blocks > 1,
        "rounded full sum splits");
  auto first = kernel.run();
  double exact = 0, magnitude = 0;
  for (float v : values.values) { exact += v; magnitude += std::fabs(v); }
  check(std::fabs(first[0] - exact) <= 1e-6 * magnitude, "rounded full sum error bound");
  for (int call = 0; call < 3; ++call) equal_bits(kernel.run(), first, "rounded full sum determinism");
  return forced;
}
static void tree_epilogues(bool reuse) {
  auto runtime = shared_options(reuse);
  auto compare = [&](const TensorPtr &root, const std::vector<float> &expected,
                     bool exact, const std::string &name) {
    auto kernel = CudaJitKernel::compile(root, {genType::CUDA}, runtime);
    auto first = kernel.run();
    if (exact) equal_bits(first, expected, name + " host reference");
    else {
      // The host library rounds log its own way: the corpus tolerance for
      // math-library cases.
      check(first.size() == expected.size(), name + " size");
      for (size_t i = 0; i < first.size(); ++i)
        check(std::isfinite(first[i]) &&
              std::fabs(first[i] - expected[i]) <= 1e-6f * (1 + std::fabs(expected[i])),
              name + " host tolerance " + std::to_string(i));
    }
    for (int call = 0; call < 3; ++call)
      equal_bits(kernel.run(), first, name + " deterministic epilogue");
  };
  HostTensor h{{3, 37}, std::vector<float>(3 * 37)};
  for (size_t i = 0; i < h.values.size(); ++i)
    h.values[i] = static_cast<float>(i % 13 + 1) / 16.0f;
  auto x = std::make_shared<Tensor>(h.shape, h.values);
  auto means = host_reduce(h, ReduceKind::Mean, {1}, true);
  auto denominator = means, ordered = means;
  for (size_t i = 0; i < means.values.size(); ++i) {
    denominator.values[i] = std::sqrt(means.values[i] + 0.25f);
    ordered.values[i] = 3.0f / (8.0f - means.values[i]);
  }
  compare(sqrt(mean(x, {1}, true) + tensor(0.25f)), denominator.values, true, "row sqrt mean");
  compare(tensor(3.0f) / (tensor(8.0f) - mean(x, {1}, true)), ordered.values, true,
          "noncommutative row epilogue");
  compare(x / sqrt(mean(x, {1}, true) + tensor(0.25f)),
          host_binary('/', h, denominator).values, true, "row epilogue then broadcast");
  auto sums = host_reduce(h, ReduceKind::Sum, {1}, true);
  for (float &v : sums.values) v = std::log(v);
  compare(log(sum(x, {1}, true)), sums.values, false, "row log sum");

  size_t specials = 0;
  for (const auto &c : strict_schedule_cases())
    if (c.numeric.name == "strict_max_specials_suffix" ||
        c.numeric.name == "strict_min_specials_prefix") {
      auto inputs = host_inputs(c.numeric);
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      for (float &v : expected) v = 2.0f / v;
      compare(tensor(2.0f) / c.numeric.build(inputs), expected, true, c.numeric.name + " epilogue");
      ++specials;
    }
  check(specials == 2, "both min/max special epilogues exercised");
  auto empty = std::make_shared<Tensor>(std::vector<int>{3, 0}, std::vector<float>{});
  compare(sqrt(sum(empty, {1}) + tensor(0.25f)), std::vector<float>(3, 0.5f), true,
          "empty-domain sum epilogue");
  compare(sqrt(mean(empty, {1}) + tensor(0.25f)),
          std::vector<float>(3, std::numeric_limits<float>::quiet_NaN()), true,
          "empty-domain mean epilogue");
  auto no_rows = std::make_shared<Tensor>(std::vector<int>{0, 64}, std::vector<float>{});
  compare(sqrt(sum(no_rows, {1}) + tensor(0.25f)), {}, true, "empty-output epilogue");

  HostTensor long_rows{{2, 65536}, std::vector<float>(2 * 65536)};
  std::vector<double> exact(2);
  for (size_t i = 0; i < long_rows.values.size(); ++i) {
    float value = 0.1f + static_cast<float>(i % 23) / 31.0f;
    long_rows.values[i] = value;
    exact[i / 65536] += value;
  }
  auto large = std::make_shared<Tensor>(long_rows.shape, long_rows.values);
  auto generated = generate(log(sum(large, {1}, true)), {genType::CUDA});
  const auto tree = cuda_tree(generated.plan.stages.at(0).schedule).value_or(CudaTree{});
  check(generated.plan.stages.size() == 1 && generated.launches.size() == 1 &&
        generated.plan.stages[0].compute->op == Op::REDUCE &&
        generated.plan.stages[0].value->op == Op::LOG && tree.blocks > 1,
        "split reduction and row log share one launch");
  auto kernel = CudaJitKernel::compile(std::move(generated), runtime);
  auto first = kernel.run();
  const double partials = static_cast<double>(tree.threads) * tree.blocks;
  const double additions = 65536.0 / partials + std::log2(partials);
  for (size_t i = 0; i < exact.size(); ++i)
    check(std::fabs(first[i] - std::log(exact[i])) <= (additions + 4 * std::log(exact[i])) * 0x1p-24,
          "split row epilogue double reference");
  for (int call = 0; call < 4; ++call)
    equal_bits(kernel.run(), first, "split row epilogue deterministic replay");
}
static void tree_metadata() {
  HostRandom rng(9);
  auto x = host_random(rng, {64, 4096}), y = host_random(rng, {40, 33});
  auto scaled = std::make_shared<Tensor>(x.shape, x.values) * tensor(0.5f);
  auto graph = sum(scaled) + sum((max)(std::make_shared<Tensor>(y.shape, y.values), {1})) +
               (max)(scaled);
  auto generated = generate(graph, {genType::CUDA});
  const StageSchedule *split = nullptr, *warp = nullptr;
  size_t split_at = 0, warp_at = 0;
  for (size_t i = 0; i < generated.launches.size(); ++i) {
    const auto &s = generated.launches[i].schedule;
    if (!groups_steps(s)) continue;
    if (cuda_tree(s)->blocks > 1 && !split) { split = &s; split_at = i; }
    if (cuda_tree(s)->threads == 32 && generated.launches[i].output_numel == 40) { warp = &s; warp_at = i; }
  }
  check(split && warp, "tree metadata fixture has a split and a one-warp launch");
  check(generated.launches[split_at].grid_x == static_cast<unsigned>(cuda_tree(*split)->blocks) &&
        generated.launches[split_at].block_x == 1024 && generated.launches[warp_at].block_x == 256 &&
        generated.launches[warp_at].grid_x == 5 && !generated.launches[warp_at].shared_bytes,
        "tree launch geometry");
  {
    auto kernel = CudaJitKernel::compile(generated, shared_options(true));
    double expected = 0;
    for (float v : x.values) expected += v * 0.5f;
    auto maxima = host_reduce(y, ReduceKind::Max, {1}, false).values;
    for (float v : maxima) expected += v;
    expected += *std::max_element(x.values.begin(), x.values.end()) * 0.5f;
    auto got = kernel.run();
    check(std::fabs(got[0] - expected) <= 1e-3 * (1 + std::fabs(expected)), "tree metadata fixture value");
  }
  using Mutation = std::function<void(GeneratedKernel &)>;
  const size_t s = split_at, w = warp_at;
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"missing tree plan", [](auto &g) { g.plan = {}; }},
    {"split grid +1", [s](auto &g) { ++g.launches[s].grid_x; }},
    {"split grid without split", [s](auto &g) { g.launches[s].grid_x = 1; }},
    {"split launch blocks", [s](auto &g) { g.launches[s].schedule.transforms.at(2).amount /= 2; }},
    {"split launch blocks 64", [s](auto &g) {
       g.launches[s].schedule.transforms.at(2).amount = 64; g.launches[s].grid_x = 64; }},
    {"split block 512", [s](auto &g) { g.launches[s].block_x = 512; }},
    {"split shared bytes", [s](auto &g) { g.launches[s].shared_bytes = 4; }},
    {"warp lanes 64", [w](auto &g) { g.launches[w].schedule.transforms.at(0).amount = 64; }},
    {"warp row threads", [w](auto &g) { g.launches[w].schedule.row_threads = 32; }},
    {"warp of 2 warps", [w](auto &g) {
       g.launches[w].schedule.transforms.push_back({TransformKind::Group, 1, 2}); }},
    {"warp grid -1", [w](auto &g) { --g.launches[w].grid_x; }},
    {"warp block 32", [w](auto &g) { g.launches[w].block_x = 32; }},
    {"warp kind scalar", [w](auto &g) { g.launches[w].schedule = {}; }},
    {"scalar launch with a group", [](auto &g) {
       for (auto &l : g.launches)
         if (l.schedule == StageSchedule{}) { l.schedule.transforms = {{TransformKind::Group, 1, 32}}; return; }
       throw std::runtime_error("tree metadata fixture has no scalar launch"); }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad, shared_options(true)); }, name);
  }
}
static void tree_negative_controls() {
  struct Mutant { const char *name, *before, *after; };
  const Mutant mutants[] = {
    {"strict_max_specials_suffix", "other_at > ", "other_at < "},
    {"strict_min_specials_prefix", "other_at > ", "other_at < "},
    {"strict_max_specials_suffix", "other != other ?", "false ?"},
    {"strict_min_specials_suffix", "other != other ?", "false ?"},
  };
  for (const auto &m : mutants) {
    bool found = false;
    for (const auto &c : strict_schedule_cases()) if (c.numeric.name == m.name) {
      found = true;
      auto inputs = host_inputs(c.numeric);
      auto generated = generate(c.numeric.build(inputs), scalar_cuda);
      check(force_tree(generated, tree_reduction_schedule(64), true) == 1, c.numeric.name + " tree mutant fixture");
      size_t replaced = 0;
      for (auto pos = generated.source.find(m.before); pos != std::string::npos;
           pos = generated.source.find(m.before, pos + std::string(m.after).size())) {
        generated.source.replace(pos, std::string(m.before).size(), m.after);
        ++replaced;
      }
      check(replaced == 2, c.numeric.name + " tree mutant anchors " + m.before);
      auto wrong = CudaJitKernel::compile(std::move(generated), shared_options(true));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " tree mutant"); },
                 c.numeric.name + " tree mutant element");
    }
    check(found, std::string(m.name) + " tree negative case found");
  }
}
static void reduction_contexts(bool reuse) {
  CudaJitOptions options; options.reuse_device_buffers = reuse;
  auto generated = mixed_reductions();
  check(current_context() == nullptr, "reduction context test starts without a current context");
  {
    CallerContexts caller;
    {
      auto k = CudaJitKernel::compile(generated, options);
      caller.preserved("reduction compile");
      auto first = k.run();
      caller.preserved("reduction run");
      equal_bits(k.run(), first, "reduction rerun");
      caller.preserved("reduction rerun");
      auto bad = generated; bad.launches[0].grid_x++;
      rejects([&] { CudaJitKernel::compile(bad, options); }, "reduction context metadata failure");
      caller.preserved("reduction metadata failure");
    }
    caller.preserved("reduction destruction");
  }
  check(current_context() == nullptr, "reduction context test leaves no current context");
}
static void automatic_tile(bool reuse) {
  auto a = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto bias = std::make_shared<Tensor>(std::vector<int>{512}, std::vector<float>(512, -0.5f));
  GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
  auto generated = generate(matmul(a, b) + bias, go);
  check(generated.launches.size() == 1 && cuda_tile_of(generated.plan.stages.at(0)) == 64 &&
            block_local(generated.launches[0].schedule),
        "automatic tiled fused dispatch");
  auto dot = host_matmul({{1, 512}, std::vector<float>(512, 1.0f)},
                        {{512, 1}, std::vector<float>(512, 1.0f)});
  auto expected = host_binary('+', dot, host_scalar(-0.5f)).values[0];
  auto options = shared_options(reuse);
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  equal_bits(kernel.run(), std::vector<float>(512 * 512, expected), "automatic tiled fused values");
}
static void automatic_aligned_tiles(bool reuse) {
  HostRandom rng(31);
  for (auto [rows, inner, columns, right, tile] :
       {std::tuple{128, 128, 128, false, 16}, {256, 128, 128, false, 32}, {16, 128, 1024, false, 16},
        {16, 128, 1024, true, 16}, {128, 128, 112, false, 0}, {128, 112, 128, false, 0}, {65, 1024, 64, false, 0},
        {128, 129, 128, false, 0}}) {
    const auto lhs = host_random(rng, {rows, inner}), rhs = host_random(rng, {inner, columns});
    const auto stored_rhs = right ? host_permute(rhs, {1, 0}) : rhs;
    auto x = std::make_shared<Tensor>(lhs.shape, lhs.values);
    auto y = std::make_shared<Tensor>(stored_rhs.shape, stored_rhs.values);
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
    auto generated = generate(matmul(x, right ? transpose(y) : y), go);
    const std::string tag = "automatic tile under the size threshold " + std::to_string(rows) + "x" +
                            std::to_string(inner) + "x" + std::to_string(columns) + (right ? " right view" : "");
    check(cuda_tile_of(generated.plan.stages.back()) == tile &&
              generated.launches.size() == (right ? 2u : 1u),
          tag + (tile ? " takes the " + std::to_string(tile) + " tile" : " stays scalar"));
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    equal_bits(run_poisoned(kernel, tag), host_matmul(lhs, rhs).values, tag);
  }
}
static void automatic_view_tiles(bool reuse) {
  HostRandom rng(29);
  const int m = 520, k = 500, n = 517;
  const auto a = host_random(rng, {m, k}), b = host_random(rng, {k, n});
  const auto expected = host_matmul(a, b).values;
  for (bool left : {false, true})
    for (bool right : {false, true}) {
      if (!left && !right) continue;
      const auto stored_a = left ? host_permute(a, {1, 0}) : a;
      const auto stored_b = right ? host_permute(b, {1, 0}) : b;
      auto x = std::make_shared<Tensor>(stored_a.shape, stored_a.values);
      auto y = std::make_shared<Tensor>(stored_b.shape, stored_b.values);
      GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
      auto generated = generate(matmul(left ? transpose(x) : x, right ? transpose(y) : y), go);
      const std::string tag = std::string("automatic view tile") + (left ? " lhs" : "") + (right ? " rhs" : "");
      check(generated.launches.size() == 1 && tiled_schedule(generated.launches[0].schedule) &&
            generated.launches[0].grid_x == 81 &&
            generated.launches[0].read_buffers == std::vector<size_t>{0, 1}, tag + " reads in place");
      auto options = shared_options(reuse);
      auto kernel = CudaJitKernel::compile(std::move(generated), options);
      equal_bits(kernel.run(), expected, tag);
    }
  const auto square = host_random(rng, {m, m});
  const auto stored = host_permute(square, {1, 0});
  auto view = transpose(std::make_shared<Tensor>(stored.shape, stored.values));
  GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
  auto generated = generate(matmul(view, view), go);
  check(generated.launches.size() == 1 && tiled_schedule(generated.launches[0].schedule) &&
        generated.launches[0].grid_x == 81, "automatic view tile of one view on both sides reads in place");
  auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
  equal_bits(kernel.run(), host_matmul(square, square).values, "automatic view tile of one view on both sides");
  for (auto [rows, inner, columns, tile] : {std::tuple{64, 1024, 1024, 32}, {64, 4096, 64, 16}, {24, 1024, 1024, 16},
                                             {32, 1024, 32, 16}, {128, 1024, 128, 16}, {64, 32768, 16, 16}}) {
    const auto lhs = host_random(rng, {rows, inner}), rhs = host_random(rng, {inner, columns});
    const auto stored_lhs = host_permute(lhs, {1, 0});
    auto x = std::make_shared<Tensor>(stored_lhs.shape, stored_lhs.values);
    auto y = std::make_shared<Tensor>(rhs.shape, rhs.values);
    auto copied = generate(matmul(transpose(x), y), go);
    const std::string tag = "automatic copy of a transposed left operand " + std::to_string(rows) + "x" +
                            std::to_string(inner) + "x" + std::to_string(columns);
    check(copied.launches.size() == 2 && cuda_tile_of(copied.plan.stages.at(1)) == tile, tag + " tiles the copy");
    auto copied_kernel = CudaJitKernel::compile(std::move(copied), shared_options(reuse));
    equal_bits(run_poisoned(copied_kernel, tag), host_matmul(lhs, rhs).values, tag);
  }
}
static void automatic_wide_left_views(bool reuse) {
  HostRandom rng(41);
  for (auto [batches, rows, inner, columns] : {std::tuple{1, 784, 512, 64}, {8, 64, 512, 64}}) {
    const std::vector<int> lhs_shape = batches == 1 ? std::vector<int>{rows, inner} : std::vector<int>{batches, rows, inner};
    const std::vector<int> rhs_shape = batches == 1 ? std::vector<int>{inner, columns} : std::vector<int>{batches, inner, columns};
    const auto lhs = host_random(rng, lhs_shape), rhs = host_random(rng, rhs_shape);
    const auto stored_lhs = host_permute(lhs, batches == 1 ? std::vector<int>{1, 0} : std::vector<int>{0, 2, 1});
    auto x = std::make_shared<Tensor>(stored_lhs.shape, stored_lhs.values);
    auto y = std::make_shared<Tensor>(rhs.shape, rhs.values);
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
    auto generated = generate(matmul(transpose(x), y), go);
    const std::string tag = "automatic 32x32 tile over a left view " + std::to_string(batches) + "x" +
                            std::to_string(rows) + "x" + std::to_string(inner) + "x" + std::to_string(columns);
    check(generated.launches.size() == 1 && cuda_tile_of(generated.plan.stages.at(0)) == 32, tag + " reads in place");
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    equal_bits(run_poisoned(kernel, tag), host_matmul(lhs, rhs).values, tag);
  }
}
static void automatic_batched_right_views(bool reuse) {
  HostRandom rng(43);
  const int h = 4, t = 128, d = 32, qh = 8, qt = 64;
  const auto a = host_random(rng, {h, 64, 256}), b = host_random(rng, {h, 64, 256});
  const auto probs = host_random(rng, {h, t, t}), v = host_random(rng, {t, h * d});
  const auto q = host_random(rng, {qt, qh * d}), k = host_random(rng, {qt, qh * d});
  auto input = [](const HostTensor &x) { return std::make_shared<Tensor>(x.shape, x.values); };
  auto host_heads = [&](const HostTensor &x, int heads) {
    const int rows = x.shape[0];
    return host_permute({{rows, heads, d}, x.values}, {1, 0, 2});
  };
  auto heads = [&](const HostTensor &x, int heads) {
    return permute(reshape(input(x), {x.shape[0], heads, d}), {1, 0, 2});
  };
  const std::tuple<const char *, std::shared_ptr<Tensor>, HostTensor, int> cases[] = {
      {"a @ transpose(b)", matmul(input(a), transpose(input(b))), host_matmul(a, host_permute(b, {0, 2, 1})), 16},
      {"PV", matmul(input(probs), heads(v, h)), host_matmul(probs, host_heads(v, h)), 16},
      {"QK^T", matmul(heads(q, qh), transpose(heads(k, qh))),
       host_matmul(host_heads(q, qh), host_permute(host_heads(k, qh), {0, 2, 1})), 32}};
  for (const auto &[what, root, expected, tile] : cases) {
    const std::string tag = std::string("automatic batched tile under the size threshold over ") + what;
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
    auto generated = generate(root, go);
    check(generated.launches.size() == 1 && cuda_tile_of(generated.plan.stages.at(0)) == tile,
          tag + " reads the views in place");
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    equal_bits(run_poisoned(kernel, tag), expected.values, tag);
  }
}
static void automatic_batched_tiles(bool reuse) {
  HostRandom rng(37);
  const int t = 260, h = 4, d = 64;
  const auto xq = host_random(rng, {t, h * d}), xk = host_random(rng, {t, h * d}),
             xv = host_random(rng, {t, h * d}), probs = host_random(rng, {h, t, t}),
             left = host_random(rng, {2, 1, 128, 256}), right = host_random(rng, {3, 256, 128});
  auto host_heads = [&](const HostTensor &x) { return host_permute({{t, h, d}, x.values}, {1, 0, 2}); };
  auto input = [](const HostTensor &x) { return std::make_shared<Tensor>(x.shape, x.values); };
  auto heads = [&](const HostTensor &x) { return permute(reshape(input(x), {t, h, d}), {1, 0, 2}); };
  struct Case { std::string name; std::shared_ptr<Tensor> root; HostTensor expected; int tile; };
  const Case cases[] = {
      {"QK^T", matmul(heads(xq), transpose(heads(xk))),
       host_matmul(host_heads(xq), host_permute(host_heads(xk), {0, 2, 1})), 64},
      {"PV", matmul(input(probs), heads(xv)), host_matmul(probs, host_heads(xv)), 16},
      {"broadcast", matmul(input(left), input(right)), host_matmul(left, right), 64}};
  for (const auto &c : cases) {
    const std::string tag = "automatic batched tile " + c.name;
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
    auto g = generate(c.root, go);
    const uint32_t blocks = c.name == "QK^T" ? 100 : c.name == "PV" ? 272 : 24;
    check(g.launches.size() == 1 && cuda_tile_of(g.plan.stages.at(0)) == c.tile &&
              g.launches[0].grid_x == blocks && g.launches[0].block_x == 256,
          tag + " selects its tile without a copy");
    auto context = CudaContext::create();
    CudaJitOptions options; options.context = context; options.reuse_device_buffers = reuse;
    auto kernel = CudaJitKernel::compile(g, options);
    std::vector<CudaDeviceBuffer> buffers;
    std::vector<CudaDeviceInput> args;
    buffers.reserve(g.bindings.size());
    for (const auto &b : g.bindings) if (b.role == BufferRole::Input) {
      buffers.push_back(context.allocate(b.shape));
      buffers.back().upload(std::as_const(*b.input).values());
      args.push_back({b.argument_index, &buffers.back()});
    }
    auto out = context.allocate(g.bindings.back().shape);
    equal_bits(poisoned(g.bindings.back().numel, tag, [&](std::span<float> host) {
      out.upload(host); kernel.run_device(args, out); out.download(host);
    }), c.expected.values, tag);
  }
}
static void small_view_tiles(bool reuse) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  HostRandom rng(31);
  auto a = host_random(rng, {33, 40}), b = host_random(rng, {37, 40});
  a.values[3] = std::numeric_limits<float>::quiet_NaN();
  a.values[40 + 7] = inf;
  std::fill_n(a.values.begin() + 2 * 40, 40, -0.0f);
  b.values[4 * 40 + 9] = -inf;
  std::fill_n(b.values.begin() + 6 * 40, 40, -0.0f);
  const auto at = host_permute(a, {1, 0}), bt = host_permute(b, {1, 0});
  auto x = std::make_shared<Tensor>(a.shape, a.values), y = std::make_shared<Tensor>(b.shape, b.values);
  auto xt = std::make_shared<Tensor>(at.shape, at.values), yt = std::make_shared<Tensor>(bt.shape, bt.values);
  for (bool left : {false, true}) {
    std::vector<float> baseline;
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const bool tile = mode != ScheduleMode::Baseline;
      const std::string tag = std::string("small view tile ") + (left ? "lhs " : "rhs ") +
                              std::to_string(int(mode));
      GenerateOptions go{genType::CUDA}; go.schedule = mode;
      auto generated = generate(left ? matmul(transpose(xt), yt) : matmul(x, transpose(y)), go);
      check(generated.launches.size() == (tile ? 1u : 2u) &&
            tiled_schedule(generated.launches.back().schedule) == tile,
            tag + " copies the transposed operand only in Baseline");
      auto options = shared_options(reuse);
      auto values = CudaJitKernel::compile(std::move(generated), options).run();
      if (!tile) {
        baseline = std::move(values);
        check(std::isnan(baseline[0]) && std::any_of(baseline.begin(), baseline.end(),
                  [](float v) { return std::isinf(v); }) && std::isfinite(baseline[5 * 37 + 3]),
              tag + " exercises NaN, infinities and finite values");
      } else {
        equal_bits(values, baseline, tag + " matches Baseline");
      }
    }
  }
}
static void view_tiles(bool reuse, int tile) {
  size_t cases = 0;
  for (const auto &c : schedule_cases()) {
    const auto &name = c.numeric.name;
    if (!name.starts_with("schedule_view_")) continue;
    ++cases;
    auto inputs = host_inputs(c.numeric);
    ComputationGraph graph;
    auto plan = in_place_views(
        plan_stages(graph.lower(c.numeric.build(inputs)), genType::C, ScheduleMode::Baseline));
    size_t tiles = 0;
    for (auto &stage : plan.stages)
      if (test_tile_legal(stage)) {
        stage.schedule = shared_tile(stage, tile / 16);
        ++tiles;
      }
    check(tiles == c.tiled_stages, name + " view tile count");
    GenerateOptions go{genType::CUDA}; go.kernel_name = name;
    auto generated = kernel_detail::render_plan(std::move(plan), go);
    auto options = shared_options(reuse);
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    exercise_inputs(kernel, c.numeric, inputs, equal_bits, check);
  }
  check(cases == 10, "every view schedule case tiled");
}
static void tile_negative_controls() {
  struct Mutant {
    const char *name;
    std::function<bool(std::string &)> mutate;
  };
  auto rewrite = [](std::string pattern, std::string format) {
    return [=](std::string &source) {
      const std::regex expression(pattern);
      if (!std::regex_search(source, expression)) return false;
      source = std::regex_replace(source, expression, format);
      return true;
    };
  };
  auto in_epilogue = [](std::string before, std::string after) {
    return [=](std::string &source) {
      auto pos = source.rfind("__syncthreads();");
      if (pos == std::string::npos) return false;
      bool found = false;
      while ((pos = source.find(before, pos)) != std::string::npos) {
        source.replace(pos, before.size(), after);
        pos += after.size();
        found = true;
      }
      return found;
    };
  };
  const std::string product = R"(float (v\d+) = __fmul_rn\((v\d+), (v\d+)\);(\s+float (v\d+) = v\d+;\s+float v\d+ = ))";
  const std::string steps = R"(#pragma unroll 16(\s+)for \(int (i\d+) = 0; \2 < (\d+); \2\+\+\))";
  const Mutant mutants[] = {
    {"schedule_no_fma", rewrite(product + R"(__fadd_rn\(\5, \1\);)",
                                "float $1 = __fmul_rn($2, $3);$4__fmaf_rn($2, $3, $5);")},
    {"schedule_cancellation", rewrite(steps, "#pragma unroll 16$1for (int $2 = $3 - 1; $2 >= 0; $2--)")},
    {"schedule_tile_17", rewrite(steps, "#pragma unroll 16$1for (int $2 = 0; $2 < $3 - 1; $2++)")},
    {"schedule_subnormal", rewrite(product, "float $1 = test_ftz(__fmul_rn($2, $3));$4")},
    {"schedule_bias_1_right", in_epilogue("__fadd_rn(", "__fsub_rn(")},
    {"schedule_signed_zero", in_epilogue("__uint_as_float(0x80000000u)", "__uint_as_float(0x00000000u)")},
    {"schedule_relu_signed_zero", in_epilogue(" > __uint_as_float(0x00000000u) || ",
                                              " >= __uint_as_float(0x00000000u) || ")},
    {"schedule_epilogue_order", rewrite(R"(__fsub_rn\(([^(),]+), ([^(),]+)\))", "__fsub_rn($2, $1)")},
    {"schedule_leaky_relu", in_epilogue("? __uint_as_float(0x3f800000u) : __uint_as_float(0x3e000000u)",
                                        "? __uint_as_float(0x3e000000u) : __uint_as_float(0x3f800000u)")},
  };
  for (int tile : {16, 64}) for (const auto &mutation : mutants) {
    bool found = false;
    for (const auto &c : schedule_cases()) if (c.numeric.name == mutation.name) {
      found = true;
      Tensors inputs;
      for (const auto &h : c.numeric.inputs)
        inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Default;
      auto generated = force_test_tiles(generate(c.numeric.build(inputs), options), tile);
      check(generated.launches.size() == 1, c.numeric.name + " mutant runs one tiled launch");
      check(mutation.mutate(generated.source), c.numeric.name + " mutant anchor");
      if (c.numeric.name == "schedule_subnormal")
        generated.source = "__device__ float test_ftz(float x) { unsigned b = __float_as_uint(x); "
                           "return __uint_as_float((b & 0x7f800000u) ? b : b & 0x80000000u); }\n" + generated.source;
      auto wrong = CudaJitKernel::compile(std::move(generated), shared_options(true));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " mutant"); },
                 c.numeric.name + " mutant element");
    }
    check(found, std::string(mutation.name) + " negative case found");
  }
}
static size_t scatter_oracle(const std::vector<NumericCase> &cases, bool reuse) {
  size_t compared = 0;
  auto compare = [&](const TensorPtr &output, const HostTensor &want, float tolerance,
                     const std::string &name, bool optimize) {
    GenerateOptions go{genType::CUDA};
    go.optimize = optimize;
    go.kernel_name = "scatter_oracle";
    auto rows = generate(output, go);
    auto per_element = rows;
    size_t forced = 0;
    for (size_t i = 0; i < rows.plan.stages.size(); ++i) {
      auto &stage = rows.plan.stages[i];
      if (!stage.compute || stage.compute != stage.value || !checked_numel(stage.value->shape) ||
          (stage.compute->op != Op::SCATTER && stage.compute->op != Op::SCATTER_ADD))
        continue;
      stage.schedule = {ScheduleKind::CudaScatter};
      per_element.plan.stages[i].schedule = {};
      ++forced;
    }
    if (!forced) return;
    render_test_plan(rows);
    render_test_plan(per_element);
    const auto got = CudaJitKernel::compile(std::move(rows), shared_options(reuse)).run();
    const auto expected = CudaJitKernel::compile(std::move(per_element), shared_options(reuse)).run();
    check(got.size() == expected.size(), name + " scatter size");
    for (size_t i = 0; i < got.size(); ++i)
      check(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(expected[i]),
            name + " CUDA scatter bits " + std::to_string(i));
    matches(got, want.values, tolerance, name + " CUDA scatter");
    ++compared;
  };
  for (const auto &c : cases)
    for (bool optimize : {false, true}) {
      Tensors inputs;
      for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      compare(c.build(inputs), c.ref(c.inputs), c.tolerance(), c.name, optimize);
    }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  HostRandom rng(43);
  struct Wide { std::vector<int> table, ids; int axis; };
  for (const Wide &w : {Wide{{3, 600}, {40}, 0}, Wide{{2, 3, 2, 260}, {5, 7}, 1}})
    for (bool accumulate : {false, true}) {
      HostTensor table = host_random(rng, w.table), ids{w.ids, {}};
      table.values[1] = -0.0f;
      table.values[2] = nan;
      for (size_t i = 0; i < host_count(w.ids); ++i)
        ids.values.push_back(i % 9 == 4 ? -1.0f : i % 11 == 6 ? 2.5f : static_cast<float>(i % 2));
      auto values_shape = w.table;
      values_shape.erase(values_shape.begin() + w.axis);
      values_shape.insert(values_shape.begin() + w.axis, w.ids.begin(), w.ids.end());
      HostTensor values = host_random(rng, values_shape);
      values.values[3] = nan;
      auto t = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
      auto output = accumulate ? scatter_add(t(table), t(ids), t(values), w.axis)
                               : scatter(t(table), t(ids), t(values), w.axis);
      compare(output, host_scatter(table, ids, values, w.axis, accumulate), 0.0f,
              std::string(accumulate ? "scatter_add" : "scatter") + " wide rows", true);
    }
  return compared;
}

static size_t walk_oracle(const std::vector<NumericCase> &cases, bool reuse) {
  size_t compared = 0;
  struct Walked {
    GeneratedKernel walk, scalar;
    size_t forced = 0;
  };
  auto walked = [&](const TensorPtr &output, bool optimize) {
    GenerateOptions go{genType::CUDA};
    go.optimize = optimize;
    go.kernel_name = "walk_oracle";
    Walked w{generate(output, go), {}};
    w.scalar = w.walk;
    for (size_t i = 0; i < w.walk.plan.stages.size(); ++i) {
      auto &stage = w.walk.plan.stages[i];
      if (stage.compute && stage.compute == stage.value && checked_numel(stage.value->shape) &&
          (stage.compute->op == Op::SCATTER || stage.compute->op == Op::SCATTER_ADD)) {
        stage.schedule = {ScheduleKind::CudaWalk};
        w.scalar.plan.stages[i].schedule = {};
        ++w.forced;
      }
    }
    render_test_plan(w.walk);
    render_test_plan(w.scalar);
    return w;
  };
  auto exact = [&](const std::vector<float> &got, const std::vector<float> &scalar,
                   const std::vector<float> &want, float tolerance, const std::string &name) {
    check(got.size() == want.size() && got.size() == scalar.size(), name + " size");
    for (size_t i = 0; i < got.size(); ++i) {
      check(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(scalar[i]),
            name + " scalar bits " + std::to_string(i));
      check(host_matches(got[i], want[i], tolerance), name + " host element " + std::to_string(i));
    }
  };
  fails_with([&] { exact({0.0f}, {0.0f}, {-0.0f}, 0.0f, "walk check: +0 for -0"); },
             "walk check: +0 for -0 host element");
  auto run = [&](GeneratedKernel k) { return CudaJitKernel::compile(std::move(k), shared_options(reuse)).run(); };
  for (const auto &c : cases)
    for (bool optimize : {false, true}) {
      Tensors inputs;
      for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      auto w = walked(c.build(inputs), optimize);
      if (!w.forced) continue;
      exact(run(w.walk), run(w.scalar), c.ref(c.inputs).values, c.tolerance(), c.name + " CUDA walk");
      ++compared;
    }
  const float nan = std::numeric_limits<float>::quiet_NaN();
  HostRandom rng(47);
  struct Narrow { std::vector<int> table, ids; int axis = 0; };
  for (const Narrow &n : {Narrow{{4099, 1}, {300}}, Narrow{{6000, 2}, {1000}}, Narrow{{2048, 8}, {16, 16}},
                          Narrow{{37, 3}, {64}}, Narrow{{512, 4}, {0}}, Narrow{{3, 4099}, {300}, 1},
                          Narrow{{5, 600, 2}, {200}, 1}, Narrow{{2, 3, 2048, 4}, {16, 16}, 2}})
    for (bool accumulate : {false, true}) {
      HostTensor table = host_random(rng, n.table), ids{n.ids, {}};
      table.values[1] = -0.0f;
      table.values[2] = nan;
      const int rows = n.table[n.axis];
      const float strays[] = {-1.0f, static_cast<float>(rows), 2.5f, nan, -0.0f};
      for (size_t p = 0; p < host_count(n.ids); ++p)
        ids.values.push_back(p % 7 == 6 ? strays[p / 7 % 5] : static_cast<float>(p * 5 % 3 + rows / 2 * (p % 2)));
      std::vector<int> values_shape(n.table.begin(), n.table.begin() + n.axis);
      values_shape.insert(values_shape.end(), n.ids.begin(), n.ids.end());
      values_shape.insert(values_shape.end(), n.table.begin() + n.axis + 1, n.table.end());
      HostTensor values = host_random(rng, values_shape);
      if (!values.values.empty()) values.values[3] = nan;
      auto t = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
      auto output = accumulate ? scatter_add(t(table), t(ids), t(values), n.axis)
                               : scatter(t(table), t(ids), t(values), n.axis);
      auto w = walked(output, true);
      const std::string name = std::string(accumulate ? "scatter_add" : "scatter") + " narrow " +
                               shape_to_str(n.table) + " along " + std::to_string(n.axis);
      check(w.forced == 1, name + " runs a CUDA walk");
      const auto want = host_scatter(table, ids, values, n.axis, accumulate).values;
      const auto scalar = run(w.scalar);
      if (accumulate && host_count(n.ids) == 1000) {
        auto lost = w.walk;
        const auto add = lost.source.find("__fadd_rn(");
        check(add != std::string::npos, name + " walk adds with __fadd_rn");
        lost.source.replace(add, 10, "__fmul_rn(");
        fails_with([&] { exact(run(std::move(lost)), scalar, want, 0.0f, name + " mutant"); },
                   name + " mutant scalar bits");
      }
      exact(run(std::move(w.walk)), scalar, want, 0.0f, name + " CUDA walk");
      ++compared;
    }
  struct Taken { std::vector<int> table, ids; int axis; };
  for (const Taken &n : {Taken{{8, 50257}, {256}, 1}, Taken{{32000, 8}, {16}, 0}}) {
    HostTensor table = host_random(rng, n.table), ids{n.ids, {}};
    table.values[1] = -0.0f;
    const int rows = n.table[n.axis];
    for (size_t p = 0; p < host_count(n.ids); ++p)
      ids.values.push_back(static_cast<float>(p * 7919 % std::max(1, rows / 3)));
    std::vector<int> values_shape(n.table.begin(), n.table.begin() + n.axis);
    values_shape.insert(values_shape.end(), n.ids.begin(), n.ids.end());
    values_shape.insert(values_shape.end(), n.table.begin() + n.axis + 1, n.table.end());
    HostTensor values = host_random(rng, values_shape);
    auto t = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
    GenerateOptions go{genType::CUDA};
    go.kernel_name = "walk_rule";
    auto chosen = generate(scatter_add(t(table), t(ids), t(values), n.axis), go);
    const std::string name = "scatter_add " + shape_to_str(n.table) + " along " + std::to_string(n.axis) + " with " +
                             std::to_string(host_count(n.ids)) + " ids";
    check(chosen.plan.stages.back().schedule.kind == ScheduleKind::CudaWalk, name + ": Default takes the walk");
    auto scalar = chosen;
    scalar.plan.stages.back().schedule = {};
    render_test_plan(scalar);
    exact(run(std::move(chosen)), run(std::move(scalar)), host_scatter(table, ids, values, n.axis, true).values,
          0.0f, name + " Default's walk");
    ++compared;
  }
  return compared;
}

static void unwritten_output_control() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4096}, std::vector<float>(4096, 1.0f));
  auto good = generate(x * tensor(0.0f), {genType::CUDA});
  auto silent = good;
  auto body = silent.source.find('{', silent.source.find("__global__ void"));
  check(body != std::string::npos, "unwritten output fixture");
  silent.source.insert(body + 1, " return; ");
  const std::vector<float> zeros(4096, 0.0f);
  for (bool reuse : {false, true}) {
    equal_bits(CudaJitKernel::compile(good, shared_options(reuse)).run(), zeros, "unwritten output reference");
    auto wrong = CudaJitKernel::compile(silent, shared_options(reuse));
    fails_with([&] { equal_bits(wrong.run(), zeros, "unwritten output"); }, "unwritten output element");
  }
}
// The host math library cannot reproduce CUDA's erff, tanhf or expf, so a
// math-library epilogue in a forced tile must match Baseline's separate scalar
// stage on the same device, bit for bit, through specials and partial tiles.
static void tiled_epilogue_oracle(bool reuse) {
  HostRandom rng(41);
  const float inf = std::numeric_limits<float>::infinity();
  const std::pair<const char *, std::function<TensorPtr(const TensorPtr &)>> activations[] = {
    {"gelu", [](const TensorPtr &x) { return nn::gelu(x); }},
    {"gelu_tanh", [](const TensorPtr &x) { return nn::gelu_tanh(x); }},
    {"tanh", [](const TensorPtr &x) { return tanh(x); }},
    {"silu", [](const TensorPtr &x) { return nn::silu(x); }},
  };
  size_t runs = 0;
  for (const auto &lhs : {std::vector<int>{33, 40}, std::vector<int>{2, 33, 40}}) {
    auto a = host_random(rng, lhs), b = host_random(rng, {40, 37}), bias = host_random(rng, {37});
    a.values[0] = std::numeric_limits<float>::quiet_NaN();
    a.values[40] = inf;
    a.values[80] = -inf;
    std::fill_n(a.values.begin() + 120, 40, -0.0f);
    const float specials[] = {-0.0f, 0.0f, std::bit_cast<float>(0x00000001u), inf, -inf, 30.0f, -30.0f};
    std::copy(std::begin(specials), std::end(specials), bias.values.begin());
    Tensors inputs;
    for (const auto *h : {&a, &b, &bias}) inputs.push_back(std::make_shared<Tensor>(h->shape, h->values));
    for (const auto &[name, activation] : activations) {
      auto output = activation(matmul(inputs[0], inputs[1]) + inputs[2]);
      GenerateOptions baseline_options{genType::CUDA}; baseline_options.schedule = ScheduleMode::Baseline;
      CudaJitOptions options; options.reuse_device_buffers = reuse;
      auto expected = CudaJitKernel::compile(generate(output, baseline_options), options).run();
      for (int tile : {16, 64}) {
        const std::string tag = std::string(name) + " tiled epilogue " + std::to_string(lhs.size()) + "D tile" +
                                std::to_string(tile);
        GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
        auto generated = force_test_tiles(generate(output, go), tile);
        check(generated.launches.size() == 1 &&
              tiled_schedule(generated.launches[0].schedule), tag + " one tiled launch");
        auto kernel = CudaJitKernel::compile(std::move(generated), options);
        equal_bits(run_poisoned(kernel, tag), expected, tag);
        ++runs;
      }
    }
  }
  check(runs == 16, "every activation, shape and tile ran");
}
static void tiled_metadata() {
  auto a = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 2.0f));
  GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Default;
  auto generated = force_test_tiles(generate(matmul(a, b) + tensor(0.5f), options));
  check(generated.launches.size() == 1 && tiled_schedule(generated.launches[0].schedule),
        "tiled metadata fixture");
  using Mutation = std::function<void(GeneratedKernel &)>;
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"unknown launch schedule", [](auto &g) { g.launches[0].schedule.kind = static_cast<ScheduleKind>(99); }},
    {"launch plan mismatch", [](auto &g) { g.launches[0].schedule = {}; }},
    {"shared memory bytes", [](auto &g) { ++g.launches[0].shared_bytes; }},
    {"missing shared memory", [](auto &g) { g.launches[0].shared_bytes = 0; }},
    {"tiled grid", [](auto &g) { ++g.launches[0].grid_x; }},
    {"tiled block", [](auto &g) { g.launches[0].block_x = 128; }},
    {"tiled missing read", [](auto &g) { g.launches[0].read_buffers.pop_back(); }},
    {"tiled unsorted reads", [](auto &g) { std::reverse(g.launches[0].read_buffers.begin(), g.launches[0].read_buffers.end()); }},
    {"tiled output capacity", [](auto &g) { ++g.bindings.back().numel; }},
    {"tiled destination", [](auto &g) { g.launches[0].destination_buffer = 0; }},
    {"forged plan compute", [](auto &g) { g.plan.stages[0].compute = std::make_shared<IOp>(*g.plan.stages[0].compute); }},
    {"missing plan compute", [](auto &g) { g.plan.stages[0].compute.reset(); }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad, shared_options(true)); }, name);
  }
}
static void compile_timeout() {
  const auto generated=generate(tensor({3},{1,2,3})+tensor(2.0f),{genType::CUDA});
  std::cout<<"compile_timeout: "<<(cuda_detail::nvrtc_stops_compiles()
      ? "NVRTC can stop a compile; checking that it stops a slow one"
      : "NVRTC cannot stop a compile; checking that a timeout is refused")<<'\n';
  if(!cuda_detail::nvrtc_stops_compiles()) {
    CudaJitOptions options; options.compile_timeout=std::chrono::seconds(60);
    rejects<std::invalid_argument>([&]{CudaJitKernel::compile(generated,options);},
                                   "a compile_timeout NVRTC cannot keep");
    return;
  }
  auto heavy=generated; heavy.source+=kernel_nvrtc_compiles_for_minutes();
  CudaJitOptions options; options.compile_timeout=std::chrono::milliseconds(200);
  const auto start=std::chrono::steady_clock::now();
  const auto message=rejects<std::runtime_error>([&]{CudaJitKernel::compile(heavy,options);},"a compile past its timeout");
  const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  check(message.find("compile_timeout")!=std::string::npos,"the error names compile_timeout: "+message);
  check(seconds<60,"NVRTC stops near the timeout, not at the end of the compile: "+std::to_string(seconds)+" s");
  options.compile_timeout=std::chrono::seconds(60);
  equal_bits(CudaJitKernel::compile(generated,options).run(),{3,4,5},"a compile within its timeout");
  options.compile_timeout=std::chrono::milliseconds(0);
  rejects<std::invalid_argument>([&]{CudaJitKernel::compile(generated,options);},"a zero compile_timeout");
  CompileOptions cpu{Device::cpu()}; cpu.cuda.compile_timeout=std::chrono::seconds(1);
  rejects<std::invalid_argument>([&]{Kernel::compile(tensor({3},{1,2,3})+tensor(2.0f),cpu);},
                                 "a CUDA compile_timeout on the CPU");
}
int main(int argc,char **argv) {
  static_assert(!std::is_copy_constructible_v<CudaJitKernel>);
  static_assert(std::is_nothrow_move_constructible_v<CudaJitKernel>);
  static_assert(std::is_nothrow_move_assignable_v<CudaJitKernel>);
  try {
    bool required=false, schedule_only=false;
    for(int i=1;i<argc;++i) {
      if(std::string(argv[i])=="--require") required=true;
      else if(std::string(argv[i])=="--schedule-only") schedule_only=true;
      else if(std::string(argv[i])=="--nvrtc-cache" && i+1<argc)
        nvrtc_cache=std::filesystem::path(argv[++i])/
            ("run-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
      else throw std::runtime_error("unknown argument: "+std::string(argv[i]));
    }
    struct Cleanup {
      ~Cleanup() { std::error_code ignored; if(!nvrtc_cache.empty()) std::filesystem::remove_all(nvrtc_cache,ignored); }
    } cleanup;
    auto available=CudaJitKernel::availability();
    if(!available.available) {std::cout<<available.reason<<'\n'; return required?1:77;}
    cuda_detail::test::assume_driver_version(1000);
    const auto probed=CudaJitKernel::availability();
    {
      cuda_detail::test::ScopedDriverProbe probe;
      const auto again=CudaJitKernel::availability();
      check(again.available && !probe.counters().calls[static_cast<size_t>(cuda_detail::test::DriverCall::Compile)],
            "a conclusive probe runs once per device");
    }
    cuda_detail::test::assume_driver_version(std::nullopt);
    check(probed.available,"a driver older than NVRTC that loads its PTX stays available: "+probed.reason);
    cuda_detail::test::poison_device_memory(true);
    if (!schedule_only) for(bool reuse:{false,true}) contexts(reuse);
    if (!schedule_only) compile_timeout();
    if (!schedule_only) std::cout<<"CUDA context stacks: 2 reuse modes, "<<checks<<" checks passed\n";
    ConstantDivisionHardwareTests::run();
    if (!schedule_only) ConstantTieHardwareTests::run();
    if (!schedule_only) NanAndSignedZeroHardwareTests::run();
    size_t runs=0, reductions=0, trees=0, failures=0; auto cases=numeric_cases(); auto schedules=schedule_cases();
    std::set<std::string> reordered;
    auto stricts=strict_schedule_cases();
    for(bool reuse:{false,true}) {
      if (!schedule_only) api(reuse);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for(bool optimize:{false,true}) if (!schedule_only) for(const auto &c:cases)
          each_case(failures, c.name + (mode == ScheduleMode::Baseline ? " baseline" : " default") +
                                  (optimize ? " optimized" : "") + (reuse ? " reused" : ""), [&] {
        Tensors inputs;
        for(const auto &h:c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape,h.values));
        GenerateOptions go{genType::CUDA}; go.optimize=optimize; go.schedule=mode; go.kernel_name="test_"+c.name;
        auto options=shared_options(reuse);
        auto generated=generate(c.build(inputs),go);
        if(std::any_of(generated.plan.stages.begin(),generated.plan.stages.end(),reassociates))
          reordered.insert(c.name);
        auto k=CudaJitKernel::compile(generated,options);
        const auto first=k.run();
        matches(first,c.ref(c.inputs).values,c.tolerance(),c.name,reordered_sum_bound(generated.plan));
        equal_bits(k.run(),first,c.name+" repeat");
        ++runs;
      });
      if (!schedule_only) {
        const size_t scattered = scatter_oracle(cases, reuse);
        check(scattered == 48, "CUDA scatter kernels: " + std::to_string(scattered));
        runs += scattered;
        const size_t walked = walk_oracle(cases, reuse);
        check(walked == 62, "CUDA walk kernels: " + std::to_string(walked));
        runs += walked;
      }
      automatic_tile(reuse);
      automatic_aligned_tiles(reuse);
      tiled_epilogue_oracle(reuse);
      for (int tile : {16, 64}) view_tiles(reuse, tile);
      automatic_view_tiles(reuse);
      automatic_wide_left_views(reuse);
      automatic_batched_right_views(reuse);
      automatic_batched_tiles(reuse);
      small_view_tiles(reuse);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (bool optimize : {false, true}) for (const auto &c : schedules)
          for (int tile : {16, 64}) {
            scheduled_case(c, optimize, mode, reuse, tile);
            ++runs;
          }
      for (bool optimize : {false, true}) for (const auto &c : stricts) {
        reductions += strict_case(c, optimize, reuse);
        ++runs;
      }
      if (!schedule_only) runs += corpus_reductions(cases, reuse);
      runs += automatic_reductions(reuse);
      thread_block_reductions(reuse);
      runs += reduction_tiles(reuse);
      size_t exact_trees = 0, sum_trees = 0, automatic_specials = 0;
      for (const auto &c : stricts) {
        if (c.numeric.name.starts_with("strict_sum_specials_") ||
            c.numeric.name.starts_with("strict_mean_specials_")) {
          auto magnitude = c.numeric.inputs;
          for (float &v : magnitude.at(0).values) v = std::fabs(v);
          std::vector<double> moved;
          for (float total : c.numeric.ref(magnitude).values) moved.push_back(2.0 * 37 * 0x1p-24 * total);
          automatic_reduction_case(c.numeric, reuse, {Planned::Tree, 32}, moved, true);
          ++automatic_specials;
          ++runs;
          continue;
        }
        auto inputs = host_inputs(c.numeric);
        GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
        auto generated = generate(c.numeric.build(inputs), go);
        for (const auto &stage : generated.plan.stages) {
          if (!groups_steps(stage.schedule)) continue;
          auto kind = stage.compute->reduction.kind;
          const bool exact = kind == ReduceKind::Min || kind == ReduceKind::Max;
          check(reassociates(stage) == !exact, c.numeric.name + " only a sum's tree reorders");
          ++(exact ? exact_trees : sum_trees);
        }
        auto options = shared_options(reuse);
        const auto expected = c.numeric.ref(c.numeric.inputs).values;
        auto kernel = CudaJitKernel::compile(generated, options);
        const auto first = kernel.run();
        equal_bits(kernel.run(), first, c.numeric.name + " Default repeat");
        matches(first, expected, 0, c.numeric.name + " Default", reordered_sum_bound(generated.plan));
        ++runs;
      }
      check(exact_trees == 12, "Default selects exact trees on 12 min/max stages of the strict cases");
      check(sum_trees == 16, "Default selects trees for 16 other sums of 32 or more terms");
      check(automatic_specials == 6, "Default tree sum/mean special rows on three layouts");
      trees += tree_exact(reuse) + tree_sums(reuse);
      const size_t laned = lanes_exact(reuse);
      check(laned == expected_laned_stages, "lanes forced on " + std::to_string(laned) +
                                                " stages of the corpus, expected " +
                                                std::to_string(expected_laned_stages));
      automatic_output_blocks(reuse);
      tree_sum_order(reuse);
      shared_tiles(reuse);
      padded_tile_lanes(reuse);
      tree_epilogues(reuse);
      reduction_contexts(reuse);
    }
    check(failures == 0, "every numeric case matches its host reference");
    if (!schedule_only)
      check(reordered == std::set<std::string>{"reduce_sum_long_rows", "reduce_mean_long_rows",
                                               "conv2d_lanes_grad_input", "uniform_sum_axis1"},
            "corpus cases whose Default plan reorders a sum: " + std::to_string(reordered.size()));
    tiled_metadata();
    tile_negative_controls();
    reduction_metadata();
    reduction_negative_controls();
    for (bool reuse : {false, true})
      fails_with([&] { thread_block_reductions(reuse, true); }, "32-thread blocks, 16-term rows sum host reference");
    for (bool reuse : {false, true})
      fails_with([&] { reduction_tiles(reuse, true); }, "reduction tile, 128 rows of 10 terms, sum host reference");
    tree_metadata();
    tree_negative_controls();
    unwritten_output_control();
    check(reductions == 78, "forced reduction tiles on 78 strict stages: " + std::to_string(reductions));
    check(trees == 1010, "forced tree reductions on 1010 stages: " + std::to_string(trees));
    std::cout<<"CUDA hardware: "<<(schedule_only?0:cases.size())<<" corpus cases, "
             <<schedules.size()<<" schedule cases, "<<stricts.size()<<" strict cases, "<<runs
             <<" configurations, "<<reductions<<" forced reduction stages, "<<trees
             <<" forced tree reductions, 2 automatic tile runs, "
             <<checks<<" checks passed\n";
    return 0;
  } catch(const std::exception &e) {std::cerr<<"CUDA failure after "<<checks<<" checks: "<<e.what()<<'\n'; return 1;}
}
