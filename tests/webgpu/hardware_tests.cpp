#include "intellect.hpp"
#include "support/check.hpp"
#include "support/numeric_cases.hpp"
#include "support/poison.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <string>

// WGSL does not promise correctly rounded arithmetic: division may be off by
// 2.5 ulp and exp, log, sin and the other builtins by more, so results are
// compared with a tolerance instead of bit for bit. Infinities must keep
// their sign and NaN must stay NaN.
static std::string mismatch(const std::vector<float> &got, const std::vector<float> &want,
                            float relative) {
  if (got.size() != want.size())
    return "size " + std::to_string(got.size()) + ", expected " + std::to_string(want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = got[i], w = want[i];
    bool ok;
    if (std::isnan(w)) ok = std::isnan(g);
    else if (std::isinf(w)) ok = g == w;
    else ok = std::isfinite(g) && std::fabs(g - w) <= 1e-6f + relative * std::fabs(w);
    if (!ok)
      return "output " + std::to_string(i) + " is " + std::to_string(g) + ", expected " +
             std::to_string(w);
  }
  return {};
}

// Cases whose WebGPU results differ from the host reference for a documented
// reason (docs/webgpu.md#numerical-behavior). They still run, but their
// values are not compared.
static const std::map<std::string, std::string> documented_differences{
    {"log_specials", "subnormal inputs flush to zero"},
    {"abs_grad", "subnormal inputs flush to zero"},
    {"clamp_grad_zero_bound", "subnormal inputs flush to zero"},
    {"leaky_relu_grad", "subnormal inputs flush to zero"},
    {"leaky_relu_zero_slope_grad", "subnormal inputs flush to zero"},
    {"tanh_relative_error_near_zero", "subnormal inputs flush to zero"},
    {"sin_relative_error_near_zero", "subnormal inputs flush to zero"},
    {"sin_specials", "sin and cos arguments beyond 1e5"},
    {"cos_specials", "sin and cos arguments beyond 1e5"},
    {"sin_grad", "sin and cos arguments beyond 1e5"},
    {"cos_grad", "sin and cos arguments beyond 1e5"},
    {"composed_batched_attention_like", "fused multiply-adds change a division by a cancelling sum"},
};

static void numeric_corpus(bool report_only) {
  size_t failures = 0, runs = 0, documented = 0;
  for (const auto &c : numeric_cases()) {
    Tensors inputs;
    for (const auto &h : c.inputs)
      inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
    const auto expected = c.ref(c.inputs).values;
    const auto difference = documented_differences.find(c.name);
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      CompileOptions options{Device::webgpu()};
      options.graph = GraphCompileOptions{};
      options.graph->schedule = mode;
      const std::string name = c.name + (mode == ScheduleMode::Baseline ? " baseline" : " default");
      std::string error;
      try {
        auto kernel = Kernel::compile(c.build(inputs), options);
        const auto got = run_poisoned(kernel, name);
        if (difference == documented_differences.end())
          error = mismatch(got, expected, c.calls_math_library ? 1e-4f : 1e-5f);
        else
          ++documented;
      } catch (const std::exception &e) {
        error = std::string("threw: ") + e.what();
      }
      ++runs;
      if (error.empty()) continue;
      ++failures;
      std::cerr << "webgpu mismatch: " << name << ": " << error << '\n';
    }
  }
  std::cerr << "webgpu numeric corpus: " << runs - failures << " of " << runs << " runs pass, "
            << documented << " of them documented differences\n";
  if (!report_only) check(failures == 0, "every numeric case matches its host reference");
}

// WGSL rejects a shader whose constant expression computes an infinity or
// NaN, so constants must reach the shader as runtime values.
static void computed_constants() {
  auto x = tensor({2}, {1, 2});
  const float inf = std::numeric_limits<float>::infinity();
  const std::pair<const char *, std::shared_ptr<Tensor>> cases[] = {
      {"sqrt(-1)", x * sqrt(tensor(-1.0f))},
      {"log(0)", x * log(tensor(0.0f))},
      {"exp(100)", x * exp(tensor(100.0f))},
  };
  const float want[] = {std::numeric_limits<float>::quiet_NaN(), -inf, inf};
  for (size_t i = 0; i < std::size(cases); ++i) {
    std::string error;
    try {
      error = mismatch(run_poisoned(Kernel::compile(cases[i].second, Device::webgpu()), cases[i].first),
                       {want[i], want[i]}, 0.0f);
    } catch (const std::exception &e) {
      error = std::string("threw: ") + e.what();
    }
    check(error.empty(), std::string(cases[i].first) + " on a constant: " + error);
  }
}

// The documented trig range: within 4 ulp of the double-precision result for
// |x| <= 1e5, signed zero kept, and bounded beyond it.
static void trig_range() {
  std::vector<float> x;
  for (int i = -200000; i <= 200000; ++i) x.push_back(static_cast<float>(i) * 0.5f);
  for (float v : {1e-8f, -1e-8f, 1e-20f, 3e-4f, 1e5f, -1e5f, 0.0f, -0.0f}) x.push_back(v);
  const size_t ranged = x.size();
  const float inf = std::numeric_limits<float>::infinity();
  for (float v : {2e5f, 1e30f, -3e38f, inf, -inf, std::numeric_limits<float>::quiet_NaN()}) x.push_back(v);
  auto input = tensor({static_cast<int>(x.size())}, x);
  for (bool cosine : {false, true}) {
    const std::string name = cosine ? "cos" : "sin";
    auto kernel = Kernel::compile(cosine ? cos(input) : sin(input), Device::webgpu());
    const auto got = run_poisoned(kernel, name + " range");
    for (size_t i = 0; i < x.size(); ++i) {
      const double want = cosine ? std::cos(static_cast<double>(x[i])) : std::sin(static_cast<double>(x[i]));
      const std::string at = name + "(" + std::to_string(x[i]) + ") = " + std::to_string(got[i]);
      if (std::isnan(x[i]) || std::isinf(x[i]))
        check(std::isnan(got[i]), at + " is NaN");
      else if (i >= ranged)
        check(std::fabs(got[i]) <= 1.0f, at + " stays in [-1, 1]");
      else
        check(std::fabs(got[i] - want) <= 4 * std::numeric_limits<float>::epsilon() * std::fabs(want) + 1e-37,
              at + " within 4 ulp of " + std::to_string(want));
    }
    if (!cosine)
      check(std::signbit(got[ranged - 1]) && !std::signbit(got[ranged - 2]), "sin keeps the sign of zero");
  }
}

int main(int argc, char **argv) {
  const bool require = argc > 1 && std::strcmp(argv[1], "--require") == 0;
  const bool report = argc > 1 && std::strcmp(argv[1], "--report") == 0;
  const auto available = webgpu_availability();
  if (!available.available) {
    std::cerr << "webgpu: " << available.reason << '\n';
    return require ? 1 : 77;
  }
  try {
    numeric_corpus(report);
    computed_constants();
    trig_range();
    std::cout << "webgpu hardware tests passed: " << checks << " checks on " << available.reason << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
