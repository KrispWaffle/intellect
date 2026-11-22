#include "intellect.hpp"
#include "render/math_functions.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

struct {
  std::string cc, root;
} config;

const float inf = std::numeric_limits<float>::infinity();
const float nan = std::numeric_limits<float>::quiet_NaN();

std::vector<float> run(const std::shared_ptr<Tensor> &out, const std::string &what) {
  JitOptions options;
  options.compiler = config.cc;
  options.work_root = config.root;
  return run_poisoned(JitKernel::compile(generate(out, {Backend::C, "math"}), options), what);
}

double ulps(float got, double ref) {
  if (std::isnan(ref))
    return std::isnan(got) ? 0 : inf;
  if (std::isinf(ref))
    return got == ref ? 0 : inf;
  if (std::fabs(ref) > std::numeric_limits<float>::max())
    return (std::isinf(got) || std::fabs(got) == std::numeric_limits<float>::max()) &&
                   std::signbit(got) == std::signbit(ref)
               ? 0
               : inf;
  if (std::isnan(got) || std::isinf(got))
    return inf;
  const int e = ref == 0 ? -126 : std::max(std::ilogb(ref), -126);
  return std::fabs(static_cast<double>(got) - ref) / std::ldexp(1.0, e - 23);
}

std::string show(float x) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%a (0x%08x)", x, std::bit_cast<std::uint32_t>(x));
  return buf;
}

std::vector<float> sweep(std::vector<float> extra) {
  std::vector<float> xs;
  for (std::uint64_t b = 0; b < (1ull << 32); b += 4099)
    xs.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(b)));
  for (float x : extra) {
    xs.push_back(x);
    xs.push_back(-x);
    xs.push_back(std::nextafter(x, inf));
    xs.push_back(std::nextafter(x, -inf));
    xs.push_back(-std::nextafter(x, inf));
    xs.push_back(-std::nextafter(x, -inf));
  }
  return xs;
}

std::vector<float> near_half_pi_multiples() {
  const double half_pi = 1.57079632679489661923;
  std::vector<float> xs;
  for (int k = 1; k <= 4096; k++)
    xs.push_back(static_cast<float>(k * half_pi));
  for (int e = 12; e < 128; e++)
    xs.push_back(static_cast<float>(std::nearbyint(std::ldexp(1.0, e) / half_pi) * half_pi));
  return xs;
}

const std::vector<float> specials = {0.0f, inf, nan, 0x1p-149f, 0x1p-127f, 0x1p-126f,
                                     std::numeric_limits<float>::max(), 1.0f, 0.5f, 2.0f};

struct Unary {
  const char *name;
  std::shared_ptr<Tensor> (*op)(const std::shared_ptr<Tensor> &);
  double (*reference)(double);
  double bound;
  std::vector<float> edges;
};

void unary(const Unary &f) {
  std::vector<float> extra = specials;
  extra.insert(extra.end(), f.edges.begin(), f.edges.end());
  const auto xs = sweep(extra);
  const auto got = run(f.op(tensor({static_cast<int>(xs.size())}, xs)), f.name);
  double worst = 0;
  float worst_at = 0;
  for (size_t i = 0; i < xs.size(); i++) {
    const double ref = f.reference(xs[i]);
    const double e = ulps(got[i], ref);
    if (e > worst) worst = e, worst_at = xs[i];
    if (!(e <= f.bound))
      check(false, std::string(f.name) + "(" + show(xs[i]) + ") is " + show(got[i]) + ", " +
                       std::to_string(e) + " ulp from " + std::to_string(ref) + "; the bound is " +
                       std::to_string(f.bound));
    if ((ref == 0 || std::isinf(ref)) && std::signbit(got[i]) != std::signbit(ref))
      check(false, std::string(f.name) + "(" + show(xs[i]) + ") is " + show(got[i]) + ", whose sign differs");
  }
  check(true, f.name);
  std::cout << f.name << ": " << xs.size() << " inputs, worst " << worst << " ulp at "
            << show(worst_at) << '\n';
}

void pow_values() {
  std::vector<float> values;
  for (float v : {0.0f, 1.0f, 0.5f, 2.0f, 3.0f, 2.5f, 0x1p-149f, 0x1p-126f, std::numeric_limits<float>::max(),
                  16777216.0f, 16777218.0f, 16777215.0f, 1.0000001f, 0.99999994f, 10.0f, 127.0f, 150.0f})
    for (float s : {1.0f, -1.0f})
      values.push_back(s * v);
  values.push_back(inf);
  values.push_back(-inf);
  values.push_back(nan);
  std::vector<float> xs, ys;
  for (float x : values)
    for (float y : values) {
      xs.push_back(x);
      ys.push_back(y);
    }
  const size_t grid = xs.size();
  std::mt19937 random(20261122);
  while (xs.size() < grid + (1u << 20)) {
    const float x = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
    if (std::isnan(x))
      continue;
    const double range = 160 / std::max(std::fabs(std::log2(std::fabs(static_cast<double>(x)))), 1e-6);
    const float y = random() & 1 ? std::bit_cast<float>(static_cast<std::uint32_t>(random()) & 0xbfffffffu)
                                 : static_cast<float>(std::uniform_real_distribution<double>(-range, range)(random));
    if (std::isnan(y))
      continue;
    xs.push_back(x);
    ys.push_back(y);
  }
  const int n = static_cast<int>(xs.size());
  const auto got = run(pow(tensor({n}, xs), tensor({n}, ys)), "pow");
  double worst = 0;
  for (size_t i = 0; i < xs.size(); i++) {
    const auto what = [&] { return "pow(" + show(xs[i]) + ", " + show(ys[i]) + ") is " + show(got[i]); };
    if (i < grid && (std::isinf(xs[i]) || std::isnan(xs[i]) || xs[i] == 0 || std::fabs(xs[i]) == 1 ||
                     std::isinf(ys[i]) || std::isnan(ys[i]) || ys[i] == 0 ||
                     (xs[i] < 0 && ys[i] != std::trunc(ys[i])))) {
      const float want = std::pow(xs[i], ys[i]);
      check(std::bit_cast<std::uint32_t>(got[i]) == std::bit_cast<std::uint32_t>(want) ||
                (std::isnan(got[i]) && std::isnan(want)),
            what() + ", where C's powf gives " + show(want));
      continue;
    }
    const double e = ulps(got[i], std::pow(static_cast<double>(xs[i]), static_cast<double>(ys[i])));
    worst = std::max(worst, e);
    if (!(e <= 1.0))
      check(false, what() + ", " + std::to_string(e) + " ulp from float64");
    const float host = intellect_math::Host::powf(xs[i], ys[i]);
    if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(host) &&
        !(std::isnan(got[i]) && std::isnan(host)))
      check(false, what() + ", where intellect_math::Host::powf gives " + show(host));
  }
  check(true, "pow");
  std::cout << "pow: " << n << " pairs, worst " << worst << " ulp\n";
}

void pow_constants() {
  const auto xs = sweep(specials);
  const auto x = tensor({static_cast<int>(xs.size())}, xs);
  const struct {
    float e;
    std::function<float(float)> want;
  } cases[] = {{1.0f, [](float v) { return v; }},
               {2.0f, [](float v) { return v * v; }},
               {-1.0f, [](float v) { return 1.0f / v; }},
               {0.5f, [](float v) { return v == -inf ? inf : std::fabs(std::sqrt(v)); }},
               {0.0f, [](float) { return 1.0f; }}};
  for (const auto &c : cases) {
    const auto got = run(pow(x, c.e), "pow(x, " + std::to_string(c.e) + ")");
    for (size_t i = 0; i < xs.size(); i++) {
      const float want = c.want(xs[i]);
      if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want) &&
          !(std::isnan(got[i]) && std::isnan(want)))
        check(false, "pow(" + show(xs[i]) + ", " + std::to_string(c.e) + ") is " + show(got[i]) +
                         ", expected " + show(want));
    }
    check(true, "pow(x, " + std::to_string(c.e) + ")");
  }
}

}

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (i + 1 < argc && a == "--cc") config.cc = argv[++i];
      else if (i + 1 < argc && a == "--work-root") config.root = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    auto trig_edges = near_half_pi_multiples();
    trig_edges.push_back(125.0f);
    const Unary functions[] = {
        {"exp", exp, [](double x) { return std::exp(x); }, 1.0, {-104.0f, 100.0f, 88.72284f, -87.33655f, -103.97208f}},
        {"log", log, [](double x) { return std::log(x); }, 1.0, {0x1p-126f, 0.75f, 1.3333334f}},
        {"tanh", tanh, [](double x) { return std::tanh(x); }, 1.0, {0x1p-13f, 8.664339742f, 9.010913347f, 0.55f}},
        {"erf", erf, [](double x) { return std::erf(x); }, 1.0, {1e-4f, 2.5f, 6.0f}},
        {"sin", sin, [](double x) { return std::sin(x); }, 1.0, trig_edges},
        {"cos", cos, [](double x) { return std::cos(x); }, 1.0, trig_edges},
    };
    if (config.cc.empty() || config.root.empty())
      throw std::runtime_error("--cc and --work-root are required");
    for (const auto &f : functions)
      unary(f);
    pow_values();
    pow_constants();
    std::cout << "math: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "math: " << e.what() << '\n';
    return 1;
  }
}
