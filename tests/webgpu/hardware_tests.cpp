#include "intellect.hpp"
#include "backends/webgpu/jit.hpp"
#include "backends/webgpu/render.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "support/check.hpp"
#include "support/gpu_tolerance.hpp"
#include "support/numeric_cases.hpp"
#include "support/poison.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>

enum class Difference {
  FlushSubnormals, // the reference of the inputs with subnormals flushed to zero
  TrigRange,       // every output except those of first inputs beyond 1e5
  Cancelling,      // relative tolerance 1e-3: fused multiply-adds round differently
  AssumesFinite,   // every output whose reference is finite: WGSL may assume no inf or NaN,
                   // and may leave such an output unwritten
  FusedSums,       // every output within sum_of_products_bounds of the reference: the shader
                   // compiler may fuse each product into its sum, and the sums cancel
};
static const std::map<std::string, Difference> documented_differences{
    {"log_specials", Difference::FlushSubnormals},
    {"abs_grad", Difference::FlushSubnormals},
    {"clamp_grad_zero_bound", Difference::FlushSubnormals},
    {"clamp_grad_zero_bound_infinite_upstream", Difference::FlushSubnormals},
    {"leaky_relu_grad", Difference::FlushSubnormals},
    {"leaky_relu_zero_slope_grad", Difference::FlushSubnormals},
    {"relu_grad_infinite_upstream", Difference::FlushSubnormals},
    {"tanh_relative_error_near_zero", Difference::FlushSubnormals},
    {"sin_relative_error_near_zero", Difference::FlushSubnormals},
    {"sin_specials", Difference::TrigRange},
    {"cos_specials", Difference::TrigRange},
    {"sin_grad", Difference::TrigRange},
    {"cos_grad", Difference::TrigRange},
    {"composed_batched_attention_like", Difference::Cancelling},
    {"conv2d_groups", Difference::Cancelling},
    {"conv2d_lanes_8", Difference::Cancelling},
    {"conv2d_lanes_4_groups", Difference::Cancelling},
    {"conv2d_lanes_6_columns", Difference::Cancelling},
    {"conv2d_pool_view", Difference::Cancelling},
    {"conv2d_padded_bias", Difference::FusedSums},
    {"softmax_single", Difference::AssumesFinite},
    {"loop_const_7f800000", Difference::AssumesFinite},
    {"leaky_relu_zero_slope_specials", Difference::AssumesFinite},
    {"pow_half", Difference::AssumesFinite},
};

static double rounding_gamma(double n) {
  const double nu = n * std::ldexp(1.0, -24);
  return nu / (1 - nu);
}

// Any two orders of a float32 sum of n terms, fused or not, differ by at most
// 2 gamma_n sum |term| (docs/testing.md); n + 1 covers magnitude_sums rounding low.
static std::vector<double> sum_of_products_bounds(const NumericCase &c) {
  auto abs_inputs = c.inputs, unit_inputs = c.inputs;
  for (auto &h : abs_inputs)
    for (float &v : h.values) v = std::fabs(v);
  for (auto &h : unit_inputs)
    std::fill(h.values.begin(), h.values.end(), 1.0f);
  const auto magnitude_sums = c.ref(abs_inputs).values, term_counts = c.ref(unit_inputs).values;
  std::vector<double> bounds;
  for (size_t i = 0; i < magnitude_sums.size(); ++i)
    bounds.push_back(2 * rounding_gamma(term_counts[i] + 1.0) * magnitude_sums[i]);
  return bounds;
}

static std::string fused_sums_mismatch(const NumericCase &c, const std::vector<float> &got) {
  const auto want = c.ref(c.inputs).values;
  const auto bounds = sum_of_products_bounds(c);
  if (got.size() != want.size())
    return "size " + std::to_string(got.size()) + ", expected " + std::to_string(want.size());
  for (size_t i = 0; i < want.size(); ++i)
    if (!(std::fabs(double(got[i]) - want[i]) <= bounds[i]))
      return "output " + std::to_string(i) + " is " + std::to_string(got[i]) + ", expected " +
             std::to_string(want[i]) + " within " + std::to_string(bounds[i]);
  return {};
}

static std::string documented_mismatch(const NumericCase &c, Difference difference,
                                       const std::vector<float> &got) {
  const float tolerance = c.calls_math_library ? 1e-4f : 1e-5f;
  if (difference == Difference::FusedSums) return fused_sums_mismatch(c, got);
  if (difference == Difference::Cancelling) return mismatch(got, c.ref(c.inputs).values, 1e-3f);
  if (difference == Difference::FlushSubnormals) {
    auto flushed = c.inputs;
    for (auto &h : flushed)
      for (float &v : h.values)
        if (std::fpclassify(v) == FP_SUBNORMAL) v = std::copysign(0.0f, v);
    return mismatch(got, c.ref(flushed).values, tolerance);
  }
  auto want = c.ref(c.inputs).values;
  if (difference == Difference::AssumesFinite) {
    if (want.size() != got.size()) return "output size differs from the reference";
    auto kept = got;
    for (size_t i = 0; i < want.size(); ++i)
      if (!std::isfinite(want[i])) kept[i] = want[i] = 0;
    return mismatch(kept, want, tolerance);
  }
  const auto &angles = c.inputs.at(0).values;
  if (angles.size() != got.size()) return "trig case output is not elementwise in its first input";
  auto kept = got;
  for (size_t i = 0; i < angles.size(); ++i)
    if (std::isfinite(angles[i]) && std::fabs(angles[i]) > 1e5f) kept[i] = want[i] = 0;
  return mismatch(kept, want, tolerance);
}

static void fused_sums_reject() {
  for (const auto &c : numeric_cases()) {
    const auto difference = documented_differences.find(c.name);
    if (difference == documented_differences.end() || difference->second != Difference::FusedSums)
      continue;
    const auto want = c.ref(c.inputs).values;
    const auto bounds = sum_of_products_bounds(c);
    check(documented_mismatch(c, difference->second, want).empty(), c.name + " matches its own reference");
    size_t rejected = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      auto moved = want;
      moved[i] = std::nextafter(static_cast<float>(want[i] + bounds[i]), INFINITY);
      rejected += documented_mismatch(c, difference->second, moved).starts_with("output " + std::to_string(i) + " ");
    }
    check(rejected == want.size(), c.name + " fails when any one output lies just past its bound");
  }
}

static size_t force_blocks(GeneratedKernel &g) {
  size_t forced = 0;
  for (auto &stage : g.plan.stages) {
    const IOp *c = stage.compute.get();
    if (!c || (c->op != Op::MATMUL && c->op != Op::REDUCE)) continue;
    const auto &shape = stage.value->shape;
    const int terms = c->op == Op::MATMUL ? c->src[0]->shape.back()
                                          : reduction_size(c->src[0]->shape, c->reduction.axes);
    std::vector<int> even;
    for (int axis = 0; axis < static_cast<int>(shape.size()); ++axis)
      if (shape[axis] % 2 == 0) even.push_back(axis);
    if (even.empty() || terms == 0 || checked_numel(shape) == 0) continue;
    stage.schedule = {};
    stage.schedule = unroll_axis(stage, even.front(), 2);
    if (even.size() > 1) stage.schedule = unroll_axis(stage, even.back(), 2);
    ++forced;
  }
  if (forced) {
    auto code = generate_wgsl(g.plan, g.kernel_name);
    g.source = std::move(code.source);
    g.launches = std::move(code.launches);
  }
  return forced;
}

static void numeric_corpus() {
  fused_sums_reject();
  size_t failures = 0, runs = 0, documented = 0, blocked = 0;
  for (const auto &c : numeric_cases()) {
    Tensors inputs;
    for (const auto &h : c.inputs)
      inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
    const auto expected = c.ref(c.inputs).values;
    const auto difference = documented_differences.find(c.name);
    std::vector<bool> may_keep;
    if (difference != documented_differences.end() && difference->second == Difference::AssumesFinite)
      for (float want : expected) may_keep.push_back(!std::isfinite(want));
    for (const char *variant : {"baseline", "default", "blocks"}) {
      const std::string name = c.name + " " + variant;
      const bool blocks = std::strcmp(variant, "blocks") == 0;
      std::string error;
      try {
        std::vector<float> got;
        if (blocks) {
          GenerateOptions options{genType::WGSL};
          options.schedule = ScheduleMode::Default;
          auto generated = generate(c.build(inputs), options);
          if (!force_blocks(generated)) continue;
          ++blocked;
          got = run_poisoned(WebGpuKernel::compile(std::move(generated)), name, may_keep);
        } else {
          CompileOptions options{Device::webgpu()};
          options.graph = GraphCompileOptions{};
          options.graph->schedule = variant[0] == 'b' ? ScheduleMode::Baseline : ScheduleMode::Default;
          got = run_poisoned(Kernel::compile(c.build(inputs), options), name, may_keep);
        }
        if (difference == documented_differences.end()) {
          error = mismatch(got, expected, c.calls_math_library ? 1e-4f : 1e-5f);
        } else {
          error = documented_mismatch(c, difference->second, got);
          ++documented;
        }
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
            << documented << " of them documented differences, " << blocked << " with forced blocks\n";
  check(failures == 0, "every numeric case matches its host reference");
  check(blocked == 107, "the corpus forces output blocks on the matmuls and reductions of 107 cases");
}

static void output_blocks() {
  HostRandom rng(90);
  auto host = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto input = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
  auto magnitude = [](HostTensor h) {
    for (float &v : h.values) v = std::fabs(v);
    return h;
  };
  struct Case {
    std::string name;
    TensorPtr out;
    HostTensor want, bound;
    double terms;
    int lanes_m, lanes_n;
  };
  std::vector<Case> cases;
  {
    auto a = host({512, 24}), b = host({24, 1024}), bias = host({1024});
    cases.push_back({"matmul with a bias", matmul(input(a), input(b)) + input(bias),
                     host_binary('+', host_matmul(a, b), bias),
                     host_binary('+', host_matmul(magnitude(a), magnitude(b)), magnitude(bias)), 25, 8, 4});
  }
  {
    auto q = host({2, 4, 128, 16}), k = host({2, 4, 128, 16});
    cases.push_back({"attention scores over a transposed operand",
                     matmul(input(q), permute(input(k), {0, 1, 3, 2})),
                     host_matmul(q, host_permute(k, {0, 1, 3, 2})),
                     host_matmul(magnitude(q), host_permute(magnitude(k), {0, 1, 3, 2})), 16, 2, 4});
  }
  {
    auto x = host({2, 4, 128, 128}), w = host({16, 4, 3, 3}), bias = host({16});
    cases.push_back({"3x3 convolution", nn::conv2d(input(x), input(w), input(bias), 1, 1),
                     host_conv2d(x, w, &bias, {3, 1, 1}, {3, 1, 1}, 1),
                     host_conv2d(magnitude(x), magnitude(w), nullptr, {3, 1, 1}, {3, 1, 1}, 1), 37, 8, 4});
  }
  {
    auto x = host({2, 8, 64, 64}), w = host({16, 8, 3, 3});
    cases.push_back({"strided convolution", nn::conv2d(input(x), input(w), nullptr, 2, 1),
                     host_conv2d(x, w, nullptr, {3, 2, 1}, {3, 2, 1}, 1),
                     host_conv2d(magnitude(x), magnitude(w), nullptr, {3, 2, 1}, {3, 2, 1}, 1), 72, 1, 2});
  }
  {
    auto x = host({2, 8, 64, 64}), y = host({2, 8, 64, 64}), w = host({16, 8, 1, 1});
    const auto sum_xy = host_binary('+', x, y), sum_abs = host_binary('+', magnitude(x), magnitude(y));
    cases.push_back({"1x1 convolution of a sum", nn::conv2d(input(x) + input(y), input(w)),
                     host_conv2d(sum_xy, w, nullptr, {1}, {1}, 1),
                     host_conv2d(sum_abs, magnitude(w), nullptr, {1}, {1}, 1), 16, 2, 4});
    auto t = host({2, 4096, 8}), u = host({2, 4096, 8});
    auto channels_first = [](const HostTensor &h) {
      auto p = host_permute(h, {0, 2, 1});
      p.shape = {2, 8, 64, 64};
      return p;
    };
    cases.push_back({"1x1 convolution of a permuted sum",
                     nn::conv2d(reshape(permute(input(t) + input(u), {0, 2, 1}), {2, 8, 64, 64}), input(w)),
                     host_conv2d(channels_first(host_binary('+', t, u)), w, nullptr, {1}, {1}, 1),
                     host_conv2d(channels_first(host_binary('+', magnitude(t), magnitude(u))), magnitude(w),
                                 nullptr, {1}, {1}, 1),
                     16, 2, 4});
  }
  for (const auto &c : cases) {
    CompileOptions options{Device::webgpu()};
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;
    auto kernel = Kernel::compile(c.out, options);
    size_t found = 0;
    std::vector<int> want;
    for (int lanes : {c.lanes_m, c.lanes_n})
      if (lanes != 1) want.push_back(lanes);
    for (const auto &launch : kernel.generated().launches) {
      std::vector<int> lanes;
      for (const Transform &t : launch.schedule.transforms)
        if (t.kind == TransformKind::Unroll) lanes.push_back(t.amount);
      if (lanes.empty()) continue;
      ++found;
      check(lanes == want, c.name + " takes " + std::to_string(c.lanes_m) + " by " +
                               std::to_string(c.lanes_n) + " lanes, not " +
                               transforms_text(launch.schedule.transforms));
    }
    check(found == 1, c.name + " has one output block stage");
    const auto got = run_poisoned(kernel, c.name);
    check(got.size() == c.want.values.size(), c.name + " output size");
    size_t nonzero = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      const double w = c.want.values[i];
      nonzero += w != 0;
      check(std::fabs(got[i] - w) <= 1e-6 * c.terms * c.bound.values[i] + 1e-6,
            c.name + " output " + std::to_string(i) + ": " + std::to_string(got[i]) + " vs " + std::to_string(w));
    }
    check(nonzero * 10 > got.size() * 9, c.name + " reference is nonzero where a zero would pass");
  }
}

static void fused_attention() {
  const double reordered = 1e-4;
  HostRandom rng(91);
  auto host = [&](std::vector<int> shape) {
    auto h = host_random(rng, std::move(shape));
    for (float &v : h.values) v /= 64.0f;
    return h;
  };
  auto input = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
  auto last_two = [](size_t rank) {
    std::vector<int> order(rank);
    for (size_t d = 0; d < rank; ++d) order[d] = static_cast<int>(d);
    std::swap(order[rank - 1], order[rank - 2]);
    return order;
  };
  struct Case {
    std::string name;
    HostTensor q, k, v;
    std::optional<int> heads;
    float scale;
    std::optional<HostTensor> mask = std::nullopt;
    bool divides = false;
    std::optional<HostTensor> weight = std::nullopt, bias = std::nullopt;
  };
  std::vector<Case> cases{
      {"Stable Diffusion's layout", host({2, 300, 320}), host({2, 300, 320}), host({2, 300, 320}), 8,
       1.0f / std::sqrt(40.0f)},
      {"cross-attention over 77 keys", host({2, 300, 320}), host({2, 77, 320}), host({2, 77, 320}), 8,
       1.0f / std::sqrt(40.0f)},
      {"a head of 80", host({1, 130, 160}), host({1, 130, 160}), host({1, 130, 160}), 2, 0.1f},
      {"a head of 80 in one workgroup", host({1, 64, 80}), host({1, 64, 80}), host({1, 64, 80}), 1, 0.08f},
      {"a head of 10", host({1, 100, 30}), host({1, 70, 30}), host({1, 70, 30}), 3, 0.3f},
      {"a value head wider than the key head", host({1, 2, 100, 24}), host({1, 2, 90, 24}),
       host({1, 2, 90, 40}), std::nullopt, 0.2f},
      {"a value every head shares", host({2, 3, 70, 16}), host({2, 3, 90, 16}), host({90, 40}), std::nullopt, 0.25f},
  };
  {
    Case rising{"scores that rise in every tile", host({1, 1, 130, 8}), host({1, 1, 300, 8}),
                host({1, 1, 300, 8}), std::nullopt, 1.0f};
    for (size_t i = 0; i < rising.q.values.size(); ++i)
      rising.q.values[i] = i % 8 ? 0.0f : static_cast<float>(static_cast<int>(i / 8 % 7) - 3);
    for (size_t i = 0; i < rising.k.values.size(); ++i)
      rising.k.values[i] = i % 8 ? 0.0f : static_cast<float>(i / 8);
    cases.push_back(rising);
    Case specials{"special values", host({1, 100, 40}), host({1, 100, 40}), host({1, 100, 40}), 1,
                  1.0f / std::sqrt(40.0f)};
    const int nan_row = 5, first_tile_inf_row = 7, inf_row = 9, inf_value_key = 50;
    specials.q.values[nan_row * 40] = std::numeric_limits<float>::quiet_NaN();
    specials.q.values[first_tile_inf_row * 40] = specials.q.values[inf_row * 40] =
        specials.q.values[inf_row * 40 + 2] = -3e38f;
    for (int j = 0; j < 100; ++j) {
      specials.k.values[j * 40] = j < 32 ? 10.0f : 0.0f;
      specials.k.values[j * 40 + 2] = j < 32 ? 0.0f : 10.0f;
    }
    specials.v.values[inf_value_key * 40 + 3] = std::numeric_limits<float>::infinity();
    cases.push_back(specials);
    const float inf = std::numeric_limits<float>::infinity();
    HostTensor causal{{130, 130}, std::vector<float>(130 * 130, 0.0f)};
    for (int i = 0; i < 130; ++i)
      for (int j = i + 1; j < 130; ++j) causal.values[i * 130 + j] = -inf;
    cases.push_back({"GPT-2's causal mask and division", host({1, 130, 128}), host({1, 130, 128}),
                     host({1, 130, 128}), 2, 8.0f, causal, true});
    HostTensor exact_weight{{128, 128}, std::vector<float>(128 * 128, 0.0f)};
    for (int i = 0; i < 128; ++i) exact_weight.values[i * 128 + (i * 37 + 5) % 128] = 2.0f;
    cases.push_back({"projections with a bias", host({1, 130, 128}), host({1, 130, 128}), host({1, 130, 128}), 2,
                     8.0f, causal, true, exact_weight, host({128})});
    auto per_head = host({2, 3, 1, 77});
    for (size_t i = 0; i < per_head.values.size(); i += 5) per_head.values[i] = -inf;
    cases.push_back({"a mask per head over 77 keys", host({2, 70, 48}), host({2, 77, 48}), host({2, 77, 48}), 3,
                     0.25f, per_head});
    HostTensor rows{{100, 100}, std::vector<float>(100 * 100, 0.0f)};
    for (int j = 0; j < 100; ++j) {
      rows.values[3 * 100 + j] = rows.values[4 * 100 + j] = -inf;
      rows.values[5 * 100 + j] = j < 50 ? -inf : 0.0f;
      rows.values[6 * 100 + j] = j < 99 ? -inf : 0.5f;
    }
    cases.push_back({"masked rows and tiles", host({1, 100, 40}), host({1, 100, 40}), host({1, 100, 40}), 1,
                     1.0f / std::sqrt(40.0f), rows});
  }
  for (const auto &c : cases) {
    auto heads = [&](const HostTensor &x) {
      if (!c.heads) return x;
      return host_permute({{x.shape[0], x.shape[1], *c.heads, x.shape[2] / *c.heads}, x.values}, {0, 2, 1, 3});
    };
    auto split = [&](const TensorPtr &x) {
      if (!c.heads) return x;
      return permute(reshape(x, {x->shape[0], x->shape[1], *c.heads, x->shape[2] / *c.heads}), {0, 2, 1, 3});
    };
    auto projected = [&](const HostTensor &x) {
      return c.weight ? host_binary('+', host_matmul(x, *c.weight), *c.bias) : x;
    };
    auto project = [&](const HostTensor &x) {
      return c.weight ? matmul(input(x), input(*c.weight)) + input(*c.bias) : input(x);
    };
    const auto hq = heads(projected(c.q)), hk = heads(projected(c.k)), hv = heads(projected(c.v));
    auto scores = host_matmul(hq, host_permute(hk, last_two(hk.shape.size())));
    if (c.scale != 1.0f) scores = host_binary(c.divides ? '/' : '*', scores, host_scalar(c.scale));
    if (c.mask) scores = host_binary('+', scores, *c.mask);
    const auto probs = host_softmax(scores, static_cast<int>(scores.shape.size()) - 1, false);
    auto magnitude = hv;
    for (float &x : magnitude.values) x = std::fabs(x);
    const auto want = host_matmul(probs, hv), bound = host_matmul(probs, magnitude);

    auto product = matmul(split(project(c.q)), permute(split(project(c.k)), last_two(hk.shape.size())));
    auto scores_of = c.scale == 1.0f ? product : c.divides ? product / tensor(c.scale) : product * tensor(c.scale);
    if (c.mask) scores_of = scores_of + input(*c.mask);
    auto out = matmul(nn::softmax(scores_of), split(project(c.v)));
    CompileOptions options{Device::webgpu()};
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;
    const auto kernel = Kernel::compile(out, options);
    const auto &launches = kernel.generated().launches;
    check(std::count_if(launches.begin(), launches.end(), [](const KernelLaunch &l) {
            return l.schedule.kind == ScheduleKind::WgslAttention;
          }) == 1,
          c.name + " runs as one WGSL attention stage");
    const auto got = run_poisoned(kernel, c.name);
    check(got.size() == want.values.size(), c.name + " output size");
    for (size_t i = 0; i < got.size(); ++i) {
      const float g = got[i], w = want.values[i];
      const std::string at = c.name + " output " + std::to_string(i) + ": " + std::to_string(g) + " vs " +
                             std::to_string(w);
      if (std::isnan(w)) check(std::isnan(g), at);
      else if (std::isinf(w)) check(g == w, at);
      else check(std::isfinite(g) && std::fabs(g - w) <= reordered * bound.values[i] + 1e-6, at);
    }
  }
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
      // A driver may evaluate exp(100) while compiling the shader and store
      // nothing (docs/webgpu.md#numerical-behavior).
      const auto kernel = Kernel::compile(cases[i].second, Device::webgpu());
      std::vector<std::vector<float>> runs;
      poisoned(2, cases[i].first, [&](std::span<float> out) {
        kernel.run_into(out);
        runs.emplace_back(out.begin(), out.end());
      }, std::vector<bool>(2, want[i] == inf));
      auto kept = runs.at(0);
      for (size_t k = 0; k < kept.size(); ++k)
        if (std::bit_cast<std::uint32_t>(runs[0][k]) == first_poison &&
            std::bit_cast<std::uint32_t>(runs[1][k]) == second_poison)
          kept[k] = inf;
      error = mismatch(kept, {want[i], want[i]}, 0.0f);
    } catch (const std::exception &e) {
      error = std::string("threw: ") + e.what();
    }
    check(error.empty(), std::string(cases[i].first) + " on a constant: " + error);
  }
}

static void split_stages_match_cpu() {
  HostRandom rng(73);
  // Positive values, so no sum cancels and a fused multiply-add stays within tolerance.
  auto input = [&](std::vector<int> shape) {
    auto h = host_random(rng, std::move(shape));
    for (float &v : h.values) v = std::fabs(v);
    return std::make_shared<Tensor>(h.shape, h.values);
  };
  std::vector<TensorPtr> parts;
  for (int i = 0; i < 12; ++i) parts.push_back(input({4, 64}));
  auto x = input({4, 64});
  auto shared = parts[0] * x;
  for (int i = 1; i < 12; ++i) shared = shared + parts[i] * x;
  auto product = parts[0] * tensor(0.01f);
  for (int i = 1; i < 9; ++i) product = product * parts[i] * tensor(0.01f);
  auto epilogue = matmul(input({4, 4}), parts[0]);
  for (int i = 1; i < 9; ++i) epilogue = epilogue + parts[i];
  auto reduction_epilogue = sum(product, {1}, true);
  for (int i = 0; i < 9; ++i) reduction_epilogue = reduction_epilogue + input({4, 1});
  auto reduced = parts[0] * tensor(0.01f);
  for (int i = 1; i < 7; ++i) reduced = reduced * parts[i] * tensor(0.01f);
  auto prologue = sum(reduced, {1}, true);
  for (int i = 0; i < 9; ++i) prologue = prologue + input({4, 1});
  auto twice = matmul(input({4, 4}), parts[0]), side = twice;
  for (int i = 1; i < 7; ++i) side = side + parts[i];
  twice = (twice + parts[7]) * side;
  for (int i = 8; i < 11; ++i) twice = twice + parts[i];
  const std::pair<const char *, TensorPtr> cases[] = {
      {"concat of 12", concat(parts)},
      {"12 products with a shared factor", shared},
      {"a reduction of a product of 9", sum(product, {1})},
      {"a matmul epilogue reading 9", epilogue},
      {"a reduction epilogue reading 9", reduction_epilogue},
      {"a stored prologue under a wide epilogue", prologue},
      {"a matmul read twice in its epilogue", twice},
  };
  for (const auto &[name, out] : cases) {
    const auto want = Kernel::compile(out, Device::cpu()).run();
    const auto kernel = Kernel::compile(out, Device::webgpu());
    check(kernel.generated().launches.size() > 1, std::string(name) + " runs in several stages");
    const auto error = mismatch(run_poisoned(kernel, name), want, 1e-5f);
    check(error.empty(), std::string(name) + ": " + error);
  }
}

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

static std::string bit_mismatch(const std::vector<float> &got, const std::vector<float> &want) {
  if (got.size() != want.size()) return "size " + std::to_string(got.size()) + ", expected " + std::to_string(want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    const auto g = std::bit_cast<std::uint32_t>(got[i]), w = std::bit_cast<std::uint32_t>(want[i]);
    if (g != w) {
      char text[64];
      std::snprintf(text, sizeof text, "output %zu has bits %08x, expected %08x", i, g, w);
      return text;
    }
  }
  return {};
}

static void tree_reductions() {
  HostRandom rng(7);
  using K = ReduceKind;
  struct Case {
    const char *name;
    std::vector<int> shape;
    K kind;
    std::vector<int> axes;
  };
  const Case cases[] = {
      {"row sum", {7, 1000}, K::Sum, {1}},       {"row mean", {3, 4097}, K::Mean, {1}},
      {"row max", {5, 777}, K::Max, {1}},        {"row min", {5, 777}, K::Min, {1}},
      {"two-axis sum", {4, 33, 65}, K::Sum, {1, 2}}, {"full sum", {100000}, K::Sum, {0}},
  };
  for (const auto &c : cases) {
    auto host = host_random(rng, c.shape);
    if (c.kind == K::Max || c.kind == K::Min) {
      host.values[3] = std::numeric_limits<float>::quiet_NaN();
      host.values[777 + 5] = -std::numeric_limits<float>::infinity();
    }
    auto x = std::make_shared<Tensor>(host.shape, host.values);
    for (int variant = 0; variant < 2; ++variant) {
      auto input = variant ? x * x : x;
      auto out = reduce(input, c.kind, c.axes);
      if (variant) out = sqrt(abs(out) + tensor(1.0f));
      CompileOptions options{Device::webgpu()};
      options.graph = GraphCompileOptions{};
      options.graph->schedule = ScheduleMode::Default;
      auto kernel = Kernel::compile(out, options);
      const std::string name = std::string(c.name) + (variant ? " with prologue and epilogue" : "");
      check(groups_steps(kernel.generated().launches.at(0).schedule),
            name + " uses a tree");
      auto squared = host;
      if (variant) for (float &v : squared.values) v = v * v;
      auto want = host_reduce(squared, c.kind, c.axes, false);
      const auto got = run_poisoned(kernel, name);
      auto magnitude = squared;
      for (float &v : magnitude.values) v = std::fabs(v);
      const auto bound = host_reduce(magnitude, K::Sum, c.axes, false);
      const double terms = double(host.values.size()) / want.values.size();
      for (size_t i = 0; i < got.size(); ++i) {
        double w = want.values[i];
        if (variant) w = std::sqrt(std::fabs(w) + 1.0);
        const std::string at = name + " output " + std::to_string(i) + ": " + std::to_string(got[i]) +
                               " vs " + std::to_string(w);
        if (std::isnan(w)) check(std::isnan(got[i]), at);
        else if (std::isinf(w)) check(got[i] == static_cast<float>(w), at);
        else if (c.kind == K::Max || c.kind == K::Min)
          check(variant ? std::fabs(got[i] - w) <= 4e-7 * std::fabs(w)
                        : bit_mismatch({got[i]}, {static_cast<float>(w)}).empty(), at);
        else check(std::fabs(got[i] - w) <= 1e-6 * terms * bound.values[i] + 1e-6, at);
      }
      // A mean's division may round by an ulp on a GPU, so only sums pin the order.
      if (variant || c.kind != K::Sum) continue;
      const size_t count = host.values.size() / got.size();
      const auto partials = static_cast<size_t>(kernel.generated().launches.at(0).schedule.transforms.at(0).amount);
      for (size_t i = 0; i < got.size(); ++i) {
        const std::vector<float> run(host.values.begin() + i * count, host.values.begin() + (i + 1) * count);
        const float folded = host_group_sum(run, {partials});
        check(std::memcmp(&got[i], &folded, sizeof(float)) == 0,
              name + " output " + std::to_string(i) + " adds in its group's order");
      }
    }
  }
}

static void tree_min_max_ties() {
  const float zero = 0.0f, negative_zero = -0.0f;
  const float first_nan = std::bit_cast<float>(0x7fc00001u), later_nan = std::bit_cast<float>(0xffc00002u);
  for (const int n : {64, 100, 2, 3, 63, 65, 129, 777, 4097, 1}) {
    std::vector<int> at;
    for (const int p : {0, 1, 2, 31, 32, 33, 62, 63, 64, 65, 66, 127, 128, 129, 255, 256, 257, 512, n - 2, n - 1})
      if (p >= 0 && p < n && std::find(at.begin(), at.end(), p) == at.end()) at.push_back(p);
    for (const ReduceKind kind : {ReduceKind::Min, ReduceKind::Max}) {
      const bool min = kind == ReduceKind::Min;
      const std::string kind_name = std::string(min ? "min" : "max") + " of " + std::to_string(n);
      std::vector<float> values;
      auto row = [&](int a, float first, int b, float later) {
        const size_t begin = values.size();
        values.resize(begin + static_cast<size_t>(n), min ? 1.0f : -1.0f);
        values[begin + static_cast<size_t>(a)] = first;
        if (b >= 0) values[begin + static_cast<size_t>(b)] = later;
      };
      for (const int a : at) {
        row(a, negative_zero, -1, 0);
        for (const int b : at)
          if (a < b) {
            row(a, negative_zero, b, zero);
            row(a, zero, b, negative_zero);
            row(a, first_nan, b, later_nan);
          }
      }
      constexpr int rows_per_block = 2;
      if (values.size() / static_cast<size_t>(n) % rows_per_block) row(0, zero, -1, 0);
      const int rows = static_cast<int>(values.size() / static_cast<size_t>(n));
      const HostTensor host{{rows, n}, values};
      auto graph = [&] { return reduce(std::make_shared<Tensor>(host.shape, host.values), kind, std::vector<int>{1}); };
      CompileOptions baseline_options{Device::webgpu()};
      baseline_options.graph = GraphCompileOptions{};
      baseline_options.graph->schedule = ScheduleMode::Baseline;
      const auto baseline = run_poisoned(Kernel::compile(graph(), baseline_options), kind_name + " baseline");
      const auto reference = host_reduce(host, kind, {1}, false).values;
      for (size_t i = 0; i < baseline.size(); ++i) {
        const std::string what = kind_name + " baseline row " + std::to_string(i);
        if (std::isnan(reference[i])) {
          check(bit_mismatch({baseline[i]}, {first_nan}).empty(), what + " keeps its first NaN");
        } else {
          check(bit_mismatch({baseline[i]}, {reference[i]}).empty(), what + " matches the host fold bit for bit");
        }
      }
      auto swapped = baseline;
      for (float &v : swapped)
        if (v == 0.0f) v = -v;
      check(!bit_mismatch(baseline, swapped).empty(), kind_name + ": the comparison tells the two zeros apart");
      auto expect = [&](std::vector<float> got, const std::string &schedule) {
        const std::string error = bit_mismatch(got, baseline);
        check(error.empty(), kind_name + " " + schedule + " matches Baseline bit for bit: " + error);
      };
      CompileOptions default_options{Device::webgpu()};
      default_options.graph = GraphCompileOptions{};
      default_options.graph->schedule = ScheduleMode::Default;
      const auto kernel = Kernel::compile(graph(), default_options);
      check(groups_steps(kernel.generated().launches.at(0).schedule) == (n >= 64),
            kind_name + " takes a tree under Default exactly from 64 terms");
      expect(run_poisoned(kernel, kind_name + " default"), "default");
      auto forced = [&](auto schedule_of, std::uint32_t block_x, std::uint32_t grid_x) {
        GenerateOptions options{genType::WGSL};
        options.schedule = ScheduleMode::Baseline;
        auto g = generate(graph(), options);
        auto &stage = g.plan.stages.at(0);
        stage.schedule = schedule_of(stage);
        validate_plan(g.plan, genType::WGSL);
        const std::string schedule = schedule_text(stage.schedule);
        auto code = generate_wgsl(g.plan, g.kernel_name);
        check(code.launches.at(0).block_x == block_x && code.launches.at(0).grid_x == grid_x,
              kind_name + " " + schedule + " launches " + std::to_string(grid_x) + " workgroups of " +
                  std::to_string(block_x));
        g.source = std::move(code.source);
        g.launches = std::move(code.launches);
        expect(run_poisoned(WebGpuKernel::compile(std::move(g)), kind_name + " " + schedule), schedule);
      };
      if (n > 1)
        for (const int partials : {64, 128, 256})
          forced([&](const StagePlan &stage) { return group_sum(stage, partials); }, partials, rows);
      forced([](const StagePlan &stage) { return unroll_axis(stage, 0, rows_per_block); }, wgsl_workgroup_size,
             (rows / rows_per_block + wgsl_workgroup_size - 1) / wgsl_workgroup_size);
    }
  }
}

static void input_updates() {
  auto x = tensor({3}, {1, 2, 3});
  auto w = tensor({3}, {10, 20, 30});
  auto kernel = Kernel::compile(x * w, Device::webgpu());
  auto expect = [&](std::vector<float> want, const std::string &what) {
    check(run_poisoned(kernel, what) == want, what);
  };
  expect({10, 40, 90}, "first run");
  expect({10, 40, 90}, "unchanged inputs");
  x->values()[0] = 5;
  expect({50, 40, 90}, "a write through values()");
  size_t xi = 0;
  for (const auto &b : kernel.generated().bindings)
    if (b.input == x) xi = b.argument_index;
  auto other = tensor({3}, {-1, -1, -1});
  kernel.bind_input(xi, other);
  expect({-10, -20, -30}, "a rebound tensor");
  other->values()[2] = 2;
  expect({-10, -20, 60}, "a write to the rebound tensor");
  auto p = tensor({3}, {1, 2, 3});
  auto doubled = Kernel::compile(p * tensor(2.0f), Device::webgpu());
  check(run_poisoned(doubled, "parameter before a step") == std::vector<float>{2, 4, 6}, "parameter before a step");
  nn::SGD sgd({p}, 0.25f);
  auto step = sgd.compile(sum(p * p));
  step();
  check(run_poisoned(doubled, "parameter after a step") == std::vector<float>{1, 2, 3}, "parameter after a step");
  std::vector<float> span{1, 1, 1};
  kernel.bind_input(xi, std::span<const float>(span));
  expect({10, 20, 30}, "a borrowed span");
  span[1] = 3;
  expect({10, 60, 30}, "a borrowed span changed without values()");
  kernel.reset_inputs();
  expect({50, 40, 90}, "the retained input after reset");
}

// Every scalar an Adam step reads changes between calls: the bias corrections
// on each update, the accumulation flag on each call, the learning rate when
// set, and the batch. A WebGPU kernel that keeps a stale copy of one of them
// leaves the WebGPU trajectory from the CPU one.
static void optimizer_inputs() {
  struct Run {
    TensorPtr p = tensor({2}, {1.0f, -2.0f}), x = tensor({2}, {0.0f, 0.0f});
    nn::Adam adam{{p}, 0.1f};
    nn::TrainStep step;
    explicit Run(Device device) : step(compiled(device)) {}
    nn::TrainStep compiled(Device device) {
      adam.accumulation_steps = 2;
      auto d = p - x;
      return adam.compile(sum(d * d), device);
    }
    float operator()(int call) {
      if (call == 4) adam.lr = 0.05f;
      x->values()[0] = 0.25f * call;
      return step();
    }
  };
  Run cpu(Device::cpu()), gpu(Device::webgpu());
  for (int call = 0; call < 6; ++call) {
    const std::string what = "Adam step " + std::to_string(call) + " on WebGPU equals the CPU";
    const float want = cpu(call), got = gpu(call);
    const auto loss = mismatch({got}, {want}, 1e-5f);
    check(loss.empty(), what + ": loss " + loss);
    const auto parameter = [](const Run &run) {
      const auto values = std::as_const(*run.p).values();
      return std::vector<float>(values.begin(), values.end());
    };
    const auto error = mismatch(parameter(gpu), parameter(cpu), 1e-5f);
    check(error.empty(), what + ": parameter " + error);
  }
}

static void resident_function() {
  auto w = tensor({3}, {1, 2, 3}), m = tensor({3}, {0, 0, 0});
  FunctionOptions options = Device::webgpu();
  options.write_back = {w, m};
  options.resident = true;
  auto step = jit([&](const TensorList &in) -> TensorList {
    return {sum(w * in.at(0)), w - in.at(0) * tensor(0.5f), m + w};
  }, options);
  rejects<std::logic_error>([&] { step.kernels({{3}}); }, "a resident WebGPU function has no kernels");
  std::vector<float> ws{1, 2, 3}, ms{0, 0, 0};
  float next = 1;
  auto expect_step = [&](const std::string &what) {
    auto x = tensor({3}, {next, -next, 2 * next});
    next += 1;
    float loss = 0;
    for (size_t i = 0; i < 3; ++i) {
      loss += ws[i] * x->values()[i];
      ms[i] += ws[i];
      ws[i] -= 0.5f * x->values()[i];
    }
    auto out = tensor({}, {std::nanf("")});
    step.call_into({x}, {out});
    check(out->values()[0] == loss, what + ": loss " + std::to_string(out->values()[0]) + ", expected " +
                                        std::to_string(loss));
  };
  expect_step("first call uploads the host state");
  expect_step("second call reads the first call's state");
  const float nan = std::nanf("");
  std::fill(w->values().begin(), w->values().end(), nan);
  std::fill(m->values().begin(), m->values().end(), nan);
  expect_step("a call reads the device state, not the host's");
  check(std::isnan(w->values()[0]) && std::isnan(m->values()[2]), "calls do not write the host state");
  step.download_state();
  check(std::vector<float>(w->values().begin(), w->values().end()) == ws &&
            std::vector<float>(m->values().begin(), m->values().end()) == ms,
        "download_state publishes both tensors, each updated from the old state");
  expect_step("an update that is never downloaded");
  w->values()[0] = 10;
  ws = {10, w->values()[1], w->values()[2]};
  ms = {m->values()[0], m->values()[1], m->values()[2]};
  step.upload_state();
  expect_step("upload_state replaces the device state");
  rejects<std::invalid_argument>([&] { step({tensor({2}, {1, 1})}); }, "other input shapes");
  step.download_state();
  check(w->values()[0] == ws[0] && m->values()[0] == ms[0], "the uploaded state was updated");
}

static void resident_program_storage() {
  std::vector<float> xs(16 * 16);
  for (size_t i = 0; i < xs.size(); ++i) xs[i] = static_cast<float>((i * 7) % 11) / 8.0f - 0.5f;
  auto run = [&](Device device) {
    auto x = tensor({16, 16}, xs);
    auto n = tensor({1}, {0});
    FunctionOptions options = device;
    options.write_back = {n};
    options.resident = true;
    auto f = jit([&](const TensorList &in) -> TensorList {
      auto a = matmul(x, x) + in.at(0);
      auto b = nn::softmax(matmul(a, transpose(x)));
      auto c = sum(exp(b) * a, {1});
      return {c + sum(a, {1}), b, x, n + tensor(1.0f)};
    }, options);
    std::vector<float> got;
    for (float shift : {0.0f, 1.0f, -2.0f}) {
      for (const auto &out : f({tensor({16, 16}, std::vector<float>(256, shift))}))
        got.insert(got.end(), out->values().begin(), out->values().end());
    }
    f.download_state();
    got.push_back(n->values()[0]);
    return got;
  };
  const auto want = run(Device::cpu()), got = run(Device::webgpu());
  check(want.back() == 3, "the C program counted three calls");
  const auto error = mismatch(got, want, 1e-4f);
  check(error.empty(), "resident WebGPU program against C: " + error);
}

static void resident_uploads() {
  auto p = tensor({2}, {1, 2}), n = tensor({1}, {0});
  FunctionOptions options = Device::webgpu();
  options.write_back = {n};
  options.resident = true;
  auto f = jit([&](const TensorList &) -> TensorList { return {p * tensor(3.0f), n}; }, options);
  auto values = [&] {
    auto out = f({})[0];
    return std::vector<float>(out->values().begin(), out->values().end());
  };
  check(values() == std::vector<float>{3, 6}, "first call");
  const std::span<float> stale = p->values();
  stale[0] = 5;
  check(values() == std::vector<float>{15, 6}, "a write through values() reaches the next call");
  stale[1] = 7;
  check(values() == std::vector<float>{15, 6}, "a write that skips values() leaves the version, so no upload");
  p->values();
  check(values() == std::vector<float>{15, 21}, "values() marks the tensor changed");
}

static void empty_outputs() {
  FunctionOptions options = Device::webgpu();
  options.resident = true;
  auto f = jit([](const TensorList &in) -> TensorList { return {exp(in.at(0)), sum(exp(in.at(0)))}; }, options);
  const auto out = f({zeros({0, 3})});
  check(out.at(0)->numel() == 0 && out.at(1)->values()[0] == 0, "an empty output beside a reduction of it");
}

static void failed_readback() {
  auto p = tensor({4}, {1, 2, 3, 4});
  FunctionOptions options = Device::webgpu();
  options.resident = true;
  auto f = jit([&](const TensorList &) -> TensorList { return {p * tensor(2.0f)}; }, options);
  webgpu_detail::test::fail_next_readback();
  rejects<std::runtime_error>([&] { f({}); }, "a download whose readback buffer Dawn refuses");
  const auto out = f({})[0];
  check(std::vector<float>(out->values().begin(), out->values().end()) == std::vector<float>{2, 4, 6, 8},
        "the next download replaces the refused readback buffer");
}

#ifdef __linux__
static long status_kb(const char *field) {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.rfind(field, 0) == 0) return std::stol(line.substr(std::strlen(field)));
  throw std::runtime_error(std::string("no ") + field + " in /proc/self/status");
}

static void upload_memory() {
  constexpr int count = 8, numel = 32 << 20;
  std::vector<TensorPtr> parts;
  for (int i = 0; i < count; ++i) {
    std::vector<float> values(numel, float(i + 1));
    std::fill(values.begin() + numel / 2, values.end(), float(3 * (i + 1)));
    parts.push_back(tensor({2, numel / 2}, values));
  }
  auto total = parts[0];
  for (int i = 1; i < count; ++i) total = total + parts[i];
  const auto kernel = Kernel::compile(sum(total, {1}), Device::webgpu());
  std::ofstream reset("/proc/self/clear_refs");
  reset << "5";
  reset.close();
  check(!reset.fail(), "reset the peak memory through /proc/self/clear_refs");
  const long before = status_kb("VmRSS:");
  const auto got = kernel.run();
  const long growth_mb = (status_kb("VmHWM:") - before) / 1024;
  for (int half : {0, 1}) {
    const double want = (half ? 3.0 : 1.0) * numel / 2 * count * (count + 1) / 2;
    check(std::fabs(got[half] - want) <= 1e-4 * want,
          "half " + std::to_string(half) + " of the upload sums to " + std::to_string(want));
  }
  check(growth_mb < 512, "the first run over 1024 MB of inputs raised peak memory by " +
                             std::to_string(growth_mb) + " MB, under 512");
}
#endif

static void unwritten_output() {
  auto g = generate(tensor({4}, {1, 2, 3, 4}) * tensor(2.0f), {genType::WGSL});
  auto &launch = g.launches.at(0);
  launch.source.insert(launch.source.find('{', launch.source.find("fn " + launch.entry_name + "(")) + 1, " return; ");
  const auto kernel = WebGpuKernel::compile(std::move(g));
  rejects<std::runtime_error>([&] { run_poisoned(kernel, "a kernel that returns first"); },
                              "a kernel that writes nothing");
}

int main(int argc, char **argv) {
  const bool require = argc > 1 && std::strcmp(argv[1], "--require") == 0;
  const auto available = webgpu_availability();
  if (!available.available) {
    std::cerr << "webgpu: " << available.reason << '\n';
    return require ? 1 : 77;
  }
  webgpu_detail::test::upload_output_before_run(true);
  try {
    unwritten_output();
    numeric_corpus();
    computed_constants();
    split_stages_match_cpu();
    trig_range();
    tree_reductions();
    tree_min_max_ties();
    output_blocks();
    fused_attention();
    input_updates();
    optimizer_inputs();
    resident_function();
    resident_program_storage();
    resident_uploads();
    empty_outputs();
    failed_readback();
#ifdef __linux__
    upload_memory();
#endif
    std::cout << "webgpu hardware tests passed: " << checks << " checks on " << available.reason << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
