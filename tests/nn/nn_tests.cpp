#include "intellect.hpp"
#include "support/poison.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
using TensorPtr = std::shared_ptr<Tensor>;

namespace {
int failures = 0;
CompileOptions base_options;

void check(bool ok, const std::string &what) {
  if (!ok) {
    failures++;
    std::printf("FAIL %s\n", what.c_str());
  }
}

template <class F> void expect_throw(F &&f, const std::string &what) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  check(false, what + " did not throw");
}

bool close(const std::vector<float> &got, const std::vector<float> &want,
           float tol) {
  if (got.size() != want.size())
    return false;
  for (size_t i = 0; i < got.size(); i++)
    if (!(std::fabs(got[i] - want[i]) <= tol * std::max(1.0f, std::fabs(want[i]))))
      return false;
  return true;
}

std::string show(const std::vector<float> &values) {
  std::string out;
  for (float v : values)
    out += " " + std::to_string(v);
  return out;
}

std::vector<float> run(const TensorPtr &e, Backend backend = Backend::C) {
  CompileOptions o = base_options;
  o.backend = backend;
  return run_poisoned(Kernel::compile(e, o), "nn kernel");
}

void expect(const std::string &name, Backend backend, const TensorPtr &e,
            const std::vector<float> &want, float tol = 0) {
  auto got = run(e, backend);
  check(close(got, want, tol), name + (backend == Backend::C ? " (C):" : " (LLVM):") +
                                   show(got));
}

void ops(Backend be) {
  auto a = tensor({2, 3}, {1, -2, 3, 0, 5, -6});
  auto p = tensor({2, 3}, {1, 2, 4, 8, 16, 0.5f});
  std::vector<float> e, l, s, t, r, sn, cs;
  for (float v : {1.f, 2.f, 4.f, 8.f, 16.f, .5f}) {
    e.push_back(std::exp(v));
    l.push_back(std::log(v));
    s.push_back(std::sqrt(v));
  }
  for (float v : {1.f, -2.f, 3.f, 0.f, 5.f, -6.f}) {
    t.push_back(std::tanh(v));
    r.push_back(std::erf(v));
    sn.push_back(std::sin(v));
    cs.push_back(std::cos(v));
  }
  expect("exp", be, exp(p), e, 1e-6f);
  expect("log", be, log(p), l, 1e-6f);
  expect("sqrt", be, sqrt(p), s);
  expect("abs", be, abs(a), {1, 2, 3, 0, 5, 6});
  expect("tanh", be, tanh(a), t, 1e-6f);
  expect("erf", be, erf(a), r, 1e-6f);
  expect("pow", be, pow(p, a), {1, 0.25f, 64, 1, 1048576, 64}, 1e-6f);
  expect("pow broadcast", be, pow(p, tensor({3}, {2, 3, 0.5f})),
         {1, 8, 2, 64, 4096, std::sqrt(0.5f)}, 1e-6f);
  expect("pow scalar", be, pow(a, 3.0f), {1, -8, 27, 0, 125, -216}, 1e-6f);
  expect("sin", be, sin(a), sn, 1e-6f);
  expect("cos", be, cos(a), cs, 1e-6f);
  expect("relu", be, relu(a), {1, 0, 3, 0, 5, 0});
  expect("argmax", be, argmax(a, 1), {2, 1});
  expect("argmin keepdims", be, argmin(a, 0, true), {1, 0, 1});
  expect("cumsum", be, cumsum(a, -1), {1, -1, 2, 0, 5, -1});
  expect("clamp", be, clamp(a, -1.5f, 3.0f), {1, -1.5f, 3, 0, 3, -1.5f});
  expect("maximum broadcast", be, maximum(a, tensor({3}, {0, 0, 4})), {1, 0, 4, 0, 5, 4});
  expect("minimum", be, minimum(a, tensor(0.0f)), {0, -2, 0, 0, 0, -6});
  expect("less", be, less(a, tensor(1.0f)), {0, 1, 0, 1, 0, 1});
  expect("equal", be, equal(a, tensor({3}, {1, 5, 3})), {1, 0, 1, 0, 1, 0});
  expect("negate", be, -a, {-1, 2, -3, 0, -5, 6});
  expect("transpose", be, transpose(a), {1, 0, -2, 5, 3, -6});
  expect("transpose expression", be, transpose(a + a), {2, 0, -4, 10, 6, -12});
  expect("reshape expression", be, reshape(a * tensor(2.0f), {3, -1}),
         {2, -4, 6, 0, 10, -12});
  expect("flatten", be, flatten(tensor({2, 1, 2}, {1, 2, 3, 4}), 1) + tensor({2}, {10, 20}),
         {11, 22, 13, 24});
  auto c = tensor({2, 3, 2}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  expect("permute rank 3", be, permute(c, {2, 0, 1}), {0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11});
  expect("expand root", be, expand(tensor({3}, {1, 2, 3}), {2, 3}), {1, 2, 3, 1, 2, 3});
  expect("expand constant", be, expand(tensor(7.0f), {2}), {7, 7});
  expect("expand into matmul", be,
         matmul(expand(tensor({1, 2}, {1, 1}), {3, 2}), tensor({2, 1}, {2, 3})), {5, 5, 5});
  expect("slice step", be, slice(c, 2, 1, 2) + slice(tensor({5}, {1, 2, 3, 4, 5}), 0, -1, 100),
         {6, 8, 10, 12, 14, 16});
  expect("slice python bounds", be, slice(tensor({5}, {1, 2, 3, 4, 5}), 0, -4, 100, 2), {2, 4});
  expect("pad", be, pad(tensor({1, 2}, {1, 2}), {{1, 0}, {0, 1}}, 9.0f), {9, 9, 9, 1, 2, 9});
  expect("pad expression", be, pad(tensor({2}, {3, 4}), {{1, 1}}) * tensor(2.0f), {0, 6, 8, 0});
  expect("concat", be, concat({a, tensor({2, 1}, {7, 8})}, -1), {1, -2, 3, 7, 0, 5, -6, 8});
  expect("stack", be, stack({tensor({2}, {1, 2}), tensor({2}, {3, 4})}, 1), {1, 3, 2, 4});
  auto halves = split(a, {1, 2}, 1);
  expect("split", be, halves[1] - halves[0], {-3, 2, 5, -6});
  expect("softmax rows", be,
         sum(exp(a - max(a, {1}, true)) / sum(exp(a - max(a, {1}, true)), {1}, true), {1}),
         {1, 1}, 1e-6f);
  auto image = tensor({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  expect("conv2d", be, nn::conv2d(image, tensor({1, 1, 2, 2}, {1, 2, 3, 4}), tensor({1}, {10})),
         {47, 57, 77, 87});
  expect("conv2d padding and stride", be,
         nn::conv2d(image, tensor({1, 1, 1, 2}, {1, -1}), nullptr, {2, 1}, {0, 1}),
         {-1, -1, -1, 3, -7, -1, -1, 9});
  expect("max_pool2d pairs", be, nn::max_pool2d(image, {2, 3}, {1, 1}), {6, 9});
  expect("avg_pool2d", be, nn::avg_pool2d(image, 2, 1), {3, 4, 6, 7});
  expect("avg_pool2d without padding in the count", be, nn::avg_pool2d(image, 2, 2, 1, false, false),
         {1, 2.5f, 5.5f, 7});
}

void view_bits(Backend be) {
  const auto bits = [](const std::vector<float> &values) {
    std::vector<uint32_t> out;
    for (float v : values)
      out.push_back(std::bit_cast<uint32_t>(v));
    return out;
  };
  const float payload = std::bit_cast<float>(0x7fc54321u), negative = std::bit_cast<float>(0xffc00001u);
  const float fill = std::bit_cast<float>(0x7fd12345u), inf = std::numeric_limits<float>::infinity();
  auto x = tensor({5}, {payload, -0.0f, negative, -inf, 0.0f});
  auto moved = run(pad(slice(x, 0, 0, 5, 2), {{1, 1}}, fill), be);
  check(bits(moved) == bits({fill, payload, negative, 0.0f, fill}),
        "slice and pad keep NaN payloads, signs and the fill's bits");
  auto joined = run(concat({x, slice(x, 0, 1, 2)}, 0), be);
  check(joined.size() == 6 && std::isnan(joined[0]) && std::isnan(joined[2]) &&
            bits({joined[1], joined[3], joined[4], joined[5]}) == bits({-0.0f, -inf, 0.0f, -0.0f}),
        "concat keeps signed zeros and infinities, and NaN stays NaN");
}

double correlation(const std::vector<float> &a, const std::vector<float> &b, size_t lag = 0) {
  const size_t n = a.size() - lag;
  double ma = 0, mb = 0;
  for (size_t i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i + lag];
  }
  ma /= n;
  mb /= n;
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; i++) {
    ab += (a[i] - ma) * (b[i + lag] - mb);
    aa += (a[i] - ma) * (a[i] - ma);
    bb += (b[i + lag] - mb) * (b[i + lag] - mb);
  }
  return ab / std::sqrt(aa * bb);
}

void uniform_draws(Backend be) {
  constexpr int n = 1 << 20;
  const std::string tag = be == Backend::C ? " (C)" : " (LLVM)";
  auto options = base_options;
  options.backend = be;
  auto seed = tensor(std::vector<int>{}, std::vector<float>{41.0f});
  Kernel kernel = Kernel::compile(stateless_uniform(seed, {n}, 9), options);
  const auto u = kernel.run();
  check(kernel.run() == u, "stateless_uniform repeats its draw" + tag);
  seed->values()[0] = 42.0f;
  const auto next_seed = kernel.run();
  seed->values()[0] = 41.0f;
  const auto next_stream = Kernel::compile(stateless_uniform(seed, {n}, 10), options).run();

  double mean = 0, variance = 0;
  bool lattice = true;
  std::vector<int> high(16), low(16);
  for (float v : u) {
    const float scaled = v * 0x1p24f;
    lattice = lattice && v >= 0.0f && v < 1.0f && scaled == std::floor(scaled);
    const auto k = static_cast<uint32_t>(scaled);
    high[k >> 20]++;
    low[k & 15]++;
    mean += v;
  }
  mean /= n;
  for (float v : u)
    variance += (v - 0.5) * (v - 0.5);
  variance /= n;
  check(lattice, "stateless_uniform gives multiples of 2^-24 in [0, 1)" + tag);
  check(std::fabs(mean - 0.5) < 0.003, "stateless_uniform mean " + std::to_string(mean) + tag);
  check(std::fabs(variance - 1.0 / 12) < 0.001,
        "stateless_uniform variance " + std::to_string(variance) + tag);
  for (int b = 0; b < 16; b++)
    check(std::abs(high[b] - n / 16) < 4096 && std::abs(low[b] - n / 16) < 4096,
          "stateless_uniform bucket " + std::to_string(b) + " is near n / 16" + tag);
  for (const auto &[name, other] : {std::pair{"the next seed", next_seed}, std::pair{"the next stream", next_stream}}) {
    size_t equal = 0;
    for (int i = 0; i < n; i++)
      equal += u[i] == other[i];
    check(equal < 8, std::string(name) + " draws anew" + tag);
    check(std::fabs(correlation(u, other)) < 0.01, std::string(name) + " is uncorrelated" + tag);
  }
  check(std::fabs(correlation(u, u, 1)) < 0.01, "neighboring elements are uncorrelated" + tag);
}

void source_only() {
  GenerateOptions g;
  g.backend = genType::ASM;
  auto x = tensor({3}, {1, 4, 9});
  auto asm_source = generate(sqrt(x) + less(x, tensor(5.0f)) + equal(x, tensor(4.0f)), g).source;
  check(asm_source.find("sqrtss") != std::string::npos, "asm sqrt uses sqrtss");
  check(asm_source.find("seta") != std::string::npos, "asm less uses seta");
  check(generate(abs(x), g).source.find("andl $0x7fffffff") != std::string::npos,
        "asm abs clears the sign bit");
  check(generate(clamp(x, 2.0f, 5.0f), g).source.find("minss") != std::string::npos,
        "asm clamp uses minss");
  expect_throw([&] { generate(exp(x), g); }, "asm exp");
  expect_throw([&] { generate(log(x), g); }, "asm log");
  for (const auto &[name, expression] : {std::pair{"softmax", nn::softmax(x)},
                                         std::pair{"logsumexp", nn::logsumexp(x)},
                                         std::pair{"tanh", tanh(x)},
                                         std::pair{"erf", erf(x)},
                                         std::pair{"pow", pow(x, x)},
                                         std::pair{"sin", sin(x)},
                                         std::pair{"cos", cos(x)},
                                         std::pair{"sigmoid", nn::sigmoid(x)},
                                         std::pair{"silu", nn::silu(x)},
                                         std::pair{"gelu_tanh", nn::gelu_tanh(x)},
                                         std::pair{"gelu", nn::gelu(x)}}) {
    try {
      generate(expression, g);
      check(false, std::string("asm ") + name + " did not throw");
    } catch (const std::exception &e) {
      check(std::string(e.what()).find("use the C or LLVM backend") != std::string::npos,
            std::string("asm ") + name + " names the C and LLVM backends: " + e.what());
    }
  }
  auto no_classes = tensor({2, 0}, std::vector<float>{});
  check(!generate(nn::logsumexp(no_classes), g).source.empty() &&
            !generate(nn::softmax(no_classes), g).source.empty(),
        "asm generates softmax and logsumexp over an empty axis, which need no exp or log");

  g.backend = genType::CUDA;
  auto cuda = generate(transpose(exp(tensor({2, 2}, {1, 2, 3, 4}))) +
                       sum(where(less(x, x), x, tensor(0.0f))), g);
  check(cuda.source.find("expf") != std::string::npos, "cuda exp uses expf");
  check(!cuda.launches.empty(), "cuda launches");
}

int reduction_stages(const KernelPlan &plan) {
  int count = 0;
  for (const auto &stage : plan.stages)
    count += stage.compute && stage.compute->op == Op::REDUCE;
  return count;
}

bool stores_at_most(const KernelPlan &plan, long long largest) {
  for (const auto &buffer : plan.buffer_specs)
    if (checked_numel(buffer.shape) > largest)
      return false;
  return true;
}

bool stores_reduction_operand(const KernelPlan &plan) {
  std::unordered_set<const IOp *> stored;
  for (const auto &stage : plan.stages)
    stored.insert(stage.value.get());
  for (const auto &stage : plan.stages)
    if (stage.compute && stage.compute->op == Op::REDUCE && stored.count(stage.compute->src[0].get()))
      return true;
  return false;
}

void convolution_plans() {
  enum class Input { Plain, Dropout, Nhwc, Twice };
  struct Conv {
    std::vector<int> x, w;
    nn::Size2 stride, padding, dilation;
    int groups;
    Input input = Input::Plain;
  };
  for (const auto &c : {Conv{{2, 4, 6, 7}, {8, 4, 3, 3}, 1, 1, 1, 1},
                        Conv{{2, 4, 7, 8}, {6, 2, 3, 2}, {2, 3}, {1, 2}, {2, 1}, 2},
                        Conv{{1, 64, 8, 8}, {64, 64, 3, 3}, 1, 1, 1, 1},
                        Conv{{64, 3, 32, 32}, {16, 3, 3, 3}, 1, 1, 1, 1},
                        Conv{{2, 4, 6, 7}, {8, 4, 3, 3}, 1, 1, 1, 1, Input::Dropout},
                        Conv{{2, 4, 6, 7}, {8, 4, 3, 3}, 1, 1, 1, 1, Input::Nhwc},
                        Conv{{2, 4, 6, 7}, {1, 4, 3, 3}, 1, 1, 1, 1, Input::Twice},
                        Conv{{2, 4, 6, 7}, {8, 4, 3, 3}, 1, 0, 1, 1, Input::Dropout},
                        Conv{{1, 64, 8, 8}, {64, 64, 3, 3}, 1, 0, 1, 1, Input::Nhwc},
                        Conv{{1, 4, 8, 8}, {4, 1, 3, 3}, 3, 1, 1, 4, Input::Nhwc}}) {
    auto x = full(c.input == Input::Nhwc ? std::vector<int>{c.x[0], c.x[2], c.x[3], c.x[1]} : c.x,
                  0.5f);
    auto w = full(c.w, 0.5f), b = full({c.w[0]}, 0.5f);
    const auto input = c.input == Input::Dropout ? nn::dropout(x, 0.5f)
                       : c.input == Input::Nhwc  ? permute(x, {0, 3, 1, 2})
                                                 : x;
    auto conv = [&](const TensorPtr &weight) {
      return nn::conv2d(input, weight, b, c.stride, c.padding, c.dilation, c.groups);
    };
    const int convs = c.input == Input::Twice ? 2 : 1;
    auto y = convs == 2 ? conv(w) + conv(full(c.w, 0.25f)) : conv(w);
    const auto grads = gradients(sum(y * y), {x, w});
    const long long padded = 1LL * c.x[0] * c.x[1] * (c.x[2] + 2 * c.padding.height) *
                             (c.x[3] + 2 * c.padding.width);
    const long long spread =
        1LL * c.x[0] * c.w[0] *
        std::max(c.x[2] + (c.w[2] - 1) * c.dilation.height, y->shape[2] * c.stride.height) *
        std::max(c.x[3] + (c.w[3] - 1) * c.dilation.width, y->shape[3] * c.stride.width);
    const long long largest = std::max<long long>(
        {checked_numel(c.x), padded, checked_numel(y->shape), spread, checked_numel(c.w)});
    const std::tuple<const char *, TensorPtr, int> roots[] = {{"conv2d", y, convs},
                                                              {"input gradient", grads[0], 2 * convs},
                                                              {"weight gradient", grads[1], convs + 1}};
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (const auto &[name, root, sums] : roots) {
          GenerateOptions options{backend};
          options.schedule = mode;
          const auto plan = generate(root, options).plan;
          const std::string tag = std::string(name) + " of x " + shape_to_str(c.x) + " padding " +
                                  std::to_string(c.padding.height) + " input " +
                                  std::to_string(static_cast<int>(c.input)) + ", backend " +
                                  std::to_string(static_cast<int>(backend)) + ", schedule " +
                                  std::to_string(static_cast<int>(mode));
          check(reduction_stages(plan) == sums, tag + " is one sum per convolution, besides the forward's");
          check(stores_at_most(plan, largest), tag + " stores no product");
          check(!stores_reduction_operand(plan), tag + " stores no reduction's operand");
        }
  }
}

void pool_plans() {
  auto x = full({2, 3, 16, 16}, 0.5f);
  for (int k : {3, 7}) {
    auto max = nn::max_pool2d(x, k, 1, k / 2), avg = nn::avg_pool2d(x, k, 1, k / 2);
    const std::tuple<const char *, TensorPtr, size_t, size_t> roots[] = {
        {"max_pool2d", max, 2, 2},
        {"avg_pool2d", avg, 2, 2},
        {"max_pool2d backward", gradients(sum(max * max), {x})[0], 4, 4},
        {"avg_pool2d backward", gradients(sum(avg * avg), {x})[0], size_t(k + 3), size_t(k + 3)},
        {"max_pool2d backward without y", gradients(sum(max), {x})[0], 3, 3}};
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (const auto &[name, root, stages, wgsl_stages] : roots) {
          GenerateOptions options{backend};
          options.schedule = mode;
          const std::string tag = std::string(name) + " " + std::to_string(k) + "x" + std::to_string(k) +
                                  ", backend " + std::to_string(static_cast<int>(backend)) +
                                  ", schedule " + std::to_string(static_cast<int>(mode));
          check(generate(root, options).plan.stages.size() == (backend == genType::WGSL ? wgsl_stages : stages),
                tag + " stage count");
        }
  }
}

const std::vector<int> resnet_x{64, 512, 28, 28}, resnet_w{512, 512, 3, 3};

void resnet_layer_plans() {
  try {
    auto y = nn::conv2d(full(resnet_x, 0.125f), full(resnet_w, 0.125f), nullptr, 1, 1);
    const long long padded = 64LL * 512 * 30 * 30;
    for (auto backend : {genType::C, genType::CUDA})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        GenerateOptions options{backend};
        options.schedule = mode;
        const auto plan = generate(y, options).plan;
        const std::string tag = "ResNet layer, backend " + std::to_string(static_cast<int>(backend)) +
                                ", schedule " + std::to_string(static_cast<int>(mode));
        check(reduction_stages(plan) == 1, tag + " is one sum");
        check(stores_at_most(plan, padded), tag + " stores no product");
      }
  } catch (const std::exception &e) {
    check(false, std::string("ResNet layer plans: ") + e.what());
  }
}

void resnet_layer_cuda() {
  auto y = nn::conv2d(full(resnet_x, 0.125f), full(resnet_w, 0.125f), nullptr, 1, 1);
  const auto got = Kernel::compile(y, CompileOptions{Device::cuda()}).run();
  size_t wrong = 0;
  for (size_t i = 0; i < got.size(); i++) {
    const size_t row = i / 28 % 28, column = i % 28;
    const int edges = (row == 0 || row == 27) + (column == 0 || column == 27);
    wrong += got[i] != (edges == 0 ? 72.0f : edges == 1 ? 48.0f : 32.0f);
  }
  check(got.size() == static_cast<size_t>(64) * 512 * 28 * 28 && wrong == 0,
        "ResNet layer on CUDA: " + std::to_string(wrong) + " wrong outputs");
}

static_assert(!std::is_copy_constructible_v<Tensor> && !std::is_copy_assignable_v<Tensor>);

void errors() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  try {
    tensor({3}, {1, 2});
    check(false, "tensor with too few values did not throw");
  } catch (const std::invalid_argument &) {
  } catch (const std::exception &) {
    check(false, "tensor with too few values threw something other than invalid_argument");
  }
  const TensorPtr null;
  expect_throw([&] { null + a; }, "null + tensor");
  expect_throw([&] { null - a; }, "null - tensor");
  expect_throw([&] { null * a; }, "null * tensor");
  expect_throw([&] { null / a; }, "null / tensor");
  expect_throw([&] { -null; }, "-null");
  expect_throw([&] { matmul(null, a); }, "matmul of a null lhs");
  expect_throw([&] { reshape(a, {4, 2}); }, "reshape to another size");
  expect_throw([&] { reshape(a, {-1, -1}); }, "reshape with two -1");
  expect_throw([&] { permute(a, {0, 0}); }, "permute repeating an axis");
  expect_throw([&] { expand(a, {3, 3}); }, "expand to an incompatible shape");
  expect_throw([&] { (a + a)->values(); }, "values() of an expression");
  expect_throw([&] { gradients(a + a, {a}); }, "gradients of a non-scalar");
  auto ids = tensor({2}, {1, 0});
  expect_throw([&] { gather(a, ids, 2); }, "gather axis past the table rank");
  expect_throw([&] { gather(a, ids, -3); }, "negative gather axis past the table rank");
  expect_throw([&] { gather(tensor(1.0f), ids); }, "gather from a scalar table");
  expect_throw([&] { gather(nullptr, ids); }, "gather from a null table");
  expect_throw([&] { gather(a, nullptr); }, "gather with null ids");
  auto unallocated_table = expand(tensor(1.0f), {max_gather_rows, 2});
  check(gather(unallocated_table, ids)->shape == std::vector<int>{2, 2}, "gather accepts 2^24 rows");
  expect_throw([&] { gather(expand(tensor(1.0f), {max_gather_rows + 1, 2}), ids); },
               "gather rejects more than 2^24 rows");
  auto rows = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  check(scatter(a, ids, rows)->shape == a->shape && scatter_add(a, ids, rows, -2)->shape == a->shape,
        "scatter and scatter_add keep the table's shape");
  expect_throw([&] { scatter(nullptr, ids, rows); }, "scatter into a null table");
  expect_throw([&] { scatter_add(a, nullptr, rows); }, "scatter_add with null ids");
  expect_throw([&] { scatter(a, ids, nullptr); }, "scatter of null values");
  expect_throw([&] { scatter_add(a, ids, rows, 2); }, "scatter_add axis past the table rank");
  expect_throw([&] { scatter(a, ids, rows, 1); }, "scatter values shaped for another axis");
  expect_throw([&] { scatter_add(a, ids, tensor({2}, {1, 2})); },
               "scatter_add values without gather's shape");
  expect_throw([&] { scatter(expand(tensor(1.0f), {max_gather_rows + 1, 2}), ids,
                             expand(tensor(1.0f), {2, 2})); },
               "scatter rejects more than 2^24 rows");
  expect_throw([&] { argmax(nullptr, 0); }, "argmax of null");
  expect_throw([&] { argmin(a, 2); }, "argmin axis past the rank");
  expect_throw([&] { argmax(tensor({2, 0}, std::vector<float>{}), 1); }, "argmax over an empty axis");
  check(argmax(expand(tensor(1.0f), {2, max_gather_rows}), 1)->shape == std::vector<int>{2},
        "argmax accepts 2^24 positions");
  expect_throw([&] { argmin(expand(tensor(1.0f), {max_gather_rows + 1}), 0); },
               "argmin rejects more than 2^24 positions");
  expect_throw([&] { cumsum(nullptr, 0); }, "cumsum of null");
  expect_throw([&] { cumsum(a, -3); }, "cumsum axis past the rank");
  expect_throw([&] { abs(nullptr); }, "abs of null");
  expect_throw([&] { tanh(nullptr); }, "tanh of null");
  expect_throw([&] { erf(nullptr); }, "erf of null");
  expect_throw([&] { pow(nullptr, a); }, "pow of a null base");
  expect_throw([&] { pow(a, nullptr); }, "pow to a null exponent");
  expect_throw([&] { pow(nullptr, 2.0f); }, "pow of a null base to a scalar");
  expect_throw([&] { sin(nullptr); }, "sin of null");
  expect_throw([&] { cos(nullptr); }, "cos of null");
  expect_throw([&] { stateless_uniform(nullptr, {2}); }, "stateless_uniform with a null seed");
  expect_throw([&] { stateless_uniform(tensor({2}, {1, 2}), {2}); },
               "stateless_uniform with a two-element seed");
  expect_throw([&] { stateless_uniform(tensor(1.0f), {-1}); }, "stateless_uniform with a negative dimension");
  auto seed = tensor(std::vector<int>{}, std::vector<float>{3.0f});
  check(run(gradients(sum(stateless_uniform(seed, {4})), {seed})[0]) == std::vector<float>{0.0f},
        "stateless_uniform sends no gradient to its seed");
  expect_throw([&] { clamp(nullptr, 0.0f, 1.0f); }, "clamp of null");
  expect_throw([&] { nn::sigmoid(nullptr); }, "sigmoid of null");
  expect_throw([&] { nn::silu(nullptr); }, "silu of null");
  expect_throw([&] { nn::gelu_tanh(nullptr); }, "gelu_tanh of null");
  expect_throw([&] { nn::gelu(nullptr); }, "gelu of null");
  expect_throw([&] { nn::leaky_relu(nullptr); }, "leaky_relu of null");
  expect_throw([&] { nn::softmax(nullptr); }, "softmax of null");
  expect_throw([&] { nn::logsumexp(nullptr); }, "logsumexp of null");
  expect_throw([&] { nn::softmax(a, 2); }, "softmax axis past the rank");
  expect_throw([&] { nn::logsumexp(a, -3); }, "logsumexp axis past the rank");
  expect_throw([&] { slice(a, 2, 0, 1); }, "slice axis past the rank");
  expect_throw([&] { slice(a, 1, 0, 3, 0); }, "slice with step 0");
  expect_throw([&] { slice(a, 1, 3, 0, -1); }, "slice with a negative step");
  expect_throw([&] { slice(tensor(1.0f), 0, 0, 1); }, "slice of a scalar");
  expect_throw([&] { slice(nullptr, 0, 0, 1); }, "slice of null");
  expect_throw([&] { pad(a, {{1, 1}}); }, "pad with one pair for two axes");
  expect_throw([&] { pad(a, {{0, 0}, {-1, 2}}); }, "negative pad width");
  expect_throw([&] { pad(nullptr, {}); }, "pad of null");
  expect_throw([&] { pad(tensor({2}, {1, 2}), {{INT_MAX, 0}}); },
               "pad past INT_MAX elements on an axis");
  check(pad(expand(tensor(1.0f), {1 << 24}), {{1, 1}})->shape ==
            std::vector<int>{(1 << 24) + 2},
        "pad accepts more than 2^24 elements on an axis");
  expect_throw([&] { concat({}, 0); }, "concat of no tensors");
  expect_throw([&] { concat({a, nullptr}, 0); }, "concat with null");
  expect_throw([&] { concat({a, tensor({3, 2}, {1, 2, 3, 4, 5, 6})}, 0); },
               "concat with different extents off the axis");
  expect_throw([&] { concat({a, tensor({6}, {1, 2, 3, 4, 5, 6})}, 0); },
               "concat with different ranks");
  expect_throw([&] { concat({a, a}, 2); }, "concat axis past the rank");
  auto long_axis = expand(tensor(1.0f), {(1 << 23) + 1});
  check(concat({long_axis, long_axis}, 0)->shape == std::vector<int>{(1 << 24) + 2},
        "concat joins more than 2^24 elements");
  auto longest_axis = expand(tensor(1.0f), {INT_MAX / 2 + 1});
  expect_throw([&] { concat({longest_axis, longest_axis}, 0); },
               "concat past INT_MAX elements");
  expect_throw([&] { stack({}, 0); }, "stack of no tensors");
  expect_throw([&] { stack({a, tensor({3, 2}, {1, 2, 3, 4, 5, 6})}, 0); },
               "stack of different shapes");
  expect_throw([&] { stack({a, a}, 3); }, "stack axis past the result rank");
  expect_throw([&] { stack({a, a}, -4); }, "negative stack axis past the result rank");
  check(stack({a, a}, -3)->shape == std::vector<int>{2, 2, 3}, "stack axis -3 is the first");
  expect_throw([&] { split(a, 0, 1); }, "split into empty chunks");
  expect_throw([&] { split(a, {1, 1}, 1); }, "split sizes short of the axis");
  expect_throw([&] { split(a, {4, -1}, 1); }, "negative split size");
  expect_throw([&] { split(nullptr, 1); }, "split of null");
  check(split(a, 2, 1).size() == 2 && split(a, 2, 1)[1]->shape == std::vector<int>{2, 1},
        "split leaves a short last chunk");
  auto empty = tensor({0, 3}, std::vector<float>{});
  check(split(empty, 2).size() == 1 && split(empty, 0).size() == 1,
        "split of an empty axis is one empty chunk");
  check(slice(a, 1, 0, 3) == a && pad(a, {{0, 0}, {0, 0}}) == a && concat({a}, 1) == a &&
            split(a, 3, 1)[0] == a,
        "views that cover their operand return it");
  auto image = expand(tensor(1.0f), {1, 2, 3, 3});
  auto kernel = expand(tensor(1.0f), {4, 2, 2, 2});
  expect_throw([&] { nn::conv2d(nullptr, kernel); }, "conv2d of null");
  expect_throw([&] { nn::conv2d(image, nullptr); }, "conv2d with a null weight");
  expect_throw([&] { nn::conv2d(reshape(image, {2, 3, 3}), kernel); }, "conv2d of a rank-3 input");
  expect_throw([&] { nn::conv2d(image, reshape(kernel, {4, 2, 4})); }, "conv2d with a rank-3 weight");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 1, 0, 1, 0); }, "conv2d with groups 0");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 1, 0, 1, 3); }, "conv2d groups not dividing the outputs");
  expect_throw([&] { nn::conv2d(image, expand(tensor(1.0f), {1, 2, 2, 2}), nullptr, 1, 0, 1, 2); },
               "conv2d with fewer outputs than groups");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 1, 0, 1, 2); },
               "conv2d input channels other than the weight's times groups");
  expect_throw([&] { nn::conv2d(image, kernel, tensor({3}, {1, 2, 3})); }, "conv2d bias of the wrong length");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 0); }, "conv2d stride 0");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 1, -1); }, "conv2d negative padding");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 1, 0, 0); }, "conv2d dilation 0");
  expect_throw([&] { nn::conv2d(image, kernel, nullptr, 1, 0, 3); }, "conv2d dilated kernel past the padded input");
  check(nn::conv2d(image, kernel, nullptr, 1, 0, {2, 1})->shape == std::vector<int>{1, 4, 1, 2},
        "conv2d accepts a dilated kernel as long as the input");
  expect_throw([&] { nn::max_pool2d(nullptr, 2); }, "max_pool2d of null");
  expect_throw([&] { nn::avg_pool2d(reshape(image, {2, 3, 3}), 2); }, "avg_pool2d of a rank-3 input");
  expect_throw([&] { nn::max_pool2d(expand(tensor(1.0f), {1, 0, 3, 3}), 2); }, "max_pool2d with no channels");
  expect_throw([&] { nn::avg_pool2d(expand(tensor(1.0f), {1, 2, 0, 3}), 1); }, "avg_pool2d with no rows");
  check(nn::max_pool2d(expand(tensor(1.0f), {0, 2, 3, 3}), 2)->shape == std::vector<int>{0, 2, 1, 1},
        "max_pool2d takes an empty batch");
  expect_throw([&] { nn::max_pool2d(image, 3, 1, 2); }, "max_pool2d padding past half the kernel");
  expect_throw([&] { nn::avg_pool2d(image, {3, 2}, 1, {1, 2}); }, "avg_pool2d padding past half the kernel");
  expect_throw([&] { nn::avg_pool2d(image, 2, 0); }, "avg_pool2d stride 0");
  expect_throw([&] { nn::max_pool2d(image, 2, 1, 0, 0); }, "max_pool2d dilation 0");
  expect_throw([&] { nn::max_pool2d(image, 4); }, "max_pool2d kernel past the input");
  expect_throw([&] { nn::avg_pool2d(image, {1, 0}); }, "avg_pool2d kernel width 0");
  auto table_grad = gradients(sum(gather(a, ids)), {a})[0];
  check(table_grad->op == Op::SCATTER_ADD, "gather's table gradient is a scatter-add");
}

TensorPtr distinct(std::vector<int> shape, int seed, float step) {
  std::vector<float> v(checked_numel(shape));
  for (size_t i = 0; i < v.size(); i++)
    v[i] = static_cast<float>((static_cast<int>(i) * 37 + seed) % 101 - 50) * step;
  return tensor(std::move(shape), std::move(v));
}

void gradcheck(const std::string &name, const std::vector<TensorPtr> &params,
               const TensorPtr &loss, float second_step = 3e-3f) {
  try {
    nn::gradcheck(loss, params, base_options);
  } catch (const std::exception &e) {
    check(false, "gradient " + name + ": " + e.what());
  }
  auto grads = gradients(loss, params);
  auto second = tensor(0.0f);
  for (size_t p = 0; p < params.size(); p++)
    second = second + sum(grads[p] * distinct(params[p]->shape, static_cast<int>(p) * 13 + 1, 0.02f));
  try {
    nn::gradcheck(second, params, base_options, second_step);
  } catch (const std::exception &e) {
    check(false, "second-order gradient " + name + ": " + e.what());
  }
  std::vector<TensorPtr> tangents;
  for (size_t p = 0; p < params.size(); p++)
    tangents.push_back(distinct(params[p]->shape, static_cast<int>(p) * 7 + 3, 0.02f));
  float along = 0;
  for (size_t p = 0; p < params.size(); p++) {
    auto g = run(grads[p]);
    for (size_t i = 0; i < g.size(); i++)
      along += g[i] * tangents[p]->values()[i];
  }
  float analytic;
  try {
    analytic = run(jvp(loss, params, tangents))[0];
  } catch (const std::exception &e) {
    check(false, "jvp " + name + ": " + e.what());
    return;
  }
  const Kernel kernel = Kernel::compile(loss, base_options);
  auto moved = [&](float step) {
    std::vector<std::vector<float>> kept;
    for (size_t p = 0; p < params.size(); p++) {
      auto v = params[p]->values();
      kept.emplace_back(v.begin(), v.end());
      for (size_t i = 0; i < kept[p].size(); i++)
        params[p]->values()[i] += step * tangents[p]->values()[i];
    }
    float value = kernel.run()[0];
    for (size_t p = 0; p < params.size(); p++)
      std::copy(kept[p].begin(), kept[p].end(), params[p]->values().begin());
    return value;
  };
  const float step = 3e-3f, numeric = (moved(step) - moved(-step)) / (2 * step);
  check(std::fabs(analytic - along) <= 1e-5f * std::max(1.0f, std::fabs(along)),
        "jvp " + name + " is the gradient along the tangents: " + std::to_string(analytic) +
            ", " + std::to_string(along));
  check(std::fabs(analytic - numeric) <= 2e-3f * std::max(1.0f, std::fabs(numeric)),
        "jvp " + name + " matches a central difference: " + std::to_string(analytic) + ", " +
            std::to_string(numeric));
}

void autograd() {
  auto a = tensor({2, 3}, {0.5f, -1.2f, 0.3f, 0.9f, -0.4f, 1.1f});
  auto b = tensor({3}, {0.7f, 1.3f, -0.6f});
  auto w = tensor({3, 2}, {0.2f, -0.5f, 0.8f, 0.1f, -0.3f, 0.6f});
  auto pos = tensor({2, 3}, {0.5f, 1.2f, 0.3f, 0.9f, 2.4f, 1.1f});
  gradcheck("add/mul broadcast", {a, b}, sum((a + b) * a * b));
  gradcheck("sub/div", {a, pos}, sum((a - pos) / pos));
  gradcheck("matmul", {a, w}, sum(matmul(a, w) * matmul(a, w)));
  gradcheck("vector matmul", {b, w}, sum(matmul(b, w)));
  gradcheck("exp/log/sqrt", {pos}, sum(log(pos) * exp(pos) + sqrt(pos)));
  gradcheck("abs/tanh/erf", {a}, sum(abs(a) * tanh(a) + tanh(a * b) + erf(a) * erf(a * b)));
  gradcheck("pow/sin/cos", {pos, a, b},
            sum(pow(pos, a) * sin(a) + pow(pos, b) + cos(pos * b) + pow(a, 3.0f)));
  gradcheck("clamp", {a}, sum(clamp(a, -1.0f, 1.0f) * a));
  gradcheck("cumsum", {a}, sum(cumsum(a, 1) * cumsum(a * b, 0) + cumsum(a, 0) * a));
  check(run(gradients(sum(argmax(a, 1, true) * argmin(a, 0)) + sum(a), {a})[0]) ==
            std::vector<float>(6, 1.0f),
        "argmax and argmin add no gradient");
  gradcheck("sigmoid/silu/gelu_tanh/gelu", {a},
            sum(nn::sigmoid(a) * nn::silu(a) + nn::gelu_tanh(a * b) + nn::gelu(a) * nn::gelu(a * b)));
  gradcheck("relu", {a}, sum(relu(a) * a));
  gradcheck("leaky_relu", {a}, sum(nn::leaky_relu(a, 0.2f) * a));
  gradcheck("minimum", {a, b}, sum(minimum(a, b) * a));
  gradcheck("where broadcast", {a, b}, sum(where(less(a, tensor(0.0f)), a, b)));
  gradcheck("mean axis", {a}, sum(mean(a * a, {1})));
  gradcheck("max", {a}, sum(max(a, {1}) * tensor(3.0f)));
  gradcheck("min", {a}, sum(min(a, {0}) * b));
  auto tied = tensor({2, 3}, {3, -1, -1, 2, 0.5f, 4});
  expect("min splits its gradient evenly between ties", Backend::C,
         gradients(sum(min(tied, {1}) * tensor({2}, {2, 6})), {tied})[0], {0, 1, 1, 0, 6, 0});
  gradcheck("transpose/reshape", {a, w},
            sum(matmul(transpose(a), reshape(w, {2, 3})) * tensor({3}, {1, 2, 3})));
  gradcheck("permute/expand", {b},
            sum(permute(expand(b, {2, 3}), {1, 0}) * tensor({3, 2}, {1, 2, 3, 4, 5, 6})));
  auto labels = tensor({2}, {1, 2});
  gradcheck("cross-entropy", {a}, nn::sparse_categorical_crossentropy(a, labels));
  auto weights = tensor({2, 3}, {1, -2, 3, 0.5f, 2, -1});
  gradcheck("softmax", {a}, sum(nn::softmax(a) * weights));
  gradcheck("softmax axis 0", {a}, sum(nn::softmax(a, 0) * weights));
  gradcheck("logsumexp", {a}, sum(nn::logsumexp(a, 0) * b));
  auto rows = tensor({3}, {1, 0, 1});
  gradcheck("gather", {a, w}, sum(gather(a, rows) * gather(w, rows, 1)));
  gradcheck("slice", {a}, sum(slice(a, 1, 0, 3, 2) * slice(a, 1, 1, 3) * tensor({2}, {2, -3})));
  gradcheck("slice step past the last read", {b}, sum(slice(b * b, 0, 0, 3, 2) * slice(b, 0, 1, 3)));
  gradcheck("pad", {a, b}, sum(pad(a * b, {{1, 0}, {0, 2}}, 4.0f) * pad(a, {{0, 1}, {2, 0}}, -1.0f)));
  gradcheck("concat/stack/split", {a, b, w},
            sum(concat({a, transpose(w), reshape(b, {1, 3})}, 0) * concat({a, a, expand(slice(b, 0, 0, 1), {1, 3})}, 0)) +
                sum(stack({b, b * b}, -1) * w) + sum(split(a, 2, 1)[1]));
  check(run(gradients(sum(gather(a, rows)), {rows})[0]) == std::vector<float>(3, 0),
        "gather ids get a zero gradient");
  auto picks = tensor({3}, {2, 7.5f, 0});
  auto v = tensor({3, 2}, {0.4f, -0.7f, 1.5f, 0.2f, -0.9f, 0.6f});
  auto c = tensor({3, 2}, {1, -2, 3, 0.5f, 2, -1});
  gradcheck("scatter", {w, v}, sum(scatter(w, picks, v) * c));
  gradcheck("scatter_add", {w, v}, sum((scatter_add(w, rows, v) + scatter_add(w, picks, v)) * c));
  auto v2 = tensor({2, 2}, {0.3f, -1.1f, 0.8f, 0.5f});
  gradcheck("scatter last axis", {a, v2, w},
            sum(scatter(a, tensor({2}, {2, 0}), v2, -1) * weights +
                scatter_add(a, tensor({3}, {1, 1, 2}), reshape(w, {2, 3}), 1) * weights));
  check(run(gradients(sum(scatter(w, rows, v) * c), {v})[0]) ==
            std::vector<float>{3, 0.5f, 1, -2, 3, 0.5f},
        "every repeated scatter id gets its row's gradient, as in PyTorch");
  check(run(gradients(sum(scatter(w, rows, v) * c), {w})[0]) ==
            std::vector<float>{0, 0, 0, 0, 2, -1},
        "scatter's table gets no gradient in the rows it overwrote");
  check(run(gradients(sum(scatter_add(w, rows, v) * c), {rows})[0]) == std::vector<float>(3, 0),
        "scatter ids get a zero gradient");
  gradcheck("gather's table gradient", {v},
            sum(gradients(sum(gather(w, picks) * v), {w})[0] * c));
  auto image = distinct({2, 4, 4, 5}, 3, 0.01f), kernel = distinct({6, 2, 3, 2}, 7, 0.01f);
  auto bias = distinct({6}, 11, 0.01f);
  auto conv = nn::conv2d(image, kernel, bias, {2, 1}, 1, {1, 2}, 2);
  gradcheck("conv2d", {image, kernel, bias}, sum(conv * conv));
  // Each element enters the second-order loss at most quadratically, so a
  // central difference has no truncation error, and a longer step shrinks the
  // float32 rounding of the loss, near 96, divided by 2 * step.
  gradcheck("conv2d input gradient", {image, kernel},
            sum(gradients(sum(conv * conv), {image})[0] * image), 1e-2f);
  image = distinct({2, 4, 4, 5}, 3, 0.05f);
  auto pooled = distinct({2, 4, 3, 3}, 5, 0.05f);
  gradcheck("max_pool2d", {image}, sum(nn::max_pool2d(image, 3, 2, 1, 1, true) * pooled));
  gradcheck("avg_pool2d", {image}, sum(nn::avg_pool2d(image, 3, 2, 1, true, false) * pooled));
  gradcheck("avg_pool2d counting padding", {image}, sum(nn::avg_pool2d(image, 3, 2, 1, true) * pooled));
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  auto ties = tensor({1, 1, 1, 4}, {2, 2, nan, nan});
  check(run(gradients(sum(nn::max_pool2d(ties, {1, 2})), {ties})[0]) == std::vector<float>{1, 0, 0, 1},
        "max_pool2d sends the gradient to the first of tied maxima and the last NaN");
  auto all_inf = tensor({1, 1, 1, 2}, {-inf, -inf});
  check(run(gradients(sum(nn::max_pool2d(all_inf, {1, 2}, 1, {0, 1})), {all_inf})[0]) ==
            std::vector<float>{1, 1},
        "a window of -inf input keeps its first position, padding included");

  check(run(gradients(sum(a), {b})[0]) == std::vector<float>{0, 0, 0},
        "unused parameter gets a zero gradient");
  check(gradients(sum(a), {}).empty(), "no parameters, no gradients");
  check(run(gradients(sum(where(a, b, tensor(0.0f))), {a})[0]) ==
            std::vector<float>(6, 0), "where condition gets a zero gradient");
  auto z = tensor({3}, {0, 1, nan});
  check(run(gradients(sum(relu(z)), {z})[0]) == std::vector<float>{0, 1, 1},
        "relu has gradient 0 at 0 and passes it through NaN");

  auto y = tanh(a) * b;
  auto seed = tensor({2, 3}, {1, -2, 0.5f, 3, -1, 2});
  std::vector<float> want_vjp;
  for (int i = 0; i < 6; i++) {
    float t = std::tanh(a->values()[i]);
    want_vjp.push_back(seed->values()[i] * b->values()[i % 3] * (1 - t * t));
  }
  expect("vjp is the cotangent times the Jacobian", Backend::C, vjp(y, {a}, seed)[0], want_vjp, 1e-6f);
  check(run(vjp(y, {a}, y)[0]) == run(gradients(sum(y * detach(y)), {a})[0]),
        "vjp does not differentiate a cotangent built from the parameters");
  expect_throw([&] { vjp(y, {a}, b); }, "vjp with a cotangent of another shape");
  expect_throw([&] { vjp(y, {a}, nullptr); }, "vjp with a null cotangent");
  gradcheck("vjp through its cotangent", {a, seed}, sum(vjp(y, {a}, seed)[0] * weights));

  auto xs = distinct({3, 4}, 5, 0.03f), w4 = distinct({4, 2}, 2, 0.05f);
  auto targets = distinct({3, 2}, 9, 0.02f);
  auto wb = expand(reshape(w4, {1, 4, 2}), {3, 4, 2});
  auto miss = tanh(reshape(matmul(reshape(xs, {3, 1, 4}), wb), {3, 2})) - targets;
  auto per_example = run(gradients(sum(miss * miss), {wb})[0]);
  std::vector<float> separate;
  for (int e = 0; e < 3; e++) {
    auto one = tanh(matmul(slice(xs, 0, e, e + 1), w4)) - slice(targets, 0, e, e + 1);
    auto g = run(gradients(sum(one * one), {w4})[0]);
    separate.insert(separate.end(), g.begin(), g.end());
  }
  check(close(per_example, separate, 1e-6f),
        "the gradient for an expanded weight holds one gradient per example:" + show(per_example));

  using Grads = std::vector<TensorPtr>;
  auto softplus = [](const TensorPtr &x) {
    return custom_gradient(log(exp(x) + tensor(1.0f)), {x},
                           [](const Grads &in, const TensorPtr &, const TensorPtr &g) {
                             return Grads{g * nn::sigmoid(in[0])};
                           });
  };
  gradcheck("custom_gradient", {a, b}, sum(softplus(a * b) * weights));
  auto twice = [&](CustomGradient rule) { return custom_gradient(a * b, {a, b}, std::move(rule)); };
  TensorPtr seen_output;
  auto doubled = twice([&](const Grads &, const TensorPtr &out, const TensorPtr &g) {
    seen_output = out;
    return Grads{g * tensor(2.0f), nullptr};
  });
  check(run(gradients(sum(doubled), {a, b})[0]) == std::vector<float>(6, 2.0f) &&
            run(gradients(sum(doubled), {b})[0]) == std::vector<float>(3, 0.0f) &&
            seen_output == doubled,
        "custom_gradient's rule replaces the operations' gradients and gets the output");
  std::weak_ptr<Tensor> held = doubled;
  doubled.reset();
  seen_output.reset();
  check(held.expired(), "a node with a custom gradient is freed with its last reference");
  expect_throw([&] { gradients(sum(twice([](const Grads &, const TensorPtr &, const TensorPtr &g) {
                                 return Grads{g};
                               })), {a}); },
               "custom_gradient rule returning one gradient for two inputs");
  expect_throw([&] { gradients(sum(twice([](const Grads &, const TensorPtr &, const TensorPtr &g) {
                                 return Grads{g, g};
                               })), {a}); },
               "custom_gradient rule returning a gradient of its output's shape for a smaller input");
  auto identity = [](const Grads &, const TensorPtr &, const TensorPtr &g) { return Grads{g}; };
  expect_throw([&] { custom_gradient(a * a, {b}, identity); },
               "custom_gradient naming an input the output does not read");
  expect_throw([&] { custom_gradient(detach(a) * b, {a}, identity); },
               "custom_gradient naming an input behind a detach");
  expect_throw([&] { custom_gradient(a, {a}, identity); }, "custom_gradient of a leaf");
  expect_throw([&] { custom_gradient(a * b, {nullptr}, identity); }, "custom_gradient with a null input");
  expect_throw([&] { custom_gradient(a * b, {a}, {}); }, "custom_gradient with no rule");
  auto broken = std::make_shared<Tensor>(Op::ADD, std::vector<int>{2, 3}, std::vector<TensorPtr>{a, nullptr});
  expect_throw([&] { custom_gradient(broken, {b}, identity); }, "custom_gradient below a null source");

  auto ta = distinct({2, 3}, 4, 0.03f), tb = distinct({3}, 8, 0.05f);
  std::vector<float> want_jvp;
  for (int i = 0; i < 6; i++) {
    float t = std::tanh(a->values()[i]);
    want_jvp.push_back((1 - t * t) * b->values()[i % 3] * ta->values()[i] + t * tb->values()[i % 3]);
  }
  auto moved_y = jvp(y, {a, b}, {ta, tb});
  check(moved_y->shape == y->shape, "jvp has its output's shape");
  expect("jvp is the Jacobian times the tangents", Backend::C, moved_y, want_jvp, 1e-6f);
  auto pulled = vjp(y, {a, b}, seed);
  float left = run(sum(moved_y * seed))[0], right = run(sum(pulled[0] * ta) + sum(pulled[1] * tb))[0];
  check(std::fabs(left - right) <= 1e-5f * std::max(1.0f, std::fabs(right)),
        "sum(jvp * u) is sum(vjp(u) * t): " + std::to_string(left) + ", " + std::to_string(right));
  expect_throw([&] { jvp(y, {a, b}, {ta}); }, "jvp with fewer tangents than inputs");
  expect_throw([&] { jvp(y, {a}, {tb}); }, "jvp with a tangent of another shape");
  expect_throw([&] { jvp(y, {a}, {nullptr}); }, "jvp with a null tangent");
  auto stopped = custom_gradient(a * b, {a}, [](const Grads &, const TensorPtr &, const TensorPtr &g) {
    return Grads{detach(g) * tensor(2.0f)};
  });
  auto squared = custom_gradient(a * b, {a}, [](const Grads &, const TensorPtr &, const TensorPtr &g) {
    return Grads{g * g};
  });
  auto overwritten = custom_gradient(a * b, {a}, [](const Grads &, const TensorPtr &, const TensorPtr &g) {
    return Grads{scatter(expand(tensor(0.0f), {2, 3}), tensor({2}, {0, 0}), g)};
  });
  for (const auto &[out, through] : {std::pair{stopped, std::string("DETACH")}, {squared, "MUL"},
                                     {overwritten, "SCATTER"}}) {
    try {
      jvp(out, {a}, {ta});
      check(false, "jvp through a rule that is not linear in its upstream gradient did not throw");
    } catch (const std::invalid_argument &e) {
      check(std::string(e.what()).find("in " + through + " [2,3],") != std::string::npos,
            std::string("jvp names the node that is not linear: ") + e.what());
    }
  }

  auto leaky = [&](CustomGradient nested) {
    return custom_gradient(a * b, {a}, [nested](const Grads &, const TensorPtr &, const TensorPtr &g) {
      return Grads{custom_gradient(g * tensor(2.0f), {g}, nested)};
    });
  };
  auto times_upstream = [](const Grads &in, const TensorPtr &, const TensorPtr &h) { return Grads{h * in[0]}; };
  auto upstream_itself = [](const Grads &in, const TensorPtr &, const TensorPtr &) { return Grads{in[0]}; };
  for (const auto &[nested, where_kept] : {std::pair{CustomGradient(times_upstream), std::string("in MUL [2,3],")},
                                           {CustomGradient(upstream_itself), "as the result,"}}) {
    try {
      jvp(leaky(nested), {a}, {ta});
      check(false, "jvp whose result still holds the upstream gradient did not throw");
    } catch (const std::invalid_argument &e) {
      check(std::string(e.what()).find("leaves the upstream gradient " + where_kept) != std::string::npos,
            std::string("jvp says where the upstream gradient stays: ") + e.what());
    }
  }

  auto edges = tensor({6}, {0, -1, 1, nan, 2, 0.5f}), infinite = tensor({6}, std::vector<float>(6, inf));
  check(run(jvp(relu(edges), {edges}, {infinite})) == std::vector<float>{0, 0, inf, inf, inf, inf},
        "relu's jvp is 0 at 0 even for an infinite tangent, and passes it through NaN");
  check(run(jvp(clamp(edges, -1.0f, 1.0f), {edges}, {infinite})) == std::vector<float>{inf, 0, 0, 0, 0, inf},
        "clamp's jvp is 0 at its bounds, outside them and at NaN, even for an infinite tangent");
  auto lhs = tensor({3}, {1, 2, 3}), rhs = tensor({3}, {1, 5, 0});
  check(run(jvp(maximum(lhs, rhs), {lhs, rhs}, {tensor({3}, {2, inf, 3}), tensor({3}, {4, 1, inf})})) ==
            std::vector<float>{3, 1, 3},
        "maximum's jvp averages tied tangents and ignores the other operand's, even an infinite one");
  auto base = tensor({3}, {0, -0.0f, 2}), power = tensor({3}, {0, 0, 2});
  check(run(jvp(pow(base, power), {base}, {tensor({3}, {inf, 1, 1})})) == std::vector<float>{0, 0, 4},
        "pow's base jvp is 0 where the exponent is 0, for any tangent");
  auto zero_base = tensor({2}, {0, 0}), exponents = tensor({2}, {2, -1});
  auto through_exponent = run(jvp(pow(zero_base, exponents), {exponents}, {tensor({2}, {inf, 1})}));
  check(std::isnan(through_exponent[0]), "pow's exponent jvp is NaN for an infinite tangent where x is 0");
  auto row = tensor({3}, {1, 3, 2});
  check(std::isnan(run(jvp(max(row, {0}), {row}, {tensor({3}, {inf, 1, 0})}))[0]),
        "a max reduction's jvp is NaN for an infinite tangent where it did not select, as amax's gradient is");
}

float host_nll(const std::vector<float> &row, int label) {
  float m = row[0];
  for (float v : row)
    m = std::max(m, v);
  float s = 0;
  for (float v : row)
    s += std::exp(v - m);
  return -(row[label] - m - std::log(s));
}

void crossentropy(Backend be) {
  auto logits = tensor({3, 4}, {1, 2, 3, 4, -1, 0, 1, 0, 2, 2, 2, 2});
  auto rows = run(sum(exp(nn::log_softmax(logits)), {1}), be);
  check(close(rows, {1, 1, 1}, 1e-6f), "log_softmax rows normalize:" + show(rows));
  const float inf = std::numeric_limits<float>::infinity();
  auto no_classes = tensor({2, 0}, std::vector<float>{});
  check(run(nn::logsumexp(no_classes), be) == std::vector<float>{-inf, -inf},
        "logsumexp over an empty axis is -inf");
  auto kept = nn::logsumexp(no_classes, -1, true);
  check(kept->shape == std::vector<int>{2, 1} && run(kept, be) == std::vector<float>{-inf, -inf},
        "logsumexp over an empty axis keeps it as 1");
  auto none = nn::logsumexp(tensor({0}, std::vector<float>{}), 0);
  check(none->shape.empty() && run(none, be) == std::vector<float>{-inf},
        "logsumexp of an empty vector is a -inf scalar");
  auto no_class_grad = gradients(sum(nn::log_softmax(no_classes) * no_classes), {no_classes})[0];
  check(no_class_grad->shape == std::vector<int>{2, 0} && run(no_class_grad, be).empty(),
        "log_softmax gradient over an empty axis is empty");
  auto labels = tensor({3}, {3, 0, 2});
  float want = (host_nll({1, 2, 3, 4}, 3) + host_nll({-1, 0, 1, 0}, 0) +
                host_nll({2, 2, 2, 2}, 2)) / 3;
  auto loss = run(nn::sparse_categorical_crossentropy(logits, labels), be);
  check(close(loss, {want}, 1e-6f), "cross-entropy value:" + show(loss));
  expect_throw([&] { nn::sparse_categorical_crossentropy(logits, tensor({2}, {0, 1})); },
               "cross-entropy with mismatched labels");
  const auto bindings = generate(nn::nll_loss(logits, labels)).bindings;
  check(std::count_if(bindings.begin(), bindings.end(),
                      [](const BufferBinding &b) { return b.role == BufferRole::Input; }) == 3,
        "nll_loss binds the scores, the labels and the class indices, and no array of zeros");

  auto per_row = [](const std::vector<float> &labels, std::optional<int> ignore = std::nullopt) {
    return nn::sparse_categorical_crossentropy(tensor({3, 4}, {1, 2, 3, 4, -1, 0, 1, 0, 2, 2, 2, 2}),
                                               tensor({3}, labels), nn::Reduction::None, ignore);
  };
  auto unnamed = run(per_row({4, -1, 1.5f}), be);
  check(unnamed.size() == 3 && std::isnan(unnamed[0]) && std::isnan(unnamed[1]) &&
            std::isnan(unnamed[2]), "cross-entropy labels C, -1 and 1.5 give NaN:" + show(unnamed));
  auto one_unnamed = run(per_row({3, 4, 2}), be);
  check(one_unnamed.size() == 3 && std::isnan(one_unnamed[1]) &&
            close({one_unnamed[0], one_unnamed[2]},
                  {host_nll({1, 2, 3, 4}, 3), host_nll({2, 2, 2, 2}, 2)}, 1e-6f),
        "cross-entropy NaN stays in the row whose label names no class:" + show(one_unnamed));
  auto unnamed_mean = run(nn::sparse_categorical_crossentropy(logits, tensor({3}, {3, 4, 2})), be);
  check(unnamed_mean.size() == 1 && std::isnan(unnamed_mean[0]),
        "cross-entropy mean with a label that names no class is NaN");
  auto ignored = run(per_row({3, -1, 2}, -1), be);
  check(close(ignored, {host_nll({1, 2, 3, 4}, 3), 0, host_nll({2, 2, 2, 2}, 2)}, 1e-6f),
        "cross-entropy ignored row gives 0:" + show(ignored));
  auto ignored_loss = nn::sparse_categorical_crossentropy(logits, tensor({3}, {3, -1, 2}),
                                                          nn::Reduction::Mean, -1);
  expect("cross-entropy mean skips ignored rows", be, ignored_loss,
         {(host_nll({1, 2, 3, 4}, 3) + host_nll({2, 2, 2, 2}, 2)) / 2}, 1e-6f);
  auto ignored_grad = run(gradients(ignored_loss, {logits})[0], be);
  check(ignored_grad.size() == 12 && std::all_of(ignored_grad.begin(), ignored_grad.end(),
                                                 [](float g) { return std::isfinite(g); }) &&
            std::all_of(ignored_grad.begin() + 4, ignored_grad.begin() + 8,
                        [](float g) { return g == 0; }),
        "cross-entropy ignored row gets a zero gradient:" + show(ignored_grad));
  auto all_ignored = tensor({3}, {-1, -1, -1});
  auto all_mean = run(nn::nll_loss(logits, all_ignored, nn::Reduction::Mean, -1), be);
  check(all_mean.size() == 1 && std::isnan(all_mean[0]), "nll_loss mean of only ignored rows is NaN");
  expect("nll_loss sum of only ignored rows", be,
         nn::nll_loss(logits, all_ignored, nn::Reduction::Sum, -1), {0});

  auto x = tensor({2, 2}, {0, 1, 2, 3});
  expect_throw([&] { nn::mse_loss(x, tensor({4}, {0, 1, 2, 3})); }, "mse_loss with mismatched shapes");
  expect_throw([&] { nn::l1_loss(x, nullptr); }, "l1_loss with a null target");
  expect_throw([&] { nn::huber_loss(x, x, nn::Reduction::Mean, 0.0f); }, "huber_loss with delta 0");
  expect_throw([&] { nn::cross_entropy(x, x, nn::Reduction::Mean, 1.5f); },
               "cross_entropy with label_smoothing 1.5");
  expect_throw([&] { nn::cross_entropy(x, tensor({2}, {0, 1})); },
               "cross_entropy with class indices");
  expect_throw([&] { nn::nll_loss(tensor({4}, {0, 1, 2, 3}), tensor({4}, {0, 1, 2, 3})); },
               "nll_loss with one-dimensional scores");

  const float neg_inf = -std::numeric_limits<float>::infinity();
  auto masked_logits = tensor({1, 2}, {0, neg_inf});
  auto masked_loss = nn::sparse_categorical_crossentropy(masked_logits, tensor({1}, {0}));
  expect("cross-entropy ignores non-selected -inf", be, masked_loss, {0});
  expect("cross-entropy finite gradients with non-selected -inf", be,
         gradients(masked_loss, {masked_logits})[0], {0, 0});

  auto mixed_logits = tensor({3, 3}, {0, neg_inf, std::log(3.0f),
                                     neg_inf, 2, neg_inf, 0, 0, 0});
  auto mixed_loss = nn::sparse_categorical_crossentropy(mixed_logits, tensor({3}, {0, 1, 2}));
  expect("cross-entropy batch with -inf and finite logits", be, mixed_loss,
         {(std::log(4.0f) + std::log(3.0f)) / 3.0f}, 1e-6f);
  expect("cross-entropy finite batch gradients with -inf", be,
         gradients(mixed_loss, {mixed_logits})[0],
         {-0.25f, 0, 0.25f, 0, 0, 0, 1.0f / 9, 1.0f / 9, -2.0f / 9}, 1e-6f);

  auto probability_loss = run(nn::cross_entropy(masked_logits, tensor({1, 2}, {1, 0})), be);
  check(probability_loss.size() == 1 && std::isnan(probability_loss[0]),
        "cross_entropy multiplies a -inf logit by its 0 probability, as PyTorch does");

  auto impossible_loss = nn::sparse_categorical_crossentropy(masked_logits, tensor({1}, {1}));
  auto impossible_value = run(impossible_loss, be);
  check(impossible_value == std::vector<float>{std::numeric_limits<float>::infinity()},
        "cross-entropy selected -inf has infinite loss:" + show(impossible_value));
  expect("cross-entropy finite gradients with selected -inf", be,
         gradients(impossible_loss, {masked_logits})[0], {1, -1});
}

void losses(Backend be) {
  const std::vector<float> in{0.5f, -1, 2, 3}, target{1, 1, -0.5f, 3};
  auto x = tensor({2, 2}, in), y = tensor({2, 2}, target);
  std::vector<float> squared, absolute, huber, huber2, logistic;
  for (size_t i = 0; i < in.size(); i++) {
    const double d = std::fabs(double(in[i]) - target[i]);
    squared.push_back(float(d * d));
    absolute.push_back(float(d));
    huber.push_back(float(d < 1 ? 0.5 * d * d : d - 0.5));
    huber2.push_back(float(d < 2 ? 0.5 * d * d : 2 * (d - 1)));
  }
  auto total = [](const std::vector<float> &v) {
    double sum = 0;
    for (float value : v) sum += value;
    return sum;
  };
  auto mean_of = [&](const std::vector<float> &v) { return std::vector<float>{float(total(v) / v.size())}; };
  auto sum_of = [&](const std::vector<float> &v) { return std::vector<float>{float(total(v))}; };
  expect("mse_loss mean", be, nn::mse_loss(x, y), mean_of(squared), 1e-6f);
  expect("mse_loss sum", be, nn::mse_loss(x, y, nn::Reduction::Sum), sum_of(squared), 1e-6f);
  expect("mse_loss none", be, nn::mse_loss(x, y, nn::Reduction::None), squared, 1e-6f);
  expect("l1_loss mean", be, nn::l1_loss(x, y), mean_of(absolute), 1e-6f);
  expect("l1_loss none", be, nn::l1_loss(x, y, nn::Reduction::None), absolute, 1e-6f);
  expect("huber_loss delta 1", be, nn::huber_loss(x, y), mean_of(huber), 1e-6f);
  expect("huber_loss delta 2", be, nn::huber_loss(x, y, nn::Reduction::None, 2.0f), huber2, 1e-6f);

  const std::vector<float> logits{0, 2, -1, 3}, probabilities{0.5f, 1, 0, 0.25f};
  for (size_t i = 0; i < logits.size(); i++) {
    const double z = logits[i];
    logistic.push_back(float(std::max(z, 0.0) - z * probabilities[i] + std::log1p(std::exp(-std::fabs(z)))));
  }
  auto z = tensor({2, 2}, logits), p = tensor({2, 2}, probabilities);
  expect("binary_cross_entropy_with_logits none", be,
         nn::binary_cross_entropy_with_logits(z, p, nn::Reduction::None), logistic, 1e-6f);
  expect("binary_cross_entropy_with_logits mean", be, nn::binary_cross_entropy_with_logits(z, p),
         mean_of(logistic), 1e-6f);

  const std::vector<float> scores{1, 2, 3, 0, 0, 1}, targets{0, 0, 1, 0.5f, 0.5f, 0};
  const double smoothing = 0.3;
  std::vector<float> rows;
  for (int r = 0; r < 2; r++) {
    double exps = 0;
    for (int c = 0; c < 3; c++) exps += std::exp(double(scores[r * 3 + c]));
    double loss = 0;
    for (int c = 0; c < 3; c++)
      loss -= (targets[r * 3 + c] * (1 - smoothing) + smoothing / 3) * (scores[r * 3 + c] - std::log(exps));
    rows.push_back(float(loss));
  }
  expect("cross_entropy label_smoothing", be,
         nn::cross_entropy(tensor({2, 3}, scores), tensor({2, 3}, targets), nn::Reduction::None, 0.3f), rows,
         1e-6f);
}

void crossentropy_duplicate_class_ids(Backend be) {
  const int classes = (1 << 24) + 2;
  const float far = -33554432.0f, near = -202.0f;
  std::vector<float> values(size_t(2) * classes, -1000.0f);
  values[0] = values[classes] = 0;
  values[1] = far;
  values[size_t(classes) + (1 << 24)] = values[size_t(classes) + (1 << 24) + 1] = near;
  auto logits = tensor({2, classes}, std::move(values));
  auto loss = nn::sparse_categorical_crossentropy(logits, tensor({2}, {1, 16777216.0f}));
  const float flat = (far + near) + near, rows_first = far + (near + near);
  check(flat != rows_first, "duplicate class IDs: the two sum orders round differently");
  const float want = rows_first / -2.0f;
  for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    CompileOptions o = base_options;
    o.backend = be;
    o.graph = GraphCompileOptions{};
    o.graph->schedule = schedule;
    auto got = Kernel::compile(loss, o).run();
    check(got.size() == 1 && std::bit_cast<uint32_t>(got[0]) == std::bit_cast<uint32_t>(want),
          std::string("cross-entropy with duplicate class IDs sums each row first") +
              (be == Backend::C ? " (C" : " (LLVM") +
              (schedule == ScheduleMode::Baseline ? ", Baseline):" : ", Default):") + show(got) +
              ", want " + std::to_string(want));
  }
  CompileOptions o = base_options;
  o.backend = be;
  auto unnamed = Kernel::compile(
      nn::sparse_categorical_crossentropy(logits, tensor({2}, {1, -1})), o).run();
  check(unnamed.size() == 1 && std::isnan(unnamed[0]),
        "cross-entropy with a label that names no class is NaN:" + show(unnamed));
  auto ignored = Kernel::compile(nn::sparse_categorical_crossentropy(
      logits, tensor({2}, {1, -1}), nn::Reduction::Mean, -1), o).run();
  check(ignored == std::vector<float>{-far}, "cross-entropy skips an ignored row:" + show(ignored));
}

void nn_module() {
  nn::manual_seed(3);
  auto r1 = nn::rand({64});
  nn::manual_seed(3);
  auto r2 = nn::rand({64});
  bool same = true, in_range = true;
  for (size_t i = 0; i < 64; i++) {
    same = same && r1->values()[i] == r2->values()[i];
    in_range = in_range && r1->values()[i] >= 0 && r1->values()[i] < 1;
  }
  check(same, "manual_seed repeats rand");
  check(in_range, "rand in [0, 1)");

  auto p = tensor({2}, {1, 1});
  expect_throw([&] { nn::SGD({p + p}); }, "optimizer over an expression");
  expect_throw([&] { nn::SGD({p, p}); }, "optimizer listing a parameter twice");
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (float beta : {-0.1f, 1.0f, nan}) {
    const auto shown = std::to_string(beta);
    expect_throw([&] { nn::Adam({p}, 0.1f, {beta, 0.999f}); }, "Adam with b1 " + shown);
    expect_throw([&] { nn::Adam({p}, 0.1f, {0.9f, beta}); }, "Adam with b2 " + shown);
    expect_throw([&] { nn::AdamW({p}, 0.1f, {beta, 0.999f}); }, "AdamW with b1 " + shown);
  }
  for (float bad : {-1.0f, inf, nan}) {
    const auto shown = std::to_string(bad);
    expect_throw([&] { nn::Adam({p}, 0.1f, {0.9f, 0.999f}, bad); }, "Adam with eps " + shown);
    expect_throw([&] { nn::AdamW({p}, 0.1f, {0.9f, 0.999f}, 1e-8f, bad); },
                 "AdamW with weight_decay " + shown);
  }
  nn::AdamW closed_ends({p}, 0.1f, {0.0f, 0.0f}, 0.0f, 0.0f);
  static_assert(!std::is_constructible_v<nn::AdamW, std::vector<TensorPtr>, float, float>);
  static_assert(!std::is_constructible_v<nn::Adam, std::vector<TensorPtr>, float, float>);

  auto x = tensor({2}, {1, 2});
  auto y = tensor({2}, {3, -1});
  {
    auto w = tensor({2}, {0.5f, 0.5f});
    nn::SGD sgd({w}, 0.1f);
    auto d = w * x - y;
    auto step = sgd.compile(sum(d * d), base_options);
    float first = step();
    check(close({first}, {6.25f + 4}, 1e-6f), "SGD returns the loss before the update");
    check(close({w->values()[0], w->values()[1]}, {1.0f, -0.3f}, 1e-6f), "SGD update");
  }
  {
    auto w = tensor({2}, {0.5f, 0.5f});
    float lr = 0.05f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    nn::Adam adam({w}, lr, {b1, b2}, eps);
    auto d = w * x - y;
    auto step = adam.compile(sum(d * d), base_options);
    double hw[2] = {0.5, 0.5}, m[2] = {0, 0}, v[2] = {0, 0};
    for (int t = 1; t <= 5; t++) {
      step();
      for (int i = 0; i < 2; i++) {
        double xi = x->values()[i], g = 2 * xi * (hw[i] * xi - y->values()[i]);
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        hw[i] -= lr * (m[i] / (1 - std::pow(b1, t))) /
                 (std::sqrt(v[i] / (1 - std::pow(b2, t))) + eps);
      }
    }
    check(adam.steps() == 5, "Adam counts steps");
    check(close({w->values()[0], w->values()[1]}, {float(hw[0]), float(hw[1])}, 1e-5f),
          "Adam matches the host reference:" + show({w->values()[0], w->values()[1]}) +
              " vs " + show({float(hw[0]), float(hw[1])}));
    x->values()[0] = 0;
    x->values()[1] = 0;
    float zero_x = step();
    check(close({zero_x}, {9 + 1}, 1e-6f), "step reads updated inputs");
  }
}

std::vector<float> math_free_training_run(const CompileOptions &options, bool adam) {
  nn::manual_seed(5);
  auto x = nn::uniform({4, 3}, -1, 1);
  auto y = nn::uniform({4, 3}, -1, 1);
  auto w1 = nn::uniform({3, 5}, -0.5f, 0.5f), b1 = nn::uniform({5}, -0.1f, 0.1f);
  auto w2 = nn::uniform({5, 3}, -0.5f, 0.5f);
  const std::vector<TensorPtr> parameters{w1, b1, w2};
  auto error = matmul(relu(matmul(x, w1) + b1), w2) - y;
  auto loss = mean(error * error);
  std::unique_ptr<nn::Optimizer> optimizer;
  if (adam) optimizer = std::make_unique<nn::Adam>(parameters, 0.01f);
  else optimizer = std::make_unique<nn::SGD>(parameters, 0.1f, 0.9f);
  optimizer->max_grad_norm = 0.5f;
  optimizer->accumulation_steps = 2;
  auto step = optimizer->compile(loss, options);
  std::vector<float> result;
  for (int i = 0; i < 6; i++)
    result.push_back(step());
  for (const auto &p : parameters)
    result.insert(result.end(), p->values().begin(), p->values().end());
  return result;
}

std::vector<float> threaded_training_run(unsigned threads, bool adam, bool resident) {
  set_cpu_threads(threads);
  nn::manual_seed(9);
  auto x = nn::uniform({64, 96}, -1, 1);
  auto y = nn::uniform({64}, 0, 9.99f);
  for (auto &label : y->values()) label = std::floor(label);
  auto w1 = nn::uniform({96, 160}, -0.2f, 0.2f), b1 = nn::uniform({160}, -0.1f, 0.1f);
  auto w2 = nn::uniform({160, 10}, -0.2f, 0.2f);
  const std::vector<TensorPtr> parameters{w1, b1, w2};
  auto hidden = nn::dropout(relu(matmul(x, w1) + b1), 0.25f);
  auto loss = nn::sparse_categorical_crossentropy(matmul(hidden, w2), y);
  std::unique_ptr<nn::Optimizer> optimizer;
  if (adam) optimizer = std::make_unique<nn::Adam>(parameters, 0.01f);
  else optimizer = std::make_unique<nn::SGD>(parameters, 0.1f, 0.9f);
  std::vector<float> result;
  if (resident) {
    auto step = nn::compile_resident(*optimizer, loss, base_options);
    for (int i = 0; i < 4; i++) result.push_back(step());
    step.download_state();
  } else {
    auto step = optimizer->compile(loss, base_options);
    for (int i = 0; i < 4; i++) result.push_back(step());
  }
  for (const auto &p : parameters)
    result.insert(result.end(), p->values().begin(), p->values().end());
  set_cpu_threads(0);
  return result;
}

std::vector<float> host(const TensorPtr &t) {
  auto v = t->values();
  return {v.begin(), v.end()};
}

float largest(const TensorPtr &t) {
  float m = 0;
  for (float v : t->values())
    m = std::max(m, std::fabs(v));
  return m;
}

float rms(const TensorPtr &t) {
  double total = 0;
  for (float v : t->values())
    total += double(v) * v;
  return static_cast<float>(std::sqrt(total / t->numel()));
}

void generators() {
  nn::Generator a(11), b(11);
  nn::manual_seed(5);
  const auto from_default = host(nn::rand({8}));
  nn::manual_seed(5);
  const auto first = host(nn::uniform({64}, -1, 1, a));
  check(host(nn::uniform({64}, -1, 1, b)) == first, "generators with one seed repeat");
  check(host(nn::rand({8})) == from_default, "a generator leaves the default one alone");
  a.manual_seed(11);
  check(host(nn::uniform({64}, -1, 1, a)) == first, "Generator::manual_seed restarts it");
  nn::Generator five(5);
  check(host(nn::rand({8}, five)) == from_default, "the default generator is a Generator");

  constexpr int threads = 4, n = 4096;
  nn::manual_seed(9);
  std::set<std::vector<float>> serial, parallel;
  for (int t = 0; t < threads; t++)
    serial.insert(host(nn::rand({n})));
  nn::manual_seed(9);
  std::vector<std::vector<float>> drawn(threads);
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; t++)
    workers.emplace_back([&drawn, t] { drawn[t] = host(nn::rand({n})); });
  for (auto &worker : workers)
    worker.join();
  parallel.insert(drawn.begin(), drawn.end());
  check(parallel == serial, "threads sharing the default generator draw whole runs");

  constexpr int tensors = 20000;
  auto draw = [](int t, std::vector<float> &values, std::vector<int> &ids) {
    nn::Generator own(100 + t);
    for (int i = 0; i < tensors; i++) {
      auto r = nn::rand({1}, own);
      values.push_back(r->values()[0]);
      ids.push_back(r->id);
    }
  };
  std::vector<std::vector<float>> alone(threads), together(threads);
  std::vector<std::vector<int>> ids(threads), unused(threads);
  for (int t = 0; t < threads; t++)
    draw(t, alone[t], unused[t]);
  workers.clear();
  for (int t = 0; t < threads; t++)
    workers.emplace_back([&, t] { draw(t, together[t], ids[t]); });
  for (auto &worker : workers)
    worker.join();
  std::set<int> distinct;
  for (const auto &list : ids)
    distinct.insert(list.begin(), list.end());
  check(together == alone, "threads with their own generators repeat their draws");
  check(distinct.size() == size_t(threads) * tensors, "tensors built on many threads get distinct ids");
}

void initializers() {
  auto bounded = [](const TensorPtr &t, double bound, const std::string &what) {
    const float m = largest(t);
    check(m <= static_cast<float>(bound) && m > 0.9 * bound,
          what + " bound " + std::to_string(bound) + ", largest " + std::to_string(m));
  };
  auto spread = [](const TensorPtr &t, double std, const std::string &what) {
    const float r = rms(t);
    check(std::fabs(r - std) < 0.05 * std,
          what + " std " + std::to_string(std) + ", rms " + std::to_string(r));
  };
  bounded(nn::kaiming_uniform({10, 600}, 0.0f), std::sqrt(6.0 / 600), "kaiming_uniform [out, in]");
  bounded(nn::kaiming_uniform({20, 3, 5, 5}, 0.0f), std::sqrt(6.0 / 75), "kaiming_uniform conv");
  bounded(nn::kaiming_uniform({20, 3, 5}, 1.0f), std::sqrt(3.0 / 15), "kaiming_uniform conv1d, a = 1");
  spread(nn::kaiming_normal({200, 300}, 0.0f), std::sqrt(2.0 / 300), "kaiming_normal [out, in]");
  spread(nn::kaiming_normal({64, 16, 3, 3}), std::sqrt(2.0 / (1.0001 * 144)), "kaiming_normal conv");
  bounded(nn::xavier_uniform({200, 400}), std::sqrt(6.0 / 600), "xavier_uniform");
  bounded(nn::xavier_uniform({8, 4, 3, 3}, 2.0f), 2 * std::sqrt(6.0 / 108), "xavier_uniform conv, gain 2");
  spread(nn::xavier_normal({300, 500}), std::sqrt(2.0 / 800), "xavier_normal");
  spread(nn::xavier_normal({32, 16, 5, 5}, 0.5f), 0.5 * std::sqrt(2.0 / 1200), "xavier_normal conv, gain 0.5");

  nn::Generator g(3), h(3);
  const auto bound = static_cast<float>(std::sqrt(6.0 / (96 + 32)));
  check(host(nn::xavier_uniform({96, 32}, 1.0f, g)) == host(nn::uniform({96, 32}, -bound, bound, h)),
        "xavier_uniform is uniform over its bound");

  expect_throw([] { nn::kaiming_uniform({5}); }, "kaiming_uniform of a vector");
  expect_throw([] { nn::kaiming_normal({}); }, "kaiming_normal of a scalar");
  expect_throw([] { nn::xavier_uniform({7}); }, "xavier_uniform of a vector");
  expect_throw([] { nn::xavier_normal({0, 0, 3}); }, "xavier_normal with no fans");
  expect_throw([] { nn::kaiming_normal({5, 0}); }, "kaiming_normal with fan_in 0");
  expect_throw([] { nn::kaiming_uniform({4, -1}); }, "kaiming_uniform of a negative shape");
  check(nn::xavier_uniform({0, 5})->numel() == 0, "xavier_uniform of an empty weight");
}

void parameter_counts() {
  nn::Linear linear(3, 4);
  check(nn::parameter_count(linear.parameters()) == 16, "Linear(3, 4) has 16 parameters");
  auto w = tensor({2, 5}, std::vector<float>(10));
  check(nn::parameter_count({w, w, tensor({3}, {1, 2, 3})}) == 13, "a repeated tensor counts once");
  check(nn::parameter_count({}) == 0, "no parameters");
  expect_throw([] { nn::parameter_count({nullptr}); }, "parameter_count of null");
}

void batches() {
  constexpr int rows = 10;
  std::vector<float> values, labels;
  for (int r = 0; r < rows; r++) {
    values.insert(values.end(), {float(r), float(r)});
    labels.push_back(10.0f * r);
  }
  auto data = tensor({rows, 1, 2}, values), label_data = tensor({rows}, labels);
  auto x = zeros({3, 1, 2}), y = zeros({3});
  auto fill = [&](nn::Batches &b) {
    for (auto &v : x->values())
      v = std::numeric_limits<float>::quiet_NaN();
    for (auto &v : y->values())
      v = std::numeric_limits<float>::quiet_NaN();
    b.next();
    std::vector<int> picked;
    for (int r = 0; r < 3; r++) {
      const float row = x->values()[2 * r];
      check(x->values()[2 * r + 1] == row && y->values()[r] == 10 * row,
            "a batch row keeps its data and label together");
      picked.push_back(static_cast<int>(row));
    }
    return picked;
  };

  nn::Batches ordered({data, label_data}, {x, y}, false);
  check(ordered.size() == 3, "10 rows give 3 batches of 3");
  std::vector<int> seen;
  for (int i = 0; i < 4; i++)
    for (int r : fill(ordered))
      seen.push_back(r);
  check(seen == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2},
        "unshuffled batches visit rows in order and drop the last partial batch");

  auto epochs = [&](std::uint64_t seed) {
    nn::Generator g(seed);
    nn::Batches shuffled({data, label_data}, {x, y}, true, g);
    std::vector<std::vector<int>> orders(3);
    for (auto &order : orders)
      for (int i = 0; i < shuffled.size(); i++)
        for (int r : fill(shuffled))
          order.push_back(r);
    return orders;
  };
  const auto orders = epochs(4);
  for (const auto &order : orders)
    check(std::set<int>(order.begin(), order.end()).size() == 9 && order.size() == 9,
          "a shuffled epoch visits 9 distinct rows");
  check(orders[0] != orders[1] && orders[1] != orders[2], "each epoch reshuffles");
  check(epochs(4) == orders, "a generator's seed repeats the shuffles");

  expect_throw([&] { nn::Batches({data}, {x, y}); }, "Batches with a missing dataset");
  expect_throw([&] { nn::Batches({data, tensor({9}, std::vector<float>(9))}, {x, y}); },
               "Batches over datasets of different rows");
  expect_throw([&] { nn::Batches({data}, {zeros({3, 2})}); }, "Batches with another row shape");
  expect_throw([&] { nn::Batches({data, label_data}, {x, zeros({2})}); },
               "Batches of different sizes");
  expect_throw([&] { nn::Batches({data}, {zeros({11, 1, 2})}); }, "Batches past the rows");
  expect_throw([&] { nn::Batches({data}, {zeros({0, 1, 2})}); }, "Batches of size 0");
  expect_throw([&] { nn::Batches({data + data}, {x}); }, "Batches over an expression");
  expect_throw([&] { nn::Batches({zeros({4})}, {zeros({})}); }, "Batches into a scalar");
}

void gradcheck_rejects() {
  auto x = tensor({3}, {0.5f, -1.0f, 2.0f});
  const auto before = host(x);
  nn::gradcheck(sum(x * x), {x}, base_options);
  expect_throw([&] { nn::gradcheck(sum(x * detach(x)), {x}, base_options); },
               "gradcheck of a wrong gradient");
  expect_throw([&] { nn::gradcheck(sum(x * x) + tensor(0.01f) * sum(x - detach(x)), {x}, base_options); },
               "gradcheck of a gradient 1% off");
  check(host(x) == before, "gradcheck restores its inputs after a failure");
  expect_throw([&] { nn::gradcheck(x * x, {x}, base_options); }, "gradcheck of a vector loss");
  expect_throw([&] { nn::gradcheck(sum(x * x), {x * x}, base_options); },
               "gradcheck of an expression input");
}

void threaded_training() {
  for (auto [adam, resident] : {std::pair{true, false}, {false, true}}) {
    const auto one = threaded_training_run(1, adam, resident);
    const auto eight = threaded_training_run(8, adam, resident);
    bool same = one.size() == eight.size();
    for (size_t i = 0; same && i < one.size(); i++)
      same = std::bit_cast<std::uint32_t>(one[i]) == std::bit_cast<std::uint32_t>(eight[i]);
    check(same, std::string(resident ? "resident " : "") + (adam ? "Adam" : "SGD") +
                    " steps give the same bits on one and eight threads");
  }
}

void host_step_paths(const std::string &clang) {
  CompileOptions llvm = base_options;
  llvm.backend = Backend::LLVM;
  llvm.native.compiler = clang;
  for (bool adam : {false, true}) {
    const auto program = math_free_training_run(base_options, adam), kernels = math_free_training_run(llvm, adam);
    bool same = program.size() == kernels.size();
    for (size_t i = 0; same && i < program.size(); i++)
      same = std::bit_cast<std::uint32_t>(program[i]) == std::bit_cast<std::uint32_t>(kernels[i]);
    check(same, std::string(adam ? "Adam" : "SGD") +
                    " host steps give the same bits as a C program and as LLVM kernels");
  }
}
}

int main(int argc, char **argv) {
  fs::path root = fs::temp_directory_path() / "intellect-nn-tests";
  std::string cc, clang;
  bool cuda = false, required = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (i + 1 < argc && a == "--work-root")
      root = argv[++i];
    else if (i + 1 < argc && a == "--cc")
      cc = argv[++i];
    else if (i + 1 < argc && a == "--clang")
      clang = argv[++i];
    else if (a == "--cuda")
      cuda = true;
    else if (a == "--require")
      required = true;
    else {
      std::fprintf(stderr, "usage: intellect_nn_tests [--work-root DIR] [--cc CC] [--clang CLANG]"
                           " [--cuda [--require]]\n");
      return 2;
    }
  }
  if (cuda) {
    const auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::printf("%s\n", available.reason.c_str());
      return required ? 1 : 77;
    }
    try {
      resnet_layer_cuda();
    } catch (const std::exception &e) {
      std::printf("FAIL unexpected exception: %s\n", e.what());
      failures++;
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures != 0;
  }
  try {
    fs::create_directories(root);
    base_options = CompileOptions{Device::cpu()};
    base_options.native.work_root = root;
    if (!cc.empty())
      base_options.native.compiler = cc;
    ops(Backend::C);
    view_bits(Backend::C);
    uniform_draws(Backend::C);
    crossentropy(Backend::C);
    losses(Backend::C);
    crossentropy_duplicate_class_ids(Backend::C);
    if (!clang.empty()) {
      CompileOptions keep = base_options;
      base_options.native.compiler = clang;
      ops(Backend::LLVM);
      view_bits(Backend::LLVM);
      uniform_draws(Backend::LLVM);
      crossentropy(Backend::LLVM);
      losses(Backend::LLVM);
      crossentropy_duplicate_class_ids(Backend::LLVM);
      base_options = keep;
      host_step_paths(clang);
    } else {
      std::puts("LLVM checks skipped (no --clang)");
    }
    source_only();
    convolution_plans();
    pool_plans();
    resnet_layer_plans();
    errors();
    autograd();
    nn_module();
    generators();
    initializers();
    parameter_counts();
    batches();
    gradcheck_rejects();
    threaded_training();
  } catch (const std::exception &e) {
    std::printf("FAIL unexpected exception: %s\n", e.what());
    failures++;
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures != 0;
}
