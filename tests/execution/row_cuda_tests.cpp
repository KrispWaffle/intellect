// CUDA row groups on the GPU: Default runs each row group in one launch and
// adds its row sums across the block, in another order than Baseline. It
// matches Baseline and host references within a tolerance derived per case and
// repeats bit for bit, through NaN, infinities and signed zeros, partial
// thread strides, rank-3 rows, broadcast terminals, values computed at
// broadcast shapes, causal attention and training. Its min/max and random
// draws keep Baseline's bits, and so does a plan without a row group once its
// grouped sums are back on the scalar schedule.
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "support/check.hpp"
#include "support/cuda_poison.hpp"
#include "support/reference.hpp"
#include "support/strict_sums.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
constexpr float inf = std::numeric_limits<float>::infinity();

void equal_bits(const std::vector<float> &a, const std::vector<float> &b, const std::string &what) {
  check(a.size() == b.size(), what + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
              std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
          what + " element " + std::to_string(i));
}

// Row 0 and any row past 5 are finite. Row 1 holds a NaN, rows 2 and 3 an
// infinity, row 4 alternating signed zeros and row 5 only -inf.
std::vector<float> row_values(int rows, int columns, bool specials) {
  std::vector<float> v(static_cast<size_t>(rows) * columns);
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 8.0f;
  if (!specials)
    return v;
  auto at = [&](int r, int c) -> float & { return v[static_cast<size_t>(r) * columns + c]; };
  at(1, columns / 2) = std::numeric_limits<float>::quiet_NaN();
  at(2, columns - 1) = inf;
  at(3, 0) = -inf;
  for (int c = 0; c < columns; ++c) {
    at(4, c) = c % 2 ? -0.0f : 0.0f;
    at(5, c) = -inf;
  }
  return v;
}

TensorPtr norm(const TensorPtr &x, const TensorPtr &gain, const TensorPtr &bias) {
  auto centered = x - mean(x, {-1}, true);
  return centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f)) * gain + bias;
}

// The scalar schedule's float operations in its order: sums from +0 in index
// order, then the row broadcast. bias_at maps (row, column) to a bias element.
std::vector<float> host_norm(const std::vector<float> &x, int columns, const std::vector<float> &gain,
                             const std::vector<float> &bias,
                             const std::function<size_t(size_t, int)> &bias_at) {
  std::vector<float> y(x.size());
  for (size_t r = 0; r < x.size() / columns; ++r) {
    const float *row = x.data() + r * columns;
    float sum = 0.0f;
    for (int j = 0; j < columns; ++j) sum = sum + row[j];
    const float m = sum / static_cast<float>(columns);
    float squares = 0.0f;
    for (int j = 0; j < columns; ++j) {
      const float d = row[j] - m;
      squares = squares + d * d;
    }
    const float deviation = std::sqrt(squares / static_cast<float>(columns) + 1e-5f);
    for (int j = 0; j < columns; ++j)
      y[r * columns + j] = (row[j] - m) / deviation * gain[j] + bias[bias_at(r, j)];
  }
  return y;
}

size_t row_launches(const GeneratedKernel &g, ScheduleKind kind) {
  return static_cast<size_t>(std::count_if(g.launches.begin(), g.launches.end(), [&](const KernelLaunch &l) {
    return l.schedule.kind == kind;
  }));
}

GenerateOptions cuda(ScheduleMode mode, bool optimize) {
  GenerateOptions options{genType::CUDA};
  options.schedule = mode;
  options.optimize = optimize;
  return options;
}

// Two orders of a sum of n terms of one sign round at most 2 n u of the sum
// apart, u = 2^-24. Each case scales this by how its result depends on the sum.
float reorder(int terms, float factor = 1.0f) { return factor * 2.0f * static_cast<float>(terms) * 0x1p-24f; }

struct Outputs {
  std::vector<float> baseline, selected;
};

// A plan with row groups adds each row's sums across its block, in another
// order than Baseline, and no schedule gives them Baseline's order. Default
// matches reference (Baseline when empty) within tolerance, as host_matches
// scales it, and repeats bit for bit.
Outputs compare_rows(const TensorPtr &root, size_t rows, const std::string &name, float tolerance,
                     const std::vector<float> &reference = {}) {
  Outputs out;
  for (bool optimize : {false, true}) {
    const auto label = name + (optimize ? " optimized" : " unoptimized");
    auto baseline = CudaJitKernel::compile(root, cuda(ScheduleMode::Baseline, optimize));
    out.baseline = run_cuda_poisoned(baseline, label + " Baseline");
    auto selected = CudaJitKernel::compile(root, cuda(ScheduleMode::Default, optimize));
    check(row_launches(selected.generated(), ScheduleKind::CudaTreeRow) == rows && rows > 0,
          label + " row launches");
    out.selected = run_cuda_poisoned(selected, label + " Default");
    const auto &expected = reference.empty() ? out.baseline : reference;
    check(out.selected.size() == expected.size(), label + " Default size");
    for (size_t i = 0; i < expected.size(); ++i)
      check(host_matches(out.selected[i], expected[i], tolerance),
            label + " Default tolerance " + std::to_string(i));
    equal_bits(selected.run(), out.selected, label + " Default repeat");
  }
  return out;
}

// A plan without a row group reorders its grouped sums only: with those on the
// scalar schedule it matches Baseline bit for bit. Default itself repeats bit
// for bit; a caller that knows its sums bounds selected against baseline.
Outputs compare_strict(const TensorPtr &root, const std::string &name) {
  Outputs out;
  for (bool optimize : {false, true}) {
    const auto label = name + (optimize ? " optimized" : " unoptimized");
    auto baseline = CudaJitKernel::compile(root, cuda(ScheduleMode::Baseline, optimize));
    out.baseline = run_cuda_poisoned(baseline, label + " Baseline");
    auto selected = CudaJitKernel::compile(root, cuda(ScheduleMode::Default, optimize));
    check(row_launches(selected.generated(), ScheduleKind::CudaTreeRow) == 0, label + " has no row group");
    out.selected = run_cuda_poisoned(selected, label + " Default");
    equal_bits(selected.run(), out.selected, label + " Default repeat");
    auto strict = CudaJitKernel::compile(strict_sums(selected.generated()));
    equal_bits(run_cuda_poisoned(strict, label + " strict"), out.baseline, label + " strict sums match Baseline");
  }
  return out;
}

void near(const std::vector<float> &actual, const std::vector<float> &expected, float tolerance,
          const std::string &what) {
  check(actual.size() == expected.size(), what + " size");
  for (size_t i = 0; i < actual.size(); ++i)
    check(host_matches(actual[i], expected[i], tolerance), what + " element " + std::to_string(i));
}

void rows() {
  for (int columns : {33, 256, 300}) {
    const auto c = std::to_string(columns);
    std::vector<float> gain_values(columns), bias_values(columns), scale_values{1.5f, -0.5f, 0.0f, 2.0f,
                                                                               -1.0f, 0.25f, 4.0f};
    for (int j = 0; j < columns; ++j) {
      gain_values[j] = static_cast<float>(j % 5 + 1) / 4.0f;
      bias_values[j] = static_cast<float>(j % 3) - 1.0f;
    }
    auto gain = tensor({columns}, gain_values), bias = tensor({columns}, bias_values);
    // A softmax, log-softmax or logsumexp sums exp(x - max) > 0, so the sum
    // moves by 2 n u of itself and each result by that fraction of its own
    // magnitude; 16 u covers the exp, log and division rounding on the way.
    const float positive = reorder(columns) + 16 * 0x1p-24f;
    // A norm's mean adds terms of both signs: it moves by 2 n u of mean|x|, at
    // most 0.8 here, and the variance by 2 n u of itself plus what the moved
    // mean changes. To first order y = (x - m) / s * gain moves by
    // gain / s * (dm + |x - m| * ds / s) <= 9 * 2 n u, for a deviation s of at
    // least 0.7, |x - m| <= 1.5 and gain <= 1.25. 16 leaves room for rounding.
    const float normed = reorder(columns, 16);
    for (bool specials : {false, true}) {
      const auto name = c + (specials ? " columns with specials" : " columns");
      const auto values = row_values(7, columns, specials);
      auto x = tensor({7, columns}, values);
      const auto norm_reference =
          host_norm(values, columns, gain_values, bias_values, [](size_t, int j) { return j; });
      equal_bits(compare_rows(norm(x, gain, bias), 1, "norm " + name, normed, norm_reference).baseline,
                 norm_reference, "norm " + name + " Baseline host reference");

      const HostTensor host{{7, columns}, values};
      const std::pair<std::string, std::function<std::pair<TensorPtr, HostTensor>()>> cases[] = {
        {"softmax", [&] { return std::pair{nn::softmax(x), host_softmax(host, 1, false)}; }},
        {"log_softmax", [&] { return std::pair{nn::log_softmax(x), host_softmax(host, 1, true)}; }},
        {"logsumexp", [&] { return std::pair{nn::logsumexp(x, -1, true), host_logsumexp(host, 1, true)}; }},
      };
      for (const auto &[label, build] : cases) {
        const auto [root, reference] = build();
        // Specials follow the Baseline comparison; finite rows also match an
        // independent double reference, which either order is within n u of.
        const auto out = compare_rows(root, 1, label + " " + name, positive);
        if (!specials) {
          near(out.selected, reference.values, positive, label + " " + name + " Default host reference");
          near(out.baseline, reference.values, positive, label + " " + name + " Baseline host reference");
        }
      }
      // Broadcast terminals: a per-row [7,1] scale and reshape(labels) [7,1]
      // against the class ids [columns].
      compare_rows(nn::softmax(x * tensor({7, 1}, scale_values)), 1, "row scale " + name, positive);
      auto labels = tensor({7}, {0, static_cast<float>(columns - 1), 5, 17, 1, 2, 3});
      // The loss is the mean of 7 picked log-probabilities. Each is at most
      // 2.75 + ln 300 < 8.5 in magnitude and moves by `positive` of that; the
      // pick and the 7-term mean keep their order.
      compare_rows(nn::sparse_categorical_crossentropy(x, labels), 1, "sparse ce " + name, 8.5f * positive);

      // Rank 3, with a bias [3,1] broadcast across the columns.
      const auto cube_values = row_values(6, columns, specials);
      auto cube = tensor({2, 3, columns}, cube_values);
      std::vector<float> lead_bias{0.5f, -2.0f, 0.0f};
      const auto cube_reference = host_norm(cube_values, columns, gain_values, lead_bias,
                                            [](size_t r, int) { return r % 3; });
      equal_bits(compare_rows(norm(cube, gain, tensor({3, 1}, lead_bias)), 1, "rank 3 norm " + name, normed,
                              cube_reference).baseline,
                 cube_reference, "rank 3 norm " + name + " Baseline host reference");
      compare_rows(nn::softmax(cube), 1, "rank 3 softmax " + name, positive);
      // Three stacked norms and a softmax: eight dependent reductions, of
      // which the row group keeps the last four and the first four are stored.
      auto stacked = x;
      for (int layer = 0; layer < 3; ++layer)
        stacked = norm(stacked, gain, bias);
      // A worst-case bound grows about nine times per norm, as a moved input
      // moves the mean, the deviation and the quotient, and reaches percents
      // of a result after three: too loose to notice a wrong sum. Roundings do
      // not all point one way, so the case is held to the bound of its last
      // sum, the softmax's. On an RTX 5070 the difference stays below 2e-7,
      // against 5e-6 at 33 columns.
      compare_rows(nn::softmax(stacked), 1, "stacked " + name, positive);
    }
  }
}

std::vector<float> varied(const std::vector<int> &shape, int salt) {
  std::vector<float> v(checked_numel(shape));
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = static_cast<float>(static_cast<int>((i * 7 + salt) % 19) - 9) / 8.0f;
  return v;
}

// Softmax cancels terms that are constant along a row, so put the per-row and
// scalar terms after it to make their evaluation observable.
void broadcasts() {
  auto in = [](std::vector<int> shape, int salt) { return tensor(shape, varied(shape, salt)); };
  auto mask = where(less(reshape(arange(5), {5, 1}), arange(33)), tensor(-inf), tensor(0.0f));
  auto column = sin(permute(in({33, 5}, 1), {1, 0}));
  auto weights = nn::softmax(in({2, 3, 5, 33}, 0) * cos(in({33}, 2)) + exp(in({2, 1, 5, 33}, 3)) + column + mask);
  // The softmax weights, at most 1, move by 2 n u of themselves over n = 33
  // columns. The factor exp(v), v <= 1.125, scales that by at most 3.1; the
  // terms added after it are the same in both modes.
  compare_rows(weights * exp(in({5, 1}, 4)) + exp(in({}, 5)) + column, 1, "computed broadcasts",
               4 * (reorder(33) + 16 * 0x1p-24f));
}

// Causal attention computes its [L,S] mask in the row group of its [H,L,S]
// or [B,H,L,S] scores. Under Baseline the output and the input gradients match
// the same module with an uploaded dense mask bit for bit. Default's output
// comes from the row group, within a tolerance; its gradient plans hold none.
void attention() {
  constexpr int L = 5, S = 33, E = 8, H = 2;
  std::vector<float> dense(L * S, 0.0f);
  for (int i = 0; i < L; ++i)
    for (int j = i + 1; j < S; ++j) dense[i * S + j] = -inf;
  for (bool batched : {false, true}) {
    const auto name = std::string(batched ? "batched " : "") + "causal attention";
    nn::manual_seed(3);
    nn::MultiheadAttention mha(E, H, 0.0f, true, true);
    auto shape = [&](int length) { return batched ? std::vector<int>{2, length, E} : std::vector<int>{length, E}; };
    auto q = tensor(shape(L), varied(shape(L), 0)), k = tensor(shape(S), varied(shape(S), 5)),
         v = tensor(shape(S), varied(shape(S), 11)), upstream = tensor(shape(L), varied(shape(L), 2));
    auto causal = mha.forward(q, k, v, nullptr, true), masked = mha.forward(q, k, v, tensor({L, S}, dense), false);
    auto roots = gradients(sum(causal * upstream), {q, k, v}), references = gradients(sum(masked * upstream), {q, k, v});
    roots.insert(roots.begin(), causal);
    references.insert(references.begin(), masked);
    const auto scores = batched ? std::vector<int>{2, H, L, S} : std::vector<int>{H, L, S};
    const auto forward = CudaJitKernel::compile(causal, cuda(ScheduleMode::Default, true));
    check(std::any_of(forward.generated().plan.stages.begin(), forward.generated().plan.stages.end(),
                      [&](const StagePlan &s) { return s.schedule.kind == ScheduleKind::CudaTreeRow && s.value->shape == scores; }),
          name + " weights are a row group");
    for (size_t i = 0; i < roots.size(); ++i) {
      const auto label = name + (i ? " gradient " + std::to_string(i) : " output");
      check(generate(roots[i], cuda(ScheduleMode::Default, true)).launches.size() ==
                generate(references[i], cuda(ScheduleMode::Default, true)).launches.size(),
            label + " launches as many kernels as the dense mask");
      const auto reference = CudaJitKernel::compile(references[i], cuda(ScheduleMode::Baseline, true)).run();
      // The weights of a row add up to 1 and move by 2 n u of themselves over
      // n = S keys. A head's output is their combination of projected values:
      // E inputs up to 1.125 through weights below 0.44 give at most 4, and
      // E weights below 0.36 out of the head at most 2.9 times that, so the
      // output moves by under 12 times the weights' bound.
      const float weighted = 12 * (reorder(S) + 16 * 0x1p-24f);
      const auto out = i ? compare_strict(roots[i], label) : compare_rows(roots[i], 1, label, weighted);
      equal_bits(out.baseline, reference, label + " matches the dense mask");
    }
  }
}

// Min/max rows fold across the block in every mode and keep the sequential
// fold's exact bits: the first NaN's payload, and on a tie, +0 against -0
// included, the later column. Columns 33, 100 and 300 leave threads idle in
// the last stride; at 300 a later NaN lands in a lower thread than the first.
void selections() {
  constexpr int rows = 8;
  auto nan = [](uint32_t payload) { return std::bit_cast<float>(0x7fc00000u | payload); };
  auto bits = [](float f) { return std::bit_cast<uint32_t>(f); };
  for (int columns : {32, 33, 100, 256, 300}) {
    std::vector<float> v(static_cast<size_t>(rows) * columns), pick(v.size());
    auto at = [&](int r, int c) -> float & { return v[static_cast<size_t>(r) * columns + c]; };
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < columns; ++c) {
        at(r, c) = static_cast<float>((c * 37 + r * 11) % 29) - 14.0f;
        pick[static_cast<size_t>(r) * columns + c] = static_cast<float>(c % 2);
      }
    at(1, columns / 3) = nan(1);
    at(1, columns - 1) = nan(2);
    at(2, 0) = nan(3);
    at(2, columns / 2) = nan(4);
    for (int c = 0; c < columns; ++c) {
      at(3, c) = c + 1 == columns ? -0.0f : 0.0f;
      at(4, c) = c + 1 == columns ? 0.0f : -0.0f;
      at(5, c) = -1.0f - static_cast<float>(c % 5);
      at(6, c) = -inf;
    }
    at(5, 1) = -0.0f;
    at(5, columns / 2) = 0.0f;
    at(5, columns - 3) = -0.0f;
    at(6, columns / 2) = inf;
    at(7, 0) = 1000.0f;
    // The scalar recurrence: keep acc when it is better or NaN, else take the term.
    std::vector<float> expected(v.size());
    for (int r = 0; r < rows; ++r) {
      float high = at(r, 0), low = at(r, 0);
      for (int c = 1; c < columns; ++c) {
        const float t = at(r, c);
        high = (high > t || high != high) ? high : t;
        low = (low < t || low != low) ? low : t;
      }
      for (int c = 0; c < columns; ++c) expected[static_cast<size_t>(r) * columns + c] = c % 2 ? high : low;
    }
    auto x = tensor({rows, columns}, v), selector = tensor({rows, columns}, pick);
    auto root = where(selector, (max)(x, {1}, true), (min)(x, {1}, true));
    for (bool optimize : {false, true})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto name = "min/max " + std::to_string(columns) + " columns mode " +
                          std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : "");
        auto kernel = CudaJitKernel::compile(root, cuda(mode, optimize));
        check(row_launches(kernel.generated(), ScheduleKind::CudaTreeRow) ==
                  (mode == ScheduleMode::Baseline ? 0u : 1u),
              name + " row launches");
        const auto actual = kernel.run();
        check(actual.size() == expected.size(), name + " size");
        for (size_t i = 0; i < actual.size(); ++i)
          check(bits(actual[i]) == bits(expected[i]), name + " exact bits at " + std::to_string(i));
      }
  }
}

// Draws in a row group: one per element, read by the max and by the
// epilogue, and one per row. In a [2,3,64] group, smaller draws of [3,64],
// [2,1,64] and [3,1] are indexed in their own shapes and then broadcast.
// Every mode gives host_uniform's exact bits.
void random_rows() {
  constexpr int rows = 4, columns = 64;
  auto seed = tensor(std::vector<int>{}, std::vector<float>{7.0f});
  auto draws = stateless_uniform(seed, {rows, columns}, 6);
  const auto element = host_uniform(7.0f, 6, {rows, columns});
  auto cube = stateless_uniform(seed, {2, 3, columns}, 8) * stateless_uniform(seed, {2, 1, columns}, 9) +
              stateless_uniform(seed, {3, columns}, 10);
  const auto host_cube = host_binary('+', host_binary('*', host_uniform(7.0f, 8, {2, 3, columns}),
                                                      host_uniform(7.0f, 9, {2, 1, columns})),
                                     host_uniform(7.0f, 10, {3, columns}));
  const std::pair<TensorPtr, HostTensor> cases[] = {
    {draws * stateless_uniform(seed, {rows, 1}, 7) - (max)(draws, {1}, true),
     host_binary('-', host_binary('*', element, host_uniform(7.0f, 7, {rows, 1})),
                 host_reduce(element, ReduceKind::Max, {1}, true))},
    {cube * stateless_uniform(seed, {3, 1}, 11) - (max)(cube, {2}, true),
     host_binary('-', host_binary('*', host_cube, host_uniform(7.0f, 11, {3, 1})),
                 host_reduce(host_cube, ReduceKind::Max, {2}, true))},
  };
  for (const auto &[root, expected] : cases)
    for (bool optimize : {false, true})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto name = "random rows " + shape_to_str(root->shape) + " mode " +
                          std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : "");
        auto kernel = CudaJitKernel::compile(root, cuda(mode, optimize));
        check(row_launches(kernel.generated(), ScheduleKind::CudaTreeRow) ==
                  (mode == ScheduleMode::Baseline ? 0u : 1u),
              name + " row launches");
        equal_bits(run_cuda_poisoned(kernel, name), expected.values, name + " host_uniform bits");
      }
}

// Layer norm into a softmax cross-entropy: the backward pass reuses forward
// row reductions, which other stages then read from their buffers.
void training() {
  constexpr int rows = 6, features = 40, classes = 36;
  struct Model {
    TensorPtr gain, bias, w, loss;
  };
  // Adam divides each gradient by its own running magnitude, so a gradient
  // that is zero in exact arithmetic would turn the rounding noise of a
  // reordered sum into steps of the full learning rate. w varies along both
  // axes: equal columns would give every class the same logit, and with it
  // gain and bias gradients of exactly zero.
  auto model = [&] {
    std::vector<float> w_values(features * classes);
    for (size_t i = 0; i < w_values.size(); ++i)
      w_values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 64.0f;
    Model m;
    m.gain = tensor({features}, std::vector<float>(features, 1.0f));
    m.bias = tensor({features}, std::vector<float>(features, 0.0f));
    m.w = tensor({features, classes}, w_values);
    auto x = tensor({rows, features}, row_values(rows, features, false));
    auto labels = tensor({rows}, {0, 35, 7, 18, 1, 2});
    m.loss = nn::sparse_categorical_crossentropy(matmul(norm(x, m.gain, m.bias), m.w), labels);
    return m;
  };
  struct Run {
    std::vector<float> losses;
    std::vector<std::vector<float>> parameters;
    size_t stages = 0;
  };
  auto train = [&](ScheduleMode mode, bool resident) {
    auto m = model();
    nn::Adam optimizer({m.gain, m.bias, m.w}, 0.01f);
    CompileOptions options{Device::cuda()};
    options.graph.emplace();
    options.graph->schedule = mode;
    Run run;
    if (resident) {
      auto step = nn::compile_resident(optimizer, m.loss, options);
      for (int i = 0; i < 4; ++i) run.losses.push_back(step());
      step.download_state();
      run.stages = step.info().stages;
    } else {
      auto step = optimizer.compile(m.loss, options);
      for (int i = 0; i < 4; ++i) run.losses.push_back(step());
    }
    for (const auto &p : {m.gain, m.bias, m.w}) {
      const auto values = p->values();
      run.parameters.emplace_back(values.begin(), values.end());
    }
    return run;
  };
  for (bool resident : {false, true}) {
    const auto name = std::string(resident ? "resident" : "host") + " training";
    const auto baseline = train(ScheduleMode::Baseline, resident), selected = train(ScheduleMode::Default, resident);
    // An Adam step is lr * m / sqrt(v), a ratio of running means of the
    // gradient: when a gradient moves by a fraction r of its magnitude, the
    // step moves by at most about 2 r lr, and four steps by 0.08 r. 1e-5
    // admits r up to 1.25e-4, 26 times the 2 n u of a sum of 40 terms of one
    // sign, which leaves room for gradient terms that cancel.
    const float parameter_tolerance = 1e-5f;
    // A logit is 40 products y * w that keep their order. y moves by the
    // norm's bound (see rows(), 16 * 2 n u = 7.6e-5) and by 3.1 parameter
    // tolerances for |y| <= 2.1 under gain and bias; with |w| <= 0.17 and the
    // moved w that is 40 * (0.17 * 1.1e-4 + 2.2 * 1e-5) = 1.6e-3 a logit, and
    // twice that for the log-softmax the loss averages: 3.3e-3 on losses above
    // 2, so 1.7e-3 relative.
    const float loss_tolerance = 1.7e-3f;
    near(selected.losses, baseline.losses, loss_tolerance, name + " losses");
    check(std::all_of(baseline.losses.begin(), baseline.losses.end(), [](float l) { return l > 2.0f; }),
          name + " losses stay in the tolerance's range");
    for (size_t i = 0; i < baseline.parameters.size(); ++i)
      near(selected.parameters[i], baseline.parameters[i], parameter_tolerance,
           name + " parameter " + std::to_string(i));
    const auto repeat = train(ScheduleMode::Default, resident);
    equal_bits(repeat.losses, selected.losses, name + " losses repeat");
    for (size_t i = 0; i < selected.parameters.size(); ++i)
      equal_bits(repeat.parameters[i], selected.parameters[i], name + " parameter " + std::to_string(i) + " repeats");
    check(selected.losses.front() != selected.losses.back(), name + " parameters change the loss");
    if (resident)
      check(selected.stages < baseline.stages, name + " Default uses fewer stages");
  }
  // The same loss and gradients as one program: its Default plan runs row
  // groups, so the comparison above covers them.
  auto m = model();
  auto roots = gradients(m.loss, {m.gain, m.bias, m.w});
  roots.insert(roots.begin(), m.loss);
  const auto program = program_detail::plan_program(roots, cuda(ScheduleMode::Default, true));
  size_t row_stages = 0;
  for (const auto &stage : program.stages) row_stages += row_launches(stage.kernel, ScheduleKind::CudaTreeRow);
  check(row_stages >= 2, "training program has forward and backward row groups");
}
} // namespace

// A slice is no strided view: a tiled matmul reads it from a stage of its own
// and matches Baseline bit for bit. A reduction over a slice or pad of its
// rows runs without a row group.
void views() {
  const auto values = row_values(512, 600, false);
  auto wide = tensor({512, 600}, values);
  auto square = tensor({512, 512}, std::vector<float>(values.begin(), values.begin() + 512 * 512));
  for (const auto &operand : {slice(wide, 1, 88, 600), transpose(slice(wide, 1, 0, 512))}) {
    auto root = matmul(operand, square);
    auto tiled = CudaJitKernel::compile(root, cuda(ScheduleMode::Default, true));
    const auto &launches = tiled.generated().launches;
    // The copy is read in row-major order, by a tile of transformations, or
    // through a transposed view, by the handwritten tile.
    check(launches.size() == 2 && launches[0].schedule == StageSchedule{} &&
              (cuda_matmul_tile(launches[1].schedule) == 64 || block_local(launches[1].schedule)) &&
              launches[1].shared_bytes == 2 * 1024 * sizeof(float),
          "a sliced matmul operand is copied, then tiled");
    equal_bits(tiled.run(), CudaJitKernel::compile(root, cuda(ScheduleMode::Baseline, true)).run(),
               "tiled matmul of a slice matches Baseline");
  }
  auto x = tensor({7, 300}, row_values(7, 300, true));
  // Both add exp(x - max) > 0 over at most 304 terms, as trees; see rows().
  const float positive = reorder(304) + 16 * 0x1p-24f;
  for (const auto &[root, name] : {std::pair{nn::softmax(slice(x, 1, 1, 300, 2)), "softmax of a strided slice"},
                                   {nn::logsumexp(pad(x, {{0, 0}, {2, 2}}, -inf), -1, true),
                                    "logsumexp of a padded row"}}) {
    const auto out = compare_strict(root, name);
    near(out.selected, out.baseline, positive, std::string(name) + " Default");
  }
}

int main(int argc, char **argv) {
  try {
    bool required = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--require") required = true;
      else if (arg != "--hardware") throw std::runtime_error("unknown argument: " + arg);
    }
    const auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << available.reason << '\n';
      return required ? 1 : 77;
    }
    rows();
    broadcasts();
    attention();
    selections();
    random_rows();
    training();
    views();
    std::cout << "CUDA row groups: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA row group failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
