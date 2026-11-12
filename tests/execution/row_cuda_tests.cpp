// CUDA row groups on the GPU: Default runs each row group in one launch and
// matches Baseline bit for bit, including NaN, infinities and signed zeros,
// partial thread strides, rank-3 rows, broadcast terminals, values computed at
// broadcast shapes, causal attention and training. Fast
// reassociates row sums, so it matches host references within a tolerance and
// repeats bit for bit; its min/max and random draws stay exact.
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "support/check.hpp"
#include "support/cuda_poison.hpp"
#include "support/reference.hpp"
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

// Default against Baseline on the GPU, and Fast against reference (Baseline
// when empty) within a tolerance; returns Default's result.
std::vector<float> compare(const TensorPtr &root, size_t rows, const std::string &name,
                           const std::vector<float> &reference = {}) {
  std::vector<float> result;
  for (bool optimize : {false, true}) {
    const auto label = name + (optimize ? " optimized" : " unoptimized");
    const auto baseline = CudaJitKernel::compile(root, cuda(ScheduleMode::Baseline, optimize)).run();
    auto kernel = CudaJitKernel::compile(root, cuda(ScheduleMode::Default, optimize));
    check(row_launches(kernel.generated(), ScheduleKind::CudaRow) == rows, label + " row launches");
    result = run_cuda_poisoned(kernel, label);
    equal_bits(result, baseline, label + " Default matches Baseline");
    equal_bits(kernel.run(), result, label + " repeat");

    auto fast = CudaJitKernel::compile(root, cuda(ScheduleMode::Fast, optimize));
    check(row_launches(fast.generated(), ScheduleKind::CudaTreeRow) == rows, label + " Fast tree row launches");
    const auto first = run_cuda_poisoned(fast, label + " Fast");
    const auto &expected = reference.empty() ? baseline : reference;
    check(first.size() == expected.size(), label + " Fast size");
    for (size_t i = 0; i < first.size(); ++i)
      check(host_matches(first[i], expected[i], 1e-5f), label + " Fast tolerance " + std::to_string(i));
    equal_bits(fast.run(), first, label + " Fast repeat");
  }
  return result;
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
    for (bool specials : {false, true}) {
      const auto name = c + (specials ? " columns with specials" : " columns");
      const auto values = row_values(7, columns, specials);
      auto x = tensor({7, columns}, values);
      const auto norm_reference =
          host_norm(values, columns, gain_values, bias_values, [](size_t, int j) { return j; });
      equal_bits(compare(norm(x, gain, bias), 1, "norm " + name, norm_reference), norm_reference,
                 "norm " + name + " host reference");

      const HostTensor host{{7, columns}, values};
      const std::pair<std::string, std::function<std::pair<TensorPtr, HostTensor>()>> cases[] = {
        {"softmax", [&] { return std::pair{nn::softmax(x), host_softmax(host, 1, false)}; }},
        {"log_softmax", [&] { return std::pair{nn::log_softmax(x), host_softmax(host, 1, true)}; }},
        {"logsumexp", [&] { return std::pair{nn::logsumexp(x, -1, true), host_logsumexp(host, 1, true)}; }},
      };
      for (const auto &[label, build] : cases) {
        const auto [root, reference] = build();
        // Specials follow the Baseline comparison; finite rows also match an
        // independent double reference.
        const auto actual = compare(root, 1, label + " " + name,
                                    specials ? std::vector<float>{} : reference.values);
        if (!specials)
          for (size_t i = 0; i < actual.size(); ++i)
            check(host_matches(actual[i], reference.values[i], 1e-5f),
                  label + " " + name + " host reference " + std::to_string(i));
      }
      // Broadcast terminals: a per-row [7,1] scale and reshape(labels) [7,1]
      // against the class ids [columns].
      compare(nn::softmax(x * tensor({7, 1}, scale_values)), 1, "row scale " + name);
      auto labels = tensor({7}, {0, static_cast<float>(columns - 1), 5, 17, 1, 2, 3});
      compare(nn::sparse_categorical_crossentropy(x, labels), 1, "sparse ce " + name);

      // Rank 3, with a bias [3,1] broadcast across the columns.
      const auto cube_values = row_values(6, columns, specials);
      auto cube = tensor({2, 3, columns}, cube_values);
      std::vector<float> lead_bias{0.5f, -2.0f, 0.0f};
      const auto cube_reference = host_norm(cube_values, columns, gain_values, lead_bias,
                                            [](size_t r, int) { return r % 3; });
      equal_bits(compare(norm(cube, gain, tensor({3, 1}, lead_bias)), 1, "rank 3 norm " + name,
                         cube_reference),
                 cube_reference, "rank 3 norm " + name + " host reference");
      compare(nn::softmax(cube), 1, "rank 3 softmax " + name);
      // Three stacked norms and a softmax: eight dependent reductions, of
      // which the row group keeps the last four and the first four are stored.
      auto stacked = x;
      for (int layer = 0; layer < 3; ++layer)
        stacked = norm(stacked, gain, bias);
      compare(nn::softmax(stacked), 1, "stacked " + name);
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
  compare(weights * exp(in({5, 1}, 4)) + exp(in({}, 5)) + column, 1, "computed broadcasts");
}

// Causal attention computes its [L,S] mask in the row group of its [H,L,S]
// or [B,H,L,S] scores. The output and the input gradients match Baseline and
// the same module with an uploaded dense mask bit for bit.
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
                      [&](const StagePlan &s) { return is_row_kind(s.schedule.kind) && s.value->shape == scores; }),
          name + " weights are a row group");
    // The gradient plans hold no row group.
    for (size_t i = 0; i < roots.size(); ++i) {
      const auto label = name + (i ? " gradient " + std::to_string(i) : " output");
      check(generate(roots[i], cuda(ScheduleMode::Default, true)).launches.size() ==
                generate(references[i], cuda(ScheduleMode::Default, true)).launches.size(),
            label + " launches as many kernels as the dense mask");
      const auto reference = CudaJitKernel::compile(references[i], cuda(ScheduleMode::Baseline, true)).run();
      equal_bits(compare(roots[i], i ? 0 : 1, label), reference, label + " matches the dense mask");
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
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast}) {
        const auto name = "min/max " + std::to_string(columns) + " columns mode " +
                          std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : "");
        auto kernel = CudaJitKernel::compile(root, cuda(mode, optimize));
        const auto kind = mode == ScheduleMode::Fast ? ScheduleKind::CudaTreeRow : ScheduleKind::CudaRow;
        check(row_launches(kernel.generated(), kind) == (mode == ScheduleMode::Baseline ? 0u : 1u),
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
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast}) {
        const auto name = "random rows " + shape_to_str(root->shape) + " mode " +
                          std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : "");
        auto kernel = CudaJitKernel::compile(root, cuda(mode, optimize));
        const auto kind = mode == ScheduleMode::Fast ? ScheduleKind::CudaTreeRow : ScheduleKind::CudaRow;
        check(row_launches(kernel.generated(), kind) == (mode == ScheduleMode::Baseline ? 0u : 1u),
              name + " row launches");
        equal_bits(run_cuda_poisoned(kernel, name), expected.values, name + " host_uniform bits");
      }
}

// Layer norm into a softmax cross-entropy: the backward pass reuses forward
// row reductions, which other stages then read from their buffers.
void training() {
  constexpr int rows = 6, features = 40, classes = 36;
  struct Run {
    std::vector<float> losses;
    std::vector<std::vector<float>> parameters;
    size_t stages = 0;
  };
  auto train = [&](ScheduleMode mode, bool resident) {
    std::vector<float> w_values(features * classes);
    for (size_t i = 0; i < w_values.size(); ++i)
      w_values[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 64.0f;
    auto gain = tensor({features}, std::vector<float>(features, 1.0f));
    auto bias = tensor({features}, std::vector<float>(features, 0.0f));
    auto w = tensor({features, classes}, w_values);
    auto x = tensor({rows, features}, row_values(rows, features, false));
    auto labels = tensor({rows}, {0, 35, 7, 18, 1, 2});
    auto loss = nn::sparse_categorical_crossentropy(matmul(norm(x, gain, bias), w), labels);
    nn::Adam optimizer({gain, bias, w}, 0.01f);
    CompileOptions options{Device::cuda()};
    options.graph.emplace();
    options.graph->schedule = mode;
    Run run;
    if (resident) {
      auto step = nn::compile_resident(optimizer, loss, options);
      for (int i = 0; i < 4; ++i) run.losses.push_back(step());
      step.download_state();
      run.stages = step.info().stages;
    } else {
      auto step = optimizer.compile(loss, options);
      for (int i = 0; i < 4; ++i) run.losses.push_back(step());
    }
    for (const auto &p : {gain, bias, w}) {
      const auto values = p->values();
      run.parameters.emplace_back(values.begin(), values.end());
    }
    return run;
  };
  for (bool resident : {false, true}) {
    const auto name = std::string(resident ? "resident" : "host") + " training";
    const auto baseline = train(ScheduleMode::Baseline, resident), selected = train(ScheduleMode::Default, resident);
    equal_bits(selected.losses, baseline.losses, name + " losses");
    for (size_t i = 0; i < baseline.parameters.size(); ++i)
      equal_bits(selected.parameters[i], baseline.parameters[i], name + " parameter " + std::to_string(i));
    check(selected.losses.front() != selected.losses.back(), name + " parameters change the loss");
    if (resident)
      check(selected.stages < baseline.stages, name + " Default uses fewer stages");
  }
  // The same loss and gradients as one program: its Default plan runs row
  // groups, so the comparison above covers them.
  std::vector<float> w_values(features * classes, 0.125f);
  auto gain = tensor({features}, std::vector<float>(features, 1.0f));
  auto bias = tensor({features}, std::vector<float>(features, 0.0f));
  auto w = tensor({features, classes}, w_values);
  auto x = tensor({rows, features}, row_values(rows, features, false));
  auto loss = nn::sparse_categorical_crossentropy(matmul(norm(x, gain, bias), w), tensor({rows}, {0, 1, 2, 3, 4, 5}));
  auto roots = gradients(loss, {gain, bias, w});
  roots.insert(roots.begin(), loss);
  const auto program = program_detail::plan_program(roots, cuda(ScheduleMode::Default, true));
  size_t row_stages = 0;
  for (const auto &stage : program.stages) row_stages += row_launches(stage.kernel, ScheduleKind::CudaRow);
  check(row_stages >= 2, "training program has forward and backward row groups");
}
} // namespace

// A slice is no strided view: a tiled matmul reads it from a stage of its own,
// and a reduction over a slice or pad of its rows runs without a row group.
// Default matches Baseline bit for bit in both.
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
  compare(nn::softmax(slice(x, 1, 1, 300, 2)), 0, "softmax of a strided slice");
  compare(nn::logsumexp(pad(x, {{0, 0}, {2, 2}}, -inf), -1, true), 0, "logsumexp of a padded row");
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
