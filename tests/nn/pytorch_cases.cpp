#include "intellect.hpp"
#include "support/poison.hpp"
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
struct Input {
  std::vector<int> shape;
  std::vector<float> values;
  bool differentiable;
};
struct Case {
  std::string name;
  std::vector<Input> inputs;
  std::function<TensorPtr(const std::vector<TensorPtr> &)> build;
};

std::vector<float> inexact_values(size_t n, unsigned seed) {
  std::vector<float> v(n);
  for (float &x : v) {
    seed = seed * 1103515245u + 12345u;
    x = static_cast<float>(static_cast<int>(seed >> 16 & 0x7ffu) - 1024) / 1792.0f;
  }
  return v;
}
Input random(std::vector<int> shape, unsigned seed) {
  auto n = static_cast<size_t>(checked_numel(shape));
  return {std::move(shape), inexact_values(n, seed), true};
}
Input spread(std::vector<float> specials, size_t n, unsigned seed, float scale) {
  for (float v : inexact_values(n, seed))
    specials.push_back(v * scale * (1792.0f / 1024.0f));
  int count = static_cast<int>(specials.size());
  return {{count}, std::move(specials), true};
}
// PyTorch rejects ids outside the table, so these hold valid ids only; the
// shared numeric cases cover invalid ids against the host reference.
Input ids(std::vector<int> shape, std::vector<float> v) { return {std::move(shape), std::move(v), false}; }
Input edge_rows() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  return {{10, 3}, {-inf,  -inf,  -inf,
                   1,     inf,   2,
                   inf,   inf,   0,
                   1,     nan,   2,
                   -inf,  0,     1,
                   -0.0f, 0,     -0.0f,
                   1000,  1000,  -1000,
                   -inf,  inf,   0,
                   0.5f,  -1.25f, 3,
                   1000,  inf,   FLT_MAX}, true};
}

Input extreme_rows() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  return {{6, 4}, {1,    3,    3,    2,
                   nan,  1,    nan,  5,
                   1,    5,    nan,  7,
                   -inf, -inf, -inf, -inf,
                   inf,  -inf, inf,  2,
                   5,    4,    4,    5}, false};
}

Input scan_rows() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  return {{4, 4}, {1,    nan,  2,    3,
                   inf,  1,    -inf, 2,
                   0.1f, 0.2f, 0.3f, -0.6f,
                   -1,   1,    0,    0.5f}, true};
}

Input norm_rows() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  return {{7, 4}, {1e4f,   1e4f+1,  1e4f+2, 1e4f+3,
                   -3e18f, 1e18f,   2e18f,  -5e17f,
                   0,      0,       0,      2.5f,
                   1,      nan,     2,      3,
                   1,      inf,     2,      3,
                   -inf,   0,       1,      2,
                   -inf,   inf,     0,      1}, true};
}

std::vector<Input> powers() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<std::pair<float, float>> pairs = {
      {0.0f, 0.0f}, {0.0f, 2.0f},  {0.0f, 0.5f}, {0.0f, -1.0f},  {nan, 0.0f},   {1.0f, nan},
      {2.0f, nan},  {-2.0f, 3.0f}, {-2.0f, -2.0f}, {-2.0f, 0.5f}, {inf, 2.0f},   {inf, -1.0f},
      {-1.0f, inf}, {2.0f, -inf}};
  auto bases = inexact_values(24, 46), exponents = inexact_values(24, 47);
  for (size_t i = 0; i < bases.size(); i++)
    pairs.push_back({std::fabs(bases[i]) * 7 + 0.0625f, exponents[i] * 5});
  Input x{{static_cast<int>(pairs.size())}, {}, true}, y = x;
  for (auto [base, exponent] : pairs) {
    x.values.push_back(base);
    y.values.push_back(exponent);
  }
  return {x, y};
}

std::vector<Input> extremum_pairs() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<std::pair<float, float>> pairs = {
      {nan, 1.0f}, {1.0f, nan},   {nan, nan},    {nan, -inf},  {inf, nan},   {2.0f, 2.0f},
      {-0.0f, 0.0f}, {0.0f, -0.0f}, {inf, inf}, {-inf, -inf}, {-1.0f, 3.0f}, {3.0f, -1.0f}};
  auto lhs = inexact_values(16, 100), rhs = inexact_values(16, 101);
  for (size_t i = 0; i < lhs.size(); i++)
    pairs.push_back({lhs[i], rhs[i]});
  Input x{{static_cast<int>(pairs.size())}, {}, true}, y = x;
  for (auto [l, r] : pairs) {
    x.values.push_back(l);
    y.values.push_back(r);
  }
  return {x, y};
}

Input palette(std::vector<int> shape, unsigned seed) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float values[] = {-inf, -0.5f, -0.0f, 0.0f, 0.25f, 0.25f, 0.75f, 0.75f, 1.0f, -1.0f, inf, nan,
                          0.5f, -0.25f, 0.125f, 1.0f, -0.75f, 0.25f, 0.0f, -0.0f};
  auto n = static_cast<size_t>(checked_numel(shape));
  std::vector<float> v(n);
  for (float &x : v) {
    seed = seed * 1103515245u + 12345u;
    x = values[(seed >> 16) % 20];
  }
  return {std::move(shape), std::move(v), true};
}

Input constant_norm_rows() {
  return {{4, 4}, {0.1f,   0.1f,    0.1f,   0.1f,
                   3.3e7f, 3.3e7f,  3.3e7f, 3.3e7f,
                   -0.0f,  0,       -0.0f,  0,
                   1e-20f, -3e-20f, 2e-20f, 5e-21f}, true};
}

std::vector<Case> cases() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> large = {-inf, -FLT_MAX, -1e4f, -88.8f, -20.0f, -0.0f, 0.0f, 1e-8f,
                                    20.0f, 88.8f, 1e4f, FLT_MAX, inf, nan};
  const std::vector<float> gelu_large = {-inf, -1e4f, -88.8f, -20.0f, -5.15625f, -0.0f, 0.0f,
                                         1e-8f, 20.0f, 88.8f, 1e4f, inf, nan};
  const std::vector<float> at_bounds = {-inf, -1.0f, -0.5f, -0.0f, 0.0f, 1.0f, 2.0f, inf, nan};
  const std::vector<float> cube_safe = {-inf, -2.0f, -0.0f, 0.0f, 1e-8f, 3.0f, 1e4f, inf, nan};
  const std::vector<float> angles = {-inf, -1e4f, -20.0f, 0.0f, 1e-8f, 20.0f, 1e4f, inf, nan};
  return {
      {"gather", {random({6, 4}, 1), ids({9}, {0, 5, 2, 2, 1, 3, -0.0f, 4, 2})},
       [](const auto &t) { return gather(t[0], t[1]); }},
      {"gather_middle_axis", {random({2, 5, 3}, 2), ids({2, 3}, {4, 0, 0, 3, 1, 4})},
       [](const auto &t) { return gather(t[0], t[1], 1); }},
      // PyTorch's index_copy result is nondeterministic for repeated ids, so
      // the scatter cases name each row at most once.
      {"scatter", {random({6, 4}, 55), ids({4}, {5, 0, 3, 1}), random({4, 4}, 56)},
       [](const auto &t) { return scatter(t[0], t[1], t[2]); }},
      {"scatter_middle_axis",
       {random({2, 5, 3}, 57), ids({2, 2}, {4, 0, 2, 1}), random({2, 2, 2, 3}, 58)},
       [](const auto &t) { return scatter(t[0], t[1], t[2], 1); }},
      {"scatter_add",
       {random({6, 4}, 59), ids({9}, {0, 5, 2, 2, 1, 3, -0.0f, 4, 2}), random({9, 4}, 60)},
       [](const auto &t) { return scatter_add(t[0], t[1], t[2]); }},
      {"scatter_add_last_axis",
       {random({3, 5}, 61), ids({2, 3}, {4, 0, 4, 1, 1, 2}), random({3, 2, 3}, 62)},
       [](const auto &t) { return scatter_add(t[0], t[1], t[2], -1); }},
      {"argmax", {extreme_rows()}, [](const auto &t) { return argmax(t[0], 1); }},
      {"argmin", {extreme_rows()}, [](const auto &t) { return argmin(t[0], -1); }},
      {"argmax_axis0_keepdims", {Input{{5, 3}, inexact_values(15, 52), false}},
       [](const auto &t) { return argmax(t[0], 0, true); }},
      {"cumsum", {random({4, 7}, 53)}, [](const auto &t) { return cumsum(t[0], 1); }},
      {"cumsum_axis0", {random({6, 3}, 54)}, [](const auto &t) { return cumsum(t[0], 0); }},
      {"cumsum_edges", {scan_rows()}, [](const auto &t) { return cumsum(t[0], -1); }},
      {"softmax", {random({5, 7}, 3)}, [](const auto &t) { return nn::softmax(t[0]); }},
      {"softmax_middle_axis", {random({2, 3, 4}, 4)}, [](const auto &t) { return nn::softmax(t[0], 1); }},
      {"softmax_edges", {edge_rows()}, [](const auto &t) { return nn::softmax(t[0]); }},
      {"softmax_empty_axis", {random({2, 0}, 5)}, [](const auto &t) { return nn::softmax(t[0]); }},
      {"log_softmax", {random({5, 7}, 6)}, [](const auto &t) { return nn::log_softmax(t[0]); }},
      {"log_softmax_axis0", {random({4, 6}, 7)}, [](const auto &t) { return nn::log_softmax(t[0], 0); }},
      {"log_softmax_edges", {edge_rows()}, [](const auto &t) { return nn::log_softmax(t[0]); }},
      {"logsumexp", {random({5, 7}, 8)}, [](const auto &t) { return nn::logsumexp(t[0]); }},
      {"logsumexp_axis0_keepdims", {random({4, 6}, 9)},
       [](const auto &t) { return nn::logsumexp(t[0], 0, true); }},
      {"logsumexp_edges", {edge_rows()}, [](const auto &t) { return nn::logsumexp(t[0]); }},
      {"logsumexp_empty_axis", {random({2, 0}, 10)}, [](const auto &t) { return nn::logsumexp(t[0]); }},
      {"abs", {spread(at_bounds, 24, 11, 4.0f)}, [](const auto &t) { return abs(t[0]); }},
      {"clamp", {spread(at_bounds, 24, 12, 2.0f)}, [](const auto &t) { return clamp(t[0], -0.5f, 1.0f); }},
      {"clamp_zero_bound", {spread(at_bounds, 24, 13, 2.0f)},
       [](const auto &t) { return clamp(t[0], 0.0f, 1.0f); }},
      {"relu_infinite_gradient", {spread(at_bounds, 24, 63, 2.0f)},
       [](const auto &t) { return sqrt(relu(t[0])); }},
      {"clamp_infinite_gradient", {spread(at_bounds, 24, 64, 2.0f)},
       [](const auto &t) { return sqrt(tensor(1.0f) - clamp(t[0], 0.0f, 1.0f)); }},
      {"maximum", extremum_pairs(), [](const auto &t) { return maximum(t[0], t[1]); }},
      {"minimum", extremum_pairs(), [](const auto &t) { return minimum(t[0], t[1]); }},
      {"maximum_broadcast", {palette({4, 5}, 102), Input{{}, {0.25f}, true}},
       [](const auto &t) { return maximum(t[0], t[1]); }},
      {"tanh", {spread(large, 40, 14, 6.0f)}, [](const auto &t) { return tanh(t[0]); }},
      {"erf", {spread(large, 40, 18, 4.0f)}, [](const auto &t) { return erf(t[0]); }},
      {"pow", powers(), [](const auto &t) { return pow(t[0], t[1]); }},
      {"pow_scalar", {spread(cube_safe, 24, 48, 3.0f)}, [](const auto &t) { return pow(t[0], 3.0f); }},
      {"pow_zero_exponent", {spread(large, 16, 49, 3.0f)}, [](const auto &t) { return pow(t[0], 0.0f); }},
      {"sin", {spread(angles, 40, 50, 8.0f)}, [](const auto &t) { return sin(t[0]); }},
      {"cos", {spread(angles, 40, 51, 8.0f)}, [](const auto &t) { return cos(t[0]); }},
      {"sigmoid", {spread(large, 40, 15, 12.0f)}, [](const auto &t) { return nn::sigmoid(t[0]); }},
      {"silu", {spread(large, 40, 16, 12.0f)}, [](const auto &t) { return nn::silu(t[0]); }},
      {"gelu_tanh", {spread(gelu_large, 40, 17, 6.0f)}, [](const auto &t) { return nn::gelu_tanh(t[0]); }},
      {"gelu", {spread(large, 40, 19, 6.0f)}, [](const auto &t) { return nn::gelu(t[0]); }},
      {"leaky_relu", {spread(large, 24, 20, 4.0f)}, [](const auto &t) { return nn::leaky_relu(t[0]); }},
      {"leaky_relu_zero_slope", {spread(large, 24, 21, 4.0f)},
       [](const auto &t) { return nn::leaky_relu(t[0], 0.0f); }},
      {"layer_norm", {random({3, 8}, 18), random({8}, 19), random({8}, 20)},
       [](const auto &t) { return nn::layer_norm(t[0], {8}, t[1], t[2]); }},
      {"layer_norm_two_axes_eps", {random({2, 3, 4}, 21), random({3, 4}, 22), random({3, 4}, 23)},
       [](const auto &t) { return nn::layer_norm(t[0], {3, 4}, t[1], t[2], 1e-3f); }},
      {"layer_norm_edges", {norm_rows(), random({4}, 24), random({4}, 25)},
       [](const auto &t) { return nn::layer_norm(t[0], {4}, t[1], t[2]); }},
      {"layer_norm_constant_edges", {constant_norm_rows(), random({4}, 43), random({4}, 44)},
       [](const auto &t) { return nn::layer_norm(t[0], {4}, t[1], t[2]); }},
      {"layer_norm_constant_rows", {{{3, 7}, {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f,
                                        1.0f / 3, 1.0f / 3, 1.0f / 3, 1.0f / 3, 1.0f / 3, 1.0f / 3, 1.0f / 3,
                                        1e4f + 0.3f, 1e4f + 0.3f, 1e4f + 0.3f, 1e4f + 0.3f, 1e4f + 0.3f,
                                        1e4f + 0.3f, 1e4f + 0.3f}, true}, random({7}, 41), random({7}, 42)},
       [](const auto &t) { return nn::layer_norm(t[0], {7}, t[1], t[2]); }},
      {"layer_norm_single", {spread(at_bounds, 7, 26, 4.0f), random({1}, 27), random({1}, 28)},
       [](const auto &t) { return nn::layer_norm(reshape(t[0], {16, 1}), {1}, t[1], t[2]); }},
      {"layer_norm_plain", {random({4, 5}, 29)}, [](const auto &t) { return nn::layer_norm(t[0], {5}); }},
      {"layer_norm_empty_batch", {random({0, 4}, 30), random({4}, 31), random({4}, 32)},
       [](const auto &t) { return nn::layer_norm(t[0], {4}, t[1], t[2]); }},
      {"rms_norm", {random({3, 8}, 33), random({8}, 34)},
       [](const auto &t) { return nn::rms_norm(t[0], {8}, t[1]); }},
      {"rms_norm_two_axes_eps", {random({2, 3, 4}, 35), random({3, 4}, 36)},
       [](const auto &t) { return nn::rms_norm(t[0], {3, 4}, t[1], 1e-3f); }},
      {"rms_norm_edges", {norm_rows(), random({4}, 37)},
       [](const auto &t) { return nn::rms_norm(t[0], {4}, t[1]); }},
      {"rms_norm_constant_edges", {constant_norm_rows(), random({4}, 45)},
       [](const auto &t) { return nn::rms_norm(t[0], {4}, t[1]); }},
      {"rms_norm_single", {spread(at_bounds, 7, 38, 4.0f), random({1}, 39)},
       [](const auto &t) { return nn::rms_norm(reshape(t[0], {16, 1}), {1}, t[1]); }},
      {"rms_norm_plain", {random({4, 5}, 40)}, [](const auto &t) { return nn::rms_norm(t[0], {5}); }},
      {"dropout_p1", {spread(large, 24, 18, 4.0f)}, [](const auto &t) { return nn::dropout(t[0], 1.0f); }},
      {"dropout_p0", {spread(large, 24, 19, 4.0f)}, [](const auto &t) { return nn::dropout(t[0], 0.0f); }},
      {"dropout_eval", {spread(large, 24, 20, 4.0f)},
       [](const auto &t) { return nn::dropout(t[0], 0.5f, false); }},
      {"slice", {random({5, 6}, 46)}, [](const auto &t) { return slice(t[0], 1, 1, 6, 2); }},
      {"slice_negative", {random({7, 3}, 47)}, [](const auto &t) { return slice(t[0], 0, -6, -1, 3); }},
      {"pad", {random({2, 3}, 48)}, [](const auto &t) { return pad(t[0], {{1, 0}, {2, 1}}, 1.5f); }},
      {"concat", {random({2, 3}, 49), random({2, 2}, 50)},
       [](const auto &t) { return concat({t[0], t[1]}, 1); }},
      {"stack", {random({3}, 51), random({3}, 52)}, [](const auto &t) { return stack({t[0], t[1]}, 1); }},
      {"split", {random({3, 7}, 53)},
       [](const auto &t) {
         auto parts = split(t[0], 3, 1);
         return concat({parts[2], parts[1], parts[0]}, 1);
       }},
      {"conv2d", {random({2, 3, 5, 6}, 54), random({4, 3, 3, 3}, 55), random({4}, 56)},
       [](const auto &t) { return nn::conv2d(t[0], t[1], t[2], 1, 1); }},
      {"conv2d_stride_dilation_groups", {random({2, 4, 7, 8}, 57), random({6, 2, 3, 2}, 58)},
       [](const auto &t) { return nn::conv2d(t[0], t[1], nullptr, {2, 3}, {1, 2}, {2, 1}, 2); }},
      {"conv2d_depthwise", {random({1, 3, 6, 5}, 59), random({3, 1, 3, 3}, 60), random({3}, 61)},
       [](const auto &t) { return nn::conv2d(t[0], t[1], t[2], 2, 1, 1, 3); }},
      {"max_pool2d", {random({2, 3, 6, 7}, 62)}, [](const auto &t) { return nn::max_pool2d(t[0], 3, 2, 1); }},
      {"max_pool2d_ceil_dilation", {random({1, 2, 6, 8}, 63)},
       [](const auto &t) { return nn::max_pool2d(t[0], {3, 2}, {2, 1}, 1, {1, 2}, true); }},
      {"max_pool2d_ties", {palette({2, 2, 5, 6}, 64)},
       [](const auto &t) { return nn::max_pool2d(t[0], 2, 1); }},
      {"avg_pool2d", {random({2, 3, 6, 7}, 65)}, [](const auto &t) { return nn::avg_pool2d(t[0], 2); }},
      {"avg_pool2d_ceil_exclude_pad", {random({1, 2, 6, 7}, 66)},
       [](const auto &t) { return nn::avg_pool2d(t[0], 3, 2, 1, true, false); }},
      {"avg_pool2d_ceil_include_pad", {random({1, 2, 6, 7}, 67)},
       [](const auto &t) { return nn::avg_pool2d(t[0], {3, 2}, 2, {1, 0}, true); }},
      {"mse_loss", {random({4, 6}, 68), random({4, 6}, 69)},
       [](const auto &t) { return nn::mse_loss(t[0], t[1]); }},
      {"mse_loss_sum", {random({4, 6}, 70), random({4, 6}, 71)},
       [](const auto &t) { return nn::mse_loss(t[0], t[1], nn::Reduction::Sum); }},
      {"mse_loss_none", {random({4, 6}, 72), random({4, 6}, 73)},
       [](const auto &t) { return nn::mse_loss(t[0], t[1], nn::Reduction::None); }},
      {"mse_loss_empty", {random({0, 3}, 74), random({0, 3}, 75)},
       [](const auto &t) { return nn::mse_loss(t[0], t[1]); }},
      {"l1_loss", {spread({0.25f, -0.5f}, 22, 76, 2.0f), spread({0.25f, -0.5f}, 22, 77, 2.0f)},
       [](const auto &t) { return nn::l1_loss(t[0], t[1]); }},
      {"l1_loss_none", {random({4, 6}, 78), random({4, 6}, 79)},
       [](const auto &t) { return nn::l1_loss(t[0], t[1], nn::Reduction::None); }},
      {"huber_loss", {spread({}, 24, 80, 3.0f), spread({}, 24, 81, 1.0f)},
       [](const auto &t) { return nn::huber_loss(t[0], t[1]); }},
      {"huber_loss_delta", {spread({0.5f, -0.5f, 0.0f}, 21, 82, 2.0f), Input{{24}, std::vector<float>(24), true}},
       [](const auto &t) { return nn::huber_loss(t[0], t[1], nn::Reduction::Sum, 0.5f); }},
      {"binary_cross_entropy_with_logits",
       {spread({0.0f, 8.0f, -8.0f, 15.0f, -15.0f}, 19, 83, 6.0f), spread({0.0f, 1.0f, 1.0f, 0.0f, 1.0f}, 19, 84, 1.0f)},
       [](const auto &t) { return nn::binary_cross_entropy_with_logits(t[0], t[1]); }},
      {"binary_cross_entropy_with_logits_none", {random({3, 5}, 85), random({3, 5}, 86)},
       [](const auto &t) { return nn::binary_cross_entropy_with_logits(t[0], t[1], nn::Reduction::None); }},
      {"cross_entropy", {random({5, 4}, 87), random({5, 4}, 88)},
       [](const auto &t) { return nn::cross_entropy(t[0], nn::softmax(t[1])); }},
      {"cross_entropy_label_smoothing", {random({5, 4}, 89), random({5, 4}, 90)},
       [](const auto &t) { return nn::cross_entropy(t[0], t[1], nn::Reduction::Sum, 0.2f); }},
      {"cross_entropy_none", {random({5, 4}, 91), random({5, 4}, 92)},
       [](const auto &t) { return nn::cross_entropy(t[0], t[1], nn::Reduction::None, 0.1f); }},
      {"nll_loss", {random({5, 4}, 93), ids({5}, {3, 0, 2, 1, 0})},
       [](const auto &t) { return nn::nll_loss(t[0], t[1]); }},
      {"nll_loss_ignore_index", {random({5, 4}, 94), ids({5}, {3, 1, 2, 1, 0})},
       [](const auto &t) { return nn::nll_loss(t[0], t[1], nn::Reduction::Mean, 1); }},
      {"nll_loss_none_ignore_index", {random({5, 4}, 95), ids({5}, {3, -100, 2, 1, -100})},
       [](const auto &t) { return nn::nll_loss(t[0], t[1], nn::Reduction::None, -100); }},
      {"sparse_categorical_crossentropy", {random({5, 4}, 96), ids({5}, {3, 0, 2, 1, 0})},
       [](const auto &t) { return nn::sparse_categorical_crossentropy(t[0], t[1]); }},
      {"sparse_categorical_crossentropy_sum", {random({5, 4}, 97), ids({5}, {3, 0, 2, 1, 0})},
       [](const auto &t) { return nn::sparse_categorical_crossentropy(t[0], t[1], nn::Reduction::Sum); }},
      {"sparse_categorical_crossentropy_ignore_index", {random({5, 4}, 98), ids({5}, {3, -100, 2, 1, 0})},
       [](const auto &t) {
         return nn::sparse_categorical_crossentropy(t[0], t[1], nn::Reduction::Mean, -100);
       }},
      {"sparse_categorical_crossentropy_none", {random({5, 4}, 99), ids({5}, {3, 0, 2, 1, 0})},
       [](const auto &t) { return nn::sparse_categorical_crossentropy(t[0], t[1], nn::Reduction::None); }},
  };
}

// NaN and Infinity are not JSON, but Python's json module reads them.
void print(const std::vector<float> &v) {
  std::printf("[");
  for (size_t i = 0; i < v.size(); i++) {
    std::printf("%s", i ? ", " : "");
    if (std::isnan(v[i]))
      std::printf("NaN");
    else if (std::isinf(v[i]))
      std::printf("%sInfinity", v[i] < 0 ? "-" : "");
    else
      std::printf("%.*g", std::numeric_limits<double>::max_digits10, static_cast<double>(v[i]));
  }
  std::printf("]");
}
void print(const std::vector<int> &v) {
  std::printf("[");
  for (size_t i = 0; i < v.size(); i++)
    std::printf("%s%d", i ? ", " : "", v[i]);
  std::printf("]");
}
}

unsigned name_seed(const std::string &name) {
  std::uint32_t hash = 2166136261u;
  for (unsigned char ch : name)
    hash = (hash ^ ch) * 16777619u;
  return hash;
}

int main(int argc, char **argv) try {
  CompileOptions options{Device::cpu()};
  options.native.work_root = std::filesystem::temp_directory_path() / "intellect-pytorch-cases";
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (i + 1 < argc && a == "--work-root")
      options.native.work_root = argv[++i];
    else if (i + 1 < argc && a == "--cc")
      options.native.compiler = argv[++i];
    else {
      std::fprintf(stderr, "usage: intellect_pytorch_cases [--work-root DIR] [--cc CC]\n");
      return 2;
    }
  }
  std::filesystem::create_directories(options.native.work_root);
  auto run = [&](const TensorPtr &e) { return Kernel::compile(e, options).run(); };
  auto all = cases();
  std::printf("{\"cases\": [");
  for (size_t c = 0; c < all.size(); c++) {
    const auto &k = all[c];
    std::vector<TensorPtr> inputs, wanted;
    for (const auto &input : k.inputs) {
      inputs.push_back(tensor(input.shape, input.values));
      if (input.differentiable)
        wanted.push_back(inputs.back());
    }
    auto out = k.build(inputs);
    auto upstream = inexact_values(static_cast<size_t>(out->numel()), name_seed(k.name));
    auto grads = gradients(sum(out * tensor(out->shape, upstream)), wanted);
    std::vector<TensorPtr> tangents;
    for (const auto &w : wanted)
      tangents.push_back(tensor(w->shape, inexact_values(static_cast<size_t>(w->numel()),
                                                         name_seed(k.name) + 1 + tangents.size())));
    std::printf("%s\n{\"name\": \"%s\", \"inputs\": [", c ? "," : "", k.name.c_str());
    for (size_t i = 0; i < k.inputs.size(); i++) {
      std::printf("%s{\"shape\": ", i ? ", " : "");
      print(k.inputs[i].shape);
      std::printf(", \"differentiable\": %s, \"values\": ", k.inputs[i].differentiable ? "true" : "false");
      print(k.inputs[i].values);
      std::printf("}");
    }
    std::printf("],\n \"forward\": ");
    print(run(out));
    std::printf(",\n \"upstream\": ");
    print(upstream);
    std::printf(",\n \"gradients\": [");
    for (size_t g = 0; g < grads.size(); g++) {
      std::printf("%s", g ? ", " : "");
      print(run(grads[g]));
    }
    std::printf("],\n \"tangents\": [");
    for (size_t g = 0; g < tangents.size(); g++) {
      std::printf("%s", g ? ", " : "");
      auto v = tangents[g]->values();
      print(std::vector<float>(v.begin(), v.end()));
    }
    std::printf("],\n \"jvp\": ");
    print(run_poisoned(Kernel::compile(jvp(out, wanted, tangents), options), k.name + " jvp"));
    std::printf("}");
  }
  std::printf("]}\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "intellect_pytorch_cases: %s\n", e.what());
  return 1;
}
