#include "numeric_cases.hpp"
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cstdio>
#include <limits>
#include <numbers>
static float bits_to_float(uint32_t bits) { return std::bit_cast<float>(bits); }
struct ElementwiseCase {
  std::string name;
  std::vector<int> shape;
  std::vector<std::vector<float>> inputs;
  std::function<TensorPtr(const Tensors &)> build;
  std::function<float(const float *)> ref;
};

static NumericCase elementwise_case(ElementwiseCase c) {
  NumericCase out{c.name, {}, c.build, nullptr};
  for (auto &values : c.inputs)
    out.inputs.push_back({c.shape, values});
  out.ref = [shape = c.shape, ref = c.ref](const Hosts &in) {
    HostTensor r{shape, std::vector<float>(host_count(shape))};
    std::vector<float> x(in.size());
    for (size_t i = 0; i < r.values.size(); i++) {
      for (size_t j = 0; j < in.size(); j++)
        x[j] = in[j].values[i];
      r.values[i] = ref(x.data());
    }
    return r;
  };
  return out;
}

static std::vector<float> ramp(size_t n, float start, float step) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; i++)
    v[i] = start + step * static_cast<float>(i % 17) +
           0.125f * static_cast<float>(i % 5);
  return v;
}

static void broadcast_cases(std::vector<NumericCase> &cases);
static void reduction_cases(std::vector<NumericCase> &cases);
static void matmul_cases(std::vector<NumericCase> &cases);
static void composed_cases(std::vector<NumericCase> &cases);
static void movement_cases(std::vector<NumericCase> &cases);
static void random_cases(std::vector<NumericCase> &cases);
static void gather_cases(std::vector<NumericCase> &cases);
static void scatter_cases(std::vector<NumericCase> &cases);
static void view_cases(std::vector<NumericCase> &cases);
static void math_library_cases(std::vector<NumericCase> &cases);
static void softmax_cases(std::vector<NumericCase> &cases);
static void activation_cases(std::vector<NumericCase> &cases);
static void power_and_trig_cases(std::vector<NumericCase> &cases);
static void argmax_cumsum_cases(std::vector<NumericCase> &cases);
static void window_cases(std::vector<NumericCase> &cases);
static void uniform_cases(std::vector<NumericCase> &cases);

std::vector<NumericCase> numeric_cases() {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<NumericCase> cases;
  auto add = [&](ElementwiseCase c) {
    cases.push_back(elementwise_case(std::move(c)));
  };

  add({"neuron", {3},
       {{1.5f, 2.0f, 3.5f}, {0.5f, 0.1f, -0.5f}, {0.1f, 0.1f, 0.1f}},
       [](const Tensors &t) { return t[0] * t[1] + t[2]; },
       [](const float *x) { return x[0] * x[1] + x[2]; }});

  std::vector<float> a6 = {1.5f, -2.25f, 3.0f, 0.1f, -7.0f, 1e-3f};
  std::vector<float> b6 = {0.5f, 4.0f, -3.0f, 0.2f, 2.5f, 3e3f};
  add({"add_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] + t[1]; },
       [](const float *x) { return x[0] + x[1]; }});
  add({"sub_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] - t[1]; },
       [](const float *x) { return x[0] - x[1]; }});
  add({"mul_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] * t[1]; },
       [](const float *x) { return x[0] * x[1]; }});
  add({"div_2x3", {2, 3}, {a6, b6},
       [](const Tensors &t) { return t[0] / t[1]; },
       [](const float *x) { return x[0] / x[1]; }});
  add({"mixed_2x3x4", {2, 3, 4},
       {ramp(24, -3.0f, 0.5f), ramp(24, 1.0f, 0.25f), ramp(24, 2.0f, -0.75f),
        ramp(24, 0.5f, 0.375f)},
       [](const Tensors &t) { return (t[0] - t[1]) * t[2] / t[3] + t[0]; },
       [](const float *x) { return (x[0] - x[1]) * x[2] / x[3] + x[0]; }});
  add({"rank4_2x1x3x2", {2, 1, 3, 2},
       {ramp(12, -1.0f, 0.3f), ramp(12, 2.0f, -0.2f), ramp(12, 0.0f, 1.1f)},
       [](const Tensors &t) { return t[0] * t[1] - t[2]; },
       [](const float *x) { return x[0] * x[1] - x[2]; }});
  add({"large_1000", {1000},
       {ramp(1000, -4.0f, 0.5f), ramp(1000, 0.25f, 0.125f),
        ramp(1000, 3.0f, -0.0625f)},
       [](const Tensors &t) { return t[0] * t[1] + t[2]; },
       [](const float *x) { return x[0] * x[1] + x[2]; }});

  std::vector<float> s5 = {1.0f, -2.0f, 0.3f, 8.0f, -0.0f};
  add({"scalar_lhs_add", {5}, {s5},
       [](const Tensors &t) { return tensor(2.5f) + t[0]; },
       [](const float *x) { return 2.5f + x[0]; }});
  add({"scalar_rhs_add", {5}, {s5},
       [](const Tensors &t) { return t[0] + tensor(2.5f); },
       [](const float *x) { return x[0] + 2.5f; }});
  add({"scalar_lhs_sub", {5}, {s5},
       [](const Tensors &t) { return tensor(10.0f) - t[0]; },
       [](const float *x) { return 10.0f - x[0]; }});
  add({"scalar_rhs_sub", {5}, {s5},
       [](const Tensors &t) { return t[0] - tensor(0.75f); },
       [](const float *x) { return x[0] - 0.75f; }});
  add({"scalar_lhs_mul", {5}, {s5},
       [](const Tensors &t) { return tensor(3.0f) * t[0]; },
       [](const float *x) { return 3.0f * x[0]; }});
  add({"scalar_rhs_div", {5}, {s5},
       [](const Tensors &t) { return t[0] / tensor(4.0f); },
       [](const float *x) { return x[0] / 4.0f; }});
  add({"scalar_lhs_div", {5}, {s5},
       [](const Tensors &t) { return tensor(3.0f) / t[0]; },
       [](const float *x) { return 3.0f / x[0]; }});
  add({"reciprocal", {3}, {{2.0f, 4.0f, 8.0f}},
       [](const Tensors &t) { return tensor(1.0f) / t[0]; },
       [](const float *x) { return 1.0f / x[0]; }});
  add({"scalar_both_sides", {5}, {s5},
       [](const Tensors &t) {
         return tensor(3.0f) * t[0] * tensor(0.5f) - tensor(1.0f);
       },
       [](const float *x) { return 3.0f * x[0] * 0.5f - 1.0f; }});
  add({"const_expr_broadcast", {5}, {s5},
       [](const Tensors &t) { return (tensor(2.0f) * tensor(0.1f)) + t[0]; },
       [](const float *x) {
         volatile float two = 2.0f;
         return (two * 0.1f) + x[0];
       }});

  add({"scalar_add", {}, {},
       [](const Tensors &) { return tensor(2.0f) + tensor(3.0f); },
       [](const float *) { return 5.0f; }});
  add({"scalar_expr", {}, {},
       [](const Tensors &) {
         return (tensor(1.5f) * tensor(-2.0f)) / tensor(3.0f) - tensor(0.25f);
       },
       [](const float *) {
         volatile float a = 1.5f;
         return (a * -2.0f) / 3.0f - 0.25f;
       }});
  add({"scalar_inexact", {}, {},
       [](const Tensors &) { return tensor(0.1f) + tensor(0.2f); },
       [](const float *) {
         volatile float a = 0.1f;
         return a + 0.2f;
       }});
  add({"one_element", {1}, {{4.0f}, {-2.5f}},
       [](const Tensors &t) { return t[0] * t[1]; },
       [](const float *x) { return x[0] * x[1]; }});
  add({"rank0_arrays", {}, {{5.0f}, {-0.5f}},
       [](const Tensors &t) { return t[0] / t[1]; },
       [](const float *x) { return x[0] / x[1]; }});

  add({"empty_1d", {0}, {{}, {}},
       [](const Tensors &t) { return t[0] + t[1]; },
       [](const float *x) { return x[0] + x[1]; }});
  add({"empty_3d", {2, 0, 3}, {{}},
       [](const Tensors &t) { return t[0] * tensor(2.0f); },
       [](const float *x) { return x[0] * 2.0f; }});

  const std::vector<uint32_t> constant_bits = {
      0x3f800001, 0x3dd9cb81, 0x5d68bcf0, 0x4b800000, 0x4b189680, 0x3dcccccd,
      0x00000001, 0x007fffff, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
      0x80000000, 0x00000000, 0xbf800000, 0x4f000000, 0xcf000000, 0x5f800000};
  for (uint32_t bits : constant_bits) {
    char name[32];
    std::snprintf(name, sizeof name, "const_%08x", static_cast<unsigned>(bits));
    float c = bits_to_float(bits);
    add({name, {}, {},
         [c](const Tensors &) { return tensor(c); },
         [c](const float *) { return c; }});
  }
  for (uint32_t bits : {0x3f800001u, 0x3dd9cb81u, 0x7f800000u, 0x7fc00000u,
                        0x80000000u, 0x00000001u}) {
    char name[32];
    std::snprintf(name, sizeof name, "loop_const_%08x",
                  static_cast<unsigned>(bits));
    float c = bits_to_float(bits);
    add({name, {4}, {{1.0f, -1.0f, 0.0f, -0.0f}},
         [c](const Tensors &t) { return t[0] * tensor(c); },
         [c](const float *x) { return x[0] * c; }});
  }

  add({"one_div_zero", {}, {},
       [](const Tensors &) { return tensor(1.0f) / tensor(0.0f); },
       [inf](const float *) { return inf; }});
  add({"neg_one_div_zero", {}, {},
       [](const Tensors &) { return tensor(-1.0f) / tensor(0.0f); },
       [inf](const float *) { return -inf; }});
  add({"one_div_neg_zero", {}, {},
       [](const Tensors &) { return tensor(1.0f) / tensor(-0.0f); },
       [inf](const float *) { return -inf; }});
  add({"zero_div_zero", {}, {},
       [](const Tensors &) { return tensor(0.0f) / tensor(0.0f); },
       [nan](const float *) { return nan; }});
  add({"array_div_zero", {6}, {{1.0f, -1.0f, 0.0f, -0.0f, inf, nan}},
       [](const Tensors &t) { return t[0] / tensor(0.0f); },
       [](const float *x) {
         volatile float zero = 0.0f;
         return x[0] / zero;
       }});
  add({"div_special", {6},
       {{1.0f, -1.0f, 0.0f, inf, 1.0f, 3.0f},
        {0.0f, -0.0f, 0.0f, inf, inf, 7.0f}},
       [](const Tensors &t) { return t[0] / t[1]; },
       [](const float *x) { return x[0] / x[1]; }});
  add({"where_specials", {8},
       {{1.0f, 0.0f, -0.0f, -2.0f, nan, inf, 1.0f, 0.0f},
        {-0.0f, inf, nan, inf, 3.0f, -inf, nan, 1.0f},
        {nan, -0.0f, 0.0f, nan, -inf, nan, 7.0f, nan}},
       [](const Tensors &t) { return where(t[0], t[1], t[2]); },
       [](const float *x) { return x[0] != 0.0f ? x[1] : x[2]; }});
  cases.push_back({"where_broadcast",
                   {{{2, 1, 1}, {1.0f, 0.0f}},
                    {{1, 3, 1}, {-0.0f, 4.0f, -5.0f}},
                    {{4}, {6.0f, 7.0f, 8.0f, 9.0f}}},
                   [](const Tensors &t) { return where(t[0], t[1], t[2]); },
                   [](const Hosts &) {
                     return HostTensor{{2, 3, 4},
                                       {-0.0f, -0.0f, -0.0f, -0.0f,
                                        4.0f, 4.0f, 4.0f, 4.0f,
                                        -5.0f, -5.0f, -5.0f, -5.0f,
                                        6.0f, 7.0f, 8.0f, 9.0f,
                                        6.0f, 7.0f, 8.0f, 9.0f,
                                        6.0f, 7.0f, 8.0f, 9.0f}};
                   }});
  cases.push_back({"where_empty",
                   {{{0, 1}, {}}, {{1, 3}, {1.0f, 2.0f, 3.0f}}, {{}, {4.0f}}},
                   [](const Tensors &t) { return where(t[0], t[1], t[2]); },
                   [](const Hosts &) { return HostTensor{{0, 3}, {}}; }});

  add({"shape_kept_after_folding", {2}, {{1.0f, 2.0f}},
       [](const Tensors &t) { return t[0] * tensor(0.0f) + tensor(0.0f); },
       [](const float *) { return 0.0f; }});

  std::vector<float> p4 = {1.0f, -2.0f, 0.5f, 3.0f};
  std::vector<float> q4 = {2.0f, 0.25f, -1.5f, 4.0f};
  add({"shared_square", {4}, {p4, q4},
       [](const Tensors &t) {
         auto s = t[0] + t[1];
         return s * s;
       },
       [](const float *x) {
         float s = x[0] + x[1];
         return s * s;
       }});
  add({"duplicate_square", {4}, {p4, q4},
       [](const Tensors &t) { return (t[0] + t[1]) * (t[0] + t[1]); },
       [](const float *x) { return (x[0] + x[1]) * (x[0] + x[1]); }});
  add({"shared_deep", {4}, {p4, q4},
       [](const Tensors &t) {
         auto s = t[0] * t[1];
         auto u = s + s;
         return u * s - s;
       },
       [](const float *x) {
         float s = x[0] * x[1];
         float u = s + s;
         return u * s - s;
       }});

  for (int n : {4, 5, 6, 7, 9, 12}) {
    std::vector<std::vector<float>> inputs;
    for (int k = 0; k < n; k++)
      inputs.push_back(ramp(3, 1.0f + static_cast<float>(k), 0.5f));
    auto chain_op = [](int k) { return k % 4; };
    add({"inputs_" + std::to_string(n), {3}, inputs,
         [n, chain_op](const Tensors &t) {
           auto acc = t[0];
           for (int k = 1; k < n; k++) {
             switch (chain_op(k)) {
             case 0: acc = acc + t[k]; break;
             case 1: acc = acc * t[k]; break;
             case 2: acc = acc - t[k]; break;
             default: acc = acc / t[k]; break;
             }
           }
           return acc;
         },
         [n, chain_op](const float *x) {
           float acc = x[0];
           for (int k = 1; k < n; k++) {
             switch (chain_op(k)) {
             case 0: acc = acc + x[k]; break;
             case 1: acc = acc * x[k]; break;
             case 2: acc = acc - x[k]; break;
             default: acc = acc / x[k]; break;
             }
           }
           return acc;
         }});
  }

  add({"pressure_chain", {2}, {{1.0f, 1.0f}, {2.0f, 2.0f}},
       [](const Tensors &t) {
         auto common = t[0] + t[1];
         auto expr = common;
         for (int i = 0; i < 20; i++)
           expr = expr + t[0];
         return expr + common;
       },
       [](const float *x) {
         float common = x[0] + x[1];
         float expr = common;
         for (int i = 0; i < 20; i++)
           expr = expr + x[0];
         return expr + common;
       }});
  add({"pressure_live20", {3}, {{1.0f, -0.5f, 2.0f}, {0.25f, 3.0f, -1.0f}},
       [](const Tensors &t) {
         Tensors v{t[0] + t[1]};
         for (int i = 1; i < 20; i++)
           v.push_back(v.back() * tensor(0.5f + static_cast<float>(i)) + t[0]);
         TensorPtr sum = v[19];
         for (int i = 18; i >= 0; i--)
           sum = v[i] + sum;
         return sum;
       },
       [](const float *x) {
         float v[20];
         v[0] = x[0] + x[1];
         for (int i = 1; i < 20; i++)
           v[i] = v[i - 1] * (0.5f + static_cast<float>(i)) + x[0];
         float sum = v[19];
         for (int i = 18; i >= 0; i--)
           sum = v[i] + sum;
         return sum;
       }});
  add({"pressure_constants", {2}, {{1.5f, -2.0f}},
       [](const Tensors &t) {
         TensorPtr sum = tensor(24.0f);
         for (int i = 23; i >= 0; i--)
           sum = tensor(static_cast<float>(i) + 0.25f) + sum;
         return sum * t[0];
       },
       [](const float *x) {
         volatile float start = 24.0f;
         float sum = start;
         for (int i = 23; i >= 0; i--)
           sum = (static_cast<float>(i) + 0.25f) + sum;
         return sum * x[0];
       }});

  for (int n : {255, 256, 257})
    add({"launch_count_" + std::to_string(n), {n}, {ramp(n, -2.0f, 0.125f)},
         [](const Tensors &t) { return t[0] * tensor(0.5f) + tensor(1.0f); },
         [](const float *x) { return x[0] * 0.5f + 1.0f; }});
  add({"no_fma_cancellation", {1},
       {{bits_to_float(0x3f800001)}, {bits_to_float(0x3f7ffffe)}, {-1.0f}},
       [](const Tensors &t) { return t[0] * t[1] + t[2]; },
       [](const float *x) { volatile float p = x[0] * x[1]; return p + x[2]; }});
  broadcast_cases(cases);
  reduction_cases(cases);
  matmul_cases(cases);
  composed_cases(cases);
  movement_cases(cases);
  random_cases(cases);
  gather_cases(cases);
  scatter_cases(cases);
  view_cases(cases);
  math_library_cases(cases);
  softmax_cases(cases);
  activation_cases(cases);
  power_and_trig_cases(cases);
  argmax_cumsum_cases(cases);
  window_cases(cases);
  uniform_cases(cases);
  return cases;
}

static HostTensor ramp_tensor(std::vector<int> shape, float start, float step) {
  size_t n = host_count(shape);
  return {std::move(shape), ramp(n, start, step)};
}

static TensorPtr apply_binary(char op, const TensorPtr &a, const TensorPtr &b) {
  switch (op) {
  case '+': return a + b;
  case '-': return a - b;
  case '*': return a * b;
  default: return a / b;
  }
}

static std::string kind_name(ReduceKind kind) {
  switch (kind) {
  case ReduceKind::Sum: return "sum";
  case ReduceKind::Mean: return "mean";
  case ReduceKind::Min: return "min";
  case ReduceKind::Max: return "max";
  }
  return "?";
}

static const ReduceKind all_kinds[] = {ReduceKind::Sum, ReduceKind::Mean,
                                       ReduceKind::Min, ReduceKind::Max};

static void broadcast_cases(std::vector<NumericCase> &cases) {
  auto binary = [&](const std::string &name, char op, std::vector<int> a,
                    std::vector<int> b) {
    cases.push_back({"bcast_" + name,
                     {ramp_tensor(a, -1.5f, 0.75f), ramp_tensor(b, 2.0f, -0.375f)},
                     [op](const Tensors &t) { return apply_binary(op, t[0], t[1]); },
                     [op](const Hosts &h) { return host_binary(op, h[0], h[1]); }});
  };
  binary("rank0_lhs", '+', {}, {3});
  binary("rank0_rhs", '*', {2, 3}, {});
  binary("row", '+', {2, 3}, {3});
  binary("col_row", '*', {2, 1}, {1, 3});
  binary("singleton_lhs", '/', {1}, {4});
  binary("singleton_rhs", '-', {4}, {1});
  binary("multi_axes", '-', {2, 1, 4}, {3, 1});
  binary("rank4", '+', {2, 1, 3, 1}, {1, 4, 1, 2});
  binary("lower_rank_middle", '/', {3, 1}, {2, 3, 4});
  binary("zero_rows", '+', {0, 3}, {1, 3});
  binary("zero_with_one", '*', {2, 0}, {2, 1});
  binary("zero_with_rank0", '-', {0}, {});

  cases.push_back({"bcast_with_constant",
                   {ramp_tensor({2, 1}, 1.0f, 0.5f), ramp_tensor({3}, -1.0f, 0.25f)},
                   [](const Tensors &t) { return (t[0] + tensor(1.0f)) * t[1]; },
                   [](const Hosts &h) {
                     return host_binary('*', host_binary('+', h[0], host_scalar(1.0f)),
                                        h[1]);
                   }});
  cases.push_back({"bcast_chain",
                   {ramp_tensor({2, 1, 3}, 0.5f, 0.5f), ramp_tensor({4, 1}, -2.0f, 1.0f),
                    ramp_tensor({3}, 3.0f, -0.5f)},
                   [](const Tensors &t) { return t[0] * t[1] - t[2] / t[1]; },
                   [](const Hosts &h) {
                     return host_binary('-', host_binary('*', h[0], h[1]),
                                        host_binary('/', h[2], h[1]));
                   }});
  cases.push_back({"bcast_self_transposed", {ramp_tensor({3, 1}, 1.0f, 1.0f),
                                                {{1, 3}, {1.0f, 1.0f, 1.0f}}},
                   [](const Tensors &t) {
                     auto row = t[0] * t[1];
                     return t[0] - row;
                   },
                   [](const Hosts &h) {
                     return host_binary('-', h[0], host_binary('*', h[0], h[1]));
                   }});
}

static void reduction_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(7);
  using Axes = std::optional<std::vector<int>>;
  for (ReduceKind kind : all_kinds) {
    std::string k = kind_name(kind);
    bool extremum = kind == ReduceKind::Min || kind == ReduceKind::Max;
    auto add = [&](const std::string &name, std::vector<int> shape, Axes axes,
                   bool keepdims, std::vector<int> normalized) {
      cases.push_back({"reduce_" + k + "_" + name, {host_random(rng, shape)},
                       [=](const Tensors &t) { return reduce(t[0], kind, axes, keepdims); },
                       [=](const Hosts &h) {
                         return host_reduce(h[0], kind, normalized, keepdims);
                       }});
    };
    add("all", {2, 3, 4}, std::nullopt, false, {0, 1, 2});
    add("all_keepdims", {2, 3, 4}, std::nullopt, true, {0, 1, 2});
    add("last_negative", {2, 3, 4}, std::vector<int>{-1}, false, {2});
    add("first", {2, 3, 4}, std::vector<int>{0}, false, {0});
    add("outer_unsorted_keepdims", {2, 3, 4}, std::vector<int>{2, 0}, true, {0, 2});
    add("negative_pair", {2, 3, 4}, std::vector<int>{-3, -2}, false, {0, 1});
    add("middle_rank4", {2, 3, 2, 2}, std::vector<int>{1, 2}, false, {1, 2});
    add("empty_axes_identity", {2, 3}, std::vector<int>{}, false, {});
    add("empty_axes_keepdims", {2, 3}, std::vector<int>{}, true, {});
    add("rank0", {}, std::nullopt, false, {});
    add("rank0_keepdims", {}, std::nullopt, true, {});
    cases.push_back({"reduce_" + k + "_negative_zero_identity", {{{}, {-0.0f}}},
                     [kind](const Tensors &t) { return reduce(t[0], kind, std::nullopt); },
                     [](const Hosts &h) { return h[0]; }});
    add("one_element", {1}, std::nullopt, false, {0});
    add("long_rows", {3, 50}, std::vector<int>{1}, false, {1});
    add("empty_output", {0, 3}, std::vector<int>{1}, false, {1});
    if (!extremum) {
      add("empty_domain", {0, 3}, std::vector<int>{0}, false, {0});
      add("empty_domain_all", {2, 0}, std::nullopt, true, {0, 1});
    }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    HostTensor specials{{7, 3},
                        {nan, 1.0f, 2.0f, 1.0f, nan, 2.0f, 1.0f, 2.0f, nan,
                         0.0f, -0.0f, -0.0f, -0.0f, 0.0f, 0.0f, inf, -inf, 3.0f,
                         -0.0f, -0.0f, -0.0f}};
    HostTensor zeros_and_infs{{2, 3}, {0.0f, -0.0f, -0.0f, inf, -inf, 3.0f}};
    cases.push_back({"reduce_" + k + "_specials", {specials},
                     [kind](const Tensors &t) { return reduce(t[0], kind, std::vector<int>{1}); },
                     [kind](const Hosts &h) { return host_reduce(h[0], kind, {1}, false); }});
    cases.push_back({"reduce_" + k + "_signed_zero_columns", {zeros_and_infs},
                     [kind](const Tensors &t) { return reduce(t[0], kind, std::vector<int>{0}); },
                     [kind](const Hosts &h) { return host_reduce(h[0], kind, {0}, false); }});
  }

  auto x = host_random(rng, {2, 3});
  cases.push_back({"reduce_sugar_free", {x},
                   [](const Tensors &t) {
                     return sum(t[0]) + mean(t[0], {1}) * (min)(t[0], {-1}) -
                            (max)(t[0], {1}, false) + (max)(t[0]) / (min)(t[0]);
                   },
                   [](const Hosts &h) {
                     auto r = [&](ReduceKind k, std::vector<int> axes) {
                       return host_reduce(h[0], k, axes, false);
                     };
                     using K = ReduceKind;
                     return host_binary(
                         '+',
                         host_binary('-',
                                     host_binary('+', r(K::Sum, {0, 1}),
                                                 host_binary('*', r(K::Mean, {1}),
                                                             r(K::Min, {1}))),
                                     r(K::Max, {1})),
                         host_binary('/', r(K::Max, {0, 1}), r(K::Min, {0, 1})));
                   }});
  cases.push_back({"reduce_sugar_keepdims", {x},
                   [](const Tensors &t) {
                     return sum(t[0], {0}, true) + mean(t[0]) - (min)(t[0], {1}, true) *
                                                                    (max)(t[0]) +
                            reduce(t[0], ReduceKind::Mean, std::nullopt, true);
                   },
                   [](const Hosts &h) {
                     using K = ReduceKind;
                     auto r = [&](K k, std::vector<int> axes, bool keep) {
                       return host_reduce(h[0], k, axes, keep);
                     };
                     auto left = host_binary('+', r(K::Sum, {0}, true), r(K::Mean, {0, 1}, false));
                     auto right = host_binary('*', r(K::Min, {1}, true), r(K::Max, {0, 1}, false));
                     return host_binary('+', host_binary('-', left, right),
                                        r(K::Mean, {0, 1}, true));
                   }});
  cases.push_back({"reduce_epilogue_rereads_terms_input",
                   {ramp_tensor({1, 3}, 1.5f, -0.75f), ramp_tensor({1, 3}, 0.25f, 0.5f),
                    ramp_tensor({2, 3}, -1.0f, 0.375f)},
                   [](const Tensors &t) {
                     auto shared = t[0] * t[1];
                     return (sum(shared - t[2], {0}, true) + shared) - t[0];
                   },
                   [](const Hosts &h) {
                     auto shared = host_binary('*', h[0], h[1]);
                     auto total = host_reduce(host_binary('-', shared, h[2]), ReduceKind::Sum, {0}, true);
                     return host_binary('-', host_binary('+', total, shared), h[0]);
                   }});
}

static void matmul_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(11);
  auto mm = [&](const std::string &name, std::vector<int> a, std::vector<int> b) {
    cases.push_back({"matmul_" + name, {host_random(rng, a), host_random(rng, b)},
                     [](const Tensors &t) { return matmul(t[0], t[1]); },
                     [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
  };
  mm("vec_vec", {3}, {3});
  mm("vec_mat", {3}, {3, 2});
  mm("mat_vec", {2, 3}, {3});
  mm("mat_mat", {2, 3}, {3, 4});
  mm("outer_k1", {3, 1}, {1, 4});
  mm("one_by_one", {1, 1}, {1, 1});
  mm("batch_lhs", {2, 2, 3}, {3, 2});
  mm("batch_rhs", {2, 3}, {2, 3, 2});
  mm("batch_both", {2, 2, 3}, {2, 3, 2});
  mm("batch_broadcast", {2, 1, 2, 3}, {3, 3, 2});
  mm("batch_broadcast_ones", {1, 2, 2, 3}, {3, 1, 3, 2});
  mm("vec_batch", {3}, {2, 3, 4});
  mm("batch_vec", {2, 4, 3}, {3});
  mm("long_k", {2, 40}, {40, 3});
  mm("k0", {2, 0}, {0, 3});
  mm("k0_vec_vec", {0}, {0});
  mm("k0_batch", {2, 1, 0}, {0, 2});
  mm("m0", {0, 3}, {3, 2});
  mm("n0", {2, 3}, {3, 0});
  mm("batch0", {0, 2, 3}, {3, 2});

  HostTensor a{{1, 3}, {1.0f / 3.0f, 1.0f / 7.0f, 1.0f / 11.0f}};
  HostTensor b{{3, 1}, {3.0f, 7.0f, -11.0f}};
  cases.push_back({"matmul_no_fma", {a, b},
                   [](const Tensors &t) { return matmul(t[0], t[1]); },
                   [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  HostTensor sa{{2, 2}, {-0.0f, -0.0f, inf, 1.0f}};
  HostTensor sb{{2, 2}, {0.0f, nan, 0.0f, 1.0f}};
  cases.push_back({"matmul_specials", {sa, sb},
                   [](const Tensors &t) { return matmul(t[0], t[1]); },
                   [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
}

static void composed_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(13);
  auto r = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  using K = ReduceKind;
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref) {
    cases.push_back({"composed_" + name, std::move(inputs), std::move(build), std::move(ref)});
  };

  add("linear_bias_sum", {r({3, 4}), r({4, 2}), r({2})},
      [](const Tensors &t) { return sum(matmul(t[0], t[1]) + t[2], {-1}); },
      [](const Hosts &h) {
        return host_reduce(host_binary('+', host_matmul(h[0], h[1]), h[2]), K::Sum, {1}, false);
      });
  add("center_rows", {r({2, 5})},
      [](const Tensors &t) { return t[0] - mean(t[0], {-1}, true); },
      [](const Hosts &h) {
        return host_binary('-', h[0], host_reduce(h[0], K::Mean, {1}, true));
      });
  add("shared_matmul", {r({3, 4}), r({4, 2})},
      [](const Tensors &t) {
        auto h = matmul(t[0], t[1]);
        return sum(h, {1}) + (max)(h, {1});
      },
      [](const Hosts &h) {
        auto m = host_matmul(h[0], h[1]);
        return host_binary('+', host_reduce(m, K::Sum, {1}, false),
                           host_reduce(m, K::Max, {1}, false));
      });
  add("shared_elementwise", {r({2, 3}), r({2, 3})},
      [](const Tensors &t) {
        auto s = t[0] * t[1] + t[0];
        return s - sum(s, {0}) * (min)(s);
      },
      [](const Hosts &h) {
        auto s = host_binary('+', host_binary('*', h[0], h[1]), h[0]);
        return host_binary('-', s,
                           host_binary('*', host_reduce(s, K::Sum, {0}, false),
                                       host_reduce_all(s, K::Min)));
      });
  add("nested_reduce", {r({2, 3, 4})},
      [](const Tensors &t) { return sum((max)(t[0], {2}), {0}); },
      [](const Hosts &h) {
        return host_reduce(host_reduce(h[0], K::Max, {2}, false), K::Sum, {0}, false);
      });
  add("matmul_chain", {r({2, 3}), r({3, 4}), r({4, 2})},
      [](const Tensors &t) { return matmul(matmul(t[0], t[1]), t[2]); },
      [](const Hosts &h) { return host_matmul(host_matmul(h[0], h[1]), h[2]); });
  add("reduce_feeds_matmul", {r({3, 4}), r({4, 2})},
      [](const Tensors &t) { return matmul(mean(t[0], {0}), t[1]); },
      [](const Hosts &h) { return host_matmul(host_reduce(h[0], K::Mean, {0}, false), h[1]); });
  add("expression_operands", {r({2, 3}), r({2, 3}), r({3, 2})},
      [](const Tensors &t) { return matmul(t[0] + t[1], t[2] * tensor(0.5f)); },
      [](const Hosts &h) {
        return host_matmul(host_binary('+', h[0], h[1]),
                           host_binary('*', h[2], host_scalar(0.5f)));
      });
  add("same_input_both_sides", {r({3, 3})},
      [](const Tensors &t) { return matmul(t[0], t[0]) - t[0]; },
      [](const Hosts &h) { return host_binary('-', host_matmul(h[0], h[0]), h[0]); });
  add("square_of_sum", {r({3, 4})},
      [](const Tensors &t) {
        auto s = sum(t[0], {1});
        return s * s;
      },
      [](const Hosts &h) {
        auto s = host_reduce(h[0], K::Sum, {1}, false);
        return host_binary('*', s, s);
      });
  add("square_under_permute", {r({3, 4}), r({3, 4})},
      [](const Tensors &t) {
        auto d = t[0] - t[1];
        return transpose(d * d);
      },
      [](const Hosts &h) {
        auto d = host_binary('-', h[0], h[1]);
        return host_permute(host_binary('*', d, d), {1, 0});
      });
  add("intern_axes", {r({2, 2})},
      [](const Tensors &t) { return sum(t[0], {0}) - sum(t[0], {1}); },
      [](const Hosts &h) {
        return host_binary('-', host_reduce(h[0], K::Sum, {0}, false),
                           host_reduce(h[0], K::Sum, {1}, false));
      });
  add("intern_kinds", {r({2, 3})},
      [](const Tensors &t) {
        return sum(t[0], {1}) + (max)(t[0], {1}) - (min)(t[0], {1}) * mean(t[0], {1});
      },
      [](const Hosts &h) {
        auto red = [&](K k) { return host_reduce(h[0], k, {1}, false); };
        return host_binary('-', host_binary('+', red(K::Sum), red(K::Max)),
                           host_binary('*', red(K::Min), red(K::Mean)));
      });
  add("intern_keepdims", {r({2, 3})},
      [](const Tensors &t) { return sum(t[0], {1}, true) + sum(t[0], {1}); },
      [](const Hosts &h) {
        return host_binary('+', host_reduce(h[0], K::Sum, {1}, true),
                           host_reduce(h[0], K::Sum, {1}, false));
      });
  add("normalize_rows", {r({3, 4})},
      [](const Tensors &t) { return (t[0] - (max)(t[0], {1}, true)) / sum(t[0], {1}, true); },
      [](const Hosts &h) {
        return host_binary('/', host_binary('-', h[0], host_reduce(h[0], K::Max, {1}, true)),
                           host_reduce(h[0], K::Sum, {1}, true));
      });
  add("reduce_of_broadcast", {r({2, 1}), r({3})},
      [](const Tensors &t) { return sum(t[0] * t[1], {0}); },
      [](const Hosts &h) { return host_reduce(host_binary('*', h[0], h[1]), K::Sum, {0}, false); });
  add("scalar_results", {r({4}), r({2, 2})},
      [](const Tensors &t) { return mean(t[0]) * tensor(2.0f) + sum(t[1]) - (min)(t[0]); },
      [](const Hosts &h) {
        return host_binary('-',
                           host_binary('+', host_binary('*', host_reduce_all(h[0], K::Mean),
                                                        host_scalar(2.0f)),
                                       host_reduce_all(h[1], K::Sum)),
                           host_reduce_all(h[0], K::Min));
      });
  add("batched_attention_like", {r({2, 3, 4}), r({2, 4, 3}), r({3})},
      [](const Tensors &t) {
        auto scores = matmul(t[0], t[1]) - t[2];
        return matmul(scores / sum(scores, {-1}, true), t[0]);
      },
      [](const Hosts &h) {
        auto scores = host_binary('-', host_matmul(h[0], h[1]), h[2]);
        return host_matmul(host_binary('/', scores, host_reduce(scores, K::Sum, {2}, true)),
                           h[0]);
      });
  add("empty_stage_feeds_output", {r({0, 3}), r({3})},
      [](const Tensors &t) { return sum(t[0], {0}) + t[1]; },
      [](const Hosts &h) {
        return host_binary('+', host_reduce(h[0], K::Sum, {0}, false), h[1]);
      });
  auto rows_of = [](const HostTensor &row, int count) {
    HostTensor rows{{count, row.shape[0]}, {}};
    for (int i = 0; i < count; i++)
      rows.values.insert(rows.values.end(), row.values.begin(), row.values.end());
    return rows;
  };
  add("expand_read_by_two_reductions", {r({32})},
      [](const Tensors &t) {
        auto square = t[0] * t[0];
        auto rows = expand(square, {3, 32});
        return (min)(rows - (min)(rows + square, {0}), {1});
      },
      [=](const Hosts &h) {
        auto square = host_binary('*', h[0], h[0]);
        auto rows = rows_of(square, 3);
        auto low = host_reduce(host_binary('+', rows, square), K::Min, {0}, false);
        return host_reduce(host_binary('-', rows, low), K::Min, {1}, false);
      });
  add("expanded_row_scale_read_by_two_sums", {r({4, 8})},
      [](const Tensors &t) {
        auto scale = expand(sqrt(mean(t[0] * t[0], {1}, true) + tensor(1e-5f)), {4, 8});
        return sum(t[0] / scale, {0}) + sum(t[0] * scale, {1}, true);
      },
      [](const Hosts &h) {
        auto scale = host_binary('+', host_reduce(host_binary('*', h[0], h[0]), K::Mean, {1}, true),
                                 host_scalar(1e-5f));
        for (auto &v : scale.values)
          v = std::sqrt(v);
        return host_binary('+', host_reduce(host_binary('/', h[0], scale), K::Sum, {0}, false),
                           host_reduce(host_binary('*', h[0], scale), K::Sum, {1}, true));
      });
  add("expand_under_pad_and_matmul", {r({32}), r({32, 34})},
      [](const Tensors &t) {
        auto square = t[0] * t[0];
        auto rows = expand(square, {3, 32});
        return matmul(rows - square, t[1]) + (min)(pad(rows, {{0, 0}, {1, 1}}), {0});
      },
      [=](const Hosts &h) {
        auto square = host_binary('*', h[0], h[0]);
        auto rows = rows_of(square, 3);
        return host_binary('+', host_matmul(host_binary('-', rows, square), h[1]),
                           host_reduce(host_pad(rows, {{0, 0}, {1, 1}}, 0.0f), K::Min, {0}, false));
      });
  HostTensor square_sum_rows{{4, 8}, {}};
  for (float total : {1.0f, 4.0f, 16.0f, 64.0f})
    for (float share : {0.5f, 1.5f, 1.0f, 1.0f, 2.0f, 0.5f, 1.0f, 0.5f})
      square_sum_rows.values.push_back(total / 8 * share);
  add("expanded_norm_grad", {square_sum_rows},
      [](const Tensors &t) {
        auto norm = expand(sqrt(sum(t[0], {1}, true)), {4, 8});
        return gradients(sum(t[0] / norm), {t[0]})[0];
      },
      [](const Hosts &h) {
        auto grad = host_reduce(h[0], K::Sum, {1}, true);
        for (auto &v : grad.values)
          v = 0.5f / std::sqrt(v);
        return host_binary('*', grad, HostTensor{{4, 8}, std::vector<float>(32, 1.0f)});
      });
}

static void movement_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(17);
  auto r = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  using K = ReduceKind;
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref) {
    cases.push_back({"movement_" + name, std::move(inputs), std::move(build), std::move(ref)});
  };
  auto reshaped = [](HostTensor t, std::vector<int> shape) {
    t.shape = std::move(shape);
    return t;
  };

  add("reshape_broadcast", {r({4}), r({3}), r({4})},
      [](const Tensors &t) { return reshape(t[0] + t[2], {4, 1}) * t[1]; },
      [=](const Hosts &h) {
        return host_binary('*', reshaped(host_binary('+', h[0], h[2]), {4, 1}), h[1]);
      });
  add("transpose_expression", {r({2, 3}), r({3}), r({3, 2})},
      [](const Tensors &t) { return transpose(t[0] - t[1]) + t[2]; },
      [](const Hosts &h) {
        return host_binary('+', host_permute(host_binary('-', h[0], h[1]), {1, 0}), h[2]);
      });
  add("permute_rank3", {r({2, 4, 3}), r({3, 2, 1})},
      [](const Tensors &t) { return permute(t[0] * tensor(2.0f), {2, 0, 1}) - t[1]; },
      [](const Hosts &h) {
        return host_binary('-', host_permute(host_binary('*', h[0], host_scalar(2.0f)), {2, 0, 1}),
                           h[1]);
      });
  add("reshape_of_transpose", {r({2, 3}), r({2})},
      [](const Tensors &t) {
        return reshape(transpose(t[0] * t[0]), {2, 3}) - reshape(t[1], {2, 1});
      },
      [=](const Hosts &h) {
        return host_binary('-', reshaped(host_permute(host_binary('*', h[0], h[0]), {1, 0}), {2, 3}),
                           reshaped(h[1], {2, 1}));
      });
  add("reduce_reshape", {r({4, 6})},
      [](const Tensors &t) { return sum(reshape(t[0] * t[0], {6, 4}), {1}); },
      [=](const Hosts &h) {
        return host_reduce(reshaped(host_binary('*', h[0], h[0]), {6, 4}), K::Sum, {1}, false);
      });
  add("reduce_transpose", {r({4, 6})},
      [](const Tensors &t) { return (max)(transpose(t[0] + t[0]), {1}); },
      [](const Hosts &h) {
        return host_reduce(host_permute(host_binary('+', h[0], h[0]), {1, 0}), K::Max, {1}, false);
      });
  add("reshape_matmul_result", {r({2, 3}), r({3, 4}), r({8})},
      [](const Tensors &t) { return reshape(matmul(t[0], t[1]), {8}) + t[2]; },
      [=](const Hosts &h) {
        return host_binary('+', reshaped(host_matmul(h[0], h[1]), {8}), h[2]);
      });
  add("transpose_matmul_operand", {r({3, 2}), r({3, 2}), r({3, 4})},
      [](const Tensors &t) { return matmul(transpose(t[0] + t[1]), t[2]); },
      [](const Hosts &h) {
        return host_matmul(host_permute(host_binary('+', h[0], h[1]), {1, 0}), h[2]);
      });
  add("shared_transpose", {r({2, 3})},
      [](const Tensors &t) {
        auto s = transpose(t[0] * t[0]);
        return sum(s, {1}, true) + s;
      },
      [](const Hosts &h) {
        auto s = host_permute(host_binary('*', h[0], h[0]), {1, 0});
        return host_binary('+', host_reduce(s, K::Sum, {1}, true), s);
      });
  add("output_reshape", {r({2, 3}), r({2, 3})},
      [](const Tensors &t) { return reshape(t[0] * t[1], {6}); },
      [=](const Hosts &h) { return reshaped(host_binary('*', h[0], h[1]), {6}); });
  add("output_transpose", {r({2, 3}), r({2, 3})},
      [](const Tensors &t) { return transpose(t[0] - t[1]); },
      [](const Hosts &h) { return host_permute(host_binary('-', h[0], h[1]), {1, 0}); });
  add("empty_reshape", {r({0, 3})},
      [](const Tensors &t) { return reshape(t[0] * t[0], {3, 0}); },
      [=](const Hosts &h) { return reshaped(host_binary('*', h[0], h[0]), {3, 0}); });
  add("split_heads", {r({3, 3, 10})},
      [](const Tensors &t) {
        return permute(reshape(t[0], {3, 3, 2, 5}), {0, 2, 1, 3}) * tensor(0.5f);
      },
      [=](const Hosts &h) {
        return host_binary('*', host_permute(reshaped(h[0], {3, 3, 2, 5}), {0, 2, 1, 3}),
                           host_scalar(0.5f));
      });
  add("merge_heads_bias", {r({3, 2, 3, 5}), r({10})},
      [](const Tensors &t) { return reshape(permute(t[0], {0, 2, 1, 3}), {3, 3, 10}) + t[1]; },
      [=](const Hosts &h) {
        return host_binary('+', reshaped(host_permute(h[0], {0, 2, 1, 3}), {3, 3, 10}), h[1]);
      });
  add("round_trip", {r({3, 3, 10})},
      [](const Tensors &t) {
        auto heads = permute(reshape(t[0], {3, 3, 2, 5}), {0, 2, 1, 3});
        return reshape(permute(heads, {0, 2, 1, 3}), {3, 3, 10}) * t[0];
      },
      [](const Hosts &h) { return host_binary('*', h[0], h[0]); });
  add("regrouped_transpose", {r({6, 4})},
      [](const Tensors &t) { return transpose(reshape(transpose(t[0]), {6, 4})) + tensor(1.0f); },
      [=](const Hosts &h) {
        return host_binary('+', host_permute(reshaped(host_permute(h[0], {1, 0}), {6, 4}), {1, 0}),
                           host_scalar(1.0f));
      });
  add("slice_of_transpose", {r({5, 6})},
      [](const Tensors &t) { return slice(transpose(t[0]), 1, 1, 5) * tensor(2.0f); },
      [](const Hosts &h) {
        return host_binary('*', host_slice(host_permute(h[0], {1, 0}), 1, 1, 5, 1),
                           host_scalar(2.0f));
      });
}

static void random_cases(std::vector<NumericCase> &cases) {
  HostRandom rng(20261017);
  auto dims = [&](int rank, int lo, int hi) {
    std::vector<int> s(static_cast<size_t>(rank));
    for (int &d : s)
      d = lo + rng.below(hi - lo + 1);
    return s;
  };
  auto broadcastable = [&](const std::vector<int> &target) {
    size_t drop = static_cast<size_t>(rng.below(static_cast<int>(target.size()) + 1));
    std::vector<int> s(target.begin() + static_cast<long>(drop), target.end());
    for (int &d : s)
      if (rng.below(3) == 0)
        d = 1;
    return s;
  };
  const char ops[] = {'+', '-', '*', '/'};
  for (int i = 0; i < 32; i++) {
    std::string name = "random_" + std::to_string(i);
    switch (i % 4) {
    case 0: {
      auto out = dims(rng.below(4), 1, 3);
      auto a = broadcastable(out), b = broadcastable(out);
      char op = ops[rng.below(4)];
      cases.push_back({name + "_broadcast", {host_random(rng, a), host_random(rng, b)},
                       [op](const Tensors &t) { return apply_binary(op, t[0], t[1]); },
                       [op](const Hosts &h) { return host_binary(op, h[0], h[1]); }});
      break;
    }
    case 1: {
      int rank = 1 + rng.below(3);
      auto shape = dims(rank, 1, 4);
      std::vector<int> axes, normalized;
      for (int axis = 0; axis < rank; axis++)
        if (rng.below(2)) {
          normalized.push_back(axis);
          axes.push_back(rng.below(2) ? axis - rank : axis);
        }
      if (rng.below(2))
        std::reverse(axes.begin(), axes.end());
      bool keepdims = rng.below(2) == 0;
      ReduceKind kind = all_kinds[rng.below(4)];
      cases.push_back({name + "_reduce_" + kind_name(kind), {host_random(rng, shape)},
                       [=](const Tensors &t) { return reduce(t[0], kind, axes, keepdims); },
                       [=](const Hosts &h) {
                         return host_reduce(h[0], kind, normalized, keepdims);
                       }});
      break;
    }
    case 2: {
      auto batch = dims(rng.below(3), 1, 3);
      int m = 1 + rng.below(3), k = rng.below(4), n = 1 + rng.below(3);
      std::vector<int> a = broadcastable(batch), b = broadcastable(batch);
      if (rng.below(4) == 0) {
        a = {k};
      } else {
        a.push_back(m);
        a.push_back(k);
      }
      if (rng.below(4) == 0) {
        b = {k};
      } else {
        b.push_back(k);
        b.push_back(n);
      }
      cases.push_back({name + "_matmul", {host_random(rng, a), host_random(rng, b)},
                       [](const Tensors &t) { return matmul(t[0], t[1]); },
                       [](const Hosts &h) { return host_matmul(h[0], h[1]); }});
      break;
    }
    default: {
      int m = 1 + rng.below(3), k = 1 + rng.below(3), n = 1 + rng.below(3);
      ReduceKind kind = all_kinds[rng.below(4)];
      int axis = rng.below(2) ? -1 : 0;
      int normalized = axis < 0 ? 1 : 0;
      char op = ops[rng.below(3)];
      cases.push_back({name + "_composed_" + kind_name(kind),
                       {host_random(rng, {m, k}), host_random(rng, {k, n}),
                        host_random(rng, {n})},
                       [=](const Tensors &t) {
                         return reduce(apply_binary(op, matmul(t[0], t[1]), t[2]), kind,
                                       std::vector<int>{axis});
                       },
                       [=](const Hosts &h) {
                         return host_reduce(host_binary(op, host_matmul(h[0], h[1]), h[2]),
                                            kind, {normalized}, false);
                       }});
      break;
    }
    }
  }
}

static void gather_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = bits_to_float(0x00000005);
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref) {
    cases.push_back({"gather_" + name, std::move(inputs), std::move(build), std::move(ref)});
  };
  auto lookup = [](int axis) {
    return [axis](const Tensors &t) { return gather(t[0], t[1], axis); };
  };
  auto lookup_ref = [](int axis) {
    return [axis](const Hosts &h) { return host_gather(h[0], h[1], axis); };
  };
  auto table_grad = [](std::vector<int> table, int axis) {
    return [table, axis](const Tensors &t) {
      auto unread_table = zeros(table);
      return gradients(sum(gather(unread_table, t[0], axis) * t[1]), {unread_table})[0];
    };
  };
  auto table_grad_ref = [](int axis, int rows) {
    return [axis, rows](const Hosts &h) { return host_scatter_add(h[0], h[1], axis, rows); };
  };

  HostTensor table{{5, 3}, {1.5f,    -0.0f, nan,  inf,  -inf, 0.0f,  -2.25f, 3.0f,
                            tiny,    7.0f,  -7.0f, 0.5f, FLT_MAX, -1.0f, 2.0f}};
  HostTensor ids{{16}, {2.0f, 0.0f, 4.0f, 2.0f, -0.0f, nan, -1.0f, 5.0f, 2.5f, -0.5f, inf,
                        -inf, 4.5f, 1e30f, 1.0f, 3.0f}};
  HostTensor upstream{{16, 3}, {1.0f,  -0.0f, inf,   0.25f, -0.0f, 2.0f,   -3.0f, nan,  0.5f,
                                2.0f,  -0.0f, -inf,  -0.25f, 1.0f, -0.0f,  nan,   inf,  -inf,
                                nan,   1.0f,  1.0f,  inf,   inf,  inf,     nan,   nan,  nan,
                                1.0f,  2.0f,  3.0f,  4.0f,  5.0f, 6.0f,    7.0f,  8.0f, 9.0f,
                                nan,   -inf,  inf,   10.0f, 11.0f, 12.0f,  -0.0f, -0.0f, -0.0f,
                                tiny,  -tiny, 3.5f}};
  add("rows", {table, ids}, lookup(0), lookup_ref(0));
  add("negative_axis", {table, ids}, lookup(-2), lookup_ref(0));
  add("grad", {ids, upstream}, table_grad({5, 3}, 0), table_grad_ref(0, 5));
  std::vector<float> arange{0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
  add("grad_dense", {ids, upstream, {{5}, arange}},
      [](const Tensors &t) {
        auto unread_table = zeros({5, 3});
        auto one_hot = equal(reshape(t[0], {16, 1, 1}), reshape(t[2], {1, 5, 1}));
        auto dense = sum(where(one_hot, reshape(unread_table, {1, 5, 3}), tensor(0.0f)), {1});
        return gradients(sum(dense * t[1]), {unread_table})[0];
      },
      table_grad_ref(0, 5));

  HostTensor cube{{2, 4, 3}, {}};
  for (int i = 0; i < 24; i++)
    cube.values.push_back(i % 7 == 3 ? -0.0f : static_cast<float>(i) - 11.5f);
  HostTensor grid{{2, 2}, {3.0f, 0.0f, nan, 3.0f}};
  HostTensor grid_upstream{{2, 2, 2, 3}, {}};
  for (int i = 0; i < 24; i++)
    grid_upstream.values.push_back(i == 5 ? -inf : i == 17 ? nan : 0.5f * static_cast<float>(i - 9));
  add("middle_axis", {cube, grid}, lookup(1), lookup_ref(1));
  add("grad_middle_axis", {grid, grid_upstream}, table_grad({2, 4, 3}, 1),
      table_grad_ref(1, 4));
  add("last_axis", {{{3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}},
                    {{5}, {3.0f, 0.0f, 0.0f, 2.0f, 4.0f}}},
      lookup(-1), lookup_ref(1));
  HostTensor unit_table{{1, 4, 1}, {-1.0f, -0.0f, 2.0f, inf}};
  HostTensor unit_ids{{1, 3}, {3.0f, 1.0f, 3.0f}};
  add("unit_dims", {unit_table, unit_ids}, lookup(1), lookup_ref(1));
  add("grad_unit_dims", {unit_ids, {{1, 1, 3, 1}, {-0.0f, 1.25f, 2.0f}}},
      table_grad({1, 4, 1}, 1), table_grad_ref(1, 4));
  HostTensor four{{4, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
  add("scalar_id", {four, {{}, {2.0f}}}, lookup(0), lookup_ref(0));
  add("grad_scalar_id", {{{}, {2.0f}}, {{3}, {-0.0f, nan, 1.0f}}}, table_grad({4, 3}, 0),
      table_grad_ref(0, 4));
  add("empty_ids", {four, {{0}, {}}}, lookup(0), lookup_ref(0));
  add("grad_empty_ids", {{{0}, {}}, {{0, 3}, {}}}, table_grad({4, 3}, 0), table_grad_ref(0, 4));
  add("empty_width", {{{4, 0}, {}}, {{3}, {1.0f, 0.0f, 3.0f}}}, lookup(0), lookup_ref(0));
  add("empty_table", {{{0, 3}, {}}, {{2}, {0.0f, -0.0f}}}, lookup(0), lookup_ref(0));
  add("grad_empty_table", {{{2}, {0.0f, -0.0f}}, {{2, 3}, {1, 2, 3, 4, 5, 6}}},
      table_grad({0, 3}, 0), table_grad_ref(0, 0));
}

static void scatter_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = bits_to_float(0x00000005);
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref)});
  };
  auto both = [&](const std::string &suffix, Hosts inputs, int axis, int host_axis) {
    for (bool accumulate : {false, true})
      add((accumulate ? "scatter_add_" : "scatter_") + suffix, inputs,
          [=](const Tensors &t) {
            return accumulate ? scatter_add(t[0], t[1], t[2], axis) : scatter(t[0], t[1], t[2], axis);
          },
          [=](const Hosts &h) { return host_scatter(h[0], h[1], h[2], host_axis, accumulate); });
  };

  HostTensor table{{5, 3}, {1.5f,  -0.0f, nan,
                            inf,   -inf,  -0.0f,
                            -2.25f, 3.0f, tiny,
                            -0.0f, nan,   0.5f,
                            FLT_MAX, -1.0f, 2.0f}};
  HostTensor ids{{16}, {2.0f, 0.0f, 4.0f, 2.0f, -0.0f, nan, -1.0f, 5.0f, 2.5f, -0.5f, inf,
                        -inf, 4.5f, 1e30f, 4.0f, 2.0f}};
  HostTensor values{{16, 3}, {1.0f,   -0.0f, inf,
                              0.25f,  -0.0f, 2.0f,
                              -3.0f,  nan,   0.5f,
                              2.0f,   -0.0f, -inf,
                              -0.25f, -0.0f, -0.0f,
                              nan,    inf,   -inf,
                              9.0f,   9.0f,  9.0f,
                              inf,    inf,   inf,
                              nan,    nan,   nan,
                              1.0f,   2.0f,  3.0f,
                              4.0f,   5.0f,  6.0f,
                              7.0f,   8.0f,  9.0f,
                              nan,    -inf,  inf,
                              10.0f,  11.0f, 12.0f,
                              FLT_MAX, -0.0f, -0.0f,
                              -0.0f,  nan,   tiny}};
  both("rows", {table, ids, values}, 0, 0);

  HostTensor cube{{2, 4, 3}, {}};
  for (int i = 0; i < 24; i++)
    cube.values.push_back(i % 7 == 3 ? -0.0f : static_cast<float>(i) - 11.5f);
  HostTensor grid{{2, 2}, {3.0f, 0.0f, nan, 3.0f}};
  HostTensor grid_values{{2, 2, 2, 3}, {}};
  for (int i = 0; i < 24; i++)
    grid_values.values.push_back(i == 5 ? -inf : i == 17 ? nan : 0.5f * static_cast<float>(i - 9));
  both("middle_axis", {cube, grid, grid_values}, -2, 1);
  both("last_axis", {{{3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}},
                     {{5}, {3.0f, 0.0f, 0.0f, 2.0f, 4.0f}},
                     {{3, 5}, {-1, -2, -3, -4, -5, -6, -7, -8, -9, -10, -11, -12, -13, -14, -15}}},
       -1, 1);
  both("unit_dims", {{{1, 4, 1}, {-1.0f, -0.0f, 2.0f, inf}}, {{1, 3}, {3.0f, 1.0f, 3.0f}},
                     {{1, 1, 3, 1}, {-0.0f, 1.25f, 2.0f}}},
       1, 1);
  HostTensor four{{4, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -0.0f}};
  both("scalar_id", {four, {{}, {2.0f}}, {{3}, {-0.0f, nan, 1.0f}}}, 0, 0);
  both("empty_ids", {four, {{0}, {}}, {{0, 3}, {}}}, 0, 0);
  both("empty_table", {{{0, 3}, {}}, {{2}, {0.0f, -0.0f}}, {{2, 3}, {1, 2, 3, 4, 5, 6}}}, 0, 0);
  both("empty_width", {{{4, 0}, {}}, {{3}, {1.0f, 0.0f, 3.0f}}, {{3, 0}, {}}}, 0, 0);
  add("scatter_add_order",
      {{{6}, {16777216.0f, -0.0f, -0.0f, 5.0f, inf, FLT_MAX}},
       {{7}, {0.0f, 0.0f, 2.0f, 3.0f, 4.0f, 5.0f, 5.0f}},
       {{7}, {1.0f, 1.0f, -0.0f, -5.0f, -inf, FLT_MAX, -FLT_MAX}}},
      [](const Tensors &t) { return scatter_add(t[0], t[1], t[2]); },
      [](const Hosts &h) { return host_scatter(h[0], h[1], h[2], 0, true); });
  auto grad = [](bool accumulate, bool of_table, std::vector<int> table_shape,
                 std::vector<int> values_shape, int axis) -> Build {
    return [=](const Tensors &t) {
      auto unread_table = zeros(table_shape), unread_values = zeros(values_shape);
      auto out = accumulate ? scatter_add(unread_table, t[0], unread_values, axis)
                            : scatter(unread_table, t[0], unread_values, axis);
      return gradients(sum(out * t[1]), {of_table ? unread_table : unread_values})[0];
    };
  };
  auto values_grad_ref = [](int axis) -> Ref {
    return [=](const Hosts &h) { return host_gather(h[1], h[0], axis, 0.0f); };
  };
  auto table_grad_ref = [](std::vector<int> values_shape, int axis) -> Ref {
    return [=](const Hosts &h) {
      HostTensor zero{values_shape, std::vector<float>(host_count(values_shape), 0.0f)};
      return host_scatter(h[1], h[0], zero, axis, false);
    };
  };
  HostTensor upstream{{5, 3}, {-0.0f, nan,   1.0f,
                               inf,   2.0f,  -0.0f,
                               -inf,  tiny,  3.0f,
                               4.0f,  -5.0f, nan,
                               6.0f,  -0.0f, FLT_MAX}};
  add("scatter_grad_values", {ids, upstream}, grad(false, false, {5, 3}, {16, 3}, 0),
      values_grad_ref(0));
  add("scatter_add_grad_values", {ids, upstream}, grad(true, false, {5, 3}, {16, 3}, 0),
      values_grad_ref(0));
  add("scatter_grad_table", {ids, upstream}, grad(false, true, {5, 3}, {16, 3}, 0),
      table_grad_ref({16, 3}, 0));
  HostTensor cube_upstream{{2, 4, 3}, {}};
  for (int i = 0; i < 24; i++)
    cube_upstream.values.push_back(i == 4 ? nan : i % 5 == 1 ? -0.0f : static_cast<float>(i) - 8.0f);
  add("scatter_add_grad_values_middle_axis", {grid, cube_upstream},
      grad(true, false, {2, 4, 3}, {2, 2, 2, 3}, -2), values_grad_ref(1));
  add("scatter_grad_table_middle_axis", {grid, cube_upstream},
      grad(false, true, {2, 4, 3}, {2, 2, 2, 3}, 1), table_grad_ref({2, 2, 2, 3}, 1));
  add("scatter_grad_values_scalar_id", {{{}, {2.0f}}, four}, grad(false, false, {4, 3}, {3}, 0),
      values_grad_ref(0));
  add("scatter_expressions", {table, ids, values},
      [](const Tensors &t) {
        return scatter(t[0] * tensor(2.0f), t[1], t[2] - tensor(1.0f)) * tensor(-1.0f);
      },
      [](const Hosts &h) {
        auto written = host_scatter(host_binary('*', h[0], host_scalar(2.0f)), h[1],
                                    host_binary('-', h[2], host_scalar(1.0f)), 0, false);
        return host_binary('*', written, host_scalar(-1.0f));
      });
}

static std::function<HostTensor(const Hosts &)> each(std::function<double(double, double)> f) {
  return [f](const Hosts &h) {
    HostTensor out = h[0];
    for (size_t i = 0; i < out.values.size(); i++)
      out.values[i] = static_cast<float>(f(h[0].values[i], h.size() > 1 ? h[1].values[i] : 0.0));
    return out;
  };
}

using Unary = TensorPtr (*)(const TensorPtr &);

static std::function<TensorPtr(const Tensors &)> input_gradient(Unary op) {
  return [op](const Tensors &t) { return gradients(sum(op(t[0]) * t[1]), {t[0]})[0]; };
}

static void math_library_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = bits_to_float(0x00000005);
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref), true});
  };
  HostTensor exps{{14}, {-inf, -110.0f, -100.0f, -1.0f, -0.0f, 0.0f, tiny, 0.5f, 1.0f, 10.0f,
                         88.0f, 89.0f, inf, nan}};
  HostTensor exp_upstream{{14}, {1.0f, 2.0f, -1.5f, 0.75f, -0.0f, 1.0f, -2.0f, 0.25f, -1.0f,
                                 0.5f, 1.25f, 0.0f, -0.5f, 1.0f}};
  add("exp_specials", {exps}, [](const Tensors &t) { return exp(t[0]); },
      each([](double x, double) { return std::exp(x); }));
  add("exp_grad", {exps, exp_upstream}, input_gradient(exp),
      each([](double x, double w) {
        float float32_exp = static_cast<float>(std::exp(x));
        return w * float32_exp;
      }));
  HostTensor logs{{13}, {-inf, -1.0f, -tiny, -0.0f, 0.0f, tiny, 0.5f, 1.0f, 2.0f, 1e30f,
                         FLT_MAX, inf, nan}};
  HostTensor log_upstream{{13}, {1.0f, -1.0f, 2.0f, 1.0f, -1.0f, 0.5f, -0.0f, 3.0f, -2.0f, 1.0f,
                                 0.25f, 1.0f, 1.0f}};
  add("log_specials", {logs}, [](const Tensors &t) { return log(t[0]); },
      each([](double x, double) { return std::log(x); }));
  cases.push_back({"log_grad", {logs, log_upstream}, input_gradient(log),
                   each([](double x, double w) { return w / x; })});
}

static void softmax_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref, bool math = true) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref), math});
  };
  HostTensor edges{{10, 3}, {-inf,    -inf,    -inf,
                            1.0f,    inf,     2.0f,
                            inf,     inf,     0.0f,
                            1.0f,    nan,     2.0f,
                            -inf,    0.0f,    1.0f,
                            -0.0f,   0.0f,    -0.0f,
                            1000.0f, 1000.0f, -1000.0f,
                            -inf,    inf,     0.0f,
                            0.5f,    -1.25f,  3.0f,
                            1000.0f, inf,     std::numeric_limits<float>::max()}};
  HostTensor edge_upstream{{10, 3}, {0.5f,  -1.25f, 2.0f,  1.0f,   -0.0f, 0.75f, -0.5f, 1.5f,  -2.0f,
                                    0.25f, 1.0f,   -1.0f, 0.5f,   -1.25f, 2.0f, -0.5f, 0.125f, 1.0f,
                                    -0.5f, 1.5f,   0.25f, 0.75f,  -0.25f, 1.0f, 0.5f,  -1.25f, 2.0f,
                                    0.5f, -1.25f, 2.0f}};
  HostTensor row_upstream{{10}, {0.0f, -1.25f, 2.0f, 1.0f, -0.0f, 0.75f, -0.5f, 1.5f, 0.25f, -0.25f}};
  HostTensor singles{{5, 1}, {-0.0f, inf, -inf, nan, 7.0f}};
  HostRandom rng(20261104);
  auto finite = [&](std::vector<int> shape) {
    auto t = host_random(rng, std::move(shape));
    for (float &v : t.values)
      v /= 32.0f;
    return t;
  };
  HostTensor columns = finite({4, 5}), column_upstream = finite({4, 5});
  HostTensor cube = finite({2, 3, 4}), cube_upstream = finite({2, 3, 4});
  HostTensor empty_axis{{2, 0}, {}}, no_rows{{0, 3}, {}};

  using Softmax = TensorPtr (*)(const TensorPtr &, int);
  auto forward = [](Softmax op, int axis) -> Build {
    return [=](const Tensors &t) { return op(t[0], axis); };
  };
  auto backward = [](Softmax op, int axis) -> Build {
    return [=](const Tensors &t) { return gradients(sum(op(t[0], axis) * t[1]), {t[0]})[0]; };
  };
  auto ref = [](bool log, int axis) -> Ref {
    return [=](const Hosts &h) { return host_softmax(h[0], axis, log); };
  };
  auto grad_ref = [](bool log, int axis) -> Ref {
    return [=](const Hosts &h) { return host_softmax_grad(h[0], h[1], axis, log); };
  };
  for (bool log : {true, false}) {
    std::string name = log ? "log_softmax" : "softmax";
    Softmax op = log ? nn::log_softmax : nn::softmax;
    add(name + "_rows", {edges}, forward(op, -1), ref(log, 1));
    add(name + "_grad_rows", {edges, edge_upstream}, backward(op, -1), grad_ref(log, 1));
    add(name + "_axis0", {columns}, forward(op, 0), ref(log, 0));
    add(name + "_grad_axis0", {columns, column_upstream}, backward(op, 0), grad_ref(log, 0));
    add(name + "_empty_axis", {empty_axis}, forward(op, -1), ref(log, 1), false);
    add(name + "_no_rows", {no_rows}, forward(op, -1), ref(log, 1), false);
  }
  add("softmax_middle_axis", {cube}, forward(nn::softmax, 1), ref(false, 1));
  add("softmax_grad_middle_axis", {cube, cube_upstream}, backward(nn::softmax, 1),
      grad_ref(false, 1));
  add("softmax_single", {singles}, forward(nn::softmax, -1), ref(false, 1));

  auto lse = [](int axis, bool keepdims) -> Build {
    return [=](const Tensors &t) { return nn::logsumexp(t[0], axis, keepdims); };
  };
  auto lse_ref = [](int axis, bool keepdims) -> Ref {
    return [=](const Hosts &h) { return host_logsumexp(h[0], axis, keepdims); };
  };
  auto lse_grad = [](int axis) -> Build {
    return [=](const Tensors &t) { return gradients(sum(nn::logsumexp(t[0], axis) * t[1]), {t[0]})[0]; };
  };
  auto lse_grad_ref = [](int axis) -> Ref {
    return [=](const Hosts &h) { return host_logsumexp_grad(h[0], h[1], axis); };
  };
  add("logsumexp_rows", {edges}, lse(-1, false), lse_ref(1, false));
  add("logsumexp_rows_keepdims", {edges}, lse(-1, true), lse_ref(1, true));
  add("logsumexp_grad_rows", {edges, row_upstream}, lse_grad(-1), lse_grad_ref(1));
  add("logsumexp_axis0", {columns}, lse(0, false), lse_ref(0, false));
  add("logsumexp_grad_axis0", {columns, finite({5})}, lse_grad(0), lse_grad_ref(0));
  add("logsumexp_single", {singles}, lse(-1, false), lse_ref(1, false));
  add("logsumexp_no_rows", {no_rows}, lse(-1, false), lse_ref(1, false), false);
}

static void activation_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = bits_to_float(0x00000001);
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref, bool math) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref), math});
  };
  auto forward = [](Unary op) -> Build {
    return [op](const Tensors &t) { return op(t[0]); };
  };
  auto sign = [](double x) { return static_cast<double>((0 < x) - (x < 0)); };
  HostTensor wide{{24}, {-inf,  -FLT_MAX, -1e4f, -88.8f, -20.0f, -3.0f, -1.0f, -0.5f,
                         -1e-8f, -tiny,    -0.0f, 0.0f,   tiny,   1e-8f, 0.5f,  1.0f,
                         3.0f,  9.0f,     20.0f, 88.8f,  1e4f,   FLT_MAX, inf,  nan}};
  HostTensor upstream{{24}, {1.0f,  -1.0f, 0.5f,  -0.0f, 1.25f, -1.0f, 3.0f,  -0.75f,
                             2.0f,  1.0f,  -1.5f, 0.25f, -1.0f, 0.5f,  -2.5f, 1.0f,
                             0.75f, -1.0f, 2.0f,  -0.5f, 1.5f,  -1.0f, 1.0f,  0.5f}};
  HostTensor empty{{2, 0}, {}};
  HostTensor near_zero{{8}, {1e-8f, -1e-8f, 1e-20f, 3e-4f, bits_to_float(0x00800000), 1e-40f,
                             tiny, -tiny}};
  HostTensor zeros{{2}, {-0.0f, 0.0f}};

  add("abs_specials", {wide}, forward(abs), each([](double x, double) { return std::fabs(x); }),
      false);
  add("abs_grad", {wide, upstream}, input_gradient(abs),
      each([sign](double x, double w) { return w * sign(x); }), false);
  add("abs_empty", {empty}, forward(abs), each([](double x, double) { return x; }), false);

  add("tanh_specials", {wide}, forward(tanh), each([](double x, double) { return std::tanh(x); }),
      true);
  add("tanh_grad", {wide, upstream}, input_gradient(tanh), each([](double x, double w) {
        double float32_tanh = static_cast<float>(std::tanh(x));
        return w * (1 - float32_tanh * float32_tanh);
      }), true);
  add("tanh_relative_error_near_zero", {near_zero}, [](const Tensors &t) { return tanh(t[0]) / t[0]; },
      each([](double x, double) { return std::tanh(x) / x; }), true);
  add("tanh_signed_zero", {zeros}, [](const Tensors &t) { return tensor(1.0f) / tanh(t[0]); },
      each([](double x, double) { return 1 / x; }), true);
  add("tanh_empty", {empty}, forward(tanh), each([](double x, double) { return x; }), false);

  HostTensor erf_near_zero{{8}, {1e-8f, -1e-8f, 1e-20f, 1e-30f, 3e-4f, -3e-4f, FLT_MIN, -FLT_MIN}};
  add("erf_specials", {wide}, forward(erf), each([](double x, double) { return std::erf(x); }),
      true);
  add("erf_grad", {wide, upstream}, input_gradient(erf), each([](double x, double w) {
        return w * 2 / std::sqrt(std::acos(-1.0)) * std::exp(-x * x);
      }), true);
  add("erf_relative_error_near_zero", {erf_near_zero}, [](const Tensors &t) { return erf(t[0]) / t[0]; },
      each([](double x, double) { return std::erf(x) / x; }), true);
  add("erf_signed_zero", {zeros}, [](const Tensors &t) { return tensor(1.0f) / erf(t[0]); },
      each([](double x, double) { return 1 / x; }), true);
  add("erf_empty", {empty}, forward(erf), each([](double x, double) { return x; }), false);

  HostTensor bounds{{17}, {-inf, -FLT_MAX, -2.0f, -1.0f, -0.5f, -tiny, -0.0f, 0.0f, tiny, 0.5f,
                           1.0f, 2.0f, FLT_MAX, inf, nan, -1e-8f, 1e-8f}};
  HostTensor bound_upstream{{17}, {1.0f, -2.0f, 0.5f, -1.5f, 1.25f, -1.0f, 3.0f, -0.75f, 2.0f,
                                   -0.5f, 1.0f, -1.0f, 0.25f, 1.5f, -2.0f, 0.5f, -1.25f}};
  auto clamp_ref = [](float lo, float hi) {
    return [=](double x, double) { return host_min(host_max(static_cast<float>(x), lo), hi); };
  };
  auto relu_ref = [](double x, double) { return host_max(static_cast<float>(x), 0.0f); };
  add("clamp_specials", {bounds}, [](const Tensors &t) { return clamp(t[0], -1.0f, 1.0f); },
      each(clamp_ref(-1.0f, 1.0f)), false);
  add("clamp_zero_bound", {bounds}, [](const Tensors &t) { return clamp(t[0], 0.0f, 1.0f); },
      each(clamp_ref(0.0f, 1.0f)), false);
  add("clamp_reversed_bounds", {bounds}, [](const Tensors &t) { return clamp(t[0], 1.0f, -1.0f); },
      each(clamp_ref(1.0f, -1.0f)), false);
  add("clamp_nan_bound", {bounds}, [nan](const Tensors &t) { return clamp(t[0], nan, 1.0f); },
      each(clamp_ref(nan, 1.0f)), false);
  add("clamp_relu", {bounds}, [inf](const Tensors &t) { return clamp(t[0], 0.0f, inf); },
      each(relu_ref), false);
  add("relu_specials", {bounds}, forward(relu), each(relu_ref), false);
  struct Bounds {
    const char *name;
    float lo, hi;
  };
  HostTensor infinite_upstream{{17}, {}};
  for (int i = 0; i < 17; i++)
    infinite_upstream.values.push_back(i % 2 ? -inf : inf);
  for (auto [name, lo, hi] : {Bounds{"clamp_grad", -1.0f, 1.0f},
                              Bounds{"clamp_grad_zero_bound", 0.0f, 1.0f},
                              Bounds{"clamp_grad_unbounded", -inf, inf}}) {
    for (auto [suffix, upstream] : {std::pair{"", &bound_upstream},
                                    std::pair{"_infinite_upstream", &infinite_upstream}})
      add(std::string(name) + suffix, {bounds, *upstream},
          [lo, hi](const Tensors &t) {
            return gradients(sum(clamp(t[0], lo, hi) * t[1]), {t[0]})[0];
          },
          each([lo, hi](double x, double w) { return lo < x && x < hi ? w : 0.0; }), false);
  }
  add("relu_grad_infinite_upstream", {bounds, infinite_upstream},
      [](const Tensors &t) { return gradients(sum(relu(t[0]) * t[1]), {t[0]})[0]; },
      each([](double x, double w) { return x <= 0 ? 0.0 : w; }), false);
  HostTensor extremum_lhs{{16}, {nan, 1.0f, nan, nan, inf, 2.0f, -0.0f, 0.0f, inf, -inf, -1.0f, 3.0f,
                                 0.5f, -2.0f, FLT_MAX, -FLT_MAX}};
  HostTensor extremum_rhs{{16}, {1.0f, nan, nan, -inf, nan, 2.0f, 0.0f, -0.0f, inf, -inf, 3.0f,
                                 -1.0f, -0.5f, -2.0f, inf, -FLT_MAX}};
  HostTensor extremum_upstream{{16}, {1.0f, -2.0f, 0.5f, -1.5f, 1.25f, -1.0f, 3.0f, -0.75f, 2.0f,
                                      -0.5f, 1.0f, -1.0f, 0.25f, 1.5f, -2.0f, 0.5f}};
  for (bool is_max : {true, false})
    for (int side : {0, 1})
      cases.push_back(
          {std::string(is_max ? "maximum" : "minimum") + (side ? "_grad_rhs" : "_grad_lhs"),
           {extremum_lhs, extremum_rhs, extremum_upstream},
           [is_max, side](const Tensors &t) {
             auto y = is_max ? maximum(t[0], t[1]) : minimum(t[0], t[1]);
             return gradients(sum(y * t[2]), {t[side]})[0];
           },
           [is_max, side](const Hosts &h) {
             HostTensor out{h[0].shape, {}};
             for (size_t i = 0; i < h[0].values.size(); i++) {
               float x = h[side].values[i], other = h[1 - side].values[i], w = h[2].values[i];
               bool loses = is_max ? x < other : other < x;
               out.values.push_back(loses ? 0.0f : x == other ? w * 0.5f : w);
             }
             return out;
           }});
  add("clamp_empty", {empty}, [](const Tensors &t) { return clamp(t[0], -1.0f, 1.0f); },
      each([](double x, double) { return x; }), false);

  struct Leaky {
    std::string name;
    Unary op;
    float slope;
  };
  const Leaky leaky[] = {
      {"leaky_relu", [](const TensorPtr &x) { return nn::leaky_relu(x); }, 0.01f},
      {"leaky_relu_zero_slope", [](const TensorPtr &x) { return nn::leaky_relu(x, 0.0f); }, 0.0f},
  };
  for (const auto &[name, op, slope] : leaky) {
    add(name + "_specials", {wide}, forward(op),
        each([s = slope](double x, double) { return x > 0 ? x : x * s; }), false);
    add(name + "_grad", {wide, upstream}, input_gradient(op),
        each([s = slope](double x, double w) { return x > 0 ? w : w * s; }), false);
  }
  add("leaky_relu_empty", {empty}, forward(leaky[0].op), each([](double x, double) { return x; }),
      false);

  auto logistic = [](double x) { return 1 / (1 + std::exp(-x)); };
  const double beta = std::sqrt(2 / std::acos(-1.0)), kappa = 0.044715;
  auto gelu = [=](double x) { return 0.5 * x * (1 + std::erf(x / std::sqrt(2.0))); };
  auto gelu_tanh = [=](double x) { return 0.5 * x * (1 + std::tanh(beta * (x + kappa * x * x * x))); };
  auto float32_square_overflows = [](double x) {
    return std::isinf(static_cast<float>(x) * static_cast<float>(x));
  };
  struct Activation {
    std::string name;
    Unary op;
    std::function<double(double)> value, derivative;
  };
  const Activation activations[] = {
      {"sigmoid", nn::sigmoid, logistic,
       [=](double x) { return logistic(x) * (1 - logistic(x)); }},
      {"silu", nn::silu, [=](double x) { return x * logistic(x); },
       [=](double x) { return logistic(x) * (1 + x * (1 - logistic(x))); }},
      {"gelu", nn::gelu, gelu, [=](double x) {
         return 0.5 * (1 + std::erf(x / std::sqrt(2.0))) +
                x * std::exp(-x * x / 2) / std::sqrt(2 * std::acos(-1.0));
       }},
      {"gelu_tanh", nn::gelu_tanh, gelu_tanh, [=](double x) {
         if (float32_square_overflows(x))
           return std::numeric_limits<double>::quiet_NaN();
         double t = std::tanh(beta * (x + kappa * x * x * x));
         return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * beta * (1 + 3 * kappa * x * x);
       }},
  };
  for (const auto &a : activations) {
    add(a.name + "_specials", {wide}, forward(a.op),
        each([f = a.value](double x, double) { return f(x); }), true);
    add(a.name + "_grad", {wide, upstream}, input_gradient(a.op),
        each([f = a.derivative](double x, double w) { return w * f(x); }), true);
    if (a.value(0) == 0)
      add(a.name + "_signed_zero", {zeros},
          [op = a.op](const Tensors &t) { return tensor(1.0f) / op(t[0]); },
          each([f = a.value](double x, double) { return 1 / f(x); }), true);
    add(a.name + "_empty", {empty}, forward(a.op), each([](double x, double) { return x; }),
        false);
  }
  HostTensor erf_saturates{{3}, {-20.0f, -1e4f, -FLT_MAX}};
  add("gelu_large_negative_signed_zero", {erf_saturates},
      [](const Tensors &t) { return tensor(1.0f) / nn::gelu(t[0]); },
      each([=](double x, double) { return 1 / gelu(x); }), true);
}

static void power_and_trig_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = bits_to_float(0x00000001);
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref, bool math) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref), math});
  };
  auto columns = [](std::vector<std::pair<float, float>> pairs) {
    const int n = static_cast<int>(pairs.size());
    Hosts out{{{n}, {}}, {{n}, {}}};
    for (auto [x, y] : pairs) {
      out[0].values.push_back(x);
      out[1].values.push_back(y);
    }
    return out;
  };
  HostTensor empty{{2, 0}, {}};

  Build power = [](const Tensors &t) { return pow(t[0], t[1]); };
  add("pow_specials",
      columns({{nan, 0.0f},     {nan, -0.0f},     {1.0f, nan},       {1.0f, inf},
               {-1.0f, inf},    {-1.0f, -inf},    {0.0f, 0.0f},      {inf, 0.0f},
               {0.0f, -3.0f},   {-0.0f, -3.0f},   {-0.0f, -2.0f},    {0.0f, -0.5f},
               {0.0f, -inf},    {-0.0f, 3.0f},    {0.0f, 0.5f},      {-2.0f, 3.0f},
               {-2.0f, -2.0f},  {-2.0f, 0.5f},    {-8.0f, 1.0f / 3}, {0.5f, inf},
               {2.0f, inf},     {0.5f, -inf},     {2.0f, -inf},      {-inf, 3.0f},
               {-inf, 2.0f},    {-inf, -3.0f},    {inf, -1.0f},      {inf, 0.5f},
               {nan, 2.0f},     {2.0f, nan},      {2.0f, 0.5f},      {10.0f, 38.0f},
               {10.0f, 39.0f},  {10.0f, -45.0f},  {-3.0f, 2.0f},     {2.0f, -1.0f},
               {-0.5f, 1e30f},  {-2.0f, 1e30f},   {FLT_MAX, 1.0f},   {2.0f, -149.0f}}),
      power, each([](double x, double y) { return std::pow(x, y); }), true);
  add("pow_signed_zero",
      columns({{-0.0f, 3.0f}, {-0.0f, 2.0f}, {-0.0f, 1.0f}, {0.0f, 3.0f}, {-0.0f, 0.5f},
               {-inf, -3.0f}, {-inf, -2.0f}, {inf, -1.0f}, {-2.0f, -201.0f}, {-2.0f, -200.0f},
               {-0.5f, 201.0f}, {-0.5f, 1e30f}}),
      [](const Tensors &t) { return tensor(1.0f) / pow(t[0], t[1]); },
      each([](double x, double y) { return 1 / static_cast<float>(std::pow(x, y)); }), true);
  add("pow_empty", {empty, empty}, power, each([](double x, double) { return x; }), false);
  // C kernels render a constant exponent of 0.5 as a square root, and clang
  // compiles LLVM's the same way under -fno-math-errno: 1 ulp from glibc's
  // powf at the subnormal and normal inputs here, and NaN of another sign;
  // -0 and -inf still need powf's +0 and +inf.
  HostTensor halves{{11}, {-inf, -2.0f, -0.0f, 0.0f, bits_to_float(0x0000072f),
                           bits_to_float(0x00803773), bits_to_float(0x01808d76), 2.0f, 4.0f,
                           inf, nan}};
  add("pow_half", {halves}, [](const Tensors &t) { return pow(t[0], 0.5f); },
      each([](double x, double) { return std::pow(x, 0.5); }), true);

  HostTensor angles{{29}, {-inf,  -FLT_MAX, -3e38f, -1e30f, -1e4f, -100.0f, -3.0f, -1.0f,
                           -0.5f, -1e-8f,   -tiny,  -0.0f,  0.0f,  tiny,    1e-8f, 0.5f,
                           1.0f,  1.5f,     3.0f,   10.0f,  100.0f, 1e4f,   3e5f,  1e6f,
                           1e30f, 3e38f,    FLT_MAX, inf,   nan}};
  HostTensor near_zero{{8}, {1e-8f, -1e-8f, 1e-20f, 3e-4f, FLT_MIN, 1e-40f, tiny, -tiny}};
  auto multiples = [](double offset) {
    HostTensor out{{8}, {}};
    for (double k : {1.0, -1.0, 2.0, 3.0, 10.0, 100.0, 1000.0, 1e4})
      out.values.push_back(static_cast<float>((k + offset) * std::numbers::pi));
    return out;
  };
  struct Trig {
    std::string name;
    Unary op;
    double (*host)(double);
    double zero_at;
  };
  const Trig trig[] = {
      {"sin", sin, [](double x) { return std::sin(x); }, 0.0},
      {"cos", cos, [](double x) { return std::cos(x); }, 0.5},
  };
  static constexpr float lift = 16777216.0f;
  for (const auto &[name, op, host, zero_at] : trig) {
    add(name + "_specials", {angles}, [o = op](const Tensors &t) { return o(t[0]); },
        each([f = host](double x, double) { return f(x); }), true);
    add(name + "_pi_multiples", {multiples(zero_at)},
        [o = op](const Tensors &t) { return o(t[0]) * tensor(lift); },
        each([f = host](double x, double) { return f(x) * lift; }), true);
    add(name + "_empty", {empty}, [o = op](const Tensors &t) { return o(t[0]); },
        each([](double x, double) { return x; }), false);
  }
  add("sin_relative_error_near_zero", {near_zero}, [](const Tensors &t) { return sin(t[0]) / t[0]; },
      each([](double x, double) { return std::sin(x) / x; }), true);
  add("sin_signed_zero", {{{2}, {-0.0f, 0.0f}}}, [](const Tensors &t) { return tensor(1.0f) / sin(t[0]); },
      each([](double x, double) { return 1 / x; }), true);

  const float pattern[] = {1.0f, -1.5f, 0.5f, -0.0f, 2.0f, -1.0f, 0.25f};
  HostTensor angle_upstream{{29}, {}};
  for (size_t i = 0; i < 29; i++)
    angle_upstream.values.push_back(pattern[i % 7]);
  add("sin_grad", {angles, angle_upstream}, input_gradient(sin),
      each([](double x, double w) { return w * static_cast<float>(std::cos(x)); }), true);
  add("cos_grad", {angles, angle_upstream}, input_gradient(cos),
      each([](double x, double w) { return w * -static_cast<float>(std::sin(x)); }), true);

  struct Point {
    float x, y, w;
  };
  const Point points[] = {
      {0.0f, 0.0f, 1.0f},   {0.0f, 0.0f, inf},     {0.0f, 2.0f, 1.5f},    {0.0f, 0.5f, 1.0f},
      {0.0f, -1.0f, 1.0f},  {-0.0f, -1.0f, 1.0f},  {0.0f, nan, 1.0f},     {nan, 0.0f, 2.0f},
      {1.0f, nan, 1.0f},    {2.0f, 3.0f, 0.5f},    {-2.0f, 3.0f, 1.0f},   {-2.0f, 0.5f, 1.0f},
      {-2.0f, 2.0f, -1.0f}, {0.5f, -1.5f, 1.0f},   {inf, 2.0f, 1.0f},     {inf, -1.0f, 1.0f},
      {2.0f, -inf, 1.0f},   {3.0f, 2.0f, -0.0f},   {1e10f, 4.0f, 1.0f},   {10.0f, 2.5f, -2.0f}};
  Hosts xyw(3);
  for (auto [x, y, w] : points) {
    xyw[0].values.push_back(x);
    xyw[1].values.push_back(y);
    xyw[2].values.push_back(w);
  }
  for (auto &h : xyw)
    h.shape = {static_cast<int>(h.values.size())};
  auto power_gradient = [](size_t wrt) -> Build {
    return [wrt](const Tensors &t) { return gradients(sum(pow(t[0], t[1]) * t[2]), {t[wrt]})[0]; };
  };
  auto each_triple = [](std::function<double(double, double, double)> f) -> Ref {
    return [f](const Hosts &h) {
      HostTensor out = h[0];
      for (size_t i = 0; i < out.values.size(); i++)
        out.values[i] = static_cast<float>(f(h[0].values[i], h[1].values[i], h[2].values[i]));
      return out;
    };
  };
  add("pow_base_grad", xyw, power_gradient(0), each_triple([](double x, double y, double w) {
        if (y == 0)
          return 0.0;
        return w * static_cast<float>(y * static_cast<float>(std::pow(x, y - 1)));
      }), true);
  add("pow_exponent_grad", xyw, power_gradient(1), each_triple([](double x, double y, double w) {
        if (x == 0 && y >= 0)
          return w * 0.0;
        double out = static_cast<float>(std::pow(x, y)), ln = static_cast<float>(std::log(x));
        return w * static_cast<float>(out * ln);
      }), true);

  HostTensor bases{{12}, {-inf, -1e20f, -3.0f, -0.5f, -0.0f, 0.0f, 0.5f, 2.0f, 1e13f, 1e20f, inf, nan}};
  HostTensor base_upstream{{12}, {1.0f, -1.0f, 0.5f, 2.0f, -1.5f, inf, 1.0f, -0.0f, 0.25f, 1.0f, -1.0f, 1.0f}};
  add("pow_scalar_grad", {bases, base_upstream},
      [](const Tensors &t) { return gradients(sum(pow(t[0], 3.0f) * t[1]), {t[0]})[0]; },
      each([](double x, double w) { return w * static_cast<float>(3 * static_cast<float>(x * x)); }),
      true);
  HostTensor nan_upstream = base_upstream;
  nan_upstream.values[0] = nan;
  add("pow_zero_exponent_grad", {bases, nan_upstream},
      [](const Tensors &t) { return gradients(sum(pow(t[0], 0.0f) * t[1]), {t[0]})[0]; },
      each([](double, double) { return 0.0; }), true);
}

static HostTensor host_arg_extreme(const HostTensor &x, int axis, bool keepdims, bool largest) {
  HostTensor out{x.shape, {}};
  if (keepdims)
    out.shape[axis] = 1;
  else
    out.shape.erase(out.shape.begin() + axis);
  for (const auto &row : host_rows(x.shape, axis)) {
    size_t best = 0;
    for (size_t k = 1; k < row.size(); k++) {
      float b = x.values[row[best]], v = x.values[row[k]];
      if (!std::isnan(b) && (std::isnan(v) || (largest ? v > b : v < b)))
        best = k;
    }
    out.values.push_back(static_cast<float>(best));
  }
  return out;
}

static HostTensor host_log_step_scan(const HostTensor &x, int axis, bool from_start) {
  HostTensor out{x.shape, std::vector<float>(x.values.size())};
  for (const auto &row : host_rows(x.shape, axis)) {
    const size_t n = row.size();
    std::vector<float> y(n);
    for (size_t i = 0; i < n; i++)
      y[i] = x.values[row[i]];
    for (size_t k = 1; k < n; k *= 2) {
      const auto prev = y;
      for (size_t i = 0; i < n; i++) {
        const bool inside = from_start ? i >= k : i + k < n;
        y[i] = prev[i] + (inside ? prev[from_start ? i - k : i + k] : -0.0f);
      }
    }
    for (size_t i = 0; i < n; i++)
      out.values[row[i]] = y[i] + 0.0f;
  }
  return out;
}

static void argmax_cumsum_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref)});
  };
  HostTensor rows{{9, 4}, {1.0f,  3.0f,  3.0f,  2.0f,
                           nan,   1.0f,  nan,   5.0f,
                           1.0f,  5.0f,  nan,   7.0f,
                           -inf,  -inf,  -inf,  -inf,
                           -0.0f, 0.0f,  -1.0f, -0.0f,
                           0.0f,  -0.0f, 1.0f,  -0.0f,
                           inf,   -inf,  inf,   2.0f,
                           5.0f,  4.0f,  4.0f,  5.0f,
                           3.0f,  2.0f,  -inf,  inf}};
  HostTensor cube{{2, 3, 4}, {}};
  for (int i = 0; i < 24; i++)
    cube.values.push_back(i == 9 ? nan : i % 5 == 2 ? -0.0f : static_cast<float>((i * 7) % 5));
  HostTensor singles{{5, 1}, {-0.0f, inf, -inf, nan, 7.0f}};
  HostTensor no_rows{{0, 3}, {}};
  for (bool largest : {true, false}) {
    std::string name = largest ? "argmax" : "argmin";
    auto op = largest ? argmax : argmin;
    auto build = [op](int axis, bool keepdims) -> Build {
      return [=](const Tensors &t) { return op(t[0], axis, keepdims); };
    };
    auto ref = [largest](int axis, bool keepdims) -> Ref {
      return [=](const Hosts &h) { return host_arg_extreme(h[0], axis, keepdims, largest); };
    };
    add(name + "_rows", {rows}, build(1, false), ref(1, false));
    add(name + "_columns_keepdims", {rows}, build(0, true), ref(0, true));
    add(name + "_middle_axis", {cube}, build(-2, false), ref(1, false));
    add(name + "_single", {singles}, build(-1, false), ref(1, false));
    add(name + "_no_rows", {no_rows}, build(1, true), ref(1, true));
  }

  HostTensor sums{{7, 4}, {1.0f,    nan,     2.0f,  3.0f,
                           inf,     1.0f,    -inf,  2.0f,
                           -0.0f,   -0.0f,   -0.0f, 1.0f,
                           1.0f,    1e8f,    -1e8f, 1.0f,
                           FLT_MAX, FLT_MAX, -inf,  0.0f,
                           0.1f,    0.2f,    0.3f,  -0.6f,
                           -1.0f,   1.0f,    -0.0f, -0.0f}};
  HostTensor upstream{{7, 4}, {1.0f,   2.0f,  -3.0f, 0.5f,
                               inf,    1.0f,  2.0f,  -1.0f,
                               -0.0f,  -0.0f, -0.0f, -0.0f,
                               1.0f,   nan,   1.0f,  1.0f,
                               1e8f,   1.0f,  -1e8f, 1.0f,
                               0.1f,   0.2f,  0.3f,  -0.6f,
                               -inf,   inf,   1.0f,  2.0f}};
  auto scan = [](int axis) -> Build {
    return [=](const Tensors &t) { return cumsum(t[0], axis); };
  };
  auto scan_ref = [](int axis) -> Ref {
    return [=](const Hosts &h) { return host_log_step_scan(h[0], axis, true); };
  };
  auto scan_grad = [](int axis) -> Build {
    return [=](const Tensors &t) {
      auto unread = zeros(t[0]->shape);
      return gradients(sum(cumsum(unread, axis) * t[0]), {unread})[0];
    };
  };
  auto scan_grad_ref = [](int axis) -> Ref {
    return [=](const Hosts &h) { return host_log_step_scan(h[0], axis, false); };
  };
  HostTensor long_rows{{2, 13}, {1.0f,  1e8f,  -1e8f, 1.0f,  0.1f,  3.0f,  -1e8f,
                                 1e8f,  0.3f,  7.0f,  -0.0f, 2.5f,  1e-3f,
                                 -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f,
                                 -0.0f, -0.0f, -0.0f, -0.0f, -0.0f, -0.0f}};
  HostTensor long_columns{{13, 2}, {}};
  for (int i = 0; i < 13; i++)
    for (int r = 0; r < 2; r++)
      long_columns.values.push_back(long_rows.values[r * 13 + i]);
  HostRandom rng(20261105);
  HostTensor block = host_random(rng, {2, 5, 3}), block_upstream = host_random(rng, {2, 5, 3});
  HostTensor long_block = host_random(rng, {2, 9, 3});
  add("cumsum_rows", {sums}, scan(1), scan_ref(1));
  add("cumsum_grad_rows", {upstream}, scan_grad(-1), scan_grad_ref(1));
  add("cumsum_columns", {sums}, scan(0), scan_ref(0));
  add("cumsum_grad_columns", {upstream}, scan_grad(0), scan_grad_ref(0));
  add("cumsum_middle_axis", {block}, scan(-2), scan_ref(1));
  add("cumsum_grad_middle_axis", {block_upstream}, scan_grad(1), scan_grad_ref(1));
  add("cumsum_long_rows", {long_rows}, scan(1), scan_ref(1));
  add("cumsum_grad_long_rows", {long_rows}, scan_grad(1), scan_grad_ref(1));
  add("cumsum_long_columns", {long_columns}, scan(0), scan_ref(0));
  add("cumsum_grad_long_columns", {long_columns}, scan_grad(0), scan_grad_ref(0));
  add("cumsum_long_middle_axis", {long_block}, scan(1), scan_ref(1));
  add("cumsum_grad_long_middle_axis", {long_block}, scan_grad(-2), scan_grad_ref(1));
  add("cumsum_single", {singles}, scan(1), scan_ref(1));
  add("cumsum_grad_single", {singles}, scan_grad(1), [](const Hosts &h) { return h[0]; });
  add("cumsum_empty_axis", {{{3, 0}, {}}}, scan(1), scan_ref(1));
  add("cumsum_no_rows", {no_rows}, scan(1), scan_ref(1));
}

static void view_cases(std::vector<NumericCase> &cases) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float tiny = bits_to_float(0x00000005);
  HostRandom rng(31);
  auto r = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto add = [&](std::string name, Hosts inputs, std::function<TensorPtr(const Tensors &)> build,
                 std::function<HostTensor(const Hosts &)> ref) {
    cases.push_back({name, std::move(inputs), std::move(build), std::move(ref)});
  };
  HostTensor specials{{3, 4}, {1.5f, -0.0f, nan,  inf,  -inf, 0.0f, tiny, -tiny,
                               FLT_MAX, -2.25f, 3.0f, 7.0f}};

  add("slice_columns", {specials},
      [](const Tensors &t) { return slice(t[0], 1, 1, 3); },
      [](const Hosts &h) { return host_slice(h[0], 1, 1, 3, 1); });
  add("slice_step", {r({11})},
      [](const Tensors &t) { return slice(t[0], 0, 1, 11, 3); },
      [](const Hosts &h) { return host_slice(h[0], 0, 1, 11, 3); });
  add("slice_negative", {r({6, 4})},
      [](const Tensors &t) { return slice(t[0], -2, -4, -1, 2); },
      [](const Hosts &h) { return host_slice(h[0], 0, -4, -1, 2); });
  add("slice_clamped", {r({2, 5})},
      [](const Tensors &t) { return slice(t[0], 1, -100, 100, 2); },
      [](const Hosts &h) { return host_slice(h[0], 1, -100, 100, 2); });
  add("slice_empty", {r({4, 3})},
      [](const Tensors &t) { return slice(t[0], 0, 3, 1) * tensor(2.0f); },
      [](const Hosts &h) { return host_binary('*', host_slice(h[0], 0, 3, 1, 1), host_scalar(2.0f)); });
  add("slice_two_axes", {specials},
      [](const Tensors &t) { return slice(slice(t[0], 0, 1, 3), 1, 0, 4, 3); },
      [](const Hosts &h) { return host_slice(host_slice(h[0], 0, 1, 3, 1), 1, 0, 4, 3); });
  add("slice_expression", {r({4, 6}), r({6})},
      [](const Tensors &t) { return slice(t[0] * t[1], 1, 1, 6, 2) + tensor(1.0f); },
      [](const Hosts &h) {
        return host_binary('+', host_slice(host_binary('*', h[0], h[1]), 1, 1, 6, 2),
                           host_scalar(1.0f));
      });
  add("slice_broadcast", {r({5, 1}), r({3})},
      [](const Tensors &t) { return slice(t[0], 0, 0, 5, 2) - t[1]; },
      [](const Hosts &h) { return host_binary('-', host_slice(h[0], 0, 0, 5, 2), h[1]); });
  add("slice_of_permute", {r({3, 5})},
      [](const Tensors &t) { return slice(transpose(t[0]), 0, 1, 4) * slice(t[0], 1, 0, 3); },
      [](const Hosts &h) {
        return host_binary('*', host_slice(host_permute(h[0], {1, 0}), 0, 1, 4, 1),
                           host_slice(h[0], 1, 0, 3, 1));
      });
  add("permute_of_slice", {r({4, 6})},
      [](const Tensors &t) { return transpose(slice(t[0] + t[0], 1, 1, 6, 2)); },
      [](const Hosts &h) {
        return host_permute(host_slice(host_binary('+', h[0], h[0]), 1, 1, 6, 2), {1, 0});
      });
  add("reshape_of_slice", {r({4, 6})},
      [](const Tensors &t) { return reshape(slice(t[0], 0, 1, 3), {3, 4}); },
      [](const Hosts &h) {
        auto s = host_slice(h[0], 0, 1, 3, 1);
        s.shape = {3, 4};
        return s;
      });
  add("slice_matmul_operand", {r({3, 8}), r({4, 2})},
      [](const Tensors &t) { return matmul(slice(t[0], 1, 1, 8, 2), t[1]); },
      [](const Hosts &h) { return host_matmul(host_slice(h[0], 1, 1, 8, 2), h[1]); });
  add("slice_matmul_result", {r({3, 4})},
      [](const Tensors &t) { return matmul(t[0], slice(matmul(transpose(t[0]), t[0]), 1, 1, 4)); },
      [](const Hosts &h) {
        return host_matmul(h[0], host_slice(host_matmul(host_permute(h[0], {1, 0}), h[0]), 1, 1, 4, 1));
      });
  add("slice_reduce", {r({5, 6})},
      [](const Tensors &t) { return sum(slice(t[0] * t[0], 1, 0, 6, 2), {1}); },
      [](const Hosts &h) {
        return host_reduce(host_slice(host_binary('*', h[0], h[0]), 1, 0, 6, 2), ReduceKind::Sum,
                           {1}, false);
      });
  using Widths = std::vector<std::pair<int, int>>;
  auto padded = [](Widths widths, float fill) {
    return [=](const Tensors &t) { return pad(t[0], widths, fill); };
  };
  auto padded_ref = [](Widths widths, float fill) {
    return [=](const Hosts &h) { return host_pad(h[0], widths, fill); };
  };
  for (auto [name, fill] : {std::pair{"zero", 0.0f}, {"neg_zero", -0.0f}, {"nan", nan},
                            {"inf", -inf}, {"value", 2.5f}}) {
    add(std::string("pad_fill_") + name, {specials}, padded({{1, 0}, {2, 1}}, fill),
        padded_ref({{1, 0}, {2, 1}}, fill));
  }
  add("pad_one_side", {r({4})}, padded({{0, 3}}, 1.0f), padded_ref({{0, 3}}, 1.0f));
  add("pad_constant_coordinate", {r({1})},
      [](const Tensors &t) { return slice(pad(t[0], {{1, 0}}, -1.0f), 0, 0, 1); },
      [](const Hosts &h) { return host_slice(host_pad(h[0], {{1, 0}}, -1.0f), 0, 0, 1, 1); });
  add("pad_unit_axes", {r({1, 3, 1})}, padded({{2, 1}, {0, 0}, {1, 1}}, -1.0f),
      padded_ref({{2, 1}, {0, 0}, {1, 1}}, -1.0f));
  add("pad_empty_input", {{{0, 3}, {}}}, padded({{2, 1}, {0, 1}}, -0.0f),
      padded_ref({{2, 1}, {0, 1}}, -0.0f));
  add("pad_empty_output", {r({2, 0})}, padded({{1, 1}, {0, 0}}, 3.0f),
      padded_ref({{1, 1}, {0, 0}}, 3.0f));
  add("pad_expression", {r({3, 4}), r({4})},
      [](const Tensors &t) { return pad(t[0] * t[1], {{1, 1}, {0, 2}}, 0.5f) - tensor(1.0f); },
      [](const Hosts &h) {
        return host_binary('-', host_pad(host_binary('*', h[0], h[1]), {{1, 1}, {0, 2}}, 0.5f),
                           host_scalar(1.0f));
      });
  add("pad_broadcast", {r({3, 1}), r({2, 5, 5})},
      [](const Tensors &t) { return pad(t[0], {{0, 2}, {1, 3}}) * t[1]; },
      [](const Hosts &h) {
        return host_binary('*', host_pad(h[0], {{0, 2}, {1, 3}}, 0.0f), h[1]);
      });
  add("pad_of_permute", {r({2, 3})},
      [](const Tensors &t) { return pad(transpose(t[0] + t[0]), {{1, 0}, {0, 1}}, 9.0f); },
      [](const Hosts &h) {
        return host_pad(host_permute(host_binary('+', h[0], h[0]), {1, 0}), {{1, 0}, {0, 1}}, 9.0f);
      });
  add("slice_of_pad", {r({4, 5})},
      [](const Tensors &t) { return slice(slice(pad(t[0], {{1, 1}, {1, 1}}), 0, 1, 6, 2), 1, 0, 6, 3); },
      [](const Hosts &h) {
        return host_slice(host_slice(host_pad(h[0], {{1, 1}, {1, 1}}, 0.0f), 0, 1, 6, 2), 1, 0, 6, 3);
      });
  add("pad_of_slice", {r({6})},
      [](const Tensors &t) { return pad(slice(t[0], 0, 1, 6, 2), {{2, 2}}, -2.0f); },
      [](const Hosts &h) { return host_pad(host_slice(h[0], 0, 1, 6, 2), {{2, 2}}, -2.0f); });
  add("pad_of_pad", {r({2})},
      [](const Tensors &t) { return pad(pad(t[0] * t[0], {{1, 0}}, 4.0f), {{0, 2}}, -4.0f); },
      [](const Hosts &h) {
        return host_pad(host_pad(host_binary('*', h[0], h[0]), {{1, 0}}, 4.0f), {{0, 2}}, -4.0f);
      });
  add("pad_matmul_operand", {r({2, 3}), r({4, 2})},
      [](const Tensors &t) { return matmul(pad(t[0], {{0, 0}, {0, 1}}), t[1]); },
      [](const Hosts &h) { return host_matmul(host_pad(h[0], {{0, 0}, {0, 1}}, 0.0f), h[1]); });
  add("pad_reduce", {r({3, 4})},
      [=](const Tensors &t) { return (max)(pad(t[0] * t[0], {{0, 0}, {1, 1}}, -inf), {1}); },
      [=](const Hosts &h) {
        return host_reduce(host_pad(host_binary('*', h[0], h[0]), {{0, 0}, {1, 1}}, -inf),
                           ReduceKind::Max, {1}, false);
      });
  add("pad_shared", {r({3})},
      [](const Tensors &t) {
        auto e = t[0] * tensor(3.0f);
        return pad(e, {{0, 1}}) + pad(e, {{1, 0}});
      },
      [](const Hosts &h) {
        auto e = host_binary('*', h[0], host_scalar(3.0f));
        return host_binary('+', host_pad(e, {{0, 1}}, 0.0f), host_pad(e, {{1, 0}}, 0.0f));
      });
  HostTensor left{{2, 3}, {-0.0f, 0.0f, nan, inf, -inf, -0.0f}};
  HostTensor middle{{2, 1}, {-0.0f, tiny}};
  HostTensor right{{2, 2}, {0.0f, -0.0f, -tiny, nan}};
  add("concat_signed_zero", {left, middle, right},
      [](const Tensors &t) { return concat({t[0], t[1], t[2]}, 1); },
      [](const Hosts &h) { return host_concat({h[0], h[1], h[2]}, 1); });
  add("concat_rows", {r({1, 3}), r({3, 3})},
      [](const Tensors &t) { return concat({t[0], t[1]}, -2); },
      [](const Hosts &h) { return host_concat({h[0], h[1]}, 0); });
  add("concat_empty_part", {left, right},
      [](const Tensors &t) { return concat({t[0], slice(t[1], 1, 2, 2), t[1]}, 1); },
      [](const Hosts &h) { return host_concat({h[0], h[1]}, 1); });
  add("concat_all_empty", {{{0, 2}, {}}, {{0, 2}, {}}},
      [](const Tensors &t) { return concat({t[0], t[1]}, 1); },
      [](const Hosts &h) { return host_concat({h[0], h[1]}, 1); });
  add("concat_expressions", {r({2, 3}), r({2, 3})},
      [](const Tensors &t) { return sum(concat({t[0] * t[1], t[0] - t[1]}, 1), {1}); },
      [](const Hosts &h) {
        return host_reduce(host_concat({host_binary('*', h[0], h[1]), host_binary('-', h[0], h[1])}, 1),
                           ReduceKind::Sum, {1}, false);
      });
  add("concat_matmul_operand", {r({2, 3}), r({1, 3}), r({3, 2})},
      [](const Tensors &t) { return matmul(concat({t[0], t[1]}, 0), t[2]); },
      [](const Hosts &h) { return host_matmul(host_concat({h[0], h[1]}, 0), h[2]); });
  add("stack_new_axis", {left, right},
      [](const Tensors &t) { return stack({slice(t[0], 1, 0, 2), slice(t[0], 1, 1, 3), t[1]}, 1); },
      [](const Hosts &h) {
        auto unit = [](HostTensor x) {
          x.shape.insert(x.shape.begin() + 1, 1);
          return x;
        };
        return host_concat({unit(host_slice(h[0], 1, 0, 2, 1)), unit(host_slice(h[0], 1, 1, 3, 1)),
                            unit(h[1])}, 1);
      });
  add("stack_last_axis", {r({3}), r({3})},
      [](const Tensors &t) { return stack({t[0], t[1]}, -1); },
      [](const Hosts &h) {
        HostTensor out{{3, 2}, {}};
        for (int i = 0; i < 3; i++)
          out.values.insert(out.values.end(), {h[0].values[i], h[1].values[i]});
        return out;
      });
  add("split_chunks", {r({3, 7})},
      [](const Tensors &t) {
        auto parts = split(t[0], 3, 1);
        return parts[0] + parts[1] * slice(parts[2], 1, 0, 1);
      },
      [](const Hosts &h) {
        return host_binary('+', host_slice(h[0], 1, 0, 3, 1),
                           host_binary('*', host_slice(h[0], 1, 3, 6, 1), host_slice(h[0], 1, 6, 7, 1)));
      });
  add("split_sections", {specials},
      [](const Tensors &t) {
        auto parts = split(t[0], {1, 0, 2}, 0);
        return concat({parts[2], parts[1], parts[0]}, 0);
      },
      [](const Hosts &h) {
        return host_concat({host_slice(h[0], 0, 1, 3, 1), host_slice(h[0], 0, 0, 1, 1)}, 0);
      });

  auto unread = [](std::vector<int> shape) { return zeros(std::move(shape)); };
  add("slice_grad", {r({2, 3})},
      [=](const Tensors &t) {
        auto x = unread({5, 3});
        return gradients(sum(slice(x, 0, 1, 5, 2) * reshape(slice(t[0], 1, 0, 3), {2, 3})), {x})[0];
      },
      [](const Hosts &h) { return host_unslice(h[0], {5, 3}, 0, 1, 5, 2); });
  HostTensor spread_upstream{{2, 2}, {-0.0f, nan, inf, -1.5f}};
  add("slice_grad_two_axes", {spread_upstream},
      [=](const Tensors &t) {
        auto x = unread({4, 6});
        return gradients(sum(slice(slice(x, 0, 0, 4, 3), 1, 1, 6, 3) * t[0]), {x})[0];
      },
      [](const Hosts &h) {
        auto rows = host_unslice(h[0], {2, 6}, 1, 1, 6, 3);
        return host_unslice(rows, {4, 6}, 0, 0, 4, 3);
      });
  add("pad_grad", {r({4, 6})},
      [=](const Tensors &t) {
        auto x = unread({2, 3});
        return gradients(sum(pad(x, {{1, 1}, {2, 1}}, nan) * t[0]), {x})[0];
      },
      [](const Hosts &h) { return host_slice(host_slice(h[0], 0, 1, 3, 1), 1, 2, 5, 1); });
  add("concat_grad", {r({2, 7})},
      [=](const Tensors &t) {
        auto x = unread({2, 3});
        auto side = expand(tensor(2.0f), {2, 2});
        return gradients(sum(concat({side, x, side}, 1) * t[0]), {x})[0];
      },
      [](const Hosts &h) { return host_slice(h[0], 1, 2, 5, 1); });
  add("slice_of_shared_pad", {r({3, 4})},
      [](const Tensors &t) {
        auto p = pad(t[0], {{1, 1}, {1, 1}}, -2.0f);
        TensorPtr out;
        for (int i = 0; i < 3; i++) {
          auto rows = slice(p, 0, i, i + 3);
          auto term = slice(rows, 1, 0, 4) * slice(rows, 1, 2, 6);
          out = out ? out + term : term;
        }
        return out;
      },
      [](const Hosts &h) {
        auto p = host_pad(h[0], {{1, 1}, {1, 1}}, -2.0f);
        HostTensor out;
        for (int i = 0; i < 3; i++) {
          auto rows = host_slice(p, 0, i, i + 3, 1);
          auto term = host_binary('*', host_slice(rows, 1, 0, 4, 1), host_slice(rows, 1, 2, 6, 1));
          out = i ? host_binary('+', out, term) : term;
        }
        return out;
      });
  add("slice_shared_reduction", {r({3, 5, 4})},
      [](const Tensors &t) {
        auto v = slice(sum(t[0], std::vector<int>{1}), 0, 0, 2);
        return slice(v, 1, 0, 3) + slice(v, 1, 1, 4);
      },
      [](const Hosts &h) {
        auto v = host_slice(host_reduce(h[0], ReduceKind::Sum, {1}, false), 0, 0, 2, 1);
        return host_binary('+', host_slice(v, 1, 0, 3, 1), host_slice(v, 1, 1, 4, 1));
      });
  add("slice_shared", {r({4, 4})},
      [](const Tensors &t) {
        auto e = t[0] * tensor(3.0f);
        return slice(e, 0, 0, 2) + slice(e, 0, 2, 4);
      },
      [](const Hosts &h) {
        auto e = host_binary('*', h[0], host_scalar(3.0f));
        return host_binary('+', host_slice(e, 0, 0, 2, 1), host_slice(e, 0, 2, 4, 1));
      });
  add("scatter_of_views",
      {r({4, 3}), {{8}, {0.0f, 3.0f, 9.0f, 4.0f, 1.0f, -1.0f, 2.0f, 4.0f}}, r({8, 3})},
      [](const Tensors &t) {
        auto table = pad(t[0], {{1, 0}, {0, 0}}, -0.0f);
        auto written = scatter_add(table, slice(t[1], 0, 1, 8, 2), slice(t[2], 0, 1, 8, 2));
        return slice(written, 1, 0, 3, 2);
      },
      [](const Hosts &h) {
        auto written = host_scatter(host_pad(h[0], {{1, 0}, {0, 0}}, -0.0f),
                                    host_slice(h[1], 0, 1, 8, 2), host_slice(h[2], 0, 1, 8, 2),
                                    0, true);
        return host_slice(written, 1, 0, 3, 2);
      });
  HostTensor ties{{4, 3}, {1.0f, nan, 1.0f, -0.0f, 0.0f, -inf, 2.0f, 2.0f, 5.0f, inf, -1.0f, inf}};
  add("concat_split_of_argmax", {ties},
      [](const Tensors &t) {
        auto parts = split(concat({argmax(t[0], 1, true), argmin(t[0], 1, true)}, 1), 3, 0);
        return concat({parts[1], parts[0]}, 0);
      },
      [](const Hosts &h) {
        auto both = host_concat({host_arg_extreme(h[0], 1, true, true),
                                 host_arg_extreme(h[0], 1, true, false)}, 1);
        return host_concat({host_slice(both, 0, 3, 4, 1), host_slice(both, 0, 0, 3, 1)}, 0);
      });
}

static void window_cases(std::vector<NumericCase> &cases) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  HostRandom rng(41);
  auto r = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto quarters = [&](std::vector<int> shape, float scale = 0.25f) {
    HostTensor t{std::move(shape), {}};
    t.values.resize(host_count(t.shape));
    for (float &v : t.values)
      v = static_cast<float>(rng.below(17) - 8) * scale;
    return t;
  };
  auto palette = [&](std::vector<int> shape, std::vector<float> values) {
    HostTensor t{std::move(shape), {}};
    t.values.resize(host_count(t.shape));
    for (float &v : t.values)
      v = values[static_cast<size_t>(rng.below(static_cast<int>(values.size())))];
    return t;
  };
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref) {
    cases.push_back({std::move(name), std::move(inputs), std::move(build), std::move(ref)});
  };

  struct Conv {
    HostAxis h, w;
    int groups = 1;
  };
  auto conv = [](Conv c, const Tensors &t, const TensorPtr &bias) {
    return nn::conv2d(t[0], t[1], bias, {c.h.stride, c.w.stride}, {c.h.padding, c.w.padding},
                      {c.h.dilation, c.w.dilation}, c.groups);
  };
  auto conv_case = [&](std::string name, Conv c, HostTensor x, HostTensor w, bool bias) {
    Hosts inputs{std::move(x), std::move(w)};
    if (bias)
      inputs.push_back(r({inputs[1].shape[0]}));
    add("conv2d_" + name, std::move(inputs),
        [=](const Tensors &t) { return conv(c, t, bias ? t[2] : nullptr); },
        [=](const Hosts &h) {
          return host_conv2d(h[0], h[1], bias ? &h[2] : nullptr, c.h, c.w, c.groups);
        });
  };
  // Draws x before w, which two arguments of one call would not promise.
  auto random_conv = [&](std::string name, Conv c, std::vector<int> x_shape, std::vector<int> w_shape, bool bias) {
    HostTensor x = r(std::move(x_shape));
    HostTensor w = r(std::move(w_shape));
    conv_case(std::move(name), c, std::move(x), std::move(w), bias);
  };
  random_conv("padded_bias", {{3, 1, 1}, {3, 1, 1}}, {2, 3, 4, 5}, {4, 3, 3, 3}, true);
  random_conv("stride_dilation", {{2, 2, 1, 2}, {2, 3, 2, 1}}, {1, 2, 7, 8}, {3, 2, 2, 2}, false);
  random_conv("groups", {{1}, {2, 1, 1}, 2}, {2, 4, 3, 5}, {6, 2, 1, 2}, true);
  random_conv("depthwise", {{2, 2, 1}, {1, 2}, 3}, {1, 3, 5, 4}, {3, 1, 2, 1}, true);
  random_conv("1x1", {{1}, {1}}, {2, 3, 2, 3}, {5, 3, 1, 1}, false);
  random_conv("kernel_past_input", {{3, 1, 1}, {1}}, {1, 2, 2, 3}, {2, 2, 3, 1}, true);
  random_conv("empty_batch", {{1}, {2}}, {0, 2, 3, 3}, {2, 2, 1, 2}, true);
  random_conv("lanes_8", {{3, 1, 1}, {3, 1, 1}}, {2, 3, 5, 7}, {8, 3, 3, 3}, true);
  random_conv("lanes_4_groups", {{3, 1, 1}, {3, 1, 1}, 2}, {1, 4, 6, 5}, {8, 2, 3, 3}, false);
  random_conv("lanes_6_columns", {{3, 1, 1}, {3, 1, 1}}, {1, 2, 4, 8}, {6, 2, 3, 3}, true);
  conv_case("specials", {{1}, {2, 1, 1}},
            {{1, 1, 3, 3}, {1.5f, nan, 2.0f, -inf, 0.5f, -0.0f, 3.0f, inf, -2.0f}},
            {{2, 1, 1, 2}, {0.5f, -1.0f, inf, -0.0f}}, false);

  auto pool_view = [](const TensorPtr &x, const TensorPtr &w, int padding) {
    const int n = x->shape[0], c = x->shape[1], oc = w->shape[0], k = w->shape[2];
    const int oh = x->shape[2] + 2 * padding - k + 1, ow = x->shape[3] + 2 * padding - k + 1;
    auto unfold = [k](TensorPtr t, int axis, int out) {
      const int length = t->shape[axis];
      std::vector<int> one = t->shape, wide = t->shape, flat = t->shape, rows = t->shape;
      one.insert(one.begin() + axis, 1);
      wide.insert(wide.begin() + axis, k + 1);
      flat[axis] = (k + 1) * length;
      t = slice(reshape(expand(reshape(t, one), wide), flat), axis, 0, k * (length + 1));
      rows[axis] = length + 1;
      rows.insert(rows.begin() + axis, k);
      return slice(reshape(t, rows), axis + 1, 0, out);
    };
    auto padded = pad(x, {{0, 0}, {0, 0}, {padding, padding}, {padding, padding}});
    auto win = unfold(unfold(padded, 2, oh), 4, ow);
    auto columns = reshape(permute(win, {0, 1, 2, 4, 3, 5}), {n, 1, c * k * k, oh * ow});
    auto y = sum(columns * reshape(w, {1, oc, c * k * k, 1}), {2});
    return reshape(y, {n, oc, oh, ow});
  };
  HostTensor pool_weights = r({3, 2, 3, 3});
  pool_weights.values[18] = inf;
  add("conv2d_pool_view", {r({2, 2, 5, 6}), pool_weights},
      [=](const Tensors &t) { return pool_view(t[0], t[1], 1); },
      [](const Hosts &h) {
        const HostTensor padded = host_pad(h[0], {{0, 0}, {0, 0}, {1, 1}, {1, 1}}, 0.0f);
        const int n = h[0].shape[0], c = h[0].shape[1], oc = h[1].shape[0], k = h[1].shape[2];
        const int oh = padded.shape[2] - k + 1, ow = padded.shape[3] - k + 1;
        HostTensor columns{{n, 1, c * k * k, oh * ow}, {}};
        host_each(columns.shape, [&](const std::vector<int> &at) {
          const int tap = at[2], p = at[3];
          columns.values.push_back(padded.values[host_offset(
              {at[0], tap / (k * k), p / ow + tap / k % k, p % ow + tap % k}, padded.shape)]);
        });
        HostTensor weights{{1, oc, c * k * k, 1}, h[1].values};
        HostTensor y = host_reduce(host_binary('*', columns, weights), ReduceKind::Sum, {2}, false);
        y.shape = {n, oc, oh, ow};
        return y;
      });

  auto grad_cases = [&](const std::string &prefix, Conv c, std::vector<int> xs, std::vector<int> ws,
                        bool bias) {
    const int out = ws[0];
    const HostTensor x = quarters(xs), w = quarters(ws);
    const HostTensor g = quarters({xs[0], out, c.h.out(xs[2]), c.w.out(xs[3])});
    const HostTensor x0{xs, std::vector<float>(host_count(xs))}, w0{ws, std::vector<float>(host_count(ws))};
    auto grads = [=](const HostTensor &input, const HostTensor &weight, const HostTensor &upstream) {
      return host_conv2d_grads(input, weight, upstream, c.h, c.w, c.groups);
    };
    auto conv_grad = [=](const TensorPtr &input, const TensorPtr &weight, const TensorPtr &b,
                         const TensorPtr &upstream, const TensorPtr &wanted) {
      return gradients(sum(conv(c, {input, weight}, b) * upstream), {wanted})[0];
    };
    add(prefix + "input", {w, g},
        [=](const Tensors &t) {
          auto input = zeros(xs);
          return conv_grad(input, t[0], zeros({out}), t[1], input);
        },
        [=](const Hosts &h) { return grads(x0, h[0], h[1]).input; });
    add(prefix + "weight", {x, g},
        [=](const Tensors &t) {
          auto weight = zeros(ws);
          return conv_grad(t[0], weight, zeros({out}), t[1], weight);
        },
        [=](const Hosts &h) { return grads(h[0], w0, h[1]).weight; });
    if (bias)
      add(prefix + "bias", {g},
          [=](const Tensors &t) {
            auto b = zeros({out});
            return conv_grad(zeros(xs), zeros(ws), b, t[0], b);
          },
          [=](const Hosts &h) { return grads(x0, w0, h[0]).bias; });
  };
  grad_cases("conv2d_grad_", {{2, 2, 1, 1}, {2, 1, 0, 2}, 2}, {2, 4, 5, 6}, {4, 2, 2, 2}, true);
  grad_cases("conv2d_strided_grad_", {{3, 3, 2, 2}, {2, 2, 2, 1}}, {1, 3, 9, 8}, {2, 3, 3, 2}, false);
  grad_cases("conv2d_lanes_grad_", {{3, 1, 1}, {3, 1, 1}}, {1, 8, 5, 5}, {4, 8, 3, 3}, false);

  auto max_pool = [](HostAxis h, HostAxis w) -> Build {
    return [=](const Tensors &t) {
      return nn::max_pool2d(t[0], {h.kernel, w.kernel}, {h.stride, w.stride}, {h.padding, w.padding},
                            {h.dilation, w.dilation}, h.ceil_mode);
    };
  };
  auto avg_pool = [](HostAxis h, HostAxis w, bool include) -> Build {
    return [=](const Tensors &t) {
      return nn::avg_pool2d(t[0], {h.kernel, w.kernel}, {h.stride, w.stride}, {h.padding, w.padding},
                            h.ceil_mode, include);
    };
  };
  const HostAxis two{2, 2};
  const std::vector<float> ties{-inf, -1.5f, -0.0f, 0.0f, 0.75f, 0.75f, 0.75f, 2.0f, 2.0f, 2.0f,
                                -1.5f, 0.0f, -0.0f, 1.0f, 1.0f, inf, 0.5f, 0.5f, -3.0f, nan};
  add("max_pool2d_default_stride", {r({2, 2, 5, 6})},
      [](const Tensors &t) { return nn::max_pool2d(t[0], 2); },
      [=](const Hosts &h) { return host_max_pool2d(h[0], two, two).first; });
  const HostAxis rows{3, 2, 1, 1, true}, columns{3, 2, 1, 2, true};
  add("max_pool2d_padded_ceil", {palette({2, 2, 6, 7}, ties)}, max_pool(rows, columns),
      [=](const Hosts &h) { return host_max_pool2d(h[0], rows, columns).first; });
  add("max_pool2d_empty_batch", {r({0, 3, 4, 4})}, max_pool(two, two),
      [=](const Hosts &h) { return host_max_pool2d(h[0], two, two).first; });
  const HostAxis overlap{3, 1, 1};
  add("max_pool2d_grad", {palette({1, 2, 5, 5}, ties), quarters({1, 2, 5, 5})},
      [=](const Tensors &t) { return gradients(sum(max_pool(overlap, overlap)(t) * t[1]), {t[0]})[0]; },
      [=](const Hosts &h) { return host_max_pool2d_grad(h[0], h[1], overlap, overlap); });

  add("avg_pool2d_default_stride", {r({2, 2, 5, 6})},
      [](const Tensors &t) { return nn::avg_pool2d(t[0], 2); },
      [=](const Hosts &h) { return host_avg_pool2d(h[0], two, two, true); });
  const HostAxis tall{3, 2, 1, 1, true}, wide{2, 2, 0, 1, true};
  add("avg_pool2d_padded_ceil", {r({1, 2, 6, 7})}, avg_pool(tall, tall, true),
      [=](const Hosts &h) { return host_avg_pool2d(h[0], tall, tall, true); });
  const std::vector<float> sums{-0.0f, -0.0f, -0.0f, 0.0f, 1.25f, -2.5f, inf, -inf, 3.0f, -0.0f, nan,
                                -0.0f, 0.5f, -0.0f};
  add("avg_pool2d_exclude_pad", {palette({2, 1, 6, 7}, sums)}, avg_pool(tall, wide, false),
      [=](const Hosts &h) { return host_avg_pool2d(h[0], tall, wide, false); });
  add("avg_pool2d_negative_zero", {{{1, 2, 2, 2}, {-0.0f, -0.0f, -0.0f, -0.0f, 1.5f, -0.0f, -1.5f, -0.0f}}},
      [](const Tensors &t) { return nn::avg_pool2d(t[0], 2); },
      [=](const Hosts &h) { return host_avg_pool2d(h[0], two, two, true); });
  add("avg_pool2d_empty_batch", {r({0, 1, 3, 3})}, avg_pool({3, 1, 1}, {3, 1, 1}, false),
      [=](const Hosts &h) { return host_avg_pool2d(h[0], {3, 1, 1}, {3, 1, 1}, false); });
  add("avg_pool2d_grad", {quarters({1, 2, tall.out(6), wide.out(7)}, 2.25f)},
      [=](const Tensors &t) {
        auto input = zeros({1, 2, 6, 7});
        return gradients(sum(avg_pool(tall, wide, false)({input}) * t[0]), {input})[0];
      },
      [=](const Hosts &h) {
        return host_avg_pool2d_grad({{1, 2, 6, 7}, std::vector<float>(84)}, h[0], tall, wide, false);
      });

  const HostAxis padded{2, 2, 1};
  add("max_pool2d_grad_negative_infinity_windows",
      {{{1, 1, 3, 3}, {-inf, -inf, -inf, -inf, -inf, -inf, 1.5f, -inf, -inf}}, {{1, 1, 2, 2}, {5, 7, 11, 13}}},
      [=](const Tensors &t) { return gradients(sum(max_pool(padded, padded)(t) * t[1]), {t[0]})[0]; },
      [=](const Hosts &h) { return host_max_pool2d_grad(h[0], h[1], padded, padded); });

  const Conv strided{{2, 2, 1}, {3, 2, 0, 2}};
  const std::vector<int> xs{1, 1, 5, 7};
  HostTensor infinite = quarters({2, 1, 2, 3});
  infinite.values[1] = inf;
  infinite.values[8] = -inf;
  const HostTensor x0{xs, std::vector<float>(host_count(xs))};
  add("conv2d_strided_grad_infinite_weight", {infinite, quarters({1, 2, strided.h.out(5), strided.w.out(7)})},
      [=](const Tensors &t) {
        auto input = zeros(xs);
        return gradients(sum(conv(strided, {input, t[0]}, nullptr) * t[1]), {input})[0];
      },
      [=](const Hosts &h) { return host_conv2d_grads(x0, h[0], h[1], strided.h, strided.w, 1).input; });
  HostTensor upstream = quarters({1, 2, strided.h.out(5), strided.w.out(7)});
  upstream.values[0] = inf;
  const HostTensor w0{{2, 1, 2, 3}, std::vector<float>(12)};
  add("conv2d_padded_grad_infinite_upstream", {quarters(xs), upstream},
      [=](const Tensors &t) {
        auto weight = zeros({2, 1, 2, 3});
        return gradients(sum(conv(strided, {t[0], weight}, nullptr) * t[1]), {weight})[0];
      },
      [=](const Hosts &h) { return host_conv2d_grads(h[0], w0, h[1], strided.h, strided.w, 1).weight; });
}

static void uniform_cases(std::vector<NumericCase> &cases) {
  using Build = std::function<TensorPtr(const Tensors &)>;
  using Ref = std::function<HostTensor(const Hosts &)>;
  auto add = [&](std::string name, Hosts inputs, Build build, Ref ref) {
    cases.push_back({"uniform_" + name, std::move(inputs), std::move(build), std::move(ref)});
  };
  auto draw = [](std::vector<int> shape, uint32_t stream) -> Build {
    return [=](const Tensors &t) { return stateless_uniform(t[0], shape, stream); };
  };
  auto drawn = [](std::vector<int> shape, uint32_t stream) -> Ref {
    return [=](const Hosts &h) { return host_uniform(h[0].values[0], stream, shape); };
  };
  const HostTensor seed{{}, {7.0f}};

  add("values", {seed}, draw({5, 37}, 3), drawn({5, 37}, 3));
  add("negative_zero_seed", {{{}, {-0.0f}}}, draw({64}, 0), drawn({64}, 0));
  add("largest_counter_seed", {{{}, {16777215.0f}}}, draw({64}, 1), drawn({64}, 1));
  add("high_streams", {seed},
      [](const Tensors &t) {
        return stateless_uniform(t[0], {40}, 0x80000000u) -
               stateless_uniform(t[0], {40}, 0xffffffffu);
      },
      [](const Hosts &h) {
        auto a = host_uniform(h[0].values[0], 0x80000000u, {40});
        auto b = host_uniform(h[0].values[0], 0xffffffffu, {40});
        return host_binary('-', a, b);
      });
  add("one_element_seed", {{{1, 1}, {7.0f}}}, draw({3, 4}, 3),
      [](const Hosts &) { return host_uniform(7.0f, 3, {3, 4}); });
  add("constant_seed", {}, [](const Tensors &) { return stateless_uniform(tensor(5.0f), {9}, 2); },
      [](const Hosts &) { return host_uniform(5.0f, 2, {9}); });
  add("empty", {seed}, draw({0, 3}, 1), drawn({0, 3}, 1));

  add("transposed_plus_broadcast", {seed},
      [](const Tensors &t) {
        return transpose(stateless_uniform(t[0], {3, 5}, 1)) + stateless_uniform(t[0], {5, 1}, 2);
      },
      [](const Hosts &h) {
        auto a = host_permute(host_uniform(h[0].values[0], 1, {3, 5}), {1, 0});
        return host_binary('+', a, host_uniform(h[0].values[0], 2, {5, 1}));
      });
  add("sliced_and_padded", {seed},
      [](const Tensors &t) {
        return slice(stateless_uniform(t[0], {6, 9}, 8), 1, 1, 9, 3) +
               pad(stateless_uniform(t[0], {4, 3}, 9), {{1, 1}, {0, 0}}, -0.5f);
      },
      [](const Hosts &h) {
        auto a = host_slice(host_uniform(h[0].values[0], 8, {6, 9}), 1, 1, 9, 3);
        auto b = host_pad(host_uniform(h[0].values[0], 9, {4, 3}), {{1, 1}, {0, 0}}, -0.5f);
        return host_binary('+', a, b);
      });
  add("seed_from_slice", {{{3}, {1.0f, 7.0f, 2.0f}}},
      [](const Tensors &t) { return stateless_uniform(slice(t[0], 0, 1, 2), {2, 5}, 3); },
      [](const Hosts &) { return host_uniform(7.0f, 3, {2, 5}); });
  add("expanded_row", {seed},
      [](const Tensors &t) {
        return expand(stateless_uniform(t[0], {1, 7}, 4), {3, 7}) * stateless_uniform(t[0], {3, 7}, 4);
      },
      [](const Hosts &h) {
        auto row = host_uniform(h[0].values[0], 4, {1, 7});
        return host_binary('*', row, host_uniform(h[0].values[0], 4, {3, 7}));
      });

  for (ReduceKind kind : {ReduceKind::Min, ReduceKind::Max, ReduceKind::Sum})
    for (int axis : {0, 1})
      add(kind_name(kind) + "_axis" + std::to_string(axis), {seed},
          [=](const Tensors &t) { return reduce(stateless_uniform(t[0], {6, 40}, 5), kind, std::vector<int>{axis}); },
          [=](const Hosts &h) {
            return host_reduce(host_uniform(h[0].values[0], 5, {6, 40}), kind, {axis}, false);
          });

  add("shared_draw", {seed},
      [](const Tensors &t) {
        auto rows = stateless_uniform(t[0], {4, 24}, 6);
        return rows * stateless_uniform(t[0], {4, 1}, 7) - max(rows, {1}, true);
      },
      [](const Hosts &h) {
        auto rows = host_uniform(h[0].values[0], 6, {4, 24});
        auto scaled = host_binary('*', rows, host_uniform(h[0].values[0], 7, {4, 1}));
        return host_binary('-', scaled, host_reduce(rows, ReduceKind::Max, {1}, true));
      });
}
