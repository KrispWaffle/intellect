#ifndef INTELLECT_TESTS_GRAPH_FUZZ_HPP
#define INTELLECT_TESTS_GRAPH_FUZZ_HPP

#include "intellect.hpp"
#include "support/check.hpp"
#include "render/math_functions.hpp"
#include "support/reference.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>

inline std::string hex(float x) {
  std::ostringstream out;
  out << std::hex << std::setw(8) << std::setfill('0') << std::bit_cast<uint32_t>(x);
  return out.str();
}

using TensorPtr = std::shared_ptr<Tensor>;
struct Value {
  TensorPtr tensor;
  HostTensor host;
  HostTensor bound;
  size_t id;
};

inline uint64_t ulps_apart(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b) ? 0 : UINT64_MAX;
  auto order = [](float x) {
    const auto bits = std::bit_cast<int32_t>(x);
    return bits >= 0 ? int64_t{bits} : -int64_t{bits & 0x7fffffff} - 1;
  };
  const int64_t d = order(a) - order(b);
  return static_cast<uint64_t>(d < 0 ? -d : d);
}

inline uint64_t max_ulps(const std::vector<float> &actual, const std::vector<float> &expected) {
  if (actual.size() != expected.size()) return UINT64_MAX;
  uint64_t worst = 0;
  for (size_t i = 0; i < actual.size(); ++i) worst = std::max(worst, ulps_apart(actual[i], expected[i]));
  return worst;
}

inline void compare(const std::vector<float> &actual, const std::vector<float> &expected, uint64_t ulps,
             const std::string &context) {
  check(actual.size() == expected.size(), context + ": output size");
  for (size_t i = 0; i < actual.size(); ++i)
    check(ulps_apart(actual[i], expected[i]) <= ulps,
          context + ": element " + std::to_string(i) + " expected " + std::to_string(expected[i]) + " (0x" +
              hex(expected[i]) + "), got " + std::to_string(actual[i]) + " (0x" + hex(actual[i]) + ")");
}

template <class F>
HostTensor host_map(const HostTensor &a, const HostTensor &b, F f) {
  HostTensor out{host_broadcast_shape(a.shape, b.shape), {}};
  out.values.resize(host_count(out.shape));
  host_each(out.shape, [&](const std::vector<int> &coord) {
    out.values[host_offset(coord, out.shape)] = f(host_at_broadcast(a, coord), host_at_broadcast(b, coord));
  });
  return out;
}

enum class Wgsl { Monotone, Periodic, Exact };

struct MathFunction {
  const char *name;
  TensorPtr (*op)(const TensorPtr &, const TensorPtr &);
  float (*host)(float, float);
  float (*c_kernel)(float, float);
  double (*in_double)(double, double);
  bool positive, binary, libm;
  uint64_t cuda_ulps;
  Wgsl wgsl;
};

// c_kernel is intellect's function, which C kernels compute; they call the C
// library for the others. in_double rounded to float is the correctly rounded
// value.
// cuda_ulps bounds how far CUDA's function, or a compiler's value of a call of
// literals, may be from glibc's: the sum of the
// maximum errors in NVIDIA's CUDA C++ Programming Guide (Mathematical
// Functions, single precision) and in glibc 2.39's
// sysdeps/x86_64/fpu/libm-test-ulps.
inline constexpr MathFunction math_functions[] = {
  {"exp", [](const TensorPtr &x, const TensorPtr &) { return exp(x); }, [](float x, float) { return std::exp(x); }, [](float x, float) { return intellect_math::Host::expf(x); }, [](double x, double) { return std::exp(x); }, false, false, true, 3, Wgsl::Monotone},
  {"log", [](const TensorPtr &x, const TensorPtr &) { return log(x); }, [](float x, float) { return std::log(x); }, [](float x, float) { return intellect_math::Host::logf(x); }, [](double x, double) { return std::log(x); }, true, false, true, 2, Wgsl::Monotone},
  {"tanh", [](const TensorPtr &x, const TensorPtr &) { return tanh(x); }, [](float x, float) { return std::tanh(x); }, [](float x, float) { return intellect_math::Host::tanhf(x); }, [](double x, double) { return std::tanh(x); }, false, false, true, 4, Wgsl::Monotone},
  {"erf", [](const TensorPtr &x, const TensorPtr &) { return erf(x); }, [](float x, float) { return std::erf(x); }, [](float x, float) { return intellect_math::Host::erff(x); }, [](double x, double) { return std::erf(x); }, false, false, true, 3, Wgsl::Monotone},
  {"sin", [](const TensorPtr &x, const TensorPtr &) { return sin(x); }, [](float x, float) { return std::sin(x); }, [](float x, float) { return intellect_math::Host::sinf(x); }, [](double x, double) { return std::sin(x); }, false, false, true, 3, Wgsl::Periodic},
  {"cos", [](const TensorPtr &x, const TensorPtr &) { return cos(x); }, [](float x, float) { return std::cos(x); }, [](float x, float) { return intellect_math::Host::cosf(x); }, [](double x, double) { return std::cos(x); }, false, false, true, 3, Wgsl::Periodic},
  {"sqrt", [](const TensorPtr &x, const TensorPtr &) { return sqrt(x); }, [](float x, float) { return std::sqrt(x); }, nullptr, [](double x, double) { return std::sqrt(x); }, true, false, false, 0, Wgsl::Monotone},
  {"abs", [](const TensorPtr &x, const TensorPtr &) { return abs(x); }, [](float x, float) { return std::fabs(x); }, nullptr, [](double x, double) { return std::fabs(x); }, false, false, false, 0, Wgsl::Exact},
  {"pow", [](const TensorPtr &x, const TensorPtr &y) { return pow(x, y); }, [](float x, float y) { return std::pow(x, y); }, nullptr, [](double x, double y) { return std::pow(x, y); }, true, true, true, 5, Wgsl::Monotone},
};

inline const MathFunction &math_function(std::string_view name) {
  for (const auto &f : math_functions)
    if (f.name == name) return f;
  throw std::logic_error("no math function " + std::string(name));
}

inline constexpr double unit_roundoff = 0x1p-24;

// docs/testing.md, "GPU graph fuzzing", derives each bound rule below.
inline HostTensor zero_bound(const std::vector<int> &shape) {
  return {shape, std::vector<float>(host_count(shape), 0.0f)};
}

inline HostTensor magnitude(HostTensor t) {
  for (float &v : t.values) v = std::fabs(v);
  return t;
}

inline HostTensor plus(const HostTensor &a, const HostTensor &b) { return host_binary('+', a, b); }

inline HostTensor scaled(const HostTensor &a, double k) {
  return host_binary('*', a, host_scalar(static_cast<float>(k)));
}

inline HostTensor binary_bound(char op, const Value &a, const Value &b) {
  HostTensor out{host_broadcast_shape(a.host.shape, b.host.shape), {}};
  out.values.resize(host_count(out.shape));
  host_each(out.shape, [&](const std::vector<int> &at) {
    const double x = host_at_broadcast(a.host, at), ex = host_at_broadcast(a.bound, at);
    const double y = host_at_broadcast(b.host, at), ey = host_at_broadcast(b.bound, at);
    const double u = unit_roundoff;
    if (a.id == b.id && std::isfinite(ex) && (op == '<' || op == '=' || op == '-')) {
      out.values[host_offset(at, out.shape)] = 0;
      return;
    }
    double e = 0;
    switch (op) {
    case '+':
    case '-': e = ex + ey + 2 * u * (std::fabs(x) + std::fabs(y)); break;
    case '*': e = std::fabs(x) * ey + std::fabs(y) * ex + ex * ey + 2 * u * std::fabs(x * y); break;
    // WGSL divides within 2.5 ulp and an ulp is at most 2u of the result;
    // the host rounds within u.
    case '/':
      e = std::fabs(y) <= ey ? INFINITY
                             : (std::fabs(x) * ey + std::fabs(y) * ex) / (std::fabs(y) * (std::fabs(y) - ey)) +
                                   6 * u * std::fabs(x / y);
      break;
    case 'M':
    case 'm': e = std::max(ex, ey); break;
    case '<':
    case '=': e = (ex == 0 && ey == 0) || std::fabs(x - y) > ex + ey ? 0 : 1; break;
    default: throw std::logic_error(std::string("binary_bound: no rule for ") + op);
    }
    out.values[host_offset(at, out.shape)] = static_cast<float>(e);
  });
  return out;
}

inline HostTensor where_bound(const Value &mask, const Value &chosen, const Value &otherwise) {
  HostTensor out{host_broadcast_shape(mask.host.shape, host_broadcast_shape(chosen.host.shape, otherwise.host.shape)),
                 {}};
  out.values.resize(host_count(out.shape));
  host_each(out.shape, [&](const std::vector<int> &at) {
    out.values[host_offset(at, out.shape)] =
        host_at_broadcast(mask.bound, at) != 0 ? INFINITY
        : host_at_broadcast(mask.host, at) != 0 ? host_at_broadcast(chosen.bound, at)
                                                 : host_at_broadcast(otherwise.bound, at);
  });
  return out;
}

inline HostTensor matmul_bound(const Value &a, const Value &b) {
  const auto n = static_cast<double>(a.host.shape.back());
  const auto x = magnitude(a.host), y = magnitude(b.host);
  return plus(plus(host_matmul(x, b.bound), host_matmul(a.bound, y)),
              plus(host_matmul(a.bound, b.bound), scaled(host_matmul(x, y), 2 * n * unit_roundoff)));
}

inline HostTensor conv_bound(const Value &x, const Value &w, const Value *bias, const HostAxis &ah, const HostAxis &aw,
                             int groups) {
  const auto n = static_cast<double>(w.host.shape[1] * w.host.shape[2] * w.host.shape[3] + (bias ? 1 : 0));
  const auto mx = magnitude(x.host), mw = magnitude(w.host);
  const auto bias_magnitude = bias ? magnitude(bias->host) : HostTensor{};
  return plus(plus(host_conv2d(x.bound, mw, bias ? &bias->bound : nullptr, ah, aw, groups),
                   host_conv2d(mx, w.bound, nullptr, ah, aw, groups)),
              plus(host_conv2d(x.bound, w.bound, nullptr, ah, aw, groups),
                   scaled(host_conv2d(mx, mw, bias ? &bias_magnitude : nullptr, ah, aw, groups), 2 * n * unit_roundoff)));
}

inline HostTensor reduce_bound(const Value &a, ReduceKind kind, int axis, bool keep) {
  if (kind == ReduceKind::Min || kind == ReduceKind::Max) return host_reduce(a.bound, ReduceKind::Max, {axis}, keep);
  const auto n = static_cast<double>(a.host.shape[static_cast<size_t>(axis)]);
  if (kind == ReduceKind::Sum)
    return plus(host_reduce(a.bound, ReduceKind::Sum, {axis}, keep),
                scaled(host_reduce(magnitude(a.host), ReduceKind::Sum, {axis}, keep), 2 * n * unit_roundoff));
  return plus(host_reduce(a.bound, ReduceKind::Mean, {axis}, keep),
              scaled(host_reduce(magnitude(a.host), ReduceKind::Mean, {axis}, keep), (2 * n + 6) * unit_roundoff));
}

inline HostTensor scatter_bound(const Value &table, const Value &ids, const Value &rows, int axis, bool sum) {
  const auto copied = host_scatter(table.bound, ids.host, rows.bound, axis, sum);
  if (!sum) return copied;
  const auto terms = static_cast<double>(ids.host.values.size() + 1);
  return plus(copied, scaled(host_scatter(magnitude(table.host), ids.host, magnitude(rows.host), axis, true),
                             2 * terms * unit_roundoff));
}

inline HostTensor math_bound(const MathFunction &f, const Value &x, const HostTensor &y, bool non_negative) {
  HostTensor out{host_broadcast_shape(x.host.shape, y.shape), {}};
  out.values.resize(host_count(out.shape));
  host_each(out.shape, [&](const std::vector<int> &at) {
    const float v = host_at_broadcast(x.host, at), p = host_at_broadcast(y, at);
    const double e = host_at_broadcast(x.bound, at), fx = f.host(v, p);
    double moved = 0;
    if (std::isinf(e)) moved = INFINITY;
    else if (f.wgsl == Wgsl::Periodic) moved = std::min(e, 2.0);
    else if (e > 0) {
      const double lo = non_negative ? std::max(v - e, 0.0) : v - e, hi = v + e;
      for (double end : {lo, hi, lo < 0 && hi > 0 ? 0.0 : hi}) {
        const double d = std::fabs(f.host(static_cast<float>(end), p) - fx);
        moved = std::max(moved, std::isnan(d) ? INFINITY : d);
      }
    }
    const double rounding = f.wgsl == Wgsl::Exact ? 0 : 1e-6 + 1e-4 * std::fabs(fx);
    out.values[host_offset(at, out.shape)] = static_cast<float>(moved + rounding);
  });
  return out;
}

// WGSL bounds log's error absolutely, not relatively, on [0.5, 2].
inline HostTensor softmax_bound(const Value &x, int axis, bool log, const HostTensor &out) {
  const auto moved = host_reduce(x.bound, ReduceKind::Max, {axis}, true);
  const auto shifted = host_binary('-', x.host, host_reduce(x.host, ReduceKind::Max, {axis}, true));
  const double summed = 2 * x.host.shape[static_cast<size_t>(axis)] * unit_roundoff;
  HostTensor bound{out.shape, std::vector<float>(out.values.size())};
  host_each(out.shape, [&](const std::vector<int> &at) {
    const size_t i = host_offset(at, out.shape);
    const double e = host_at_broadcast(moved, at), y = out.values[i], s = shifted.values[i];
    bound.values[i] = static_cast<float>(log ? 2 * e + summed + 1e-6 + 1e-4 * (std::fabs(s) + std::fabs(s - y))
                                             : std::min(y * std::expm1(2 * e), 1.0) + (1e-4 + summed) * y);
  });
  return bound;
}

enum class Step {
  Add, Subtract, ScaleOrMultiply, Reduce, Matmul, Layout, SharedBias, Relu,
  Select, Extremum, Gather, Scatter, Slice, Pad, Random, Conv, Math, Softmax, ConstantPower, Wide, Attention,
  Count
};
inline constexpr const char *step_names[] = {
  "add", "subtract", "scale-or-multiply", "reduce", "matmul", "layout", "shared-bias", "relu", "select",
  "extremum", "gather", "scatter", "slice", "pad", "random", "conv", "math", "softmax", "constant-power",
  "wide", "attention"};
static_assert(std::size(step_names) == static_cast<size_t>(Step::Count));

enum class Kind {
  Copy, Add, Sum, Extremum, Select, Random, PowerOfTwo, Product, Division, Mean, Matmul, Conv, Math, Softmax, Count
};
inline constexpr const char *kind_names[] = {
  "copy", "add", "sum", "extremum", "select", "random", "power-of-two", "product", "division", "mean", "matmul",
  "conv", "math", "softmax"};
static_assert(std::size(kind_names) == static_cast<size_t>(Kind::Count));
constexpr uint32_t bit(Kind kind) { return 1u << static_cast<int>(kind); }

inline std::set<std::pair<const Tensor *, uint32_t>> leaves(const Tensor &root) {
  std::set<std::pair<const Tensor *, uint32_t>> found;
  std::set<const Tensor *> seen;
  std::vector<const Tensor *> stack{&root};
  while (!stack.empty()) {
    const Tensor *t = stack.back();
    stack.pop_back();
    if (!seen.insert(t).second) continue;
    if (t->op == Op::CONST) found.emplace(nullptr, std::bit_cast<uint32_t>(t->const_value));
    else if (t->src.empty()) found.emplace(t, 0);
    for (const auto &s : t->src) stack.push_back(s.get());
  }
  return found;
}

inline bool known(const Tensor &t) {
  return std::ranges::all_of(leaves(t), [](const auto &leaf) { return !leaf.first; });
}

// A shader compiler adds terms it knows at compile time first, rewriting
// (x + c1) + c2 as x + (c1 + c2).
inline bool adds_known(const Tensor &t) {
  switch (t.op) {
  case Op::ADD: case Op::SUB:
    return std::ranges::any_of(t.src, [](const auto &s) { return known(*s) || adds_known(*s); });
  case Op::RESHAPE: case Op::PERMUTE: case Op::EXPAND: case Op::SLICE: case Op::PAD:
    return adds_known(*t.src[0]);
  default:
    return false;
  }
}

inline bool shares_leaf(const Tensor &a, const Tensor &b) {
  const auto from_a = leaves(a);
  return std::ranges::any_of(leaves(b), [&](const auto &leaf) { return from_a.contains(leaf); });
}

struct Checked {
  Value value;
  uint64_t ulps;
  bool libm;
  uint32_t kinds_drawn;
  bool finite;
};

struct Graph {
  HostRandom random;
  std::vector<Value> values;
  std::ostream &trace;
  size_t max_elements = 64;
  std::vector<Checked> side_outputs;
  bool libm = false, finite = true;
  uint32_t families = 0, kinds_drawn = 0;
  std::vector<std::vector<size_t>> sum_orders;
  std::vector<size_t> choice_terms;
  std::vector<int> choice_tensor_ids;
  std::set<const Tensor *> reached;
  std::vector<bool> folds;
  size_t fold_points = 0;
  // WebGPU compares math within a bound, so it needs no fold points.
  bool track_folds = true;
  // C kernels: intellect's functions, which no compiler folds, where c_kernel is set.
  bool own_math = false;
  std::function<HostTensor(const MathFunction &, const HostTensor &x, const HostTensor &y)> evaluate = {};
  // Measured on the backend under test: what a kernel computes for each call
  // with its arguments as literals. Compilers differ in which calls they fold
  // and to what value.
  std::function<HostTensor(const MathFunction &, const HostTensor &x, const HostTensor &y)> literal_call = {};
  static constexpr float read = 0, literal_everywhere = 1;
  std::map<const Tensor *, HostTensor> knowns;
  std::map<const Tensor *, std::vector<std::set<uint32_t>>> possible;
  // Ways of knowing a graph's math steps may take, so that fold points stay
  // within the 12 a case enumerates.
  static constexpr size_t fold_point_cap = 12;
  size_t fold_budget = fold_point_cap;
  // Elements of a call left to run where the compiler would fold it differently.
  std::map<const Tensor *, std::vector<size_t>> unfolded;
  uint32_t next_known = 2, next_class = 0;

  Value add(TensorPtr tensor, HostTensor host, HostTensor bound, const std::string &operation, Kind kind) {
    check(host.values.size() <= max_elements, "fuzzer exceeded its element budget");
    check(tensor->shape == host.shape, operation + ": reference shape mismatch");
    check(bound.shape == host.shape, operation + ": bound shape mismatch");
    for (float &e : bound.values) e = std::isnan(e) ? INFINITY : e;
    kinds_drawn |= bit(kind);
    finite = finite && std::ranges::all_of(host.values, [](float x) { return std::isfinite(x); });
    Value value{std::move(tensor), std::move(host), std::move(bound), values.size()};
    trace << 'v' << value.id << " = " << operation << " shape=[";
    for (int d : value.host.shape) trace << d << ',';
    trace << "] reference=[";
    for (float x : value.host.values) trace << x << ',';
    trace << "]\n" << std::flush;
    values.push_back(value);
    link_choices(*value.tensor);
    return value;
  }

  void link_choices(const Tensor &root) {
    std::vector<const Tensor *> sums, stack{&root};
    while (!stack.empty()) {
      const Tensor *t = stack.back();
      stack.pop_back();
      if (!reached.insert(t).second) continue;
      if (t->op == Op::REDUCE && (t->reduction.kind == ReduceKind::Sum || t->reduction.kind == ReduceKind::Mean))
        sums.push_back(t);
      for (const auto &s : t->src) stack.push_back(s.get());
    }
    std::ranges::sort(sums, {}, [](const Tensor *t) { return t->id; });
    for (const Tensor *t : sums) {
      if (choice_tensor_ids.size() == choice_terms.size()) break;
      check(static_cast<size_t>(reduction_size(t->src[0]->shape, t->reduction.axes)) == choice_terms[choice_tensor_ids.size()],
            "a sum choice point and its Tensor add as many terms");
      choice_tensor_ids.push_back(t->id);
    }
    check(choice_tensor_ids.size() == choice_terms.size(), "every sum choice point has a Tensor");
  }

  Value input(std::vector<int> shape) {
    HostTensor host{std::move(shape), {}};
    host.values.resize(host_count(host.shape));
    for (float &v : host.values) v = random.value() / 64.0f;
    auto t = std::make_shared<Tensor>(host.shape, host.values);
    auto bound = zero_bound(host.shape);
    return add(std::move(t), std::move(host), std::move(bound), "input", Kind::Copy);
  }

  Value ids_with_invalid(int count, int rows) {
    HostTensor host{{count}, {}};
    for (int i = 0; i < count; ++i) {
      const float invalid[] = {-1.0f, static_cast<float>(rows), 0.5f};
      host.values.push_back(random.below(8) ? static_cast<float>(random.below(rows)) : invalid[random.below(3)]);
    }
    auto t = std::make_shared<Tensor>(host.shape, host.values);
    auto bound = zero_bound(host.shape);
    return add(std::move(t), std::move(host), std::move(bound), "ids", Kind::Copy);
  }

  static std::string name(const Value &v) { return "v" + std::to_string(v.id); }

  Checked output(const Value &v, uint64_t ulps) const { return {v, ulps, libm, kinds_drawn, finite}; }

  Value binary(char op, const Value &a, const Value &b) {
    TensorPtr t;
    if (op == '+') t = a.tensor + b.tensor;
    else if (op == '-') t = a.tensor - b.tensor;
    else if (op == '*') t = a.tensor * b.tensor;
    else if (op == '/') t = a.tensor / b.tensor;
    else if (op == '<') t = less(a.tensor, b.tensor);
    else t = maximum(a.tensor, b.tensor);
    int exponent = 0;
    const bool power_of_two = b.host.shape.empty() && std::frexp(b.host.values[0], &exponent) == 0.5f;
    const bool cancels = a.tensor != b.tensor &&
                         (shares_leaf(*a.tensor, *b.tensor) || (known(*b.tensor) && adds_known(*a.tensor)) ||
                          (known(*a.tensor) && adds_known(*b.tensor)));
    const Kind kind = op == '+' || op == '-' ? (cancels ? Kind::Add : Kind::Sum)
                      : op == '<' ? Kind::Select : op == 'M' ? Kind::Extremum
                      : power_of_two ? Kind::PowerOfTwo : op == '*' ? Kind::Product : Kind::Division;
    return add(std::move(t), host_binary(op, a.host, b.host), binary_bound(op, a, b), name(a) + op + name(b), kind);
  }

  Value select(const Value &mask, const Value &chosen, const Value &otherwise) {
    return add(where(mask.tensor, chosen.tensor, otherwise.tensor), host_where(mask.host, chosen.host, otherwise.host),
               where_bound(mask, chosen, otherwise),
               "where " + name(mask) + "," + name(chosen) + "," + name(otherwise), Kind::Select);
  }

  Value constant(float x) {
    return add(tensor(x), host_scalar(x), zero_bound({}), "constant " + std::to_string(x), Kind::Copy);
  }

  Value reshape_to(const Value &a, std::vector<int> shape) {
    auto host = a.host, bound = a.bound;
    host.shape = bound.shape = shape;
    return add(reshape(a.tensor, shape), std::move(host), std::move(bound), "reshape " + name(a), Kind::Copy);
  }

  Value other_operand(const Value &current) {
    std::vector<Value> compatible;
    for (const auto &v : values)
      if (v.id != current.id && (v.host.shape == current.host.shape || v.host.shape.empty()) &&
          std::ranges::none_of(side_outputs, [&](const Checked &c) { return c.value.id == v.id; }))
        compatible.push_back(v);
    if (compatible.empty()) return current;
    return compatible[static_cast<size_t>(random.below(static_cast<int>(compatible.size())))];
  }

  template <class Reference> HostTensor choose(size_t terms, Reference reference) {
    check(choice_terms.size() < 16, "fuzzer exceeded its 16 sum choice points");
    const size_t point = choice_terms.size();
    choice_terms.push_back(terms);
    if (point >= sum_orders.size()) return reference();
    const bool split = host_split_sums;
    auto groups = std::move(host_split_groups);
    host_split_sums = !sum_orders[point].empty();
    host_split_groups = sum_orders[point];
    auto out = reference();
    host_split_sums = split;
    host_split_groups = std::move(groups);
    return out;
  }

  HostTensor reduce_reference(const HostTensor &a, ReduceKind kind, int axis, bool keep) {
    auto reference = [&] { return host_reduce(a, kind, {axis}, keep); };
    if (kind != ReduceKind::Sum && kind != ReduceKind::Mean) return reference();
    return choose(static_cast<size_t>(a.shape[static_cast<size_t>(axis)]), reference);
  }

  HostTensor conv_reference(const HostTensor &x, const HostTensor &w, const HostTensor *bias, const HostAxis &ah,
                            const HostAxis &aw, int groups) {
    auto reference = [&] { return host_conv2d(x, w, bias, ah, aw, groups); };
    return choose(static_cast<size_t>(w.shape[1] * w.shape[2] * w.shape[3]), reference);
  }

  HostTensor call(const MathFunction &f, const HostTensor &x, const HostTensor &y) const {
    if (own_math && f.c_kernel) return host_map(x, y, f.c_kernel);
    return evaluate ? evaluate(f, x, y) : host_map(x, y, f.host);
  }

  HostTensor reference_of(const Tensor &t) const {
    if (t.op == Op::CONST) return host_scalar(t.const_value);
    const auto value = std::ranges::find_if(values, [&](const Value &v) { return v.tensor.get() == &t; });
    if (value == values.end()) throw std::logic_error("graph fuzz: a picked operand has no reference");
    return value->host;
  }

  // A compiler may know an element in one copy of the code and not in
  // another: NVRTC folds a padded row's first term in the loop's first
  // iteration and not its last. Each way a copy may know a value gets its own
  // id. A minimum or maximum of equal bits known in different ways picks by
  // its kernel's comparison, which a compiler that knows an operand may rewrite.
  // A compiler that knows every operand of an elementwise operation knows its
  // result in the same copies, so a call of it can fold too.
  static bool computes_elementwise(Op op) {
    switch (op) {
    case Op::ADD: case Op::SUB: case Op::MUL: case Op::DIV: case Op::CMPLT: case Op::CMPEQ: case Op::EXP:
    case Op::LOG: case Op::SQRT: case Op::ABS: case Op::TANH: case Op::ERF: case Op::POW: case Op::SIN: case Op::COS:
      return true;
    default:
      return false;
    }
  }

  const HostTensor &known_elements(const Tensor &t) {
    if (const auto found = knowns.find(&t); found != knowns.end()) return found->second;
    HostTensor out{t.shape, std::vector<float>(host_count(t.shape), read)};
    auto fresh = [&] { return static_cast<float>(next_known++); };
    auto each = [&](auto element) {
      host_each(t.shape, [&](const std::vector<int> &at) { out.values[host_offset(at, t.shape)] = element(at); });
    };
    auto source = [&](size_t s) -> const HostTensor & { return known_elements(*t.src[s]); };
    const bool copies_one = t.op == Op::REDUCE &&
                            (t.reduction.kind == ReduceKind::Min || t.reduction.kind == ReduceKind::Max) &&
                            std::ranges::all_of(t.reduction.axes, [&](int a) { return t.src[0]->shape[static_cast<size_t>(a)] == 1; });
    if (t.op == Op::CONST) {
      out.values.assign(out.values.size(), literal_everywhere);
    } else if (t.op == Op::RAND) {
      each([&](const std::vector<int> &) { return fresh(); });
    } else if (t.op == Op::MINIMUM || t.op == Op::MAXIMUM) {
      const auto a = reference_of(*t.src[0]), b = reference_of(*t.src[1]);
      const auto &ka = source(0), &kb = source(1);
      std::map<std::pair<float, float>, float> ties;
      each([&](const std::vector<int> &at) {
        const float x = host_at_broadcast(a, at), y = host_at_broadcast(b, at);
        const float kx = host_at_broadcast(ka, at), ky = host_at_broadcast(kb, at);
        if (kx != ky && std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y)) {
          const auto tie = ties.find({kx, ky});
          return tie != ties.end() ? tie->second : ties.emplace(std::pair{kx, ky}, fresh()).first->second;
        }
        return (t.op == Op::MINIMUM ? x < y : x > y) || x != x ? kx : ky;
      });
    } else if (t.op == Op::WHERE) {
      const auto mask = reference_of(*t.src[0]);
      const auto &chosen = source(1), &otherwise = source(2);
      each([&](const std::vector<int> &at) {
        return host_at_broadcast(mask, at) != 0 ? host_at_broadcast(chosen, at) : host_at_broadcast(otherwise, at);
      });
    } else if (computes_elementwise(t.op)) {
      std::map<std::vector<float>, float> combined;
      each([&](const std::vector<int> &at) {
        std::vector<float> ways;
        for (const auto &s : t.src) ways.push_back(host_at_broadcast(known_elements(*s), at));
        if (std::ranges::find(ways, read) != ways.end()) return read;
        const auto one = std::ranges::find_if(ways, [](float k) { return k != literal_everywhere; });
        if (std::ranges::all_of(ways, [&](float k) { return k == literal_everywhere || k == *one; }))
          return one == ways.end() ? literal_everywhere : *one;
        const auto found = combined.find(ways);
        return found != combined.end() ? found->second : combined.emplace(ways, fresh()).first->second;
      });
      if (const auto left = unfolded.find(&t); left != unfolded.end())
        for (size_t i : left->second) out.values[i] = read;
    } else if (t.op == Op::RESHAPE || t.op == Op::DETACH || copies_one) {
      out.values = source(0).values;
    } else if (t.op == Op::PERMUTE) {
      out.values = host_permute(source(0), t.permutation).values;
    } else if (t.op == Op::EXPAND) {
      const auto &k = source(0);
      each([&](const std::vector<int> &at) { return host_at_broadcast(k, at); });
    } else if (t.op == Op::SLICE) {
      const auto &k = source(0);
      each([&](std::vector<int> at) {
        for (size_t d = 0; d < at.size(); ++d) at[d] = t.starts[d] + t.steps[d] * at[d];
        return host_at_broadcast(k, at);
      });
    } else if (t.op == Op::PAD) {
      const auto &k = source(0);
      std::map<std::vector<int>, float> cells;
      each([&](std::vector<int> at) {
        std::vector<int> cell(at.size());
        for (size_t d = 0; d < at.size(); ++d) {
          at[d] -= t.starts[d];
          cell[d] = at[d] < 0 ? at[d] : std::max(at[d] - t.src[0]->shape[d] + 1, 0);
        }
        if (std::ranges::all_of(cell, [](int side) { return side == 0; })) return host_at_broadcast(k, at);
        const auto found = cells.find(cell);
        return found != cells.end() ? found->second : cells.emplace(cell, fresh()).first->second;
      });
    } else if (known(t)) {
      const bool everywhere = std::ranges::all_of(t.src, [&](const auto &s) {
        return std::ranges::all_of(known_elements(*s).values, [](float k) { return k == literal_everywhere; });
      });
      each([&](const std::vector<int> &) { return everywhere ? literal_everywhere : fresh(); });
    }
    return knowns.emplace(&t, std::move(out)).first->second;
  }

  // Per element, the classes of value it may be known as, from the graph alone
  // and never its values, so every rebuild of a case finds the same: a pick
  // may take either side. Within one build each class has one value and one
  // way of knowing, so a step's fold points are at most the classes of its
  // argument, and a tie of a minimum or maximum, which needs equal bits.
  const std::vector<std::set<uint32_t>> &possible_ways(const Tensor &t) {
    if (const auto found = possible.find(&t); found != possible.end()) return found->second;
    std::vector<std::set<uint32_t>> out(host_count(t.shape));
    std::map<std::vector<uint32_t>, uint32_t> classes;
    auto named = [&](std::vector<uint32_t> key) {
      const auto found = classes.find(key);
      return found != classes.end() ? found->second : classes.emplace(std::move(key), next_class++).first->second;
    };
    // More classes than any budget: kept as a fixed set so the count stays small.
    const auto over = [] {
      std::set<uint32_t> ways;
      for (uint32_t i = 0; i <= fold_point_cap; ++i) ways.insert(UINT32_MAX - i);
      return ways;
    };
    auto each = [&](auto element) {
      host_each(t.shape, [&](const std::vector<int> &at) {
        auto ways = element(at);
        out[host_offset(at, t.shape)] = ways.size() > fold_point_cap ? over() : std::move(ways);
      });
    };
    auto at_source = [&](size_t s, const std::vector<int> &at) -> const std::set<uint32_t> & {
      const Tensor &source = *t.src[s];
      std::vector<int> coordinate(source.shape.size());
      for (size_t d = 0; d < coordinate.size(); ++d) {
        const size_t from = at.size() - coordinate.size() + d;
        coordinate[d] = source.shape[d] == 1 ? 0 : at[from];
      }
      return possible_ways(source)[host_offset(coordinate, source.shape)];
    };
    const bool copies_one = t.op == Op::REDUCE &&
                            (t.reduction.kind == ReduceKind::Min || t.reduction.kind == ReduceKind::Max) &&
                            std::ranges::all_of(t.reduction.axes, [&](int a) { return t.src[0]->shape[static_cast<size_t>(a)] == 1; });
    if (t.op == Op::CONST) {
      const uint32_t c = named({});
      for (auto &e : out) e = {c};
    } else if (t.op == Op::RAND) {
      for (size_t i = 0; i < out.size(); ++i) out[i] = {named({static_cast<uint32_t>(i)})};
    } else if (t.op == Op::MINIMUM || t.op == Op::MAXIMUM || t.op == Op::WHERE) {
      const size_t first = t.op == Op::WHERE ? 1 : 0;
      each([&](const std::vector<int> &at) {
        const auto &a = at_source(first, at), &b = at_source(first + 1, at);
        std::set<uint32_t> ways = a;
        ways.insert(b.begin(), b.end());
        return ways;
      });
    } else if (t.op == Op::RESHAPE || t.op == Op::DETACH || copies_one) {
      out = possible_ways(*t.src[0]);
    } else if (t.op == Op::PERMUTE) {
      const auto &k = possible_ways(*t.src[0]);
      const auto &shape = t.src[0]->shape;
      host_each(shape, [&](const std::vector<int> &at) {
        std::vector<int> to(at.size());
        for (size_t d = 0; d < at.size(); ++d) to[d] = at[static_cast<size_t>(t.permutation[d])];
        out[host_offset(to, t.shape)] = k[host_offset(at, shape)];
      });
    } else if (t.op == Op::EXPAND) {
      each([&](const std::vector<int> &at) { return at_source(0, at); });
    } else if (t.op == Op::SLICE || t.op == Op::PAD) {
      const auto &k = possible_ways(*t.src[0]);
      each([&](std::vector<int> at) -> std::set<uint32_t> {
        std::vector<uint32_t> cell(at.size());
        bool outside = false;
        for (size_t d = 0; d < at.size(); ++d) {
          at[d] = t.op == Op::SLICE ? t.starts[d] + t.steps[d] * at[d] : at[d] - t.starts[d];
          const int beyond = at[d] < 0 ? at[d] : std::max(at[d] - t.src[0]->shape[d] + 1, 0);
          cell[d] = static_cast<uint32_t>(beyond);
          outside = outside || beyond != 0;
        }
        return outside ? std::set{named(cell)} : k[host_offset(at, t.src[0]->shape)];
      });
    } else if (computes_elementwise(t.op)) {
      each([&](const std::vector<int> &at) {
        for (size_t s = 0; s < t.src.size(); ++s)
          if (at_source(s, at).empty()) return std::set<uint32_t>{};
        std::vector<std::vector<uint32_t>> keys{{}};
        for (size_t s = 0; s < t.src.size(); ++s) {
          const auto &ways = at_source(s, at);
          if (keys.size() * ways.size() > fold_point_cap) return over();
          std::vector<std::vector<uint32_t>> next;
          for (const auto &key : keys)
            for (uint32_t w : ways) {
              next.push_back(key);
              next.back().push_back(w);
            }
          keys = std::move(next);
        }
        std::set<uint32_t> ways;
        for (auto &key : keys) ways.insert(named(std::move(key)));
        return ways;
      });
    } else if (known(t)) {
      for (size_t i = 0; i < out.size(); ++i) out[i] = {named({static_cast<uint32_t>(i)})};
    }
    return possible.emplace(&t, std::move(out)).first->second;
  }

  // A compiler that knows a math library call's arguments may evaluate the
  // call itself, to literal_call's value. It does so in code, not per element,
  // so a step's known arguments and the ids of how the kernel knows them are
  // one fold point however many elements share them.
  void fold(const MathFunction &f, const Value &x, const Value &y, HostTensor &out, const Tensor &result) {
    if (!track_folds || (own_math && f.c_kernel)) return;
    const auto &kx = known_elements(*x.tensor), &ky = known_elements(*y.tensor);
    using Arguments = std::pair<uint32_t, uint32_t>;
    std::map<Arguments, size_t> batch;
    HostTensor xs{{0}, {}}, ys{{0}, {}};
    auto arguments = [&](const std::vector<int> &at) {
      const float a = host_at_broadcast(x.host, at), b = host_at_broadcast(y.host, at);
      const float ka = host_at_broadcast(kx, at), kb = host_at_broadcast(ky, at);
      return std::pair{Arguments{std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)},
                       ka == read || kb == read ? std::pair{read, read} : std::pair{ka, kb}};
    };
    host_each(out.shape, [&](const std::vector<int> &at) {
      const auto [key, known_as] = arguments(at);
      if (known_as.first == read || !batch.emplace(key, xs.values.size()).second) return;
      xs.values.push_back(std::bit_cast<float>(key.first));
      ys.values.push_back(std::bit_cast<float>(key.second));
    });
    if (batch.empty()) return;
    xs.shape = ys.shape = {static_cast<int>(xs.values.size())};
    if (!literal_call) throw std::logic_error("graph fuzz: a call of known arguments needs a measured literal_call");
    const auto folded = literal_call(f, xs, ys);
    std::map<std::pair<Arguments, std::pair<float, float>>, size_t> points;
    host_each(out.shape, [&](const std::vector<int> &at) {
      const auto [key, known_as] = arguments(at);
      if (known_as.first == read) return;
      float &value = out.values[host_offset(at, out.shape)];
      const float literal = folded.values[batch.at(key)];
      if (ulps_apart(literal, value) == 0) return;
      auto point = points.find({key, known_as});
      if (point == points.end()) {
        check(fold_points < fold_point_cap, "fuzzer exceeded its 12 fold points");
        point = points.emplace(std::pair{key, known_as}, fold_points++).first;
      }
      if (point->second < folds.size() && folds[point->second]) value = literal;
      else unfolded[&result].push_back(host_offset(at, out.shape));
    });
  }

  // A step that would take more ways of knowing than the budget has left
  // takes abs instead, which every compiler evaluates exactly.
  const MathFunction &within_fold_budget(const MathFunction &f, const Value &x) {
    if (f.binary || f.name == std::string_view("abs")) return f;
    std::set<uint32_t> ways;
    for (const auto &element : possible_ways(*x.tensor)) ways.insert(element.begin(), element.end());
    if (ways.size() > fold_budget) return math_function("abs");
    fold_budget -= ways.size();
    return f;
  }

  Value math(const MathFunction &drawn, Value x) {
    const auto &f = within_fold_budget(drawn, x);
    if (f.positive) x = math(math_function("abs"), x);
    const auto y = f.binary ? input(x.host.shape) : x;
    libm = libm || f.libm;
    auto out = call(f, x.host, y.host);
    auto result = f.op(x.tensor, y.tensor);
    fold(f, x, y, out, *result);
    return add(std::move(result), std::move(out), math_bound(f, x, y.host, f.positive),
               f.name + (" " + name(x)) + (f.binary ? "," + name(y) : ""), Kind::Math);
  }

  Value softmax(const Value &x, int axis, bool log) {
    libm = true;
    const auto shifted = host_binary('-', x.host, host_reduce(x.host, ReduceKind::Max, {axis}, true));
    const auto e = call(math_function("exp"), shifted, shifted);
    const auto s = reduce_reference(e, ReduceKind::Sum, axis, true);
    auto out = log ? host_binary('-', shifted, call(math_function("log"), s, s)) : host_binary('/', e, s);
    auto bound = softmax_bound(x, axis, log, out);
    return add(log ? nn::log_softmax(x.tensor, axis) : nn::softmax(x.tensor, axis), std::move(out), std::move(bound),
               (log ? "log_softmax " : "softmax ") + name(x) + " axis=" + std::to_string(axis), Kind::Softmax);
  }

  // A pow whose exponent the renderer or compiler can see may become x*x, 1/x
  // or a square root. Each is correctly rounded, and the reference's powf
  // errs by under 1 ulp. Both are then one of the two floats around the exact
  // value, at most 1 ulp apart.
  Checked power(const Value &x, float exponent) {
    const auto before = std::pair{kinds_drawn, finite};
    const auto &f = math_function("pow");
    const auto v = add(pow(x.tensor, exponent), call(f, x.host, host_scalar(exponent)),
                       math_bound(f, x, host_scalar(exponent), false), "pow " + name(x) + " " + std::to_string(exponent),
                       Kind::Math);
    auto out = output(v, 1);
    out.libm = true;
    std::tie(kinds_drawn, finite) = before;
    return out;
  }

  Value blocked_matmul() {
    const int batch = 1 << random.below(4);
    const bool batched = batch > 1 && random.below(2);
    max_elements = static_cast<size_t>(batch) * 9 * 65;
    const auto a = batch > 1 ? input({batch, 9, 65}) : input({9, 65});
    const auto b = batched ? input({batch, 65, 8}) : input({65, 8});
    return add(matmul(a.tensor, b.tensor), host_matmul(a.host, b.host), matmul_bound(a, b),
               "matmul " + name(a) + "," + name(b), Kind::Matmul);
  }

  Value attention(const Value &current) {
    const int count = static_cast<int>(current.host.values.size());
    const int head = count % 2 == 0 && random.below(2) ? 2 : 1, keys = count / head;
    max_elements = std::max(max_elements, size_t{64} * static_cast<size_t>(std::max(keys, 2)));
    const auto q = input({64, head});
    const auto k = reshape_to(current, {keys, head});
    const auto kt = add(permute(k.tensor, {1, 0}), host_permute(k.host, {1, 0}), host_permute(k.bound, {1, 0}),
                        "transpose " + name(k), Kind::Copy);
    auto scores = add(matmul(q.tensor, kt.tensor), host_matmul(q.host, kt.host), matmul_bound(q, kt),
                      "matmul " + name(q) + "," + name(kt), Kind::Matmul);
    if (random.below(2)) scores = binary('*', scores, constant(random.below(2) ? 0.5f : 0.70710677f));
    const auto p = softmax(scores, 1, false);
    const auto v = input({keys, 1 + random.below(2)});
    return add(matmul(p.tensor, v.tensor), host_matmul(p.host, v.host), matmul_bound(p, v),
               "matmul " + name(p) + "," + name(v), Kind::Matmul);
  }

  std::vector<Checked> build(uint64_t seed, int steps) {
    const int kinds = static_cast<int>(Step::Count);
    Value current = random.below(4) ? input({1 + random.below(4), 1 + random.below(4)})
                                    : input({1, 32 + random.below(33)});
    for (int index = 0; index < steps; ++index) {
      const auto step = static_cast<Step>(index == 0 ? static_cast<int>(seed % kinds) : random.below(kinds));
      if (current.host.shape.empty()) current = reshape_to(current, {1, 1});
      const int rank = static_cast<int>(current.host.shape.size());
      const int axis = random.below(rank);
      const int rows = current.host.shape[static_cast<size_t>(axis)];
      switch (step) {
      case Step::Add:
      case Step::Subtract:
        current = binary(step == Step::Add ? '+' : '-', current, other_operand(current));
        break;
      case Step::ScaleOrMultiply:
        if (random.below(2)) {
          current = binary('/', current, constant(0.5f * static_cast<float>(1 + random.below(4))));
        } else {
          auto shape = current.host.shape;
          for (int &d : shape) if (random.below(2)) d = 1;
          current = binary('*', current, input(shape));
        }
        break;
      case Step::Reduce: {
        const bool keep = random.below(2) != 0;
        const ReduceKind kinds[] = {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Min, ReduceKind::Max};
        const Kind drawn_kinds[] = {Kind::Sum, Kind::Mean, Kind::Extremum, Kind::Extremum};
        const char *names[] = {"sum", "mean", "min", "max"};
        const int kind = random.below(4);
        current = add(reduce(current.tensor, kinds[kind], std::vector<int>{axis}, keep),
                      reduce_reference(current.host, kinds[kind], axis, keep),
                      reduce_bound(current, kinds[kind], axis, keep),
                      std::string(names[kind]) + " " + name(current) + " axis=" +
                          std::to_string(axis) + " keepdims=" + std::to_string(keep), drawn_kinds[kind]);
        break;
      }
      case Step::Matmul: {
        if (rank == 2 && current.host.shape[0] > 4)
          current = reshape_to(current, {static_cast<int>(current.host.values.size())});
        const int inner = current.host.shape.back();
        const int columns = std::max(1, std::min(4, static_cast<int>(max_elements) / inner));
        const auto rhs = input({inner, 1 + random.below(columns)});
        current = add(matmul(current.tensor, rhs.tensor), host_matmul(current.host, rhs.host),
                      matmul_bound(current, rhs), "matmul " + name(current) + "," + name(rhs), Kind::Matmul);
        break;
      }
      case Step::Layout:
        if (rank == 2 && random.below(2)) {
          current = add(permute(current.tensor, {1, 0}), host_permute(current.host, {1, 0}),
                        host_permute(current.bound, {1, 0}), "transpose " + name(current), Kind::Copy);
        } else {
          const int n = static_cast<int>(current.host.values.size());
          current = reshape_to(current, rank == 1 ? std::vector<int>{1, n} : std::vector<int>{n});
        }
        break;
      case Step::SharedBias: {
        const auto shared = binary('+', current, input({current.host.shape.back()}));
        current = binary('*', binary('+', shared, shared), constant(0.25f));
        break;
      }
      case Step::Relu:
        current = add(relu(current.tensor), host_binary('M', current.host, host_scalar(0.0f)), current.bound,
                      "relu " + name(current), Kind::Extremum);
        break;
      case Step::Select: {
        const auto other = other_operand(current);
        if (random.below(2)) {
          const auto mask = add(equal(current.tensor, other.tensor),
                                host_map(current.host, other.host, [](float x, float y) { return x == y ? 1.0f : 0.0f; }),
                                binary_bound('=', current, other), name(current) + "==" + name(other), Kind::Select);
          current = select(mask, input(current.host.shape), current);
        } else {
          const auto mask = binary('<', current, other);
          current = select(mask, current, input(current.host.shape));
        }
        break;
      }
      case Step::Extremum:
        if (random.below(2)) {
          current = binary('M', current, other_operand(current));
        } else {
          const auto other = other_operand(current);
          current = add(minimum(current.tensor, other.tensor),
                        host_map(current.host, other.host, [](float x, float y) { return x < y || x != x ? x : y; }),
                        binary_bound('m', current, other), "minimum " + name(current) + "," + name(other),
                        Kind::Extremum);
        }
        break;
      case Step::Gather: {
        const auto picks = ids_with_invalid(1 + random.below(rows), rows);
        current = add(gather(current.tensor, picks.tensor, axis), host_gather(current.host, picks.host, axis),
                      host_gather(current.bound, picks.host, axis, 0.0f),
                      "gather " + name(current) + "," + name(picks) + " axis=" + std::to_string(axis), Kind::Copy);
        break;
      }
      case Step::Scatter: {
        const auto picks = ids_with_invalid(1 + random.below(rows), rows);
        auto shape = current.host.shape;
        shape[static_cast<size_t>(axis)] = picks.host.shape[0];
        const auto rows_in = input(shape);
        const bool sum = random.below(2) != 0;
        current = add(sum ? scatter_add(current.tensor, picks.tensor, rows_in.tensor, axis)
                          : scatter(current.tensor, picks.tensor, rows_in.tensor, axis),
                      host_scatter(current.host, picks.host, rows_in.host, axis, sum),
                      scatter_bound(current, picks, rows_in, axis, sum),
                      std::string(sum ? "scatter_add " : "scatter ") + name(current) + "," + name(picks) +
                          "," + name(rows_in) + " axis=" + std::to_string(axis), sum ? Kind::Sum : Kind::Copy);
        break;
      }
      case Step::Slice: {
        const int start = random.below(rows), stop = start + 1 + random.below(rows - start);
        const int stride = 1 + random.below(2);
        const int from = random.below(2) ? start - rows : start;
        current = add(slice(current.tensor, axis, from, stop, stride),
                      host_slice(current.host, axis, from, stop, stride), host_slice(current.bound, axis, from, stop, stride),
                      "slice " + name(current) + " axis=" + std::to_string(axis) + " " + std::to_string(from) +
                          ":" + std::to_string(stop) + ":" + std::to_string(stride), Kind::Copy);
        break;
      }
      case Step::Pad: {
        std::vector<std::pair<int, int>> widths(static_cast<size_t>(rank));
        size_t count = 1;
        for (size_t d = 0; d < widths.size(); ++d) {
          widths[d] = {random.below(2), random.below(2)};
          count *= static_cast<size_t>(current.host.shape[d] + widths[d].first + widths[d].second);
        }
        if (count > max_elements) widths.assign(widths.size(), {0, 0});
        const float fill = random.below(2) ? 0.0f : -1.5f;
        current = add(pad(current.tensor, widths, fill), host_pad(current.host, widths, fill),
                      host_pad(current.bound, widths, 0.0f),
                      "pad " + name(current) + " fill=" + std::to_string(fill), Kind::Copy);
        break;
      }
      case Step::Random: {
        const float seed_value = static_cast<float>(random.below(1000));
        const auto stream = static_cast<std::uint32_t>(random.below(4));
        const auto uniform = add(stateless_uniform(tensor(seed_value), current.host.shape, stream),
                                 host_uniform(seed_value, stream, current.host.shape), zero_bound(current.host.shape),
                                 "uniform seed=" + std::to_string(seed_value) + " stream=" + std::to_string(stream),
                                 Kind::Random);
        current = binary('+', current, uniform);
        break;
      }
      case Step::Conv: {
        const auto &shape = current.host.shape;
        const auto x = reshape_to(current, rank == 1 ? std::vector<int>{1, 1, 1, shape[0]}
                                           : random.below(2) ? std::vector<int>{1, 1, shape[0], shape[1]}
                                                             : std::vector<int>{1, shape[0], 1, shape[1]});
        const int channels = x.host.shape[1];
        const int groups = channels > 1 && random.below(2) ? channels : 1;
        int filters = groups == 1 ? 1 + random.below(3) : channels;
        HostAxis axes[2]{{1}, {1}};
        for (int d = 0; d < 2; ++d) {
          auto &a = axes[d];
          a.stride = 1 + random.below(2);
          a.padding = random.below(2);
          a.dilation = 1 + random.below(2);
          a.kernel = 1 + random.below(std::min(3, (x.host.shape[2 + d] + 2 * a.padding - 1) / a.dilation + 1));
        }
        const auto taps = static_cast<size_t>(channels / groups * axes[0].kernel * axes[1].kernel);
        const auto out = static_cast<size_t>(axes[0].out(x.host.shape[2]) * axes[1].out(x.host.shape[3]));
        if (filters * std::max(taps, out) > max_elements) {
          filters = groups == 1 ? 1 : channels;
          for (auto &a : axes) a = {1, a.stride};
        }
        const auto weight = input({filters, channels / groups, axes[0].kernel, axes[1].kernel});
        const bool biased = random.below(2) != 0;
        const auto bias = biased ? input({filters}) : weight;
        auto pair = [](int h, int w) { return std::to_string(h) + "," + std::to_string(w); };
        const auto y = add(nn::conv2d(x.tensor, weight.tensor, biased ? bias.tensor : nullptr,
                                      {axes[0].stride, axes[1].stride}, {axes[0].padding, axes[1].padding},
                                      {axes[0].dilation, axes[1].dilation}, groups),
                           conv_reference(x.host, weight.host, biased ? &bias.host : nullptr, axes[0], axes[1], groups),
                           conv_bound(x, weight, biased ? &bias : nullptr, axes[0], axes[1], groups),
                           "conv2d " + name(x) + "," + name(weight) + (biased ? "," + name(bias) : "") +
                               " stride=" + pair(axes[0].stride, axes[1].stride) +
                               " padding=" + pair(axes[0].padding, axes[1].padding) +
                               " dilation=" + pair(axes[0].dilation, axes[1].dilation) +
                               " groups=" + std::to_string(groups), Kind::Conv);
        current = reshape_to(y, {y.host.shape[1] * y.host.shape[2], y.host.shape[3]});
        break;
      }
      case Step::Math:
        current = math(math_functions[random.below(static_cast<int>(std::size(math_functions)))], current);
        break;
      case Step::Softmax:
        current = softmax(current, rows == 1 && rank == 2 ? 1 - axis : axis, random.below(2) != 0);
        break;
      case Step::ConstantPower: {
        const float exponents[] = {2.0f, -1.0f, 0.5f, 3.0f, 1.5f};
        side_outputs.push_back(power(current, exponents[random.below(5)]));
        break;
      }
      case Step::Wide:
        for (int inputs = 7 + random.below(4); inputs > 0; --inputs)
          current = binary('+', current, input(current.host.shape));
        break;
      case Step::Attention:
        current = attention(current);
        break;
      case Step::Count:
        break;
      }
      families |= 1u << static_cast<int>(step);
    }
    auto outputs = side_outputs;
    outputs.push_back(output(current, 0));
    return outputs;
  }
};

inline std::vector<Checked> build_case(Graph &graph, bool blocked, uint64_t seed, uint64_t steps) {
  if (blocked) return {graph.output(graph.blocked_matmul(), 0)};
  return graph.build(seed, static_cast<int>(steps));
}

inline void c_kernel_math(Graph &g) { g.own_math = true; }

using Build = std::function<std::vector<Checked>(Graph &)>;

inline std::vector<std::vector<std::vector<float>>> choice_references(
    uint64_t seed, const Build &build, const std::vector<std::vector<size_t>> &orders,
    const std::function<void(Graph &)> &prepare = {}) {
  std::vector<std::vector<std::vector<float>>> references;
  for (std::vector<bool> folds;;) {
    std::ostringstream discard;
    Graph graph{HostRandom(seed), {}, discard};
    if (prepare) prepare(graph);
    graph.sum_orders = orders;
    graph.folds = folds;
    const auto outputs = build(graph);
    references.resize(outputs.size());
    for (size_t k = 0; k < outputs.size(); ++k) references[k].push_back(outputs[k].value.host.values);
    folds.resize(graph.fold_points);
    while (!folds.empty() && folds.back()) folds.pop_back();
    if (folds.empty()) return references;
    folds.back() = true;
  }
}

inline Build case_builder(bool blocked, uint64_t seed, uint64_t steps) {
  return [=](Graph &graph) { return build_case(graph, blocked, seed, steps); };
}

inline Build padded_row_sum(const MathFunction &f, float c, int rows, int n) {
  return [=, &f](Graph &g) {
    g.max_elements = static_cast<size_t>(rows * (n + 2));
    const auto x = g.input({rows, n});
    const std::vector<std::pair<int, int>> widths{{0, 0}, {1, 1}};
    const auto padded = g.add(pad(x.tensor, widths, c), host_pad(x.host, widths, c), host_pad(x.bound, widths, 0.0f),
                              "pad " + Graph::name(x), Kind::Copy);
    const auto terms = g.math(f, padded);
    return std::vector{g.output(g.add(sum(terms.tensor, {1}, true), g.reduce_reference(terms.host, ReduceKind::Sum, 1, true),
                                      reduce_bound(terms, ReduceKind::Sum, 1, true), "sum " + Graph::name(terms), Kind::Sum),
                                0)};
  };
}

struct LiteralCache {
  std::function<std::vector<float>(const MathFunction &, const HostTensor &x, const HostTensor &y)> run;
  std::map<std::tuple<std::string, uint32_t, uint32_t>, float> values;
  HostTensor operator()(const MathFunction &f, const HostTensor &x, const HostTensor &y) {
    auto key = [&](float a, float b) { return std::tuple{std::string(f.name), std::bit_cast<uint32_t>(a), std::bit_cast<uint32_t>(b)}; };
    HostTensor missing_x{{0}, {}}, missing_y{{0}, {}};
    std::set<std::tuple<std::string, uint32_t, uint32_t>> asked;
    for (size_t i = 0; i < x.values.size(); ++i) {
      const float a = x.values[i], b = host_at_broadcast(y, {static_cast<int>(i)});
      if (values.contains(key(a, b)) || !asked.insert(key(a, b)).second) continue;
      missing_x.values.push_back(a);
      missing_y.values.push_back(b);
    }
    if (!missing_x.values.empty()) {
      missing_x.shape = missing_y.shape = {static_cast<int>(missing_x.values.size())};
      const auto literal = run(f, missing_x, missing_y);
      check(literal.size() == missing_x.values.size(), std::string(f.name) + ": one literal value per argument");
      for (size_t i = 0; i < literal.size(); ++i) values[key(missing_x.values[i], missing_y.values[i])] = literal[i];
    }
    HostTensor out{x.shape, {}};
    for (size_t i = 0; i < x.values.size(); ++i)
      out.values.push_back(values.at(key(x.values[i], host_at_broadcast(y, {static_cast<int>(i)}))));
    return out;
  }
};

inline std::vector<float> input_values() {
  std::vector<float> x;
  for (int k = -1000; k <= 1000; ++k) x.push_back(static_cast<float>(k) / 7.0f / 64.0f);
  return x;
}

inline std::pair<HostTensor, HostTensor> probe_arguments(const MathFunction &f) {
  HostTensor x{{2001}, input_values()};
  if (f.positive) for (float &v : x.values) v = std::fabs(v) + 0.25f;
  return {x, f.binary ? HostTensor{x.shape, std::vector<float>(x.values.size(), 1.5f)} : x};
}

struct MeasuredFolds {
  std::vector<size_t> differ;
  size_t rounded = 0;
  // A differing argument, one whose literal value is not correctly rounded if there is one.
  std::optional<size_t> example;
};

inline MeasuredFolds measure_folds(const MathFunction &f, const HostTensor &x, const HostTensor &y,
                                   const std::vector<float> &literal, const std::vector<float> &read) {
  MeasuredFolds m;
  for (size_t i = 0; i < literal.size(); ++i) {
    if (ulps_apart(literal[i], read[i]) == 0) continue;
    m.differ.push_back(i);
    const bool correct = literal[i] == static_cast<float>(f.in_double(x.values[i], y.values[i]));
    m.rounded += correct;
    if (!m.example || (!correct && literal[*m.example] == static_cast<float>(f.in_double(x.values[*m.example], y.values[*m.example]))))
      m.example = i;
  }
  return m;
}

inline std::vector<float> literal_values(LiteralCache &literals, const MathFunction &f, const HostTensor &x,
                                         const HostTensor &y, size_t chunk) {
  std::vector<float> out;
  for (size_t at = 0; at < x.values.size(); at += chunk) {
    const auto end = std::min(x.values.size(), at + chunk);
    const HostTensor px{{static_cast<int>(end - at)}, {x.values.begin() + static_cast<ptrdiff_t>(at), x.values.begin() + static_cast<ptrdiff_t>(end)}};
    const HostTensor py{px.shape, {y.values.begin() + static_cast<ptrdiff_t>(at), y.values.begin() + static_cast<ptrdiff_t>(end)}};
    const auto values = literals(f, px, py).values;
    out.insert(out.end(), values.begin(), values.end());
  }
  return out;
}

inline std::vector<std::vector<size_t>> planned_sum_orders(const KernelPlan &plan, const Graph &graph) {
  std::vector<std::vector<size_t>> orders(graph.choice_tensor_ids.size());
  std::vector<bool> planned(orders.size());
  const auto rows = row_groups(plan);
  for (size_t i = 0; i < plan.stages.size(); ++i) {
    const StagePlan &stage = plan.stages[i];
    if (!reassociates(stage)) continue;
    check(stage.schedule.kind != ScheduleKind::WgslAttention, "a WGSL attention's sum order is not modeled");
    const bool tree = stage.schedule.kind == ScheduleKind::CudaTreeRow;
    std::vector<size_t> groups;
    for (const Transform &t : (tree ? tree_reduction_schedule(stage.schedule.row_threads) : stage.schedule).transforms)
      if (t.kind == TransformKind::Group) groups.push_back(static_cast<size_t>(t.amount));
    std::vector<const IOp *> reductions;
    if (tree) {
      for (const auto &r : rows[i].value().reductions)
        if (r->reduction.kind == ReduceKind::Sum || r->reduction.kind == ReduceKind::Mean) reductions.push_back(r.get());
    } else {
      reductions.push_back(stage.compute.get());
    }
    for (const IOp *r : reductions) {
      const auto point = std::ranges::find(graph.choice_tensor_ids, r->id);
      check(point != graph.choice_tensor_ids.end(), "the plan reorders a sum that is no choice point: IOp " +
                                                 std::to_string(r->id));
      const auto p = static_cast<size_t>(point - graph.choice_tensor_ids.begin());
      check(!planned[p] || orders[p] == groups, "two stages add one sum in different orders");
      orders[p] = groups;
      planned[p] = true;
    }
  }
  return orders;
}

inline uint64_t number(const std::string &s) {
  uint64_t n = 0;
  auto result = std::from_chars(s.data(), s.data() + s.size(), n);
  check(result.ec == std::errc{} && result.ptr == s.data() + s.size(), "invalid integer: " + s);
  return n;
}

inline void write(const std::filesystem::path &path, const std::string &content) {
  std::ofstream out(path);
  out << content;
  check(static_cast<bool>(out), "could not write " + path.string());
}

#endif
