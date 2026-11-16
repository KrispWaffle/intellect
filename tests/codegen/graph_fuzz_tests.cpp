#include "intellect.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>

namespace fs = std::filesystem;
namespace {
std::string hex(float x) {
  std::ostringstream out;
  out << std::hex << std::setw(8) << std::setfill('0') << std::bit_cast<uint32_t>(x);
  return out.str();
}

using TensorPtr = std::shared_ptr<Tensor>;
struct Value {
  TensorPtr tensor;
  HostTensor host;
  size_t id;
};

uint64_t ulps_apart(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b) ? 0 : UINT64_MAX;
  auto order = [](float x) {
    const auto bits = std::bit_cast<int32_t>(x);
    return bits >= 0 ? int64_t{bits} : -int64_t{bits & 0x7fffffff} - 1;
  };
  const int64_t d = order(a) - order(b);
  return static_cast<uint64_t>(d < 0 ? -d : d);
}

uint64_t max_ulps(const std::vector<float> &actual, const std::vector<float> &expected) {
  if (actual.size() != expected.size()) return UINT64_MAX;
  uint64_t worst = 0;
  for (size_t i = 0; i < actual.size(); ++i) worst = std::max(worst, ulps_apart(actual[i], expected[i]));
  return worst;
}

void compare(const std::vector<float> &actual, const std::vector<float> &expected, uint64_t ulps,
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

struct MathFunction {
  const char *name;
  TensorPtr (*op)(const TensorPtr &, const TensorPtr &);
  float (*host)(float, float);
  bool positive, binary, libm;
};

// The host functions are the float overloads, so they call the same libm
// functions as C and LLVM kernels do in this process.
constexpr MathFunction math_functions[] = {
  {"exp", [](const TensorPtr &x, const TensorPtr &) { return exp(x); }, [](float x, float) { return std::exp(x); }, false, false, true},
  {"log", [](const TensorPtr &x, const TensorPtr &) { return log(x); }, [](float x, float) { return std::log(x); }, true, false, true},
  {"tanh", [](const TensorPtr &x, const TensorPtr &) { return tanh(x); }, [](float x, float) { return std::tanh(x); }, false, false, true},
  {"erf", [](const TensorPtr &x, const TensorPtr &) { return erf(x); }, [](float x, float) { return std::erf(x); }, false, false, true},
  {"sin", [](const TensorPtr &x, const TensorPtr &) { return sin(x); }, [](float x, float) { return std::sin(x); }, false, false, true},
  {"cos", [](const TensorPtr &x, const TensorPtr &) { return cos(x); }, [](float x, float) { return std::cos(x); }, false, false, true},
  {"sqrt", [](const TensorPtr &x, const TensorPtr &) { return sqrt(x); }, [](float x, float) { return std::sqrt(x); }, true, false, false},
  {"abs", [](const TensorPtr &x, const TensorPtr &) { return abs(x); }, [](float x, float) { return std::fabs(x); }, false, false, false},
  {"pow", [](const TensorPtr &x, const TensorPtr &y) { return pow(x, y); }, [](float x, float y) { return std::pow(x, y); }, true, true, true},
};

const MathFunction &math_function(std::string_view name) {
  for (const auto &f : math_functions)
    if (f.name == name) return f;
  throw std::logic_error("no math function " + std::string(name));
}

enum class Step {
  Add, Subtract, ScaleOrMultiply, Reduce, Matmul, Layout, SharedBias, Relu,
  Select, Extremum, Gather, Scatter, Slice, Pad, Random, Conv, Math, Softmax, ConstantPower, Count
};
constexpr const char *step_names[] = {
  "add", "subtract", "scale-or-multiply", "reduce", "matmul", "layout", "shared-bias", "relu", "select",
  "extremum", "gather", "scatter", "slice", "pad", "random", "conv", "math", "softmax", "constant-power"};
static_assert(std::size(step_names) == static_cast<size_t>(Step::Count));

struct Checked {
  Value value;
  uint64_t ulps;
  bool libm;
};

struct Graph {
  HostRandom random;
  std::vector<Value> values;
  std::ostream &trace;
  size_t max_elements = 64;
  std::vector<Checked> side_outputs;
  bool libm = false;
  uint32_t families = 0, sequential_sums = 0;
  int choice_points = 0;

  Value add(TensorPtr tensor, HostTensor host, const std::string &operation) {
    check(host.values.size() <= max_elements, "fuzzer exceeded its element budget");
    check(tensor->shape == host.shape, operation + ": reference shape mismatch");
    Value value{std::move(tensor), std::move(host), values.size()};
    trace << 'v' << value.id << " = " << operation << " shape=[";
    for (int d : value.host.shape) trace << d << ',';
    trace << "] reference=[";
    for (float x : value.host.values) trace << x << ',';
    trace << "]\n" << std::flush;
    values.push_back(value);
    return value;
  }

  Value input(std::vector<int> shape) {
    HostTensor host{std::move(shape), {}};
    host.values.resize(host_count(host.shape));
    for (float &v : host.values) v = random.value() / 64.0f;
    auto t = std::make_shared<Tensor>(host.shape, host.values);
    return add(std::move(t), std::move(host), "input");
  }

  Value ids_with_invalid(int count, int rows) {
    HostTensor host{{count}, {}};
    for (int i = 0; i < count; ++i) {
      const float invalid[] = {-1.0f, static_cast<float>(rows), 0.5f};
      host.values.push_back(random.below(8) ? static_cast<float>(random.below(rows)) : invalid[random.below(3)]);
    }
    auto t = std::make_shared<Tensor>(host.shape, host.values);
    return add(std::move(t), std::move(host), "ids");
  }

  static std::string name(const Value &v) { return "v" + std::to_string(v.id); }

  Value binary(char op, const Value &a, const Value &b) {
    TensorPtr t;
    if (op == '+') t = a.tensor + b.tensor;
    else if (op == '-') t = a.tensor - b.tensor;
    else if (op == '*') t = a.tensor * b.tensor;
    else if (op == '/') t = a.tensor / b.tensor;
    else if (op == '<') t = less(a.tensor, b.tensor);
    else t = maximum(a.tensor, b.tensor);
    return add(std::move(t), host_binary(op, a.host, b.host), name(a) + op + name(b));
  }

  Value select(const Value &mask, const Value &chosen, const Value &otherwise) {
    return add(where(mask.tensor, chosen.tensor, otherwise.tensor), host_where(mask.host, chosen.host, otherwise.host),
               "where " + name(mask) + "," + name(chosen) + "," + name(otherwise));
  }

  Value constant(float x) { return add(tensor(x), host_scalar(x), "constant " + std::to_string(x)); }

  Value reshape_to(const Value &a, std::vector<int> shape) {
    auto host = a.host;
    host.shape = shape;
    return add(reshape(a.tensor, shape), std::move(host), "reshape " + name(a));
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

  HostTensor reduce_reference(const HostTensor &a, ReduceKind kind, int axis, bool keep) {
    const auto later = a.shape.begin() + axis + 1;
    if (!libm || (kind != ReduceKind::Sum && kind != ReduceKind::Mean) || a.shape[static_cast<size_t>(axis)] < 32 ||
        std::any_of(later, a.shape.end(), [](int d) { return d != 1; }))
      return host_reduce(a, kind, {axis}, keep);
    check(choice_points < 16, "fuzzer exceeded its sum choice points");
    const bool split = host_split_sums, sequential = sequential_sums >> choice_points++ & 1u;
    host_split_sums = split && !sequential;
    auto out = host_reduce(a, kind, {axis}, keep);
    host_split_sums = split;
    return out;
  }

  Value math(const MathFunction &f, Value x) {
    if (f.positive) x = math(math_function("abs"), x);
    const auto y = f.binary ? input(x.host.shape) : x;
    libm = libm || f.libm;
    return add(f.op(x.tensor, y.tensor), host_map(x.host, y.host, f.host),
               f.name + (" " + name(x)) + (f.binary ? "," + name(y) : ""));
  }

  Value softmax(const Value &x, int axis, bool log) {
    libm = true;
    const auto shifted = host_binary('-', x.host, host_reduce(x.host, ReduceKind::Max, {axis}, true));
    const auto e = host_map(shifted, shifted, math_function("exp").host);
    const auto s = reduce_reference(e, ReduceKind::Sum, axis, true);
    return add(log ? nn::log_softmax(x.tensor, axis) : nn::softmax(x.tensor, axis),
               log ? host_binary('-', shifted, host_map(s, s, math_function("log").host)) : host_binary('/', e, s),
               (log ? "log_softmax " : "softmax ") + name(x) + " axis=" + std::to_string(axis));
  }

  // A pow whose exponent the C or LLVM compiler can see may become x*x, 1/x or
  // a square root. Each is correctly rounded and glibc's powf errs by under
  // 1 ulp. Both are then one of the two floats around the exact value, at
  // most 1 ulp apart.
  Checked power(const Value &x, float exponent) {
    return {add(pow(x.tensor, exponent), host_map(x.host, host_scalar(exponent), math_function("pow").host),
                "pow " + name(x) + " " + std::to_string(exponent)),
            1, true};
  }

  Value blocked_matmul() {
    max_elements = 9 * 65;
    const auto a = input({9, 65}), b = input({65, 8});
    return add(matmul(a.tensor, b.tensor), host_matmul(a.host, b.host),
               "matmul " + name(a) + "," + name(b));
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
        const char *names[] = {"sum", "mean", "min", "max"};
        const int kind = random.below(4);
        current = add(reduce(current.tensor, kinds[kind], std::vector<int>{axis}, keep),
                      reduce_reference(current.host, kinds[kind], axis, keep),
                      std::string(names[kind]) + " " + name(current) + " axis=" +
                          std::to_string(axis) + " keepdims=" + std::to_string(keep));
        break;
      }
      case Step::Matmul: {
        if (rank == 2 && current.host.shape[0] > 4)
          current = reshape_to(current, {static_cast<int>(current.host.values.size())});
        const int inner = current.host.shape.back();
        const int columns = std::max(1, std::min(4, static_cast<int>(max_elements) / inner));
        const auto rhs = input({inner, 1 + random.below(columns)});
        current = add(matmul(current.tensor, rhs.tensor), host_matmul(current.host, rhs.host),
                      "matmul " + name(current) + "," + name(rhs));
        break;
      }
      case Step::Layout:
        if (rank == 2 && random.below(2)) {
          current = add(permute(current.tensor, {1, 0}), host_permute(current.host, {1, 0}),
                        "transpose " + name(current));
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
        current = add(relu(current.tensor), host_binary('M', current.host, host_scalar(0.0f)),
                      "relu " + name(current));
        break;
      case Step::Select: {
        const auto other = other_operand(current);
        if (random.below(2)) {
          const auto mask = add(equal(current.tensor, other.tensor),
                                host_map(current.host, other.host, [](float x, float y) { return x == y ? 1.0f : 0.0f; }),
                                name(current) + "==" + name(other));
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
                        "minimum " + name(current) + "," + name(other));
        }
        break;
      case Step::Gather: {
        const auto picks = ids_with_invalid(1 + random.below(rows), rows);
        current = add(gather(current.tensor, picks.tensor, axis), host_gather(current.host, picks.host, axis),
                      "gather " + name(current) + "," + name(picks) + " axis=" + std::to_string(axis));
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
                      std::string(sum ? "scatter_add " : "scatter ") + name(current) + "," + name(picks) +
                          "," + name(rows_in) + " axis=" + std::to_string(axis));
        break;
      }
      case Step::Slice: {
        const int start = random.below(rows), stop = start + 1 + random.below(rows - start);
        const int stride = 1 + random.below(2);
        const int from = random.below(2) ? start - rows : start;
        current = add(slice(current.tensor, axis, from, stop, stride),
                      host_slice(current.host, axis, from, stop, stride),
                      "slice " + name(current) + " axis=" + std::to_string(axis) + " " + std::to_string(from) +
                          ":" + std::to_string(stop) + ":" + std::to_string(stride));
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
                      "pad " + name(current) + " fill=" + std::to_string(fill));
        break;
      }
      case Step::Random: {
        const float seed_value = static_cast<float>(random.below(1000));
        const auto stream = static_cast<std::uint32_t>(random.below(4));
        const auto drawn = add(stateless_uniform(tensor(seed_value), current.host.shape, stream),
                               host_uniform(seed_value, stream, current.host.shape),
                               "uniform seed=" + std::to_string(seed_value) + " stream=" + std::to_string(stream));
        current = binary('+', current, drawn);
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
                           host_conv2d(x.host, weight.host, biased ? &bias.host : nullptr, axes[0], axes[1], groups),
                           "conv2d " + name(x) + "," + name(weight) + (biased ? "," + name(bias) : "") +
                               " stride=" + pair(axes[0].stride, axes[1].stride) +
                               " padding=" + pair(axes[0].padding, axes[1].padding) +
                               " dilation=" + pair(axes[0].dilation, axes[1].dilation) +
                               " groups=" + std::to_string(groups));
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
      case Step::Count:
        break;
      }
      families |= 1u << static_cast<int>(step);
    }
    auto outputs = side_outputs;
    outputs.push_back({current, 0, libm});
    return outputs;
  }
};

std::vector<Checked> build_case(Graph &graph, bool blocked, uint64_t seed, uint64_t steps) {
  if (blocked) return {{graph.blocked_matmul(), 0, false}};
  return graph.build(seed, static_cast<int>(steps));
}

std::vector<std::vector<std::vector<float>>> split_sum_references(bool blocked, uint64_t seed, uint64_t steps,
                                                                   int choice_points) {
  HostSplitSums sums;
  std::vector<std::vector<std::vector<float>>> references;
  for (uint32_t mask = 0; mask < 1u << choice_points; ++mask) {
    std::ostringstream discard;
    Graph graph{HostRandom(seed), {}, discard};
    graph.sequential_sums = mask;
    const auto outputs = build_case(graph, blocked, seed, steps);
    references.resize(outputs.size());
    for (size_t k = 0; k < outputs.size(); ++k) references[k].push_back(outputs[k].value.host.values);
  }
  return references;
}

std::vector<float> execute(GeneratedKernel generated, const fs::path &compiler, const fs::path &directory,
                           const std::string &context) {
  JitOptions jit;
  jit.compiler = compiler;
  jit.work_root = directory;
  jit.compile_timeout = std::chrono::seconds(20);
  return run_poisoned(JitKernel::compile(std::move(generated), jit), context);
}

std::string wrong_libm(std::string source, const std::string &function, int arity, int ulps) {
  std::string types, parameters, arguments;
  for (int i = 0; i < arity; ++i) {
    const std::string separator = i ? ", " : "", a = "a" + std::to_string(i);
    types += separator + "float";
    parameters += separator + "float " + a;
    arguments += separator + a;
  }
  std::string result = function + "(" + arguments + ")";
  for (int i = 0; i < ulps; ++i) result = "nextafterf(" + result + ", __builtin_inff())";
  size_t calls = 0;
  for (size_t at = source.find(function + "("); at != std::string::npos; at = source.find(function + "(", at)) {
    source.insert(at, "wrong_");
    at += 6 + function.size();
    ++calls;
  }
  check(calls > 0, "the kernel calls " + function);
  return "float " + function + "(" + types + ");\nfloat nextafterf(float, float);\nstatic float wrong_" + function +
         "(" + parameters + ") { return " + result + "; }\n" + source;
}

void rejection_cases(const fs::path &root, const fs::path &cc, const fs::path &clang) {
  const auto directory = root / "rejections";
  fs::create_directories(directory);
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9);
  Graph graph{HostRandom(20261115), {}, trace};
  graph.max_elements = 80;
  auto caught = [&](const std::string &family, const Value &kernel, genType backend, uint64_t ulps,
                    const std::string &function = {}, int arity = 0, int wrong_ulps = 0) {
    GenerateOptions go;
    go.backend = backend;
    go.schedule = ScheduleMode::Baseline;
    auto generated = generate(kernel.tensor, go);
    if (!function.empty()) generated.source = wrong_libm(generated.source, function, arity, wrong_ulps);
    const auto context = family + " rejection case";
    const auto actual = execute(std::move(generated), backend == genType::LLVM ? clang : cc, directory, context);
    std::cout << context << ": " << max_ulps(actual, kernel.host.values) << " ulps from the reference" << std::endl;
    rejects([&] { compare(actual, kernel.host.values, ulps, context); }, context + " caught");
  };
  const auto &absolute = math_function("abs");
  const auto x = graph.math(absolute, graph.input({1, 4, 4, 4})), w = graph.math(absolute, graph.input({2, 4, 3, 3}));
  auto half = [](const Value &v, int from) { return slice(v.tensor, 1, from, from + 2, 1); };
  const auto split = graph.add(nn::conv2d(half(x, 0), half(w, 0)) + nn::conv2d(half(x, 2), half(w, 2)),
                               host_conv2d(x.host, w.host, nullptr, {3}, {3}, 1),
                               "conv2d " + Graph::name(x) + "," + Graph::name(w) + " summed over two channel halves");
  caught("conv c", split, genType::C, 0);
  caught("conv asm", split, genType::ASM, 0);
  if (!clang.empty()) caught("conv llvm", split, genType::LLVM, 0);
  caught("math", graph.math(math_function("exp"), graph.input({1, 32})), genType::C, 0, "expf", 1, 1);
  caught("softmax", graph.softmax(graph.input({2, 40}), 1, false), genType::C, 0, "expf", 1, 1);
  const auto power = graph.power(graph.input({1, 32}), 2.0f);
  caught("constant-power", power.value, genType::C, power.ulps, "powf", 2, 2);
}

uint64_t number(const std::string &s) {
  uint64_t n = 0;
  auto result = std::from_chars(s.data(), s.data() + s.size(), n);
  check(result.ec == std::errc{} && result.ptr == s.data() + s.size(), "invalid integer: " + s);
  return n;
}

void write(const fs::path &path, const std::string &content) {
  std::ofstream out(path);
  out << content;
  check(static_cast<bool>(out), "could not write " + path.string());
}
}

int main(int argc, char **argv) {
  try {
    uint64_t seed = 20261023, cases = 16, steps = 8;
    fs::path root, cc, clang;
    bool require_llvm = false, require_families = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--require-llvm") require_llvm = true;
      else if (arg == "--require-families") require_families = true;
      else if (i + 1 < argc && arg == "--seed") seed = number(argv[++i]);
      else if (i + 1 < argc && arg == "--cases") cases = number(argv[++i]);
      else if (i + 1 < argc && arg == "--steps") steps = number(argv[++i]);
      else if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else if (i + 1 < argc && arg == "--cc") cc = argv[++i];
      else if (i + 1 < argc && arg == "--clang") clang = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + arg);
    }
    check(cases >= 1 && cases <= 128 && steps >= 1 && steps <= 16,
          "bounds: --cases 1..128, --steps 1..16");
    check(!root.empty() && !cc.empty(), "--work-root and --cc are required");
    check(!require_llvm || !clang.empty(), "required LLVM compiler absent");
    root = fs::absolute(root);
    const float above_one = std::nextafter(1.0f, 2.0f);
    rejects([&] { compare({2}, {1}, 0, "negative control"); }, "wrong value detected");
    rejects([&] { compare({std::numeric_limits<float>::quiet_NaN()}, {0}, 0, "negative control"); }, "NaN detected");
    rejects([&] { compare({above_one}, {1}, 0, "negative control"); }, "one-ulp difference detected");
    rejects([&] { compare({-0.0f}, {0}, 0, "negative control"); }, "zero's sign detected");
    compare({std::numeric_limits<float>::quiet_NaN()}, {-std::numeric_limits<float>::quiet_NaN()}, 0,
            "any NaN matches NaN");
    compare({above_one}, {1}, 1, "one ulp within one ulp");
    rejects([&] { compare({std::nextafter(above_one, 2.0f)}, {1}, 1, "negative control"); },
            "two-ulp difference detected at one ulp");
    rejection_cases(root, cc, clang);
    constexpr int kinds = static_cast<int>(Step::Count);
    size_t runs = 0, asm_rejections = 0, choice_points = 0, family_graphs[kinds]{}, split_graphs = 0;
    for (uint64_t index = 0; index <= cases; ++index) {
      const bool blocked = index == cases;
      const uint64_t case_seed = blocked ? seed : seed + index;
      const std::string case_name = (blocked ? "blocked-matmul-seed-" : "seed-") + std::to_string(case_seed);
      auto directory = root / case_name;
      fs::create_directories(directory);
      std::cout << "Graph " << case_name << " steps=" << steps << " artifacts=" << directory.string() << std::endl;
      std::ofstream trace(directory / "graph.txt");
      trace << std::setprecision(9) << "--seed " << case_seed << " --cases 1 --steps " << steps << '\n';
      Graph graph{HostRandom(case_seed), {}, trace};
      const auto outputs = build_case(graph, blocked, case_seed, steps);
      check(static_cast<bool>(trace), "could not write graph trace");
      choice_points += static_cast<size_t>(graph.choice_points);
      for (int f = 0; f < kinds; ++f) family_graphs[f] += graph.families >> f & 1u;
      const auto split = split_sum_references(blocked, case_seed, steps, graph.choice_points);
      bool splits = false;
      for (auto backend : {genType::C, genType::ASM, genType::LLVM}) {
        if (backend == genType::LLVM && clang.empty()) continue;
        for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          for (bool optimize : {false, true}) for (size_t k = 0; k < outputs.size(); ++k) {
            const auto &output = outputs[k];
            std::string name = backend == genType::C ? "c" : backend == genType::ASM ? "asm" : "llvm";
            name += schedule == ScheduleMode::Baseline ? "-baseline" : "-default";
            name += optimize ? "-optimized" : "-unoptimized";
            if (k + 1 < outputs.size()) name += "-" + Graph::name(output.value);
            const std::string context = case_name + " " + name;
            std::cout << context << std::endl;
            GenerateOptions go;
            go.backend = backend; go.schedule = schedule; go.optimize = optimize;
            if (backend == genType::ASM && output.libm) {
              const auto message = rejects([&] { generate(output.value.tensor, go); }, context + " math library call");
              check(message.find("x86 assembly backend does not support") != std::string::npos,
                    context + ": rejected for another reason: " + message);
              ++asm_rejections;
              continue;
            }
            auto generated = generate(output.value.tensor, go);
            splits = splits || std::ranges::any_of(generated.plan.stages, [](const StagePlan &stage) {
              return loop_nest(stage).partials() > 1;
            });
            if (blocked) {
              check(generated.plan.stages.size() == 1, context + " one matmul stage");
              const auto &stage = generated.plan.stages[0];
              const int width = schedule == ScheduleMode::Baseline ? 0 :
                  backend == genType::C || backend == genType::LLVM ? 8 : 0;
              check(stage.schedule == (width ? unroll_flat(width) : StageSchedule{}),
                    context + " automatic matmul block");
            }
            write(directory / (name + ".source.txt"), generated.source);
            write(directory / (name + ".plan.txt"), pretty_print_plan(generated.plan));
            const auto actual = execute(std::move(generated), backend == genType::LLVM ? clang : cc, directory, context);
            const bool default_split_sums = schedule == ScheduleMode::Default && backend != genType::ASM;
            const auto candidates = default_split_sums ? split[k] : std::vector<std::vector<float>>{output.value.host.values};
            compare(actual, *std::ranges::min_element(candidates, {}, [&](const auto &e) { return max_ulps(actual, e); }),
                    output.ulps, context + " reference");
            ++runs;
          }
        }
      }
      split_graphs += splits;
    }
    if (clang.empty()) std::cout << "LLVM variants not run: no --clang supplied\n";
    std::cout << "Graphs per family:";
    for (int f = 0; f < kinds; ++f) std::cout << ' ' << step_names[f] << '=' << family_graphs[f];
    std::cout << '\n';
    std::cout << "Graphs whose Default plan splits a sum: " << split_graphs << '\n';
    for (int f = 0; f < kinds; ++f)
      check(!require_families || family_graphs[f] > 0, std::string("no graph drew ") + step_names[f]);
    check(!require_families || split_graphs > 0, "no graph's Default plan split a sum");
    std::cout << "Graph fuzz: " << cases << " small graphs + 1 blocked matmul, " << runs
              << " native executions, " << asm_rejections << " asm variants rejected for calling the math library, "
              << choice_points << " sum choice points, " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Graph fuzz failure: " << e.what() << '\n';
    return 1;
  }
}
