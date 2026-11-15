#include "intellect.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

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

void compare(const std::vector<float> &actual, const std::vector<float> &expected,
             const std::string &context) {
  check(actual.size() == expected.size(), context + ": output size");
  for (size_t i = 0; i < actual.size(); ++i)
    check(host_matches(actual[i], expected[i], 0.0f),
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

enum class Step {
  Add, Subtract, ScaleOrMultiply, Reduce, Matmul, Layout, SharedBias, Relu,
  Select, Extremum, Gather, Scatter, Slice, Pad, Random, Count
};

struct Graph {
  HostRandom random;
  std::vector<Value> values;
  std::ostream &trace;
  size_t max_elements = 64;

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
      if (v.id != current.id && (v.host.shape == current.host.shape || v.host.shape.empty()))
        compatible.push_back(v);
    if (compatible.empty()) return current;
    return compatible[static_cast<size_t>(random.below(static_cast<int>(compatible.size())))];
  }

  Value blocked_matmul() {
    max_elements = 9 * 65;
    const auto a = input({9, 65}), b = input({65, 8});
    return add(matmul(a.tensor, b.tensor), host_matmul(a.host, b.host),
               "matmul " + name(a) + "," + name(b));
  }

  Value build(uint64_t seed, int steps) {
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
                      host_reduce(current.host, kinds[kind], {axis}, keep),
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
      case Step::Count:
        break;
      }
    }
    return current;
  }
};

Value build_case(Graph &graph, bool blocked, uint64_t seed, uint64_t steps) {
  return blocked ? graph.blocked_matmul() : graph.build(seed, static_cast<int>(steps));
}

std::vector<float> split_sum_reference(bool blocked, uint64_t seed, uint64_t steps) {
  HostSplitSums sums;
  std::ostringstream discard;
  Graph graph{HostRandom(seed), {}, discard};
  return build_case(graph, blocked, seed, steps).host.values;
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
    bool require_llvm = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--require-llvm") require_llvm = true;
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
    rejects([&] { compare({2}, {1}, "negative control"); }, "wrong value detected");
    rejects([&] { compare({std::numeric_limits<float>::quiet_NaN()}, {0}, "negative control"); }, "NaN detected");
    rejects([&] { compare({std::nextafter(1.0f, 2.0f)}, {1}, "negative control"); }, "one-ulp difference detected");
    rejects([&] { compare({-0.0f}, {0}, "negative control"); }, "zero's sign detected");
    compare({std::numeric_limits<float>::quiet_NaN()}, {-std::numeric_limits<float>::quiet_NaN()},
            "any NaN matches NaN");
    size_t runs = 0;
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
      const auto output = build_case(graph, blocked, case_seed, steps);
      check(static_cast<bool>(trace), "could not write graph trace");
      const auto split = split_sum_reference(blocked, case_seed, steps);
      for (auto backend : {genType::C, genType::ASM, genType::LLVM}) {
        if (backend == genType::LLVM && clang.empty()) continue;
        for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          for (bool optimize : {false, true}) {
            std::string name = backend == genType::C ? "c" : backend == genType::ASM ? "asm" : "llvm";
            name += schedule == ScheduleMode::Baseline ? "-baseline" : "-default";
            name += optimize ? "-optimized" : "-unoptimized";
            const std::string context = case_name + " " + name;
            std::cout << context << std::endl;
            GenerateOptions go;
            go.backend = backend; go.schedule = schedule; go.optimize = optimize;
            auto generated = generate(output.tensor, go);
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
            JitOptions jit;
            jit.compiler = backend == genType::LLVM ? clang : cc;
            jit.work_root = directory;
            jit.compile_timeout = std::chrono::seconds(20);
            auto kernel = JitKernel::compile(std::move(generated), jit);
            const auto actual = run_poisoned(kernel, context);
            const bool default_split_sums = schedule == ScheduleMode::Default && backend != genType::ASM;
            compare(actual, default_split_sums ? split : output.host.values, context + " reference");
            ++runs;
          }
        }
      }
    }
    if (clang.empty()) std::cout << "LLVM variants not run: no --clang supplied\n";
    std::cout << "Graph fuzz: " << cases << " small graphs + 1 blocked matmul, " << runs
              << " native executions, " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Graph fuzz failure: " << e.what() << '\n';
    return 1;
  }
}
