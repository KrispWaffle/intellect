// Bounded graph generation with an independent numerical oracle. Each seed
// describes one case, independent of how many earlier cases were run.
#include "intellect.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

namespace fs = std::filesystem;
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
struct Value {
  TensorPtr tensor;
  HostTensor host;
  size_t id;
};

void compare(const std::vector<float> &actual, const std::vector<float> &expected,
             const std::string &context) {
  check(actual.size() == expected.size(), context + ": output size");
  for (size_t i = 0; i < actual.size(); ++i) {
    const float tolerance = 2e-5f + 2e-5f * std::abs(expected[i]);
    check(std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
              std::abs(actual[i] - expected[i]) <= tolerance,
          context + ": element " + std::to_string(i) + " expected " +
              std::to_string(expected[i]) + ", got " + std::to_string(actual[i]));
  }
}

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
    for (float &v : host.values) v = static_cast<float>(random.below(15) - 7) / 7.0f;
    auto t = std::make_shared<Tensor>(host.shape, host.values);
    return add(std::move(t), std::move(host), "input");
  }

  static std::string name(const Value &v) { return "v" + std::to_string(v.id); }

  Value binary(char op, const Value &a, const Value &b) {
    TensorPtr t;
    if (op == '+') t = a.tensor + b.tensor;
    else if (op == '-') t = a.tensor - b.tensor;
    else if (op == '*') t = a.tensor * b.tensor;
    else t = a.tensor / b.tensor;
    return add(std::move(t), host_binary(op, a.host, b.host), name(a) + op + name(b));
  }

  Value constant(float x) { return add(tensor(x), host_scalar(x), "constant " + std::to_string(x)); }

  Value reshape_to(const Value &a, std::vector<int> shape) {
    auto host = a.host;
    host.shape = shape;
    return add(reshape(a.tensor, shape), std::move(host), "reshape " + name(a));
  }

  Value blocked_matmul() {
    max_elements = 9 * 65;
    const auto a = input({9, 65}), b = input({65, 8});
    return add(matmul(a.tensor, b.tensor), host_matmul(a.host, b.host),
               "matmul " + name(a) + "," + name(b));
  }

  Value build(uint64_t seed, int steps) {
    Value current = input({1 + random.below(4), 1 + random.below(4)});
    for (int step = 0; step < steps; ++step) {
      // Consecutive seeds cover all eight operation families on their first
      // step; the rest of the topology and all operands are randomized.
      int op = step == 0 ? static_cast<int>(seed % 8) : random.below(8);
      if (op <= 1) {
        std::vector<Value> compatible;
        for (const auto &v : values)
          if (v.host.shape == current.host.shape || v.host.shape.empty()) compatible.push_back(v);
        const auto other = compatible[static_cast<size_t>(random.below(static_cast<int>(compatible.size())))];
        current = binary(op == 0 ? '+' : '-', current, other);
      } else if (op == 2) {
        if (random.below(2)) {
          const auto divisor = constant(0.5f * static_cast<float>(1 + random.below(4)));
          current = binary('/', current, divisor);
        } else {
          auto shape = current.host.shape;
          for (int &d : shape) if (random.below(2)) d = 1;
          const auto other = input(shape);
          current = binary('*', current, other);
        }
      } else if (op == 3) {
        if (current.host.shape.empty()) current = reshape_to(current, {1, 1});
        int axis = random.below(static_cast<int>(current.host.shape.size()));
        bool keep = random.below(2) != 0;
        const ReduceKind kinds[] = {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Min, ReduceKind::Max};
        const char *names[] = {"sum", "mean", "min", "max"};
        int kind = random.below(4);
        current = add(reduce(current.tensor, kinds[kind], std::vector<int>{axis}, keep),
                      host_reduce(current.host, kinds[kind], {axis}, keep),
                      std::string(names[kind]) + " " + name(current) + " axis=" +
                          std::to_string(axis) + " keepdims=" + std::to_string(keep));
      } else if (op == 4) {
        if (current.host.shape.empty()) current = reshape_to(current, {1});
        // Flatten tall shapes before matmul, keeping every intermediate <=64 elements.
        if (current.host.shape.size() == 2 && current.host.shape[0] > 4)
          current = reshape_to(current, {static_cast<int>(current.host.values.size())});
        const auto rhs = input({current.host.shape.back(), 1 + random.below(4)});
        current = add(matmul(current.tensor, rhs.tensor), host_matmul(current.host, rhs.host),
                      "matmul " + name(current) + "," + name(rhs));
      } else if (op == 5) {
        if (current.host.shape.size() == 2 && random.below(2)) {
          HostTensor transposed{{current.host.shape[1], current.host.shape[0]}, {}};
          for (int j = 0; j < current.host.shape[1]; ++j)
            for (int i = 0; i < current.host.shape[0]; ++i)
              transposed.values.push_back(current.host.values[static_cast<size_t>(i * current.host.shape[1] + j)]);
          current = add(permute(current.tensor, {1, 0}), std::move(transposed), "transpose " + name(current));
        } else {
          int n = static_cast<int>(current.host.values.size());
          auto shape = current.host.shape.size() == 1 ? std::vector<int>{1, n} : std::vector<int>{n};
          current = reshape_to(current, std::move(shape));
        }
      } else if (op == 6) {
        auto shape = current.host.shape.empty() ? std::vector<int>{} : std::vector<int>{current.host.shape.back()};
        const auto bias = input(shape);
        const auto shared = binary('+', current, bias);
        const auto combined = binary('+', shared, shared);
        const auto scale = constant(0.25f);
        current = binary('*', combined, scale);
      } else {
        auto host = current.host;
        for (float &v : host.values) v = v > 0 ? v : 0.0f;
        current = add(relu(current.tensor), std::move(host), "relu " + name(current));
      }
    }
    return current;
  }
};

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
} // namespace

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
    // Prove the comparison does not silently accept bad values or non-finites.
    rejects([&] { compare({2}, {1}, "negative control"); }, "wrong value detected");
    rejects([&] { compare({std::numeric_limits<float>::quiet_NaN()}, {0}, "negative control"); }, "NaN detected");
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
      const auto output = blocked ? graph.blocked_matmul() : graph.build(case_seed, static_cast<int>(steps));
      check(static_cast<bool>(trace), "could not write graph trace");
      std::vector<float> first;
      bool have_first = false;
      for (auto backend : {genType::C, genType::ASM, genType::LLVM}) {
        if (backend == genType::LLVM && clang.empty()) continue;
        for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          for (bool optimize : {false, true}) {
            std::string name = backend == genType::C ? "c" : backend == genType::ASM ? "asm" : "llvm";
            name += schedule == ScheduleMode::Baseline ? "-baseline" : "-default";
            name += optimize ? "-optimized" : "-unoptimized";
            const std::string context = case_name + " " + name;
            // Flush before generation or native execution, including failures that abort the process.
            std::cout << context << std::endl;
            GenerateOptions go;
            go.backend = backend; go.schedule = schedule; go.optimize = optimize;
            auto generated = generate(output.tensor, go);
            if (blocked) {
              check(generated.plan.stages.size() == 1, context + " one matmul stage");
              const auto &stage = generated.plan.stages[0];
              const int width = schedule == ScheduleMode::Baseline ? 0 :
                  backend == genType::C ? 4 : backend == genType::LLVM ? 8 : 0;
              check(stage.schedule.kind == (width ? ScheduleKind::CpuOutputBlock : ScheduleKind::Scalar) &&
                        stage.schedule.output_block == width,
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
            compare(actual, output.host.values, context + " reference");
            if (have_first) compare(actual, first, context + " cross-backend");
            else { first = actual; have_first = true; }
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
