#include "codegen/graph_fuzz.hpp"
#include "support/poison.hpp"
#include "support/strict_sums.hpp"
#include <chrono>
#include <iostream>
#include <limits>
#include <map>
#include <ranges>

namespace fs = std::filesystem;
namespace {
std::vector<float> execute(GeneratedKernel generated, const fs::path &compiler, const fs::path &directory,
                           const std::string &context) {
  JitOptions jit;
  jit.compiler = compiler;
  jit.work_root = directory;
  jit.compile_timeout = std::chrono::seconds(20);
  return run_poisoned(JitKernel::compile(std::move(generated), jit), context);
}

std::string wrong_calls(std::string source, const std::string &function, int arity, int ulps) {
  std::string parameters, arguments;
  for (int i = 0; i < arity; ++i) {
    const std::string separator = i ? ", " : "", a = "a" + std::to_string(i);
    parameters += separator + "float " + a;
    arguments += separator + a;
  }
  std::string result = function + "(" + arguments + ")";
  for (int i = 0; i < ulps; ++i) result = "nextafterf(" + result + ", __builtin_inff())";
  size_t calls = 0;
  const std::string call = " = " + function + "(";
  for (size_t at = source.find(call); at != std::string::npos; at = source.find(call, at)) {
    source.insert(at + 3, "wrong_");
    at += call.size() + 6;
    ++calls;
  }
  check(calls > 0, "the kernel calls " + function);
  const size_t guard = source.find("#define " + function + " ");
  const size_t declaration = source.find("float " + function + "(float");
  check(guard != std::string::npos || declaration != std::string::npos, "the kernel defines or declares " + function);
  const size_t end = guard != std::string::npos ? source.find("#endif\n", guard) + 7 : source.find('\n', declaration) + 1;
  return source.insert(end, "float nextafterf(float, float);\nstatic float wrong_" + function + "(" + parameters +
                                ") { return " + result + "; }\n");
}

void rejection_cases(const fs::path &root, const fs::path &cc, const fs::path &clang) {
  const auto directory = root / "rejections";
  fs::create_directories(directory);
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9);
  Graph graph{HostRandom(20261115), {}, trace};
  c_kernel_math(graph);
  graph.max_elements = 80;
  auto caught = [&](const std::string &family, const Value &kernel, genType backend, uint64_t ulps,
                    const std::string &function = {}, int arity = 0, int wrong_ulps = 0,
                    std::vector<std::vector<float>> references = {}) {
    GenerateOptions go;
    go.backend = backend;
    go.schedule = ScheduleMode::Baseline;
    auto generated = generate(kernel.tensor, go);
    if (!function.empty()) generated.source = wrong_calls(generated.source, function, arity, wrong_ulps);
    const auto context = family + " rejection case";
    const auto actual = execute(std::move(generated), backend == genType::LLVM ? clang : cc, directory, context);
    references.insert(references.begin(), kernel.host.values);
    std::cout << context << ": ";
    for (size_t i = 0; i < references.size(); ++i) std::cout << (i ? ", " : "") << max_ulps(actual, references[i]);
    std::cout << " ulps from the reference" << (references.size() > 1 ? "s" : "") << std::endl;
    const auto &closest = *std::ranges::min_element(references, {}, [&](const auto &r) { return max_ulps(actual, r); });
    rejects([&] { compare(actual, closest, ulps, context); }, context + " caught");
  };
  const auto &absolute = math_function("abs");
  const auto x = graph.math(absolute, graph.input({1, 4, 4, 4})), w = graph.math(absolute, graph.input({2, 4, 3, 3}));
  auto half = [](const Value &v, int from) { return slice(v.tensor, 1, from, from + 2, 1); };
  const auto split = graph.add(nn::conv2d(half(x, 0), half(w, 0)) + nn::conv2d(half(x, 2), half(w, 2)),
                               host_conv2d(x.host, w.host, nullptr, {3}, {3}, 1), conv_bound(x, w, nullptr, {3}, {3}, 1),
                               "conv2d " + Graph::name(x) + "," + Graph::name(w) + " summed over two channel halves",
                               Kind::Conv);
  caught("conv c", split, genType::C, 0);
  caught("conv asm", split, genType::ASM, 0);
  if (!clang.empty()) caught("conv llvm", split, genType::LLVM, 0);
  caught("math", graph.math(math_function("exp"), graph.input({1, 32})), genType::C, 0, "intellect_expf", 1, 1);
  caught("softmax", graph.softmax(graph.input({2, 40}), 1, false), genType::C, 0, "intellect_expf", 1, 1);
  const auto power = graph.power(graph.input({1, 32}), 3.0f);
  caught("constant-power", power.value, genType::C, power.ulps, "powf", 2, 2);
  const auto tanh_of_input = graph.math(math_function("tanh"), graph.input({1, 32}));
  auto one_ulp_up = tanh_of_input.host.values;
  for (float &v : one_ulp_up) v = std::nextafter(v, INFINITY);
  caught("closer reference", tanh_of_input, genType::C, 0, "intellect_tanhf", 1, 2, {one_ulp_up});
  std::ostringstream discard;
  Graph library{HostRandom(20261115), {}, discard};
  library.math(math_function("tanh"), library.input({1, 32}));
  check(library.fold_points == 0, "a math call of inputs is no fold point");
}

void sequential_split_case(const fs::path &root, const fs::path &cc) {
  const auto directory = root / "sequential-split";
  fs::create_directories(directory);
  std::ofstream trace(directory / "graph.txt");
  auto build = [&](std::vector<std::vector<size_t>> orders) {
    Graph g{HostRandom(20261122), {}, trace};
    g.max_elements = 4 * 256;
    g.sum_orders = std::move(orders);
    const auto x = g.input({4, 256});
    const auto sum = g.add(::sum(x.tensor, {1}, true), g.reduce_reference(x.host, ReduceKind::Sum, 1, true),
                           reduce_bound(x, ReduceKind::Sum, 1, true), "sum " + Graph::name(x), Kind::Sum);
    return std::pair{std::move(g), sum};
  };
  const auto [graph, sum] = build({});
  GenerateOptions go{genType::C};
  go.schedule = ScheduleMode::Default;
  const auto generated = generate(sum.tensor, go);
  const auto orders = planned_sum_orders(generated.plan, graph);
  check(orders.size() == 1 && !orders[0].empty(), "C Default splits a sum of 256 terms");
  const auto planned = build(orders).second.host.values;
  check(planned != sum.host.values, "the split and the sequential order round 256 terms differently");
  compare(execute(generated, cc, directory, "split sum"), planned, 0, "a split sum in the plan's order");
  KernelPlan scalar = generated.plan;
  for (auto &stage : scalar.stages) stage.schedule = {};
  const auto ignored = execute(render_like(std::move(scalar), generated), cc, directory, "sequential sum");
  std::cout << "a split sum added in sequence: " << max_ulps(ignored, sum.host.values) << " ulps from the sequential "
            << "order, " << max_ulps(ignored, planned) << " from the plan's" << std::endl;
  rejects([&] { compare(ignored, planned, 0, "a kernel that ignores its split"); },
          "a kernel that adds a split sum's terms in sequence caught");
}

// GCC 13 at -O2 ran out of memory compiling this stage (#148, seed 5020).
void relu_maximum_case(const fs::path &root, const fs::path &cc) {
  const auto directory = root / "relu-maximum";
  fs::create_directories(directory);
  std::ofstream trace(directory / "graph.txt");
  Graph graph{HostRandom(5020), {}, trace};
  const auto x = graph.input({1}), y = graph.input({1});
  const auto relu_x =
      graph.add(relu(x.tensor), host_binary('M', x.host, host_scalar(0.0f)), x.bound, "relu", Kind::Extremum);
  const auto out = graph.binary('-', graph.binary('M', relu_x, x), y);
  compare(execute(generate(out.tensor), cc, directory, "relu-maximum"), out.host.values, 0, "relu-maximum");
}

void singleton_max_case(const fs::path &root, const fs::path &cc) {
  const auto directory = root / "singleton-max";
  fs::create_directories(directory);
  std::ofstream trace(directory / "graph.txt");
  const auto out = [&] {
    Graph g{HostRandom(632188619), {}, trace};
    c_kernel_math(g);
    const auto u = g.add(stateless_uniform(tensor(100.0f), {1}, 2), host_uniform(100.0f, 2, {1}), zero_bound({1}),
                         "uniform seed=100 stream=2", Kind::Random);
    const auto s = g.binary('+', g.softmax(g.input({1}), 0, true), u);
    const auto r = g.add(relu(s.tensor), host_binary('M', s.host, host_scalar(0.0f)), s.bound, "relu", Kind::Extremum);
    const auto m = g.add(minimum(r.tensor, u.tensor),
                         host_map(r.host, u.host, [](float a, float b) { return a < b || a != a ? a : b; }),
                         zero_bound({1}), "minimum", Kind::Extremum);
    const auto top = g.add(reduce(m.tensor, ReduceKind::Max, std::vector<int>{0}, true),
                           host_reduce(m.host, ReduceKind::Max, {0}, true), zero_bound({1}), "max", Kind::Extremum);
    return g.math(math_function("tanh"), top);
  }();
  compare(execute(generate(out.tensor), cc, directory, "singleton-max"), out.host.values, 0, "singleton-max");
}

TensorPtr literal_calls(const MathFunction &f, const HostTensor &x, const HostTensor &y) {
  const size_t n = x.values.size();
  auto at = [&](size_t i) { return f.op(tensor(x.values[i]), tensor(y.values[i])); };
  TensorPtr out = at(n - 1);
  std::vector<float> index(n);
  for (size_t i = 0; i < n; ++i) index[i] = static_cast<float>(i);
  const auto position = std::make_shared<Tensor>(std::vector<int>{static_cast<int>(n)}, index);
  for (size_t i = n - 1; i-- > 0;) out = where(equal(position, tensor(static_cast<float>(i))), at(i), out);
  return n == 1 ? reshape(out, {1}) : out;
}

void clang_fold_case(const fs::path &root, const fs::path &cc, const fs::path &clang) {
  const auto directory = root / "clang-folds";
  fs::create_directories(directory);
  struct Call { genType backend; const char *name; float exponent; };
  for (Call c : {Call{genType::LLVM, "exp", 0}, {genType::LLVM, "log", 0}, {genType::LLVM, "tanh", 0},
                 {genType::LLVM, "erf", 0}, {genType::LLVM, "sin", 0}, {genType::LLVM, "cos", 0},
                 {genType::LLVM, "pow", 3}, {genType::LLVM, "pow", 1.5f}, {genType::C, "pow", 1.5f}}) {
    if (c.backend == genType::LLVM && clang.empty()) continue;
    const auto &f = math_function(c.name);
    auto x = input_values();
    if (f.positive) for (float &v : x) v = std::fabs(v) + 0.25f;
    std::ostringstream what_stream;
    what_stream << (c.backend == genType::C ? "c " : "llvm ") << c.name;
    if (f.binary) what_stream << " ^" << c.exponent;
    const auto what = what_stream.str();
    size_t folded = 0;
    for (size_t at = 0; at < x.size(); at += 256) {
      HostTensor part{{}, {x.begin() + static_cast<ptrdiff_t>(at), x.begin() + static_cast<ptrdiff_t>(std::min(x.size(), at + 256))}};
      part.shape = {static_cast<int>(part.values.size())};
      const auto exponent = HostTensor{part.shape, std::vector<float>(part.values.size(), c.exponent)};
      GenerateOptions go{c.backend};
      go.schedule = ScheduleMode::Baseline;
      const auto literal = execute(generate(literal_calls(f, part, exponent), go), c.backend == genType::C ? cc : clang,
                                   directory, what + " of literals");
      for (size_t i = 0; i < literal.size(); ++i) {
        const float a = part.values[i], b = exponent.values[i];
        check(std::bit_cast<uint32_t>(literal[i]) == std::bit_cast<uint32_t>(static_cast<float>(f.in_double(a, b))),
              what + "(" + hex(a) + ") of a literal is in_double rounded to float");
        folded += std::bit_cast<uint32_t>(literal[i]) != std::bit_cast<uint32_t>(f.host(a, b));
      }
    }
    std::cout << what << " of " << x.size() << " literal arguments: in_double at all, the library call's value at "
              << x.size() - folded << std::endl;
  }
}

void known_argument_cases(const fs::path &root, const fs::path &clang) {
  const auto directory = root / "known-arguments";
  fs::create_directories(directory);
  const auto &sine = math_function("sin");
  const auto arguments = input_values();
  const auto differs = std::ranges::find_if(arguments, [&](float a) {
    return static_cast<float>(sine.in_double(a, 0)) != sine.host(a, 0);
  });
  check(differs != arguments.end(), "in_double differs from the library's sin at an input value");
  const float c = *differs;
  auto references = [&](const std::function<Value(Graph &)> &build) {
    return choice_references(20261124, [&](Graph &g) { return std::vector{g.output(build(g), 0)}; }, {})[0];
  };
  auto equal_input = [&](Graph &g) {
    auto x = g.input({1, 8});
    for (float &v : x.host.values) v = c - 1;
    x.host.values[0] = c;
    return g.add(std::make_shared<Tensor>(x.host.shape, x.host.values), x.host, x.bound, "input", Kind::Copy);
  };
  auto runs = [&](const std::string &what, const std::function<Value(Graph &)> &build,
                  const std::vector<std::vector<float>> &candidates) {
    if (clang.empty()) return;
    std::ostringstream discard;
    Graph g{HostRandom(20261124), {}, discard};
    GenerateOptions go{genType::LLVM};
    const auto actual = execute(generate(build(g).tensor, go), clang, directory, what);
    compare(actual, *std::ranges::min_element(candidates, {}, [&](const auto &r) { return max_ulps(actual, r); }), 0,
            what + " on LLVM");
  };

  const auto picked = [&](Graph &g) {
    const auto x = equal_input(g);
    HostTensor mask{{1, 8}, {1, 0, 0, 0, 0, 0, 0, 0}};
    const auto m = g.add(std::make_shared<Tensor>(mask.shape, mask.values), mask, zero_bound(mask.shape), "mask",
                         Kind::Copy);
    return g.math(sine, g.select(m, x, g.constant(c)));
  };
  const auto where = references(picked);
  check(where.size() == 2, "sin(where(m, x, c)) has one fold point");
  check(where[1][0] == where[0][0], "an input element equal to the constant is not folded");
  check(std::ranges::all_of(std::views::iota(size_t{1}, size_t{8}), [&](size_t i) { return where[1][i] != where[0][i]; }),
        "the constant's elements are folded");
  runs("sin(where(m, x, c))", picked, where);

  const auto tied = [&](Graph &g) {
    const auto x = equal_input(g);
    return g.math(sine, g.binary('M', x, g.constant(c)));
  };
  const auto maximum = references(tied);
  check(maximum.size() == 4, "sin(maximum(x, c)) with x[0] == c has a fold point for the tie and one for the rest");
  check(std::ranges::any_of(maximum, [&](const auto &r) { return r[0] == maximum[0][0] && r[1] != maximum[0][1]; }),
        "the tie is folded apart from the constant's other elements");
  runs("sin(maximum(x, c))", tied, maximum);

  const auto padded_tie = [&](Graph &g) {
    auto x = g.input({1, 8});
    for (float &v : x.host.values) v = c - 1;
    x = g.add(std::make_shared<Tensor>(x.host.shape, x.host.values), x.host, x.bound, "input", Kind::Copy);
    const std::vector<std::pair<int, int>> widths{{0, 0}, {1, 1}};
    const auto padded = g.add(pad(x.tensor, widths, c), host_pad(x.host, widths, c), host_pad(x.bound, widths, 0.0f),
                              "pad", Kind::Copy);
    return g.math(sine, g.binary('M', padded, g.constant(c)));
  };
  check(references(padded_tie).size() == 8,
        "sin(maximum(pad(x, c), c)) keeps each padding end apart from the constant: three fold points");
  runs("sin(maximum(pad(x, c), c))", padded_tie, references(padded_tie));
  if (!clang.empty())
    for (int n : {65, 200})
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto padded = padded_row_sum(sine, c, 64, n);
        std::ostringstream discard;
        Graph g{HostRandom(20261124), {}, discard};
        const auto padded_output = padded(g)[0];
        GenerateOptions go{genType::LLVM};
        go.schedule = schedule;
        const auto generated = generate(padded_output.value.tensor, go);
        const auto sums = choice_references(20261124, padded, planned_sum_orders(generated.plan, g))[0];
        const auto what = "sum of sin(pad(x, c)) over " + std::to_string(n + 2) + " terms, " +
                          (schedule == ScheduleMode::Baseline ? "Baseline" : "Default");
        check(g.fold_points == 2, what + ": each end of the padding is a fold point");
        const auto actual = execute(generated, clang, directory, what);
        compare(actual, *std::ranges::min_element(sums, {}, [&](const auto &r) { return max_ulps(actual, r); }), 0,
                what + " on LLVM");
      }
  std::cout << "known arguments: sin(" << hex(c) << ") of a constant, of an input element of its bits and of "
            << "a padding" << std::endl;
}

struct Totals {
  size_t family_graphs[static_cast<size_t>(Step::Count)]{};
  size_t runs = 0, asm_rejections = 0, choice_points = 0, planned_points = 0, fold_points = 0, llvm_fold_points = 0,
         split_graphs = 0;
};

void run_case(const fs::path &root, const fs::path &cc, const fs::path &clang, const std::string &case_name,
              bool blocked, uint64_t case_seed, uint64_t steps, Totals &totals) {
  const auto directory = root / case_name;
  fs::create_directories(directory);
  std::cout << "Graph " << case_name << " steps=" << steps << " artifacts=" << directory.string() << std::endl;
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9) << "--seed " << case_seed << " --cases 1 --steps " << steps << '\n';
  Graph graph{HostRandom(case_seed), {}, trace};
  c_kernel_math(graph);
  const auto outputs = build_case(graph, blocked, case_seed, steps);
  check(static_cast<bool>(trace), "could not write graph trace");
  totals.choice_points += graph.choice_terms.size();
  totals.fold_points += graph.fold_points;
  for (int f = 0; f < static_cast<int>(Step::Count); ++f) totals.family_graphs[f] += graph.families >> f & 1u;
  if (!clang.empty()) {
    std::ostringstream discard;
    Graph library{HostRandom(case_seed), {}, discard};
    build_case(library, blocked, case_seed, steps);
    totals.llvm_fold_points += library.fold_points;
  }
  std::map<std::pair<bool, std::vector<std::vector<size_t>>>, std::vector<std::vector<std::vector<float>>>> references;
  auto planned = [&](const KernelPlan &plan, bool library_math) -> const std::vector<std::vector<std::vector<float>>> & {
    auto orders = planned_sum_orders(plan, graph);
    totals.planned_points += std::ranges::count_if(orders, [](const auto &groups) { return !groups.empty(); });
    auto key = std::pair{library_math, orders};
    auto found = references.find(key);
    if (found == references.end())
      found = references
                  .emplace(key, choice_references(case_seed, case_builder(blocked, case_seed, steps), orders,
                                                  library_math ? std::function<void(Graph &)>{} : c_kernel_math))
                  .first;
    return found->second;
  };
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
          ++totals.asm_rejections;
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
        const bool library_math = backend == genType::LLVM;
        const auto &candidates = planned(generated.plan, library_math)[k];
        const auto actual = execute(std::move(generated), backend == genType::LLVM ? clang : cc, directory, context);
        compare(actual, *std::ranges::min_element(candidates, {}, [&](const auto &e) { return max_ulps(actual, e); }),
                output.ulps, context + " reference");
        ++totals.runs;
      }
    }
  }
  totals.split_graphs += splits;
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
    size_t failures = 0, reached = 0;
    for (int i = 0; i < 3; ++i)
      each_case(failures, "negative control " + std::to_string(i), [&] {
        check(i != 1, "a failed precondition");
        ++reached;
        check(i != 2, "a failed check");
      });
    check(failures == 2 && reached == 2, "each_case counts every failing case and ends a case at its failure");
    rejection_cases(root, cc, clang);
    sequential_split_case(root, cc);
    relu_maximum_case(root, cc);
    singleton_max_case(root, cc);
    clang_fold_case(root, cc, clang);
    known_argument_cases(root, clang);
    constexpr int kinds = static_cast<int>(Step::Count);
    Totals totals;
    run_case(root, cc, clang, "pinned-seed-632188619", false, 632188619, 16, totals);
    for (uint64_t index = 0; index <= cases; ++index) {
      const bool blocked = index == cases;
      const uint64_t case_seed = blocked ? seed : seed + index;
      run_case(root, cc, clang, (blocked ? "blocked-matmul-seed-" : "seed-") + std::to_string(case_seed), blocked,
               case_seed, steps, totals);
    }
    if (clang.empty()) std::cout << "LLVM variants not run: no --clang supplied\n";
    std::cout << "Graphs per family:";
    for (int f = 0; f < kinds; ++f) std::cout << ' ' << step_names[f] << '=' << totals.family_graphs[f];
    std::cout << '\n';
    std::cout << "Graphs whose Default plan splits a sum: " << totals.split_graphs << '\n';
    for (int f = 0; f < kinds; ++f)
      check(!require_families || totals.family_graphs[f] > 0, std::string("no graph drew ") + step_names[f]);
    check(!require_families || totals.split_graphs > 0, "no graph's Default plan split a sum");
    std::cout << "Graph fuzz: " << cases << " small graphs + 1 blocked matmul + 1 pinned, " << totals.runs
              << " native executions, " << totals.asm_rejections
              << " asm variants rejected for calling the math library, " << totals.choice_points
              << " sum choice points (" << totals.planned_points << " in a plan's order, counted per run), "
              << totals.fold_points << " fold points in C's references and " << totals.llvm_fold_points
              << " in LLVM's, " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Graph fuzz failure: " << e.what() << '\n';
    return 1;
  }
}
