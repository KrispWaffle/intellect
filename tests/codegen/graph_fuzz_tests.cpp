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

// The library function each backend's kernels call for f, spelled as its
// renderer spells it; C kernels compute the others themselves.
std::string library_call(genType backend, const MathFunction &f) {
  static const std::map<std::string_view, std::string> llvm{
      {"exp", "llvm.exp.f32"}, {"log", "llvm.log.f32"},   {"tanh", "tanhf"},          {"erf", "erff"},
      {"sin", "llvm.sin.f32"}, {"cos", "llvm.cos.f32"},   {"sqrt", "llvm.sqrt.f32"}, {"abs", "llvm.fabs.f32"},
      {"pow", "llvm.pow.f32"}};
  static const std::map<std::string_view, std::string> c{{"sqrt", "sqrtf"}, {"abs", "fabsf"}, {"pow", "powf"}};
  const auto &calls = backend == genType::LLVM ? llvm : c;
  const auto found = calls.find(f.name);
  if (found == calls.end()) throw std::logic_error(std::string("no library call for ") + f.name);
  return found->second;
}

std::string c_literal(float v) {
  if (std::isnan(v)) return "__builtin_nanf(\"\")";
  if (std::isinf(v)) return v < 0 ? "-__builtin_inff()" : "__builtin_inff()";
  char text[64];
  std::snprintf(text, sizeof text, "%af", static_cast<double>(v));
  return text;
}

std::string llvm_literal(float v) {
  char text[32];
  std::snprintf(text, sizeof text, "0x%016llX",
                static_cast<unsigned long long>(std::bit_cast<uint64_t>(static_cast<double>(v))));
  return text;
}

// Element i calls f with x[i] and y[i] as literals. The source is written
// here rather than rendered, so a renderer bug in a call of constants cannot
// become its own reference.
GeneratedKernel literal_kernel(genType backend, const MathFunction &f, const HostTensor &x, const HostTensor &y) {
  const int n = static_cast<int>(x.values.size());
  GenerateOptions go{backend};
  go.schedule = ScheduleMode::Baseline;
  auto kernel = generate(pad(reshape(tensor(0.0f), {1}), {{0, n - 1}}, 0.0f), go);
  kernel.cpu_stages.clear();
  const auto call = library_call(backend, f);
  const auto literal = backend == genType::C ? c_literal : llvm_literal;
  std::ostringstream source;
  if (backend == genType::C) source << "float " << call << "(float" << (f.binary ? ", float" : "") << ");\nvoid "
                                    << kernel.kernel_name << "(float *output) {\n";
  else source << "declare float @" << call << "(float" << (f.binary ? ", float" : "") << ")\ndefine void @"
              << kernel.kernel_name << "(ptr %output) {\nentry:\n";
  for (int i = 0; i < n; ++i) {
    const auto arguments = literal(x.values[static_cast<size_t>(i)]) +
                           (f.binary ? ", " + std::string(backend == genType::C ? "" : "float ") +
                                           literal(y.values[static_cast<size_t>(i)])
                                     : "");
    if (backend == genType::C) source << "  output[" << i << "] = " << call << "(" << arguments << ");\n";
    else source << "  %v" << i << " = call float @" << call << "(float " << arguments << ")\n  %p" << i
                << " = getelementptr inbounds float, ptr %output, i64 " << i << "\n  store float %v" << i
                << ", ptr %p" << i << ", align 4\n";
  }
  source << (backend == genType::C ? "}\n" : "  ret void\n}\n");
  kernel.source = source.str();
  return kernel;
}

struct CpuLiterals {
  LiteralCache c, llvm;
};

CpuLiterals cpu_literals(const fs::path &root, const fs::path &cc, const fs::path &clang) {
  const auto directory = root / "literals";
  fs::create_directories(directory);
  auto on = [directory](genType backend, fs::path compiler) {
    return LiteralCache{[=](const MathFunction &f, const HostTensor &x, const HostTensor &y) {
                          auto values = execute(literal_kernel(backend, f, x, y), compiler, directory,
                                                std::string(f.name) + " of literals");
                          compare(values, host_map(x, y, f.host).values, f.cuda_ulps,
                                  std::string(f.name) + " of literals within its bound of the host library's");
                          return values;
                        },
                        {}};
  };
  return {on(genType::C, cc), on(genType::LLVM, clang)};
}

// Measures what clang computes for a call of literal arguments, which may be
// the library's value, the correctly rounded one or neither. Where it differs
// from the library's, a kernel of one known call must match its references.
void fold_probe(const fs::path &root, const fs::path &cc, const fs::path &clang, CpuLiterals &literals) {
  const auto directory = root / "fold-probe";
  fs::create_directories(directory);
  for (auto backend : {genType::C, genType::LLVM}) {
    if (backend == genType::LLVM && clang.empty()) continue;
    const auto &compiler = backend == genType::C ? cc : clang;
    auto &cache = backend == genType::C ? literals.c : literals.llvm;
    const std::string name = backend == genType::C ? "c " : "llvm ";
    GenerateOptions go{backend};
    go.schedule = ScheduleMode::Baseline;
    for (const auto &f : math_functions) {
      if (backend == genType::C && f.c_kernel) continue;
      const auto [x, y] = probe_arguments(f);
      const auto read = execute(generate(f.op(std::make_shared<Tensor>(x.shape, x.values),
                                              std::make_shared<Tensor>(y.shape, y.values)), go),
                                compiler, directory, name + f.name);
      compare(read, host_map(x, y, f.host).values, 0, name + f.name + " of read arguments is the host library's");
      const auto literal = literal_values(cache, f, x, y, 256);
      const auto folds = measure_folds(f, x, y, literal, read);
      std::cout << name << f.name << " of " << x.values.size() << " literal arguments differs from the read one at "
                << folds.differ.size() << ", " << folds.rounded << " of them correctly rounded" << std::endl;
      std::vector<size_t> singles(folds.differ.begin(), folds.differ.begin() + std::min<ptrdiff_t>(4, std::ssize(folds.differ)));
      if (singles.empty()) singles = {0, 1000};
      for (size_t i : singles) {
        const auto single = execute(generate(f.op(tensor(x.values[i]), tensor(y.values[i])), go), compiler, directory,
                                    name + f.name + " of one literal");
        check(ulps_apart(single[0], literal[i]) == 0 || ulps_apart(single[0], read[i]) == 0,
              name + f.name + "(" + hex(x.values[i]) + "): the rendered call of literals gives the written one's value or the read one's");
      }
      if (!folds.example || f.binary) continue;
      const float c = x.values[*folds.example];
      const auto build = [&](Graph &g) { return std::vector{g.output(g.math(f, g.constant(c)), 0)}; };
      const auto prepare = [&](Graph &g) { g.literal_call = std::ref(cache); };
      const auto references = choice_references(20261124, build, {}, prepare)[0];
      check(references.size() == 2, name + f.name + ": a known call is one fold point");
      std::ostringstream discard;
      Graph g{HostRandom(20261124), {}, discard};
      prepare(g);
      const auto what = name + f.name + "(" + hex(c) + ")";
      const auto actual = execute(generate(build(g)[0].value.tensor, go), compiler, directory, what);
      std::cout << what << ": the kernel gives " << hex(actual[0]) << ", the read argument " << hex(references[0][0])
                << ", correctly rounded " << hex(static_cast<float>(f.in_double(c, 0))) << std::endl;
      compare(actual, *std::ranges::min_element(references, {}, [&](const auto &r) { return max_ulps(actual, r); }), 0,
              what);
    }
  }
}

// Each way a compiler may fold, fed as if measured: never, to the correctly
// rounded value, and to another value. The device's own value is 1 ulp above
// the correctly rounded one, so the three differ. A kernel that folds as
// measured must match a reference, and one that folds another way must not;
// in a padded row sum a term's ulp may round away, so it only counts fold points.
void fold_model_cases() {
  const auto &f = math_function("tanh");
  const auto rounded = [&](float a, float b) { return static_cast<float>(f.in_double(a, b)); };
  const auto device = [&](float a, float b) { return std::nextafter(rounded(a, b), INFINITY); };
  struct Behavior {
    const char *name;
    std::function<float(float, float)> literal;
  };
  const Behavior behaviors[] = {{"never folds", device},
                                {"folds to the correctly rounded value", rounded},
                                {"folds to another value", [&](float a, float b) {
                                   return std::nextafter(rounded(a, b), -INFINITY);
                                 }}};
  auto prepare = [&](const Behavior &b) {
    return [&device, literal = b.literal](Graph &g) {
      g.evaluate = [&](const MathFunction &, const HostTensor &x, const HostTensor &y) { return host_map(x, y, device); };
      g.literal_call = [=](const MathFunction &, const HostTensor &x, const HostTensor &y) {
        return host_map(x, y, literal);
      };
    };
  };
  const float c = 0.70710677f;
  const std::pair<const char *, Build> graphs[] = {
      {"tanh(c)", [&](Graph &g) { return std::vector{g.output(g.math(f, g.constant(c)), 0)}; }},
      {"a padded row sum", padded_row_sum(f, c, 4, 3)}};
  for (const auto &[graph, build] : graphs)
    for (const auto &measured : behaviors) {
      const auto references = choice_references(20261124, build, {}, prepare(measured))[0];
      const bool folds = measured.literal(c, c) != device(c, c);
      check(references.size() == (!folds ? 1u : graph == std::string("tanh(c)") ? 2u : 4u),
            std::string(graph) + ", " + measured.name + ": one fold point per way of knowing c, if it folds");
      for (const auto &kernel : behaviors) {
        if (graph != std::string("tanh(c)")) break;
        const std::vector folded{kernel.literal(c, c)};
        const auto closest = max_ulps(folded, *std::ranges::min_element(references, {}, [&](const auto &r) {
          return max_ulps(folded, r);
        }));
        const bool same = kernel.literal(c, c) == measured.literal(c, c) || kernel.literal(c, c) == device(c, c);
        check(same == (closest == 0), std::string(graph) + ": a compiler that " + measured.name + ", a kernel that " +
                                          kernel.name + (same ? " matches" : " is caught"));
      }
    }
  for (int draws : {12, 13}) {
    std::ostringstream discard;
    Graph g{HostRandom(20261124), {}, discard};
    g.literal_call = [](const MathFunction &m, const HostTensor &x, const HostTensor &y) { return host_map(x, y, m.host); };
    const auto u = g.add(stateless_uniform(tensor(1.0f), {draws}, 0), host_uniform(1.0f, 0, {draws}), zero_bound({draws}),
                         "uniform", Kind::Random);
    const bool kept = g.math(f, u).tensor->op == Op::TANH;
    check(kept == (draws <= 12), "tanh of " + std::to_string(draws) + " draws, each its own way of knowing, " +
                                     (draws <= 12 ? "fits the graph's 12" : "takes abs instead"));
  }
  for (float pick : {0.0f, 1.0f}) {
    std::ostringstream discard;
    Graph g{HostRandom(20261124), {}, discard};
    g.literal_call = [](const MathFunction &m, const HostTensor &x, const HostTensor &y) { return host_map(x, y, m.host); };
    const auto u = g.add(stateless_uniform(tensor(1.0f), {13}, 0), host_uniform(1.0f, 0, {13}), zero_bound({13}),
                         "uniform", Kind::Random);
    const HostTensor mask{{13}, std::vector<float>(13, pick)};
    const auto m = g.add(std::make_shared<Tensor>(mask.shape, mask.values), mask, zero_bound(mask.shape), "mask",
                         Kind::Copy);
    check(g.math(f, g.select(m, g.constant(c), u)).tensor->op == Op::ABS,
          "tanh(where(m, c, 13 draws)) takes abs whichever side the mask picks");
  }
  {
    std::ostringstream discard;
    Graph g{HostRandom(20261124), {}, discard};
    g.literal_call = [](const MathFunction &m, const HostTensor &x, const HostTensor &y) { return host_map(x, y, m.host); };
    auto relu_of = [&](const Value &v) {
      return g.add(relu(v.tensor), host_binary('M', v.host, host_scalar(0.0f)), v.bound, "relu", Kind::Extremum);
    };
    Value previous = relu_of(relu_of(g.input({1, 4})));
    Value latest = relu_of(previous);
    for (int i = 0; i < 6; ++i) previous = std::exchange(latest, g.binary('+', latest, previous));
    check(g.math(f, g.binary('*', latest, g.input({1, 4}))).tensor->op == Op::TANH,
          "tanh of those sums times an input, which no compiler knows, keeps tanh");
    check(g.math(f, latest).tensor->op == Op::ABS,
          "tanh of six sums of three ReLUs, whose classes multiply past the budget, takes abs");
  }
  std::cout << "fold model: references follow the measured fold, for a compiler that never folds, folds to the "
               "correctly rounded value or folds to another value" << std::endl;
}

void known_argument_cases(const fs::path &root, const fs::path &clang, CpuLiterals &literals) {
  const auto directory = root / "known-arguments";
  fs::create_directories(directory);
  const auto &sine = math_function("sin");
  const auto folds_up = [](const MathFunction &f, const HostTensor &x, const HostTensor &y) {
    return host_map(x, y, [&](float a, float b) { return std::nextafter(f.host(a, b), INFINITY); });
  };
  const float c = -0.828125f;
  auto references = [&](const std::function<Value(Graph &)> &build,
                        const std::function<HostTensor(const MathFunction &, const HostTensor &, const HostTensor &)> &literal) {
    return choice_references(20261124, [&](Graph &g) { return std::vector{g.output(build(g), 0)}; }, {},
                             [&](Graph &g) { g.literal_call = literal; })[0];
  };
  auto equal_input = [&](Graph &g) {
    auto x = g.input({1, 8});
    for (float &v : x.host.values) v = c - 1;
    x.host.values[0] = c;
    return g.add(std::make_shared<Tensor>(x.host.shape, x.host.values), x.host, x.bound, "input", Kind::Copy);
  };
  auto runs = [&](const std::string &what, const std::function<Value(Graph &)> &build) {
    if (clang.empty()) return;
    std::ostringstream discard;
    Graph g{HostRandom(20261124), {}, discard};
    g.literal_call = std::ref(literals.llvm);
    const auto candidates = references(build, std::ref(literals.llvm));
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
  const auto where = references(picked, folds_up);
  check(where.size() == 2, "sin(where(m, x, c)) has one fold point");
  check(where[1][0] == where[0][0], "an input element equal to the constant is not folded");
  check(std::ranges::all_of(std::views::iota(size_t{1}, size_t{8}), [&](size_t i) { return where[1][i] != where[0][i]; }),
        "the constant's elements are folded");
  runs("sin(where(m, x, c))", picked);

  const auto tied = [&](Graph &g) {
    const auto x = equal_input(g);
    return g.math(sine, g.binary('M', x, g.constant(c)));
  };
  const auto maximum = references(tied, folds_up);
  check(maximum.size() == 4, "sin(maximum(x, c)) with x[0] == c has a fold point for the tie and one for the rest");
  check(std::ranges::any_of(maximum, [&](const auto &r) { return r[0] == maximum[0][0] && r[1] != maximum[0][1]; }),
        "the tie is folded apart from the constant's other elements");
  runs("sin(maximum(x, c))", tied);

  const auto padded_tie = [&](Graph &g) {
    auto x = g.input({1, 8});
    for (float &v : x.host.values) v = c - 1;
    x = g.add(std::make_shared<Tensor>(x.host.shape, x.host.values), x.host, x.bound, "input", Kind::Copy);
    const std::vector<std::pair<int, int>> widths{{0, 0}, {1, 1}};
    const auto padded = g.add(pad(x.tensor, widths, c), host_pad(x.host, widths, c), host_pad(x.bound, widths, 0.0f),
                              "pad", Kind::Copy);
    return g.math(sine, g.binary('M', padded, g.constant(c)));
  };
  check(references(padded_tie, folds_up).size() == 8,
        "sin(maximum(pad(x, c), c)) keeps each padding end apart from the constant: three fold points");
  runs("sin(maximum(pad(x, c), c))", padded_tie);
  check(choice_references(20261124, padded_row_sum(math_function("log"), c, 2, 3), {},
                          [&](Graph &g) {
                            g.literal_call = [&](const MathFunction &f, const HostTensor &x, const HostTensor &y) {
                              return f.name == std::string_view("log") ? folds_up(f, x, y) : host_map(x, y, f.host);
                            };
                          })[0].size() == 4,
        "log of a padded row, through the abs math() takes first, has a fold point at each end of the padding");
  const auto chained = [&](Graph &g) {
    auto x = g.input({1, 2});
    const std::vector<std::pair<int, int>> widths{{0, 0}, {1, 1}};
    const auto padded = g.add(pad(x.tensor, widths, c), host_pad(x.host, widths, c), host_pad(x.bound, widths, 0.0f),
                              "pad", Kind::Copy);
    return g.math(math_function("cos"), g.math(sine, padded));
  };
  check(choice_references(20261124, [&](Graph &g) { return std::vector{g.output(chained(g), 0)}; }, {},
                          [&](Graph &g) {
                            g.literal_call = [&](const MathFunction &f, const HostTensor &x, const HostTensor &y) {
                              return f.name == std::string_view("cos") ? folds_up(f, x, y) : host_map(x, y, f.host);
                            };
                          })[0].size() == 4,
        "cos(sin(pad(x, c))) has a fold point of cos at each end of the padding: sin of a known value is known");
  runs("cos(sin(pad(x, c)))", chained);

  const auto &cosine = math_function("cos");
  const auto shifted = [](float v, int ulps) {
    for (; ulps > 0; --ulps) v = std::nextafter(v, INFINITY);
    for (; ulps < 0; ++ulps) v = std::nextafter(v, -INFINITY);
    return v;
  };
  const auto sin_read = sine.host(c, c), sin_folded = shifted(sin_read, 4);
  const auto cos_of = [&](float v, bool folded) { return shifted(cosine.host(v, v), folded ? -1 : 0); };
  const auto nested = choice_references(
      20261124, [&](Graph &g) { return std::vector{g.output(g.math(cosine, g.math(sine, g.constant(c))), 0)}; }, {},
      [&](Graph &g) {
        g.literal_call = [&](const MathFunction &f, const HostTensor &x, const HostTensor &y) {
          return host_map(x, y, [&](float a, float b) { return shifted(f.host(a, b), &f == &sine ? 4 : -1); });
        };
      })[0];
  std::set<uint32_t> allowed, got;
  for (float v : {cos_of(sin_read, false), cos_of(sin_folded, false), cos_of(sin_folded, true)})
    allowed.insert(std::bit_cast<uint32_t>(v));
  for (const auto &r : nested) got.insert(std::bit_cast<uint32_t>(r[0]));
  check(got == allowed && !allowed.contains(std::bit_cast<uint32_t>(cos_of(sin_read, true))),
        "cos(sin(c)) folds cos only where sin folded: cos of the read sin is not known");

  const auto crossed = [&](Graph &g) {
    auto x = g.input({2, 4});
    const std::vector<std::pair<int, int>> widths{{1, 1}, {0, 0}};
    const auto p = g.add(pad(x.tensor, widths, c), host_pad(x.host, widths, c), host_pad(x.bound, widths, 0.0f), "pad",
                         Kind::Copy);
    const auto t = g.add(permute(p.tensor, {1, 0}), host_permute(p.host, {1, 0}), host_permute(p.bound, {1, 0}),
                         "transpose", Kind::Copy);
    return g.math(sine, g.binary('+', p, t));
  };
  check(choice_references(20261124, [&](Graph &g) { return std::vector{g.output(crossed(g), 0)}; }, {},
                          [&](Graph &g) { g.literal_call = folds_up; })[0].size() == 16,
        "sin(p + transpose(p)) for p padded top and bottom keeps each corner's way of knowing apart: four fold points");
  if (!clang.empty()) {
    const bool folds = literals.llvm(sine, host_scalar(c), host_scalar(c)).values[0] != sine.host(c, c);
    for (int n : {65, 200})
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto padded = padded_row_sum(sine, c, 64, n);
        const auto prepare = [&](Graph &g) { g.literal_call = std::ref(literals.llvm); };
        std::ostringstream discard;
        Graph g{HostRandom(20261124), {}, discard};
        prepare(g);
        const auto padded_output = padded(g)[0];
        GenerateOptions go{genType::LLVM};
        go.schedule = schedule;
        const auto generated = generate(padded_output.value.tensor, go);
        const auto sums = choice_references(20261124, padded, planned_sum_orders(generated.plan, g), prepare)[0];
        const auto what = "sum of sin(pad(x, c)) over " + std::to_string(n + 2) + " terms, " +
                          (schedule == ScheduleMode::Baseline ? "Baseline" : "Default");
        check(g.fold_points == (folds ? 2u : 0u), what + ": each end of the padding is a fold point if clang folds");
        const auto actual = execute(generated, clang, directory, what);
        compare(actual, *std::ranges::min_element(sums, {}, [&](const auto &r) { return max_ulps(actual, r); }), 0,
                what + " on LLVM");
      }
  }
  std::cout << "known arguments: sin(" << hex(c) << ") of a constant, of an input element of its bits and of "
            << "a padding" << std::endl;
}

struct Totals {
  size_t family_graphs[static_cast<size_t>(Step::Count)]{};
  size_t runs = 0, asm_rejections = 0, choice_points = 0, planned_points = 0, fold_points = 0, llvm_fold_points = 0,
         split_graphs = 0;
};

void run_case(const fs::path &root, const fs::path &cc, const fs::path &clang, CpuLiterals &literals,
              const std::string &case_name, bool blocked, uint64_t case_seed, uint64_t steps, Totals &totals) {
  const auto directory = root / case_name;
  fs::create_directories(directory);
  std::cout << "Graph " << case_name << " steps=" << steps << " artifacts=" << directory.string() << std::endl;
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9) << "--seed " << case_seed << " --cases 1 --steps " << steps << '\n';
  const auto c_math = [&](Graph &g) {
    c_kernel_math(g);
    g.literal_call = std::ref(literals.c);
  };
  const auto library_math = [&](Graph &g) { g.literal_call = std::ref(literals.llvm); };
  Graph graph{HostRandom(case_seed), {}, trace};
  c_math(graph);
  const auto outputs = build_case(graph, blocked, case_seed, steps);
  check(static_cast<bool>(trace), "could not write graph trace");
  totals.choice_points += graph.choice_terms.size();
  totals.fold_points += graph.fold_points;
  for (int f = 0; f < static_cast<int>(Step::Count); ++f) totals.family_graphs[f] += graph.families >> f & 1u;
  if (!clang.empty()) {
    std::ostringstream discard;
    Graph library{HostRandom(case_seed), {}, discard};
    library_math(library);
    build_case(library, blocked, case_seed, steps);
    totals.llvm_fold_points += library.fold_points;
  }
  std::map<std::pair<bool, std::vector<std::vector<size_t>>>, std::vector<std::vector<std::vector<float>>>> references;
  auto planned = [&](const KernelPlan &plan, bool library) -> const std::vector<std::vector<std::vector<float>>> & {
    auto orders = planned_sum_orders(plan, graph);
    totals.planned_points += std::ranges::count_if(orders, [](const auto &groups) { return !groups.empty(); });
    auto key = std::pair{library, orders};
    auto found = references.find(key);
    if (found == references.end())
      found = references
                  .emplace(key, choice_references(case_seed, case_builder(blocked, case_seed, steps), orders,
                                                  library ? std::function<void(Graph &)>(library_math)
                                                          : std::function<void(Graph &)>(c_math)))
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
        const bool library = backend == genType::LLVM;
        const auto &candidates = planned(generated.plan, library)[k];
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
    auto literals = cpu_literals(root, cc, clang);
    fold_probe(root, cc, clang, literals);
    fold_model_cases();
    known_argument_cases(root, clang, literals);
    constexpr int kinds = static_cast<int>(Step::Count);
    Totals totals;
    run_case(root, cc, clang, literals, "pinned-seed-632188619", false, 632188619, 16, totals);
    run_case(root, cc, clang, literals, "pinned-seed-3201764462", false, 3201764462, 16, totals);
    for (uint64_t index = 0; index <= cases; ++index) {
      const bool blocked = index == cases;
      const uint64_t case_seed = blocked ? seed : seed + index;
      run_case(root, cc, clang, literals, (blocked ? "blocked-matmul-seed-" : "seed-") + std::to_string(case_seed), blocked,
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
    std::cout << "Graph fuzz: " << cases << " small graphs + 1 blocked matmul + 2 pinned, " << totals.runs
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
