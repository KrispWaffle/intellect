#include "codegen/graph_fuzz.hpp"
#include "backends/cuda/access.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/webgpu/jit.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "compiler/moves.hpp"
#include "support/cuda_poison.hpp"
#include "support/strict_sums.hpp"
#include <iostream>
#include <map>

namespace fs = std::filesystem;
namespace {
struct Target {
  std::string name;
  genType type;
  std::function<std::vector<float>(GeneratedKernel, const std::string &context)> run_poisoned;
};

enum class Comparison { Exact, PlanOrder, Bounded, Unchecked, Count };
constexpr const char *comparison_names[] = {"exact", "exact in the plan's sum order or a fold", "bounded",
                                            "unchecked non-finite"};
static_assert(std::size(comparison_names) == static_cast<size_t>(Comparison::Count));

enum class GpuPath { RowGroup, MinMaxTree, SumTree, SharedTile, ReductionTile, Scatter, ReadCap, Attention, Count };
constexpr const char *path_names[] = {"row-group", "min-max-tree", "sum-tree", "shared-tile", "reduction-tile",
                                      "scatter", "read-cap", "attention"};
static_assert(std::size(path_names) == static_cast<size_t>(GpuPath::Count));

constexpr const char *variant_names[] = {"baseline", "default", "moved"};

GenerateOptions options(genType type, ScheduleMode schedule) {
  GenerateOptions go{type};
  go.schedule = schedule;
  return go;
}

// A fused kernel computes the device's math function with the same bits as
// this Baseline kernel: NVRTC runs with --fmad=false and without fast math.
std::vector<float> device_math(const Target &device, const MathFunction &f, const HostTensor &x, const HostTensor &y,
                               const std::function<std::string(std::string)> &mutate = {}) {
  const auto xt = std::make_shared<Tensor>(x.shape, x.values);
  const auto out = !f.binary      ? f.op(xt, xt)
                   : y.shape.empty() ? pow(xt, y.values[0])
                                     : f.op(xt, std::make_shared<Tensor>(y.shape, y.values));
  auto generated = generate(out, options(genType::CUDA, ScheduleMode::Baseline));
  if (mutate) generated.source = mutate(generated.source);
  return device.run_poisoned(std::move(generated), device.name + " " + f.name);
}

void within_bound(const MathFunction &f, const std::vector<float> &device, const HostTensor &x, const HostTensor &y,
                  const std::string &context) {
  compare(device, host_map(x, y, f.host).values, f.cuda_ulps,
          context + ": " + f.name + " within " + std::to_string(f.cuda_ulps) + " ulps of glibc");
}

HostTensor checked_device_math(const Target &device, const MathFunction &f, const HostTensor &x,
                               const HostTensor &y) {
  auto values = device_math(device, f, x, y);
  within_bound(f, values, x, y, device.name);
  return {host_broadcast_shape(x.shape, y.shape), std::move(values)};
}

struct MathCache {
  const Target &device;
  std::map<std::string, HostTensor> values;
  HostTensor operator()(const MathFunction &f, const HostTensor &x, const HostTensor &y) {
    std::string key = f.name;
    for (const HostTensor *t : {&x, &y}) {
      key += std::to_string(t->shape.size()) + ':';
      for (int d : t->shape) key += std::to_string(d) + ',';
      key.append(reinterpret_cast<const char *>(t->values.data()), t->values.size() * sizeof(float));
    }
    auto found = values.find(key);
    if (found == values.end()) found = values.emplace(key, checked_device_math(device, f, x, y)).first;
    return found->second;
  }
};

// The CUDA function each MathFunction renders to.
const char *cuda_call(const MathFunction &f) {
  const std::map<std::string_view, const char *> calls{
      {"exp", "expf"}, {"log", "logf"}, {"tanh", "tanhf"}, {"erf", "erff"}, {"sin", "sinf"},
      {"cos", "cosf"}, {"sqrt", "__fsqrt_rn"}, {"abs", "fabsf"}, {"pow", "powf"}};
  return calls.at(f.name);
}

// Spelled here rather than rendered, so a renderer bug in a call of constants
// cannot become its own reference.
GeneratedKernel literal_kernel(const MathFunction &f, const HostTensor &x, const HostTensor &y) {
  auto literal = [](float v) { return "__uint_as_float(0x" + hex(v) + "u)"; };
  std::string source = "extern \"C\" __global__ void literal_calls(float *out) {\n";
  for (size_t i = 0; i < x.values.size(); ++i)
    source += "  out[" + std::to_string(i) + "] = " + cuda_call(f) + "(" + literal(x.values[i]) +
              (f.binary ? ", " + literal(y.values[i]) : "") + ");\n";
  source += "}\n";
  return cuda_detail::source_kernel({source, "literal_calls", {}, {static_cast<int>(x.values.size())}, 1, 1},
                                    "graph fuzz");
}

// NVRTC evaluates some calls whose arguments a kernel knows to a value that is
// neither the device's nor the correctly rounded one, so the folded value is
// the one a kernel with the arguments as literals computes.
struct LiteralCache {
  const Target &device;
  std::map<std::tuple<std::string, uint32_t, uint32_t>, float> values;
  HostTensor operator()(const MathFunction &f, const HostTensor &x, const HostTensor &y) {
    auto key = [&](size_t i) {
      return std::tuple{std::string(f.name), std::bit_cast<uint32_t>(x.values[i]), std::bit_cast<uint32_t>(y.values[i])};
    };
    HostTensor missing_x{{0}, {}}, missing_y{{0}, {}};
    for (size_t i = 0; i < x.values.size(); ++i)
      if (!values.contains(key(i))) {
        missing_x.values.push_back(x.values[i]);
        missing_y.values.push_back(y.values[i]);
      }
    if (!missing_x.values.empty()) {
      missing_x.shape = missing_y.shape = {static_cast<int>(missing_x.values.size())};
      const auto literal = device.run_poisoned(literal_kernel(f, missing_x, missing_y),
                                               device.name + " " + f.name + " of literals");
      within_bound(f, literal, missing_x, missing_y, device.name + " literal");
      for (size_t i = 0; i < literal.size(); ++i)
        values[{f.name, std::bit_cast<uint32_t>(missing_x.values[i]), std::bit_cast<uint32_t>(missing_y.values[i])}] =
            literal[i];
    }
    HostTensor out{x.shape, {}};
    for (size_t i = 0; i < x.values.size(); ++i) out.values.push_back(values.at(key(i)));
    return out;
  }
};

std::string nudge_calls_up(std::string source, const std::string &function, int ulps) {
  size_t calls = 0;
  for (size_t at = source.find(function + "("); at != std::string::npos; at = source.find(function + "(", at)) {
    if (at > 0 && (std::isalnum(static_cast<unsigned char>(source[at - 1])) || source[at - 1] == '_')) {
      at += function.size();
      continue;
    }
    size_t depth = 0, end = at + function.size();
    do {
      depth += source[end] == '(';
      depth -= source[end] == ')';
      ++end;
    } while (depth);
    std::string call = source.substr(at, end - at);
    for (int i = 0; i < ulps; ++i) call = "nextafterf(" + call + ", __int_as_float(0x7f800000))";
    source.replace(at, end - at, call);
    at += call.size();
    ++calls;
  }
  check(calls > 0, "the kernel calls " + function);
  return source;
}

void return_first(GeneratedKernel &g) {
  size_t entries = 0;
  auto mutate = [&](std::string &source, const std::string &entry) {
    for (size_t at = source.find(entry); at != std::string::npos; at = source.find(entry, at)) {
      at = source.find('{', at) + 1;
      source.insert(at, " return; ");
      ++entries;
    }
  };
  if (g.backend == genType::WGSL)
    for (auto &launch : g.launches) mutate(launch.source, "@compute");
  else
    mutate(g.source, "__global__ void");
  check(entries > 0, "the kernel has an entry point");
}

Comparison compare_exact(const std::vector<float> &actual, const std::vector<std::vector<float>> &references,
                        const std::string &context) {
  const auto &closest = *std::ranges::min_element(references, {}, [&](const auto &r) { return max_ulps(actual, r); });
  compare(actual, closest, 0, context + (references.size() > 1 ? " exact in the plan's sum order or a fold" : " exact"));
  return references.size() > 1 ? Comparison::PlanOrder : Comparison::Exact;
}

// Measured on Dawn with Vulkan on an RTX 3060 Ti: WGSL computes every other
// kind bit for bit. The shader compiler fuses multiplies and adds, folds
// (x + y) - x to y, and division, mean and the math builtins round their own
// way. It was not seen to refold a sum of independent terms.
constexpr uint32_t wgsl_rounded = bit(Kind::Add) | bit(Kind::Product) | bit(Kind::Division) | bit(Kind::Mean) |
                                  bit(Kind::Matmul) | bit(Kind::Conv) | bit(Kind::Math) | bit(Kind::Softmax);

float wgsl_tolerance(const Checked &output) {
  return output.kinds_drawn & (bit(Kind::Math) | bit(Kind::Softmax)) ? 1e-4f : 1e-5f;
}

double allowance(const Checked &output, size_t i) {
  return 1e-6 + std::max(wgsl_tolerance(output) * std::fabs(double(output.value.host.values[i])),
                         double(output.value.bound.values[i]));
}

std::string shown(double x) {
  std::ostringstream out;
  out << std::setprecision(9) << x;
  return out.str();
}

// docs/webgpu.md: WGSL may assume no infinity or NaN, so an output after a
// non-finite value is only checked to be written.
Comparison compare_wgsl(const Checked &output, const std::vector<float> &actual, const std::string &context,
                        const std::vector<std::vector<float>> &references) {
  if (!output.finite) return Comparison::Unchecked;
  if (!(output.kinds_drawn & wgsl_rounded)) return compare_exact(actual, references, context);
  const auto &want = output.value.host.values;
  const auto &bound = output.value.bound.values;
  check(actual.size() == want.size(), context + ": output size");
  for (size_t i = 0; i < want.size(); ++i)
    if (std::isfinite(bound[i]))
      check(std::fabs(double(actual[i]) - want[i]) <= allowance(output, i),
            context + ": element " + std::to_string(i) + " expected " + shown(want[i]) + ", got " + shown(actual[i]) +
                ", allowed " + shown(allowance(output, i)) + " = 1e-6 + max(" + shown(wgsl_tolerance(output)) +
                " x |expected|, bound " + shown(bound[i]) + ")");
  return Comparison::Bounded;
}

GeneratedKernel moved(const GeneratedKernel &g, HostRandom &random) {
  KernelPlan plan = g.plan;
  for (size_t stage = 0; stage < plan.stages.size(); ++stage)
    for (int step = 1 + random.below(3); step > 0; --step) {
      auto moves = schedule_moves(plan, stage, genType::CUDA, SumOrder::Strict);
      if (moves.empty()) break;
      plan.stages[stage].schedule = std::move(moves[static_cast<size_t>(random.below(static_cast<int>(moves.size())))]);
    }
  return render_like(std::move(plan), g);
}

uint32_t paths(const KernelPlan &plan, genType type) {
  uint32_t found = 0;
  auto mark = [&](GpuPath p) { found |= 1u << static_cast<int>(p); };
  for (const auto &stage : plan.stages) {
    const auto &s = stage.schedule;
    const bool shares = std::ranges::any_of(s.transforms, [](const Transform &t) { return t.kind == TransformKind::Share; });
    if (s.kind == ScheduleKind::CudaTreeRow) mark(GpuPath::RowGroup);
    if (s.kind == ScheduleKind::CudaScatter) mark(GpuPath::Scatter);
    if (s.kind == ScheduleKind::WgslAttention) mark(GpuPath::Attention);
    if (type == genType::CUDA && cuda_tree(s)) mark(reassociates(stage) ? GpuPath::SumTree : GpuPath::MinMaxTree);
    if (shares && stage.compute) mark(stage.compute->op == Op::MATMUL ? GpuPath::SharedTile : GpuPath::ReductionTile);
  }
  return found;
}

bool needs_read_cap(const TensorPtr &output) {
  const auto plan = generate(output, options(genType::C, ScheduleMode::Baseline)).plan;
  constexpr size_t wgsl_max_stage_reads = 7;
  return std::ranges::any_of(plan.stages, [](const StagePlan &s) { return s.read_buffers.size() > wgsl_max_stage_reads; });
}

struct Totals {
  size_t comparisons[std::size(variant_names)][static_cast<size_t>(Comparison::Count)]{};
  size_t paths[static_cast<size_t>(GpuPath::Count)]{};
  size_t families[static_cast<size_t>(Step::Count)]{};
  size_t runs = 0, choice_points = 0, fold_points = 0, planned_points = 0, rebuilds = 0, reordered_bits = 0,
         unbounded = 0;
};

void run_case(const Target &device, const fs::path &root, const std::string &case_name, bool blocked,
              uint64_t case_seed, uint64_t steps, Totals &totals) {
  const auto directory = root / case_name;
  fs::create_directories(directory);
  std::cout << "Graph " << case_name << " steps=" << steps << " artifacts=" << directory.string() << std::endl;
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9) << "--backend " << device.name << " --seed " << case_seed << " --cases 1 --steps "
        << steps << '\n';
  MathCache math{device, {}};
  LiteralCache literals{device, {}};
  auto prepare = [&](Graph &g) {
    g.track_folds = device.type != genType::WGSL;
    if (device.type == genType::CUDA) {
      g.evaluate = std::ref(math);
      g.literal_call = std::ref(literals);
    }
  };
  Graph graph{HostRandom(case_seed), {}, trace};
  prepare(graph);
  const auto outputs = build_case(graph, blocked, case_seed, steps);
  check(static_cast<bool>(trace), "could not write graph trace");
  for (size_t f = 0; f < std::size(totals.families); ++f) totals.families[f] += graph.families >> f & 1u;
  totals.choice_points += graph.choice_terms.size();
  totals.fold_points += graph.fold_points;
  HostRandom move_random(case_seed);
  const size_t variants = device.type == genType::CUDA ? 3 : 2;
  for (size_t k = 0; k < outputs.size(); ++k) {
    const auto &output = outputs[k];
    const bool read_cap = device.type == genType::WGSL && needs_read_cap(output.value.tensor);
    for (size_t variant = 0; variant < variants; ++variant) {
      std::string name = device.name + "-" + variant_names[variant];
      if (k + 1 < outputs.size()) name += "-" + Graph::name(output.value);
      const std::string context = case_name + " " + name;
      std::cout << context << std::endl;
      auto generated = generate(output.value.tensor,
                                options(device.type, variant ? ScheduleMode::Default : ScheduleMode::Baseline));
      if (variant == 2) generated = moved(generated, move_random);
      const uint32_t reached = paths(generated.plan, device.type) | (read_cap ? 1u << static_cast<int>(GpuPath::ReadCap) : 0);
      for (size_t p = 0; p < std::size(totals.paths); ++p) totals.paths[p] += reached >> p & 1u;
      write(directory / (name + ".source.txt"), generated.source);
      write(directory / (name + ".plan.txt"), pretty_print_plan(generated.plan));
      const auto actual = device.run_poisoned(generated, context);
      const bool exact = device.type == genType::CUDA || (output.finite && !(output.kinds_drawn & wgsl_rounded));
      const auto orders = exact ? planned_sum_orders(generated.plan, graph) : std::vector<std::vector<size_t>>{};
      const bool reordered = std::ranges::any_of(orders, [](const auto &groups) { return !groups.empty(); });
      std::vector<std::vector<float>> references{output.value.host.values};
      if (reordered || (exact && graph.fold_points)) {
        references = choice_references(case_seed, case_builder(blocked, case_seed, steps), orders, prepare)[k];
        totals.rebuilds += references.size();
        for (const auto &groups : orders) totals.planned_points += !groups.empty();
        totals.reordered_bits += actual != output.value.host.values;
      }
      const auto comparison = device.type == genType::WGSL ? compare_wgsl(output, actual, context, references)
                                                           : compare_exact(actual, references, context);
      ++totals.comparisons[variant][static_cast<size_t>(comparison)];
      if (comparison == Comparison::Bounded)
        totals.unbounded += std::ranges::count_if(output.value.bound.values, [](float e) { return std::isinf(e); });
      ++totals.runs;
    }
  }
}

void rejection_cases(const Target &device, const fs::path &root) {
  const auto directory = root / "rejections";
  fs::create_directories(directory);
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9);
  auto graph = [&] {
    Graph g{HostRandom(20261117), {}, trace};
    g.max_elements = 256;
    if (device.type == genType::CUDA) {
      g.evaluate = [&](const MathFunction &f, const HostTensor &x, const HostTensor &y) {
        return checked_device_math(device, f, x, y);
      };
    }
    return g;
  };
  const auto baseline = options(device.type, ScheduleMode::Baseline);
  const std::string prefix = device.name + " rejection case: ";
  auto caught = [&](const std::string &what, const Checked &output, const GeneratedKernel &generated,
                    const std::function<std::string(const std::vector<float> &)> &distance) {
    const auto actual = device.run_poisoned(generated, prefix + what);
    std::cout << prefix << what << ": " << distance(actual) << std::endl;
    rejects([&] {
      if (device.type == genType::WGSL) compare_wgsl(output, actual, prefix + what, {output.value.host.values});
      else compare_exact(actual, {output.value.host.values}, prefix + what);
    }, prefix + what + " caught");
  };
  auto ulps_from = [](const Checked &output) {
    return [want = output.value.host.values](const std::vector<float> &actual) {
      return std::to_string(max_ulps(actual, want)) + " ulps from the reference";
    };
  };

  {
    auto g = graph();
    const auto sum = g.binary('+', g.input({4, 8}), g.input({4, 8}));
    auto generated = generate(sum.tensor, baseline);
    return_first(generated);
    const auto message = rejects([&] { device.run_poisoned(generated, prefix + "a kernel that writes nothing"); },
                                 prefix + "a kernel that writes nothing caught");
    std::cout << prefix << "a kernel that writes nothing: " << message << std::endl;
  }
  {
    auto g = graph();
    HostTensor host{{4, 8}, {}};
    for (int i = 0; i < 32; ++i) host.values.push_back(static_cast<float>(g.random.below(64) - 32) / 128);
    const auto x = g.add(std::make_shared<Tensor>(host.shape, host.values), host, zero_bound(host.shape), "input",
                         Kind::Copy);
    const auto sum = g.binary('+', x, g.constant(1.5f));
    auto output = g.output(sum, 0);
    output.value.tensor = sum.tensor + tensor(0x1p-23f);
    caught("an exact output one ulp off", output, generate(output.value.tensor, baseline),
           [&](const std::vector<float> &actual) {
             check(max_ulps(actual, output.value.host.values) == 1, prefix + "the offset moves the output one ulp");
             return ulps_from(output)(actual);
           });
  }
  if (device.type == genType::CUDA) {
    for (bool fused_softmax : {false, true}) {
      auto g = graph();
      const auto x = g.input({2, 40});
      const auto output = g.output(fused_softmax ? g.softmax(x, 1, false) : g.math(math_function("exp"), x), 0);
      auto generated = generate(output.value.tensor, baseline);
      generated.source = nudge_calls_up(generated.source, "expf", 1);
      caught(std::string(fused_softmax ? "softmax" : "exp") + " with expf 1 ulp off the device's", output, generated,
             ulps_from(output));
    }
    {
      auto g = graph();
      const auto &exp = math_function("exp");
      const auto x = g.input({4, 64}).host;
      const auto wrong = device_math(device, exp, x, x, [&](std::string source) {
        return nudge_calls_up(std::move(source), "expf", static_cast<int>(exp.cuda_ulps) + 1);
      });
      const auto glibc = host_map(x, x, exp.host).values;
      uint64_t least = UINT64_MAX;
      for (size_t i = 0; i < glibc.size(); ++i) least = std::min(least, ulps_apart(wrong[i], glibc[i]));
      std::cout << prefix << "device exp " << exp.cuda_ulps + 1 << " ulps high: " << least << " to "
                << max_ulps(wrong, glibc) << " ulps from glibc, bound " << exp.cuda_ulps << std::endl;
      rejects([&] { within_bound(exp, wrong, x, x, prefix + "device exp"); }, prefix + "device exp beyond its bound caught");
    }
  } else {
    auto offset = [&](const std::string &what, Checked output) {
      double most = 0;
      for (size_t i = 0; i < output.value.host.values.size(); ++i) most = std::max(most, allowance(output, i));
      const auto value = output.value;
      output.value.tensor = value.tensor + tensor(static_cast<float>(1.25 * most));
      caught(what + " 1.25 times its largest allowance off", output, generate(output.value.tensor, baseline),
             [&](const std::vector<float> &actual) {
               double least = INFINITY;
               for (size_t i = 0; i < actual.size(); ++i)
                 least = std::min(least, std::fabs(double(actual[i]) - value.host.values[i]) / allowance(output, i));
               return "at least " + shown(least) + " times the allowance";
             });
    };
    for (bool math : {false, true}) {
      auto g = graph();
      const auto a = g.input({4, 8});
      offset(math ? "exp" : "a product",
             g.output(math ? g.math(math_function("exp"), a) : g.binary('*', a, g.input({4, 8})), 0));
    }
    {
      auto g = graph();
      offset("the blocked matmul", g.output(g.blocked_matmul(), 0));
    }
    {
      auto g = graph();
      HostTensor host{{4, 8}, {}};
      for (int i = 0; i < 32; ++i) host.values.push_back(1024.0f + static_cast<float>(g.random.below(64)) / 8);
      const auto x = g.add(std::make_shared<Tensor>(host.shape, host.values), host, zero_bound(host.shape), "input",
                           Kind::Copy);
      const auto output = g.output(g.binary('-', g.binary('+', x, g.input({4, 8})), x), 0);
      for (size_t i = 0; i < host.values.size(); ++i)
        check(output.value.bound.values[i] > 10 * wgsl_tolerance(output) * std::fabs(output.value.host.values[i]),
              prefix + "(x + y) - x is bounded by its cancellation, not the tolerance");
      offset("(x + y) - x with |x| near 1000", output);
    }
    {
      auto g = graph();
      const auto x = g.input({4, 8}), y = g.input({4, 8});
      const auto mask = g.binary('<', x, g.binary('-', g.binary('+', x, y), y));
      const auto chosen = g.select(mask, x, g.input({4, 8}));
      size_t flips = 0;
      for (size_t i = 0; i < mask.bound.values.size(); ++i) {
        flips += mask.bound.values[i] != 0;
        check(mask.bound.values[i] == 0 || std::isinf(chosen.bound.values[i]),
              prefix + "where after a comparison that may flip is only checked to be written");
      }
      check(flips > 0, prefix + "x < (x + y) - y may flip");
      std::cout << prefix << "where over x < (x + y) - y: " << flips << " of " << mask.bound.values.size()
                << " elements may flip, their bound infinite" << std::endl;
    }
    {
      auto log_softmax_row = [&](std::vector<std::vector<size_t>> orders) {
        auto g = graph();
        g.sum_orders = std::move(orders);
        HostTensor host{{1, 64}, std::vector<float>(64, -17.0f)};
        host.values[0] = 0;
        const auto x = g.add(std::make_shared<Tensor>(host.shape, host.values), host, zero_bound(host.shape), "input",
                             Kind::Copy);
        return g.output(g.softmax(x, 1, true), 0);
      };
      const auto sequential = log_softmax_row({}), tree = log_softmax_row({{64}});
      const double moved = std::fabs(double(tree.value.host.values[0]) - sequential.value.host.values[0]);
      std::cout << prefix << "log_softmax of [0, -17 x 63] summed as a tree: " << shown(moved)
                << " from the sequential sum, allowed " << shown(allowance(sequential, 0)) << std::endl;
      check(moved > 0 && moved <= allowance(sequential, 0),
            prefix + "log_softmax's allowance covers the order of its sum");
    }
  }
  {
    auto g = graph();
    const auto x = g.input({4, 64});
    const auto sum = g.add(::sum(x.tensor, {1}, true), g.reduce_reference(x.host, ReduceKind::Sum, 1, true),
                           reduce_bound(x, ReduceKind::Sum, 1, true), "sum " + Graph::name(x), Kind::Sum);
    const auto generated = generate(sum.tensor, options(device.type, ScheduleMode::Default));
    const auto orders = planned_sum_orders(generated.plan, g);
    check(orders.size() == 1 && !orders[0].empty(), prefix + "Default adds a sum of 64 terms in another order");
    auto again = graph();
    again.sum_orders = orders;
    const auto planned = again.reduce_reference(again.input({4, 64}).host, ReduceKind::Sum, 1, true).values;
    const auto &sequential = sum.host.values;
    check(planned != sequential, prefix + "the plan's order and the sequential order round 64 terms differently");
    const auto actual = device.run_poisoned(generated, prefix + "a sum of 64 terms");
    std::string groups;
    for (size_t n : orders[0]) groups += (groups.empty() ? "" : ",") + std::to_string(n);
    std::cout << prefix << "a Default sum of 64 terms in groups " << groups << ": " << max_ulps(actual, sequential)
              << " ulps from the sequential order, " << max_ulps(actual, planned) << " from the plan's" << std::endl;
    compare_exact(actual, {planned}, prefix + "a Default sum of 64 terms in the plan's order");
    KernelPlan scalar = generated.plan;
    for (auto &stage : scalar.stages) stage.schedule = {};
    const auto ignored = device.run_poisoned(render_like(std::move(scalar), generated), prefix + "a sequential sum");
    std::cout << prefix << "the same plan's sum of 64 terms in sequence: " << max_ulps(ignored, sequential)
              << " ulps from the sequential order, " << max_ulps(ignored, planned) << " from the plan's" << std::endl;
    rejects([&] { compare_exact(ignored, {planned}, prefix + "a kernel that ignores its tree"); },
            prefix + "a kernel that adds a planned tree's terms in sequence caught");
  }
}

void fold_cases(const Target &device) {
  const std::string prefix = device.name + " fold case: ";
  MathCache math{device, {}};
  LiteralCache literals{device, {}};
  auto prepare = [&](Graph &g) {
    g.evaluate = std::ref(math);
    g.literal_call = std::ref(literals);
  };
  for (const char *name : {"tanh", "erf"}) {
    const auto &f = math_function(name);
    const HostTensor x{{2001}, input_values()};
    const auto read = device_math(device, f, x, x);
    std::vector<float> literal;
    for (size_t at = 0; at < x.values.size(); at += 64) {
      HostTensor part{{}, {x.values.begin() + static_cast<ptrdiff_t>(at),
                           x.values.begin() + static_cast<ptrdiff_t>(std::min(x.values.size(), at + 64))}};
      part.shape = {static_cast<int>(part.values.size())};
      const auto values = literals(f, part, part).values;
      literal.insert(literal.end(), values.begin(), values.end());
    }
    std::vector<float> folded;
    size_t rounded = 0;
    float c = NAN;
    bool c_rounded = true;
    for (size_t i = 0; i < literal.size(); ++i) {
      if (literal[i] == read[i]) continue;
      folded.push_back(x.values[i]);
      const bool correct = literal[i] == static_cast<float>(f.in_double(x.values[i], 0));
      rounded += correct;
      if (std::isnan(c) || (c_rounded && !correct)) {
        c = x.values[i];
        c_rounded = correct;
      }
    }
    std::cout << prefix << name << " of 2001 literal arguments differs from the read argument's at " << folded.size()
              << ", " << rounded << " of them correctly rounded" << std::endl;
    check(!std::isnan(c), prefix + "NVRTC evaluates " + name + " of a literal argument to another value");
    for (size_t i = 0; i < std::min<size_t>(4, folded.size()); ++i) {
      const auto one = host_scalar(folded[i]);
      const auto single = device.run_poisoned(generate(f.op(tensor(folded[i]), tensor(folded[i])),
                                                        options(genType::CUDA, ScheduleMode::Baseline)),
                                               prefix + "one literal");
      check(single == literals(f, one, one).values, prefix + "the rendered call of a literal gives the spelled one's value");
    }
    const auto build = [&](Graph &g) { return std::vector{g.output(g.math(f, g.constant(c)), 0)}; };
    const auto references = choice_references(20261124, build, {}, prepare)[0];
    check(references.size() == 2, prefix + "a known call is one fold point");
    std::ostringstream discard;
    Graph g{HostRandom(20261124), {}, discard};
    prepare(g);
    const auto output = build(g)[0];
    auto generated = generate(output.value.tensor, options(genType::CUDA, ScheduleMode::Baseline));
    const auto what = prefix + name + "(" + hex(c) + ")";
    const auto actual = device.run_poisoned(generated, what);
    std::cout << what << ": the kernel gives " << hex(actual[0]) << ", the read argument " << hex(references[0][0])
              << ", correctly rounded " << hex(static_cast<float>(f.in_double(c, 0))) << std::endl;
    compare_exact(actual, references, what);
    const float up = std::nextafter(actual[0], INFINITY);
    const int off = std::ranges::any_of(references, [&](const auto &r) { return r[0] == up; }) ? 2 : 1;
    generated.source = nudge_calls_up(generated.source, std::string(name) + "f", off);
    const auto nudged = device.run_poisoned(generated, what + " " + std::to_string(off) + " ulps off");
    rejects([&] { compare_exact(nudged, references, what + " off"); }, what + " off the folded value caught");
    for (int n : {65, 200})
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto padded = padded_row_sum(f, c, 64, n);
        Graph p{HostRandom(20261124), {}, discard};
        prepare(p);
        const auto padded_output = padded(p)[0];
        const auto plan = generate(padded_output.value.tensor, options(genType::CUDA, schedule));
        const auto sums = choice_references(20261124, padded, planned_sum_orders(plan.plan, p), prepare)[0];
        const auto row = prefix + "sum of " + name + "(pad(x, " + hex(c) + ")) over " + std::to_string(n + 2) +
                         " terms, " + (schedule == ScheduleMode::Baseline ? "Baseline" : "Default");
        check(p.fold_points == 2, row + ": each end of the padding is a fold point");
        const auto summed = device.run_poisoned(plan, row);
        const auto &match = *std::ranges::min_element(sums, {}, [&](const auto &r) { return max_ulps(summed, r); });
        std::cout << row << ": matches reference " << (&match - sums.data()) << " of " << sums.size() << std::endl;
        compare_exact(summed, sums, row);
      }
  }
}
}

int main(int argc, char **argv) {
  try {
    uint64_t seed = 20261023, cases = 16, steps = 16;
    fs::path root;
    std::string backend;
    bool require = false, require_families = false;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--require") require = true;
      else if (arg == "--require-families") require_families = true;
      else if (i + 1 < argc && arg == "--backend") backend = argv[++i];
      else if (i + 1 < argc && arg == "--seed") seed = number(argv[++i]);
      else if (i + 1 < argc && arg == "--cases") cases = number(argv[++i]);
      else if (i + 1 < argc && arg == "--steps") steps = number(argv[++i]);
      else if (i + 1 < argc && arg == "--work-root") root = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + arg);
    }
    check(cases >= 1 && cases <= 128 && steps >= 1 && steps <= 16, "bounds: --cases 1..128, --steps 1..16");
    check(!root.empty(), "--work-root is required");
    check(backend == "cuda" || backend == "nerve" || backend == "webgpu", "--backend cuda, nerve or webgpu");
    root = fs::absolute(root);
    Target device{backend, backend == "webgpu" ? genType::WGSL : genType::CUDA, {}};
    std::string unavailable;
    if (backend == "cuda") {
      const auto available = CudaJitKernel::availability();
      if (!available.available) unavailable = available.reason;
      else {
        CudaJitOptions jit;
        jit.context = poison_allocations_and_share_context();
        device.run_poisoned = [jit](GeneratedKernel g, const std::string &context) {
          return run_cuda_poisoned(CudaJitKernel::compile(std::move(g), jit), context);
        };
      }
    } else if (backend == "nerve") {
      const auto available = nerve_availability();
      if (!available.available) unavailable = available.reason;
      else {
        NerveOptions nerve;
        nerve.context = NerveContext::create();
        device.run_poisoned = [nerve](GeneratedKernel g, const std::string &context) {
          return run_cuda_poisoned<NerveKernel, NerveDeviceInput>(NerveKernel::compile(std::move(g), nerve), context);
        };
      }
    } else {
      const auto available = webgpu_availability();
      if (!available.available) unavailable = available.reason;
      else {
        webgpu_detail::test::upload_output_before_run(true);
        device.run_poisoned = [](GeneratedKernel g, const std::string &context) {
          return run_poisoned(WebGpuKernel::compile(std::move(g)), context);
        };
      }
    }
    if (!unavailable.empty()) {
      std::cout << backend << " unavailable: " << unavailable << '\n';
      return require ? 1 : 77;
    }
    rejection_cases(device, root);
    if (device.type == genType::CUDA) fold_cases(device);
    Totals totals;
    struct Pin { uint64_t seed, steps; };
    const auto pinned = device.type == genType::WGSL
                            ? std::vector<Pin>{{630264003, 8}, {630264921, 8}, {3576538741, 8}, {3576539150, 8},
                                               {3576539050, 8}, {4284221184, 8}, {4284221648, 8}, {4284221996, 8},
                                               {2136109619, 8}, {3553938432, 8}, {492975747, 8}}
                            : std::vector<Pin>{{3576538422, 16}, {2136108935, 16}, {1517491126, 16}, {3215969813, 16}};
    for (const auto &pin : pinned)
      run_case(device, root, "pinned-seed-" + std::to_string(pin.seed), false, pin.seed, pin.steps, totals);
    for (uint64_t index = 0; index <= cases; ++index) {
      const bool blocked = index == cases;
      const uint64_t case_seed = blocked ? seed : seed + index;
      run_case(device, root, (blocked ? "blocked-matmul-seed-" : "seed-") + std::to_string(case_seed), blocked,
               case_seed, steps, totals);
    }
    std::cout << "Graphs per family:";
    for (size_t f = 0; f < std::size(totals.families); ++f) std::cout << ' ' << step_names[f] << '=' << totals.families[f];
    std::cout << "\nPlans per GPU path:";
    for (size_t p = 0; p < std::size(totals.paths); ++p) std::cout << ' ' << path_names[p] << '=' << totals.paths[p];
    std::cout << '\n';
    std::cout << "Sum choice points: " << totals.choice_points << " in the graphs, " << totals.planned_points
              << " in a plan's order (counted per run); fold points: " << totals.fold_points << " in the graphs; "
              << totals.rebuilds << " references rebuilt, " << totals.reordered_bits
              << " outputs whose bits the plan's order or a fold changed\n";
    for (size_t v = 0; v < (device.type == genType::CUDA ? 3u : 2u); ++v) {
      std::cout << "Outputs compared, " << variant_names[v] << ':';
      for (size_t c = 0; c < static_cast<size_t>(Comparison::Count); ++c)
        std::cout << ' ' << comparison_names[c] << '=' << totals.comparisons[v][c];
      std::cout << '\n';
    }
    if (device.type == genType::WGSL)
      std::cout << "Unchecked non-finite outputs are only checked to be written: WGSL may assume no infinity or NaN\n"
                << "Elements of bounded outputs whose bound is infinite, only checked to be written: "
                << totals.unbounded << '\n';
    if (require_families) {
      for (size_t f = 0; f < std::size(totals.families); ++f)
        check(totals.families[f] > 0, std::string("no graph drew ") + step_names[f]);
      const auto required = device.type == genType::CUDA
                                ? std::vector<GpuPath>{GpuPath::RowGroup, GpuPath::SumTree, GpuPath::SharedTile}
                                : std::vector<GpuPath>{GpuPath::ReadCap, GpuPath::Attention};
      for (auto p : required)
        check(totals.paths[static_cast<size_t>(p)] > 0, std::string("no plan reached ") + path_names[static_cast<size_t>(p)]);
      size_t exact = 0;
      for (const auto &variant : totals.comparisons)
        exact += variant[static_cast<size_t>(Comparison::Exact)] + variant[static_cast<size_t>(Comparison::PlanOrder)];
      check(exact > 0, "no output was compared bit for bit");
    }
    std::cout << "GPU graph fuzz on " << backend << ": " << cases << " graphs + 1 blocked matmul + " << pinned.size()
              << " pinned, " << totals.runs
              << " runs, " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "GPU graph fuzz failure: " << e.what() << '\n';
    return 1;
  }
}
