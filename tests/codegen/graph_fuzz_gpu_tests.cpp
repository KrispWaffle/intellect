#include "codegen/graph_fuzz.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/webgpu/jit.hpp"
#include "backends/webgpu/runtime_test.hpp"
#include "compiler/moves.hpp"
#include "support/cuda_poison.hpp"
#include "support/gpu_tolerance.hpp"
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

enum class Comparison { Exact, PlanOrder, Tolerance, Unchecked, Count };
constexpr const char *comparison_names[] = {"exact", "exact in the plan's sum order", "tolerance",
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

std::vector<std::vector<std::vector<size_t>>> sum_choices(const KernelPlan &plan, const std::vector<size_t> &terms) {
  std::vector<std::pair<uint64_t, std::vector<size_t>>> reordered;
  for (size_t i = 0; i < plan.stages.size(); ++i) {
    if (!reassociates(plan.stages[i])) continue;
    const auto &s = plan.stages[i].schedule;
    const auto grouped = s.kind == ScheduleKind::CudaTreeRow ? tree_reduction_schedule(s.row_threads) : s;
    std::vector<size_t> groups;
    for (const Transform &t : grouped.transforms)
      if (t.kind == TransformKind::Group) groups.push_back(static_cast<size_t>(t.amount));
    reordered.emplace_back(reordered_terms(plan, i), std::move(groups));
  }
  std::vector<std::vector<std::vector<size_t>>> choices;
  for (size_t n : terms) {
    auto &orders = choices.emplace_back(1);
    for (const auto &[count, groups] : reordered)
      if (count == n && std::ranges::find(orders, groups) == orders.end()) orders.push_back(groups);
  }
  return choices;
}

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
  compare(actual, closest, 0, context + (references.size() > 1 ? " exact in the plan's sum order" : " exact"));
  return references.size() > 1 ? Comparison::PlanOrder : Comparison::Exact;
}

// Measured on Dawn with Vulkan on an RTX 3060 Ti: WGSL computes every other
// kind bit for bit. The shader compiler fuses multiplies and adds, and
// division, mean and the math builtins round their own way.
constexpr uint32_t wgsl_rounded = bit(Kind::Product) | bit(Kind::Division) | bit(Kind::Mean) | bit(Kind::Matmul) |
                                  bit(Kind::Conv) | bit(Kind::Math) | bit(Kind::Softmax);

float wgsl_tolerance(const Checked &output) {
  return output.kinds_drawn & (bit(Kind::Math) | bit(Kind::Softmax)) ? 1e-4f : 1e-5f;
}

// docs/webgpu.md: WGSL may assume no infinity or NaN, so an output after a
// non-finite value is only checked to be written.
Comparison compare_wgsl(const Checked &output, const std::vector<float> &actual, const std::string &context,
                        const std::vector<std::vector<float>> &references, const std::vector<float> &magnitude = {}) {
  if (!output.finite) return Comparison::Unchecked;
  const auto &want = output.value.host.values;
  if (!magnitude.empty()) {
    // A fused multiply-add chain and the sequential sum of n products differ
    // by up to about 2 n u sum |a_i b_i| (u = 2^-24), under 1e-5 of that sum
    // for n <= 83. Products that cancel leave the result far below the sum,
    // so the tolerance scales with the sum rather than the result.
    check(actual.size() == want.size(), context + " size");
    for (size_t i = 0; i < want.size(); ++i)
      check(std::fabs(double(actual[i]) - want[i]) <= 1e-6 + 1e-5 * magnitude[i],
            context + " element " + std::to_string(i) + " within 1e-6 + 1e-5 x " + std::to_string(magnitude[i]) +
                ": got " + std::to_string(actual[i]) + ", expected " + std::to_string(want[i]));
    return Comparison::Tolerance;
  }
  if (!(output.kinds_drawn & wgsl_rounded)) return compare_exact(actual, references, context);
  const auto error = mismatch(actual, want, wgsl_tolerance(output));
  check(error.empty(), context + " within " + std::to_string(wgsl_tolerance(output)) + ": " + error);
  return Comparison::Tolerance;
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

std::vector<float> blocked_magnitude(const Graph &g) {
  auto absolute = [](HostTensor t) {
    for (float &v : t.values) v = std::fabs(v);
    return t;
  };
  return host_matmul(absolute(g.values[0].host), absolute(g.values[1].host)).values;
}

struct Totals {
  size_t comparisons[std::size(variant_names)][static_cast<size_t>(Comparison::Count)]{};
  size_t paths[static_cast<size_t>(GpuPath::Count)]{};
  size_t families[static_cast<size_t>(Step::Count)]{};
  size_t runs = 0, choice_points = 0, planned_points = 0, rebuilds = 0, reordered_bits = 0;
};

constexpr size_t max_sum_orders = 64;

void run_case(const Target &device, const fs::path &root, const std::string &case_name, bool blocked,
              uint64_t case_seed, uint64_t steps, Totals &totals) {
  const auto directory = root / case_name;
  fs::create_directories(directory);
  std::cout << "Graph " << case_name << " steps=" << steps << " artifacts=" << directory.string() << std::endl;
  std::ofstream trace(directory / "graph.txt");
  trace << std::setprecision(9) << "--backend " << device.name << " --seed " << case_seed << " --cases 1 --steps "
        << steps << '\n';
  MathCache math{device, {}};
  auto prepare = [&](Graph &g) {
    g.every_sum_chooses = true;
    if (device.type == genType::CUDA) g.evaluate = std::ref(math);
  };
  Graph graph{HostRandom(case_seed), {}, trace};
  prepare(graph);
  const auto outputs = build_case(graph, blocked, case_seed, steps);
  check(static_cast<bool>(trace), "could not write graph trace");
  for (size_t f = 0; f < std::size(totals.families); ++f) totals.families[f] += graph.families >> f & 1u;
  totals.choice_points += graph.choice_terms.size();
  const auto magnitude =
      blocked && device.type == genType::WGSL ? blocked_magnitude(graph) : std::vector<float>{};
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
      const bool exact = device.type == genType::CUDA ||
                         (output.finite && magnitude.empty() && !(output.kinds_drawn & wgsl_rounded));
      const auto choices = exact ? sum_choices(generated.plan, graph.choice_terms)
                                 : std::vector<std::vector<std::vector<size_t>>>{};
      size_t combinations = 1;
      for (const auto &orders : choices) combinations *= orders.size();
      check(combinations <= max_sum_orders, context + ": " + std::to_string(combinations) +
                                                " combinations of sum orders, above the cap of " +
                                                std::to_string(max_sum_orders));
      std::vector<std::vector<float>> references{output.value.host.values};
      if (combinations > 1) {
        references = sum_order_references(blocked, case_seed, steps, choices, prepare)[k];
        totals.rebuilds += combinations;
        for (const auto &orders : choices) totals.planned_points += orders.size() > 1;
        totals.reordered_bits += actual != output.value.host.values;
      }
      const auto comparison = device.type == genType::WGSL
                                  ? compare_wgsl(output, actual, context, references, magnitude)
                                  : compare_exact(actual, references, context);
      ++totals.comparisons[variant][static_cast<size_t>(comparison)];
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
    g.every_sum_chooses = true;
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
                    const std::function<std::string(const std::vector<float> &)> &distance,
                    const std::vector<float> &magnitude = {}) {
    const auto actual = device.run_poisoned(generated, prefix + what);
    std::cout << prefix << what << ": " << distance(actual) << std::endl;
    rejects([&] {
      if (device.type == genType::WGSL) compare_wgsl(output, actual, prefix + what, {output.value.host.values}, magnitude);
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
    const auto x = g.add(std::make_shared<Tensor>(host.shape, host.values), host, "input", Kind::Copy);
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
    for (bool math : {false, true}) {
      auto g = graph();
      const auto a = g.input({4, 8});
      const auto value = math ? g.math(math_function("exp"), a) : g.binary('*', a, g.input({4, 8}));
      auto output = g.output(value, 0);
      const float tolerance = wgsl_tolerance(output);
      double largest = 0;
      for (float v : value.host.values) largest = std::max(largest, std::fabs(double(v)));
      output.value.tensor = value.tensor + tensor(static_cast<float>(1.25 * (1e-6 + tolerance * largest)));
      caught(std::string(math ? "exp" : "a product") + " 1.25 times its tolerance off", output,
             generate(output.value.tensor, baseline), [&](const std::vector<float> &actual) {
               double least = INFINITY;
               for (size_t i = 0; i < actual.size(); ++i)
                 least = std::min(least, std::fabs(double(actual[i]) - value.host.values[i]) /
                                             (1e-6 + tolerance * std::fabs(value.host.values[i])));
               return "at least " + std::to_string(least) + " times the tolerance " + std::to_string(tolerance);
             });
    }
    {
      auto g = graph();
      const auto value = g.blocked_matmul();
      auto output = g.output(value, 0);
      const auto magnitude = blocked_magnitude(g);
      float offset = 0;
      for (float m : magnitude) offset = std::max(offset, static_cast<float>(1.25 * (1e-6 + 1e-5 * m)));
      output.value.tensor = value.tensor + tensor(offset);
      caught("the blocked matmul 1.25 times its largest tolerance off", output, generate(output.value.tensor, baseline),
             [&](const std::vector<float> &actual) {
               double most = 0;
               for (size_t i = 0; i < actual.size(); ++i)
                 most = std::max(most, std::fabs(double(actual[i]) - value.host.values[i]) /
                                           (1e-6 + 1e-5 * magnitude[i]));
               return "up to " + std::to_string(most) + " times the tolerance 1e-6 + 1e-5 x sum |ab|";
             }, magnitude);
    }
  }
  {
    auto sum_of_64 = [&](std::vector<std::vector<size_t>> orders) {
      auto g = graph();
      g.sum_orders = std::move(orders);
      const auto x = g.input({4, 64});
      return g.add(::sum(x.tensor, {1}, true), g.reduce_reference(x.host, ReduceKind::Sum, 1, true),
                   "sum " + Graph::name(x), Kind::Add);
    };
    const auto sequential = sum_of_64({}).host.values;
    const auto generated = generate(sum_of_64({}).tensor, options(device.type, ScheduleMode::Default));
    const auto choices = sum_choices(generated.plan, {64});
    check(choices[0].size() == 2, prefix + "Default adds a sum of 64 terms in one other order");
    const auto planned = sum_of_64({choices[0][1]}).host.values;
    check(planned != sequential, prefix + "the plan's order and the sequential order round 64 terms differently");
    const auto actual = device.run_poisoned(generated, prefix + "a sum of 64 terms");
    std::string groups;
    for (size_t n : choices[0][1]) groups += (groups.empty() ? "" : ",") + std::to_string(n);
    std::cout << prefix << "a Default sum of 64 terms in groups " << groups << ": " << max_ulps(actual, sequential)
              << " ulps from the sequential order, " << max_ulps(actual, planned) << " from the plan's" << std::endl;
    rejects([&] { compare_exact(actual, {sequential}, prefix + "a Default sum of 64 terms in sequence"); },
            prefix + "a Default sum of 64 terms against the sequential order alone caught");
    compare_exact(actual, {sequential, planned}, prefix + "a Default sum of 64 terms in the plan's order");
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
    Totals totals;
    const auto pinned = device.type == genType::WGSL
                            ? std::vector<uint64_t>{630264003, 630264921, 3576538741, 3576539150, 3576539050,
                                                    4284221184, 4284221648, 4284221996}
                            : std::vector<uint64_t>{};
    for (uint64_t pin : pinned) run_case(device, root, "pinned-seed-" + std::to_string(pin), false, pin, 8, totals);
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
              << " offered a plan's order (counted per run), " << totals.rebuilds << " references rebuilt, "
              << totals.reordered_bits << " outputs whose bits the plan's order changed\n";
    for (size_t v = 0; v < (device.type == genType::CUDA ? 3u : 2u); ++v) {
      std::cout << "Outputs compared, " << variant_names[v] << ':';
      for (size_t c = 0; c < static_cast<size_t>(Comparison::Count); ++c)
        std::cout << ' ' << comparison_names[c] << '=' << totals.comparisons[v][c];
      std::cout << '\n';
    }
    if (device.type == genType::WGSL)
      std::cout << "Unchecked non-finite outputs are only checked to be written: WGSL may assume no infinity or NaN\n";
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
