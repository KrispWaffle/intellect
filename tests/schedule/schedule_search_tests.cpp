// Schedule candidates and the search over them. Without arguments: candidate
// legality and the beam search against scripted costs, with no compiler.
// --native and --cuda compile and run: every candidate keeps the requested
// plan's bits, a bad candidate is rejected, and the search and its cache work
// end to end.
#include "support/check.hpp"
#include "support/cuda_poison.hpp"
#include "support/schedule_cases.hpp"
#include "cli/source_capture.hpp"
#include "compiler/kernel_internal.hpp"
#include "runtime/module_cache.hpp"
#include "runtime/schedule_search_internal.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <tuple>

namespace fs = std::filesystem;
using schedule_search_detail::beam_search;
using schedule_search_detail::Bench;

namespace {
GenerateOptions options(Backend backend, ScheduleMode mode) {
  GenerateOptions o{backend};
  o.schedule = mode;
  return o;
}

std::shared_ptr<Tensor> random(HostRandom &rng, std::vector<int> shape) {
  auto host = host_random(rng, std::move(shape));
  return tensor(host.shape, host.values);
}

GeneratedKernel with_schedule(const GeneratedKernel &kernel, size_t stage, StageSchedule schedule) {
  KernelPlan plan = kernel.plan;
  plan.stages[stage].schedule = schedule;
  GenerateOptions o{kernel.backend};
  o.kernel_name = kernel.kernel_name;
  o.x86_abi = kernel.x86_abi;
  return kernel_detail::render_plan(std::move(plan), o);
}

size_t stage_of(const KernelPlan &plan, Op op) {
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if (plan.stages[i].compute && plan.stages[i].compute->op == op)
      return i;
  throw std::runtime_error("no " + op_to_str(op) + " stage");
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Graphs whose stages cover each candidate list: matmuls, sums and maxima
// over each axis, fused epilogues, a scatter and a CUDA row group.
struct Graph {
  std::string name;
  std::shared_ptr<Tensor> root;
  bool calls_math_library = false; // which the assembly backend rejects
};
std::vector<Graph> graphs() {
  HostRandom rng(20261112);
  std::vector<Graph> result;
  auto a = random(rng, {24, 40}), b = random(rng, {40, 16}), bias = random(rng, {16});
  result.push_back({"matmul bias relu", relu(matmul(a, b) + bias)});
  result.push_back({"batched matmul", matmul(random(rng, {3, 8, 40}), random(rng, {3, 40, 16}))});
  result.push_back({"transposed operand", matmul(a, transpose(random(rng, {16, 40}), 0, 1))});
  auto x = random(rng, {8, 48, 64});
  result.push_back({"sum of products last axis", sum(x * x, {2})});
  result.push_back({"sum first axis", sum(x, {0})});
  result.push_back({"mean middle axis kept", mean(x, {1}, true) + tensor(0.5f)});
  result.push_back({"max last axis", max(x, {2})});
  result.push_back({"min all axes", min(x * tensor(2.0f), {0, 1, 2})});
  result.push_back({"full sum", sum(x, {0, 1, 2})});
  auto rows = random(rng, {16, 64});
  result.push_back({"softmax rows", nn::softmax(rows, 1), true});
  std::vector<float> ids(40);
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<float>((i * 7) % 24);
  result.push_back({"embedding gradient", scatter_add(zeros({24, 16}), tensor({40}, ids),
                                                      random(rng, {40, 16}), 0)});
  return result;
}

// The width of a schedule's output block, or 0 for any other schedule.
int block_width(const StageSchedule &s) { return is_cpu_block(s) ? s.transforms[0].amount : 0; }

void candidates() {
  HostRandom rng(7);
  auto a = random(rng, {64, 64}), b = random(rng, {64, 64});
  const auto c = generate(matmul(a, b), options(Backend::C, ScheduleMode::Baseline));
  const std::vector<StageSchedule> blocks{{}, cpu_block_schedule(4), cpu_block_schedule(8),
                                          cpu_block_schedule(16), cpu_block_schedule(32)};
  check(schedule_candidates(c.plan, 0, Backend::C) == blocks,
        "a C matmul may be scalar or a block of 4, 8, 16 or 32");
  check(schedule_candidates(c.plan, 0, Backend::LLVM) == blocks, "LLVM matmul candidates");
  check(schedule_candidates(c.plan, 0, Backend::ASM) == std::vector<StageSchedule>{{}},
        "an assembly matmul has only the scalar schedule");
  const auto blocked = with_schedule(c, 0, blocks[2]);
  const auto from_block = schedule_candidates(blocked.plan, 0, Backend::C);
  check(from_block == std::vector<StageSchedule>{blocks[2], blocks[0], blocks[1], blocks[3], blocks[4]},
        "the stage's own schedule comes first");

  const auto cuda = generate(matmul(a, b), options(Backend::CUDA, ScheduleMode::Baseline));
  check(schedule_candidates(cuda.plan, 0, Backend::CUDA) ==
            std::vector<StageSchedule>{{}, {ScheduleKind::CudaMatmul, 16, 16, 16},
                                       {ScheduleKind::CudaMatmul, 64, 64, 16}},
        "a CUDA matmul may be scalar or either tile");
  const auto wgsl = generate(matmul(a, b), options(Backend::WGSL, ScheduleMode::Default));
  check(schedule_candidates(wgsl.plan, 0, Backend::WGSL).size() == 1, "WGSL stages have no other candidate");
  rejects<std::out_of_range>([&] { schedule_candidates(c.plan, 1, Backend::C); }, "a stage past the plan");

  const auto vector = generate(matmul(random(rng, {64}), b), options(Backend::C, ScheduleMode::Baseline));
  check(schedule_candidates(vector.plan, 0, Backend::C) == blocks,
        "a vector matmul may take the same blocks of its 64 outputs");
  const auto elementwise = generate(a + b, options(Backend::C, ScheduleMode::Baseline));
  check(schedule_candidates(elementwise.plan, 0, Backend::C).size() == 1, "an elementwise stage stays scalar");

  // A split sum reassociates, so it is neither offered nor replaced.
  auto x = random(rng, {8, 64});
  const auto split = generate(sum(x, {1}), options(Backend::C, ScheduleMode::Default));
  check(loop_nest(split.plan.stages[0]).partials() == 8 && reassociates(split.plan.stages[0]),
        "Default splits this sum");
  check(schedule_candidates(split.plan, 0, Backend::C).size() == 1, "a split sum has no other candidate");
  const auto strict = generate(sum(x, {1}), options(Backend::C, ScheduleMode::Baseline));
  const auto lanes = schedule_candidates(strict.plan, 0, Backend::C);
  const StagePlan &sum_stage = strict.plan.stages[0];
  check(lanes == std::vector<StageSchedule>{{}, cpu_lanes_schedule(4, 0).of(sum_stage),
                                            cpu_lanes_schedule(8, 0).of(sum_stage)},
        "a strict C sum may take output lanes but not a split");

  // A split sum elsewhere in the plan leaves another stage its candidates.
  const auto mixed = generate(sum(matmul(random(rng, {64, 64}), random(rng, {64, 64})), {1}),
                              options(Backend::C, ScheduleMode::Default));
  // The matmul's own 32 lanes, then scalar and blocks of 4, 8 and 16.
  check(mixed.plan.stages.size() == 2 && reassociates(mixed.plan.stages[1]) &&
            schedule_candidates(mixed.plan, 0, Backend::C).size() == 5 &&
            schedule_candidates(mixed.plan, 1, Backend::C).size() == 1,
        "a matmul beside a split sum keeps its scalar and block candidates");

  // Tree sums reassociate; tree minima and maxima do not.
  auto has_tree = [](const std::vector<StageSchedule> &list) {
    return std::any_of(list.begin(), list.end(), [](const StageSchedule &s) {
      return s.kind == ScheduleKind::CudaTreeReduction;
    });
  };
  const auto cuda_sum = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Baseline));
  const auto cuda_max = generate(max(x, {1}), options(Backend::CUDA, ScheduleMode::Baseline));
  const auto sums = schedule_candidates(cuda_sum.plan, 0, Backend::CUDA);
  check(sums.size() > 1 && !has_tree(sums), "a CUDA sum is offered strict layouts only");
  check(has_tree(schedule_candidates(cuda_max.plan, 0, Backend::CUDA)), "a CUDA max is offered trees");
  const auto fast = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Fast));
  check(reassociates(fast.plan.stages[0]) && schedule_candidates(fast.plan, 0, Backend::CUDA).size() == 1,
        "a tree sum has no other candidate");
}

// Every candidate is a plan validate_plan accepts and the renderer emits.
size_t legal(const std::shared_ptr<Tensor> &root, Backend backend, ScheduleMode mode,
             const std::string &name) {
  const auto kernel = generate(root, options(backend, mode));
  size_t alternatives = 0;
  for (size_t stage = 0; stage < kernel.plan.stages.size(); ++stage) {
    const auto list = schedule_candidates(kernel.plan, stage, backend);
    check(!list.empty() && list[0] == kernel.plan.stages[stage].schedule, name + ": own schedule first");
    for (size_t i = 1; i < list.size(); ++i) {
      check(std::find(list.begin(), list.begin() + i, list[i]) == list.begin() + i,
            name + ": candidates are distinct");
      const auto candidate = with_schedule(kernel, stage, list[i]);
      validate_plan(candidate.plan, backend);
      check(!reassociates(candidate.plan.stages[stage]), name + ": no candidate reassociates");
      ++alternatives;
    }
  }
  return alternatives;
}

void legality() {
  std::map<Backend, size_t> alternatives;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast})
    for (auto backend : {Backend::C, Backend::LLVM, Backend::ASM, Backend::CUDA, Backend::WGSL}) {
      for (const auto &g : graphs())
        if (backend != Backend::ASM || !g.calls_math_library)
          alternatives[backend] += legal(g.root, backend, mode, g.name);
      for (const auto &c : schedule_cases()) {
        Tensors inputs;
        for (const auto &h : c.numeric.inputs)
          inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
        alternatives[backend] += legal(c.numeric.build(inputs), backend, mode, c.numeric.name);
      }
    }
  check(alternatives[Backend::C] > 100 && alternatives[Backend::LLVM] == alternatives[Backend::C],
        "C and LLVM stages have alternatives");
  check(alternatives[Backend::CUDA] > 100, "CUDA stages have alternatives");
  check(alternatives[Backend::ASM] > 0, "an assembly scatter has an alternative");
  check(alternatives[Backend::WGSL] == 0, "WGSL has none");
}

// Two matmuls of different work, so the search visits stage 0 first.
GeneratedKernel two_matmuls() {
  HostRandom rng(11);
  auto first = matmul(random(rng, {32, 64}), random(rng, {64, 48}));
  return generate(matmul(first, random(rng, {48, 8})), options(Backend::C, ScheduleMode::Baseline));
}

void search() {
  const auto kernel = two_matmuls();
  const auto &requested = kernel.plan;
  check(requested.stages.size() == 2, "two matmul stages");
  using Cost = std::function<std::optional<double>(int, int)>;
  size_t batches = 0;
  auto measure_with = [&](Cost cost, size_t stop_at = 0) {
    return [&, cost, stop_at](const std::vector<KernelPlan> &plans) {
      ++batches;
      if (batches == stop_at)
        return std::vector<std::optional<double>>{};
      check(!plans.empty() && plans[0].stages[0].schedule == requested.stages[0].schedule &&
                plans[0].stages[1].schedule == requested.stages[1].schedule,
            "every batch starts with the requested plan");
      std::vector<std::optional<double>> times;
      for (size_t i = 0; i < plans.size(); ++i) {
        for (size_t j = 0; j < i; ++j)
          check(!(plans[i].stages[0].schedule == plans[j].stages[0].schedule &&
                  plans[i].stages[1].schedule == plans[j].stages[1].schedule),
                "a batch measures each plan once");
        times.push_back(cost(block_width(plans[i].stages[0].schedule),
                             block_width(plans[i].stages[1].schedule)));
      }
      return times;
    };
  };
  auto never = [] { return false; };
  auto widths = [](const KernelPlan &plan) {
    return std::pair(block_width(plan.stages[0].schedule), block_width(plan.stages[1].schedule));
  };

  // Independent stages: each takes its own fastest schedule.
  Cost additive = [](int x, int y) {
    return (x == 8 ? 2.0 : x == 4 ? 5.0 : 9.0) + (y == 4 ? 1.0 : y == 8 ? 2.0 : 3.0);
  };
  batches = 0;
  auto found = beam_search(requested, Backend::C, 1, measure_with(additive), never);
  check(widths(found.plan) == std::pair(8, 4) && found.complete && batches == 2,
        "independent stages take their own best schedule");
  check(found.requested_ms == 12 && found.selected_ms == 3, "times come from the last batch");
  check(found.plan.stages[0].reason == "schedule search" && found.plan.root == requested.root,
        "a changed stage says why");

  // Stage 0's best schedule alone is not the best plan's: width 8 pays off
  // only with width 8 in stage 1.
  Cost coupled = [](int x, int y) {
    return x == 4 ? 9.0 : x == 8 ? (y == 8 ? 5.0 : 10.0) : 12.0;
  };
  found = beam_search(requested, Backend::C, 1, measure_with(coupled), never);
  check(widths(found.plan) == std::pair(4, 0) && found.selected_ms == 9, "a beam of 1 is greedy");
  found = beam_search(requested, Backend::C, 2, measure_with(coupled), never);
  check(widths(found.plan) == std::pair(8, 8) && found.selected_ms == 5, "a beam of 2 keeps the runner-up");

  // A rejected plan has no time and is never kept.
  Cost rejecting = [](int x, int y) -> std::optional<double> {
    if (x == 8 || y)
      return std::nullopt;
    return x == 4 ? 4.0 : 6.0;
  };
  found = beam_search(requested, Backend::C, 2, measure_with(rejecting), never);
  check(widths(found.plan) == std::pair(4, 0), "rejected plans are not selected");
  Cost all_rejected = [](int x, int y) -> std::optional<double> {
    return x || y ? std::nullopt : std::optional(6.0);
  };
  found = beam_search(requested, Backend::C, 2, measure_with(all_rejected), never);
  check(widths(found.plan) == std::pair(0, 0) && found.complete && found.selected_ms == 6,
        "with every candidate rejected the requested plan stays");

  // Less than 2% faster is noise.
  Cost marginal = [](int x, int) { return x == 8 ? 9.9 : 10.0; };
  found = beam_search(requested, Backend::C, 2, measure_with(marginal), never);
  check(widths(found.plan) == std::pair(0, 0) && found.selected_ms == 10 && found.requested_ms == 10,
        "a plan under 2% faster does not replace the requested one");
  Cost enough = [](int x, int) { return x == 8 ? 9.8 : 10.0; };
  found = beam_search(requested, Backend::C, 2, measure_with(enough), never);
  check(widths(found.plan) == std::pair(8, 0), "a plan 2% faster does");

  // The budget: an unfinished batch is dropped, and nothing starts once it expired.
  batches = 0;
  found = beam_search(requested, Backend::C, 2, measure_with(additive, 2), never);
  check(!found.complete && widths(found.plan) == std::pair(8, 0) && found.selected_ms == 5,
        "an unfinished batch keeps the previous selection");
  batches = 0;
  found = beam_search(requested, Backend::C, 2, measure_with(additive), [] { return true; });
  check(!found.complete && batches == 0 && widths(found.plan) == std::pair(0, 0) && found.selected_ms == 0,
        "an expired budget measures nothing");

  // No candidates: nothing is measured.
  HostRandom rng(3);
  const auto plain = generate(random(rng, {8}) + random(rng, {8}), options(Backend::C, ScheduleMode::Baseline));
  batches = 0;
  found = beam_search(plain.plan, Backend::C, 2, measure_with(additive), never);
  check(found.complete && batches == 0, "a plan without candidates is complete unmeasured");
}

void rejected_options() {
  const auto kernel = two_matmuls();
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  search.beam = 0;
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, {}, search); }, "beam 0",
                                         "schedule search: beam");
  search.beam = 2;
  search.budget = std::chrono::milliseconds(-1);
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, {}, search); }, "negative budget",
                                         "schedule search: budget");
  search.budget = std::chrono::milliseconds(0);
  CompileOptions graph;
  graph.graph = GraphCompileOptions{};
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, graph, search); }, "graph options",
                                         "schedule search: options.graph");
  CompileOptions tune;
  tune.cuda.tune.enabled = true;
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, tune, search); }, "CUDA tuning",
                                         "schedule search: options.cuda.tune.enabled");
  // A zero budget compiles nothing, so this needs no compiler.
  const auto none = search_schedule(kernel, {}, search);
  check(!none.complete && !none.cache_hit && none.measured == 0 && none.kernel.source == kernel.source,
        "a zero budget returns the requested kernel");
  HostRandom rng(5);
  const auto empty = generate(matmul(random(rng, {0, 8}), random(rng, {8, 8})),
                              options(Backend::C, ScheduleMode::Baseline));
  check(search_schedule(empty, {}, search).complete, "an empty output has nothing to search");
}

std::string replaced(std::string text, const std::string &from, const std::string &to) {
  size_t count = 0;
  for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
    ++count;
  }
  if (!count)
    throw std::runtime_error("mutation found no '" + from + "'");
  return text;
}

// The candidates the bench must reject, as edits of a correct kernel.
struct Mutant {
  std::string name, from, to;
};
std::vector<Mutant> mutants(Backend backend) {
  if (backend == Backend::LLVM)
    return {{"a kernel with another result", "fadd float", "fsub float"},
            {"a kernel that does not compile", "store float", "stare float"}};
  return {{"a kernel that writes nothing", "output[", "if (0) output["},
          backend == Backend::CUDA ? Mutant{"a kernel with another result", "__fadd_rn(", "__fmul_rn("}
                                   : Mutant{"a kernel with another result", "= 0.0f;", "= 1.0f;"},
          {"a kernel that does not compile", "output[", "output{"}};
}

// The bench rejects each mutant and still times the requested plan, and a
// requested kernel that writes nothing is an error.
void bench_rejections(const GeneratedKernel &kernel, const CompileOptions &compile, const std::string &tag) {
  const size_t stage = stage_of(kernel.plan, Op::MATMUL);
  const auto list = schedule_candidates(kernel.plan, stage, kernel.backend);
  check(list.size() > 1, tag + ": the matmul has a candidate");
  KernelPlan candidate = kernel.plan;
  candidate.stages[stage].schedule = list[1];
  auto never = [] { return false; };
  {
    Bench bench(kernel, compile, never);
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && times[1] && *times[0] > 0 && *times[1] > 0 &&
              bench.measured() == 2 && bench.rejected() == 0,
          tag + ": a correct candidate is measured");
  }
  for (const auto &mutant : mutants(kernel.backend)) {
    Bench bench(kernel, compile, never);
    const auto render = bench.render;
    bench.render = [&, render](KernelPlan plan) {
      auto rendered = render(std::move(plan));
      rendered.source = replaced(rendered.source, mutant.from, mutant.to);
      return rendered;
    };
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && !times[1] && bench.measured() == 1 && bench.rejected() == 1,
          tag + ": rejects " + mutant.name);
  }
  if (kernel.backend != Backend::LLVM) {
    auto silent = kernel;
    silent.source = replaced(silent.source, "output[", "if (0) output[");
    Bench bench(silent, compile, never);
    rejects<std::runtime_error>([&] { bench.measure({kernel.plan}); },
                                tag + ": a requested kernel that writes nothing");
  }
  Bench expired(kernel, compile, [] { return true; });
  check(expired.measure({kernel.plan, candidate}).empty() && expired.measured() == 0,
        tag + ": an expired budget compiles nothing");
}

size_t kernel_runs = 0;
void count_run(source_capture::Token &token, const void *kernel, source_capture::Run run,
               std::span<float> output) {
  ++kernel_runs;
  token.sampled = true; // the nested call runs the kernel
  run(kernel, output);
  token.sampled = false;
}

// A budget that runs out while the last plan compiles stops the batch before
// any timing run: each plan has only its two checked runs.
void budget_before_timing(const GeneratedKernel &kernel, const CompileOptions &compile) {
  KernelPlan candidate = kernel.plan;
  candidate.stages[0].schedule = schedule_candidates(kernel.plan, 0, kernel.backend).at(1);
  size_t asked = 0;
  Bench bench(kernel, compile, [&] { return ++asked >= 3; });
  kernel_runs = 0;
  source_capture::on_run = count_run;
  const auto times = bench.measure({kernel.plan, candidate});
  source_capture::on_run = nullptr;
  check(times.empty() && bench.measured() == 2 && asked == 3 && kernel_runs == 4,
        "a budget spent on compiling starts no timing run");
}

std::vector<fs::path> records(const fs::path &directory) {
  std::vector<fs::path> result;
  if (fs::exists(directory))
    for (const auto &entry : fs::directory_iterator(directory))
      result.push_back(entry.path());
  return result;
}

// Searches a matmul far enough above the block and tile crossovers that
// scalar cannot win, then exercises the cache.
template <class Run>
void end_to_end(const GeneratedKernel &kernel, const CompileOptions &compile, const fs::path &cache,
                bool (*expected)(const StageSchedule &), const std::string &tag, Run run) {
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const size_t stage = stage_of(kernel.plan, Op::MATMUL);
  const auto reference = run(kernel);

  const auto found = search_schedule(kernel, compile, search);
  const auto &selected = found.kernel.plan.stages[stage].schedule;
  check(found.complete && !found.cache_hit && found.rejected == 0 && found.measured >= 3, tag + ": searched");
  check(expected(selected), tag + ": selected " + schedule_text(selected));
  check(found.selected_ms > 0 && found.selected_ms <= found.requested_ms * 0.98,
        tag + ": the selection measured faster");
  check(same_bits(run(found.kernel), reference), tag + ": the selected kernel keeps every bit");
  check(records(cache).size() == 1, tag + ": a complete search stores one record");

  const auto hit = search_schedule(kernel, compile, search);
  check(hit.cache_hit && hit.complete && hit.measured == 0 && hit.requested_ms == 0 &&
            hit.kernel.source == found.kernel.source,
        tag + ": the second search is a cache hit with the same kernel");

  // A record is applied only if each line is a candidate of its stage.
  const auto record = records(cache).at(0);
  const auto key = record.filename().string();
  const std::string own = schedule_name(ScheduleKind::Scalar) + " 0 0 0 0 0 0\n";
  const std::pair<const char *, std::string> unusable[] = {
      {"a record with a schedule that is no candidate", "scalar 0 0 0 0 0 0 group(1,8)\n"},
      {"a record with an unknown schedule", "warp_drive 0 0 0 0 0 0\n"},
      {"a record with too many stages", own + own},
      {"a record with no stage", "\n"},
  };
  for (const auto &[what, text] : unusable) {
    check(kernel.plan.stages.size() == 1, tag + ": the cache cases assume one stage");
    module_cache::store_bytes(cache, key, text);
    const auto again = search_schedule(kernel, compile, search);
    check(!again.cache_hit && again.measured >= 3 && expected(again.kernel.plan.stages[stage].schedule),
          tag + ": " + what + " is searched again");
  }
  module_cache::store_bytes(cache, key, own);
  const auto scalar = search_schedule(kernel, compile, search);
  check(scalar.cache_hit && scalar.kernel.source == kernel.source,
        tag + ": a record that keeps the requested schedules returns the requested kernel");
  {
    std::ofstream damaged(record, std::ios::binary | std::ios::trunc);
    damaged << "not a record";
  }
  check(!search_schedule(kernel, compile, search).cache_hit, tag + ": a damaged record is searched again");
  check(search_schedule(kernel, compile, search).cache_hit, tag + ": and replaced");

  // An unfinished search and a disabled cache store nothing.
  fs::remove_all(cache);
  auto brief = search;
  brief.budget = std::chrono::milliseconds(0);
  check(!search_schedule(kernel, compile, brief).complete && records(cache).empty(),
        tag + ": an unfinished search stores nothing");
  auto uncached = search;
  uncached.cache_directory.clear();
  check(!search_schedule(kernel, compile, uncached).cache_hit && records(cache).empty(),
        tag + ": an empty cache directory disables the cache");
}

// Each candidate of each stage computes the requested plan's bits.
template <class Run>
void candidate_bits(Backend backend, const std::string &tag, Run run) {
  size_t compared = 0;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (const auto &g : graphs()) {
      const auto kernel = generate(g.root, options(backend, mode));
      const auto reference = run(kernel);
      for (size_t stage = 0; stage < kernel.plan.stages.size(); ++stage) {
        const auto list = schedule_candidates(kernel.plan, stage, backend);
        for (size_t i = 1; i < list.size(); ++i, ++compared)
          check(same_bits(run(with_schedule(kernel, stage, list[i])), reference),
                tag + " " + g.name + ": stage " + std::to_string(stage) + " as " +
                    schedule_name(list[i].kind) + " keeps every bit");
      }
    }
  check(compared > 40, tag + ": candidates were compared");
}

std::uint64_t captured = 0;
std::uint64_t count_capture(const GeneratedKernel &) { return ++captured; }

void native(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(20261112);
  auto a = random(rng, {256, 256}), b = random(rng, {256, 256});
  // One thread keeps the block's lead over scalar far above timing noise.
  set_cpu_threads(1);
  for (const auto &[backend, jit, name] :
       {std::tuple{Backend::C, cc, "C"}, std::tuple{Backend::LLVM, clang, "LLVM"}}) {
    if (jit.compiler.empty())
      continue;
    CompileOptions compile;
    compile.native = jit;
    auto run = [&](const GeneratedKernel &kernel) {
      return run_poisoned(JitKernel::compile(kernel, jit), name);
    };
    candidate_bits(backend, name, run);
    const auto kernel = generate(matmul(a, b), options(backend, ScheduleMode::Baseline));
    bench_rejections(kernel, compile, name);
    budget_before_timing(kernel, compile);
    end_to_end(kernel, compile, jit.work_root / "schedule-cache",
               [](const StageSchedule &s) { return is_cpu_block(s); }, name, run);
  }
  set_cpu_threads(0);

  // The capture hooks see none of the trial kernels and come back.
  CompileOptions compile;
  compile.native = cc;
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  source_capture::on_compile = count_capture;
  const auto kernel = generate(matmul(random(rng, {64, 64}), random(rng, {64, 64})),
                               options(Backend::C, ScheduleMode::Baseline));
  const auto found = search_schedule(kernel, compile, search);
  const bool restored = source_capture::on_compile == count_capture;
  source_capture::on_compile = nullptr;
  check(found.measured >= 3 && captured == 0 && restored, "trial kernels are not captured");

  // The key covers the thread count: a search on one thread says nothing
  // about sixteen.
  search.cache_directory = cc.work_root / "schedule-cache";
  fs::remove_all(search.cache_directory);
  set_cpu_threads(1);
  check(!search_schedule(kernel, compile, search).cache_hit, "first search on one thread");
  set_cpu_threads(2);
  check(!search_schedule(kernel, compile, search).cache_hit, "two threads are another device");
  check(search_schedule(kernel, compile, search).cache_hit, "which is cached too");
  const auto other = generate(matmul(random(rng, {64, 64}), random(rng, {64, 32})),
                              options(Backend::C, ScheduleMode::Baseline));
  check(!search_schedule(other, compile, search).cache_hit, "another shape is another workload");
  set_cpu_threads(0);
}

int cuda(bool required, const fs::path &work_root) {
  const auto available = CudaJitKernel::availability();
  if (!available.available) {
    std::cout << available.reason << '\n';
    return required ? 1 : 77;
  }
  auto run = [](const GeneratedKernel &kernel) {
    return run_cuda_poisoned(CudaJitKernel::compile(kernel), "CUDA");
  };
  candidate_bits(Backend::CUDA, "CUDA", run);
  HostRandom rng(20261112);
  const auto kernel = generate(matmul(random(rng, {1024, 1024}), random(rng, {1024, 1024})),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  bench_rejections(kernel, {}, "CUDA");
  end_to_end(kernel, {}, work_root / "schedule-cache",
             [](const StageSchedule &s) { return s.kind == ScheduleKind::CudaMatmul; }, "CUDA", run);
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    bool native_mode = false, cuda_mode = false, required = false, require_llvm = false;
    JitOptions cc, clang;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--native") native_mode = true;
      else if (arg == "--cuda") cuda_mode = true;
      else if (arg == "--require") required = true;
      else if (arg == "--require-llvm") require_llvm = true;
      else if (i + 1 < argc && arg == "--cc") cc.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--clang") clang.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--work-root") cc.work_root = clang.work_root = argv[++i];
      else throw std::runtime_error("unknown argument: " + arg);
    }
    if (cuda_mode) {
      check(!cc.work_root.empty(), "CUDA mode requires --work-root");
      if (const int result = cuda(required, cc.work_root))
        return result;
    } else if (native_mode) {
      check(!cc.compiler.empty() && !cc.work_root.empty(), "native mode requires --cc and --work-root");
      check(!require_llvm || !clang.compiler.empty(), "required LLVM compiler present");
      fs::create_directories(cc.work_root);
      native(cc, clang);
    } else {
      candidates();
      legality();
      search();
      rejected_options();
    }
    std::cout << "Schedule search: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Schedule search failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
