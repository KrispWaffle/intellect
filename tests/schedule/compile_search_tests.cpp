#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/search_clock.hpp"
#include "support/state_scatter_cases.hpp"
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/capture_hooks.hpp"
#include "runtime/program.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace {
struct Searches {
  CompileSearchTally before = compile_search_tally();
  CompileSearchTally since() const {
    const auto now = compile_search_tally();
    return {now.searched - before.searched, now.cache_hits - before.cache_hits,
            now.measured - before.measured};
  }
};

void search_with(const fs::path &cache) {
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  fs::remove_all(cache);
  set_compile_search(search);
}

CompileOptions baseline(CompileOptions options) {
  GraphCompileOptions graph;
  graph.schedule = ScheduleMode::Baseline;
  options.graph = graph;
  return options;
}

std::vector<float> values(const std::shared_ptr<Tensor> &t) {
  const auto v = t->values();
  return {v.begin(), v.end()};
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]))
      return false;
  return true;
}

bool searched(const KernelPlan &plan) {
  return std::any_of(plan.stages.begin(), plan.stages.end(),
                     [](const StagePlan &s) { return s.reason == "schedule search"; });
}

bool searched(const program_detail::ProgramPlan &plan) {
  return std::any_of(plan.stages.begin(), plan.stages.end(),
                     [](const program_detail::ProgramStage &s) { return searched(s.kernel.plan); });
}

bool has_lanes(const KernelPlan &plan) {
  return std::any_of(plan.stages.begin(), plan.stages.end(),
                     [](const StagePlan &s) { return loop_nest(s).lanes() > 1; });
}

fs::path breaking_compiler(const fs::path &dir, const fs::path &compiler,
                           const std::vector<std::string> &spared, const std::string &edit,
                           const std::string &required_text = "") {
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::string sources;
  for (size_t i = 0; i < spared.size(); ++i) {
    const auto file = dir / ("spared-" + std::to_string(i) + ".c");
    std::ofstream(file, std::ios::binary) << spared[i];
    sources += " '" + file.string() + "'";
  }
  const fs::path script = dir / "cc";
  std::ofstream(script) << "#!/bin/sh\n"
                        << "from_first_definition_within() {\n"
                        << "  awk 'FNR == NR { s = s $0 \"\\n\"; next } /^void .*[)] [{]$/ { on = 1 }"
                        << " on { b = b $0 \"\\n\" } END { exit !index(s, b) }' \"$2\" \"$1\"\n}\n"
                        << "for a in \"$@\"; do case \"$a\" in *kernel.c|*kernel-*.c)\n"
                        << "  grep -qF '" << required_text << "' \"$a\" || continue\n"
                        << "  for r in" << sources
                        << "; do from_first_definition_within \"$a\" \"$r\" && continue 2; done\n"
                        << "  sed -i '" << edit << "' \"$a\" && dirname \"$a\" >> '" << (dir / "broken.log").string()
                        << "';;\nesac; done\nexec '" << compiler.string() << "' \"$@\"\n";
  fs::permissions(script, fs::perms::owner_all);
  return script;
}

size_t broken_modules(const fs::path &dir) {
  std::ifstream in(dir / "broken.log");
  std::set<std::string> modules;
  for (std::string line; std::getline(in, line);)
    modules.insert(line);
  return modules.size();
}

std::shared_ptr<Tensor> uniform(std::vector<int> shape) { return nn::uniform(std::move(shape), -1.0f, 1.0f); }

// One layer and a sum: a program of a matmul with moves and stages after it.
TensorList layer(const TensorList &in, const std::shared_ptr<Tensor> &w, const std::shared_ptr<Tensor> &b) {
  return {sum(relu(matmul(in[0], w) + b), {1})};
}

void set_beam(const char *value) {
#ifdef _WIN32
  _putenv_s("BEAM", value ? value : "");
#else
  if (value)
    ::setenv("BEAM", value, 1);
  else
    ::unsetenv("BEAM");
#endif
}

void switch_spelling() {
  set_beam("2x");
  rejects_exactly<std::invalid_argument>([] { compile_search(); }, "a BEAM that is no number",
                                         "BEAM must be a beam width");
  set_beam("3");
  const auto beam = compile_search();
  check(beam && beam->beam == 3 && !beam->budget &&
            beam->cache_directory == ScheduleSearchOptions{}.cache_directory,
        "BEAM=3 switches the compile search on with a beam of 3 and the search's defaults");
  set_compile_search(std::nullopt);
  check(!compile_search(), "set_compile_search overrides BEAM");
  ScheduleSearchOptions wide;
  wide.beam = 0;
  rejects_exactly<std::invalid_argument>([&] { set_compile_search(wide); }, "a beam of 0",
                                         "schedule search: beam");
  check(!compile_search(), "a rejected setting leaves the switch as it was");
  set_beam(nullptr);
}

// WGSL stages have no moves, so the switch leaves WebGPU kernels and programs
// as generated, without compiling or measuring anything.
void webgpu_is_not_searched(const fs::path &cache) {
  search_with(cache);
  const Searches searches;
  nn::manual_seed(7);
  auto x = uniform({16, 32}), w = uniform({32, 32}), b = uniform({32});
  GenerateOptions wgsl{Backend::WGSL};
  const auto kernel = generate(matmul(x, w), wgsl);
  CompileOptions options = Device::webgpu(0);
  const auto same = schedule_search_detail::search_compiled(kernel, options, *compile_search());
  check(same.source == kernel.source && !searched(same.plan), "a WGSL kernel is not searched");
  auto program = program_detail::plan_program(layer({x}, w, b), wgsl);
  const auto before = program;
  schedule_search_detail::search_program(program, options, *compile_search());
  for (size_t i = 0; i < program.stages.size(); ++i)
    check(program.stages[i].kernel.source == before.stages[i].kernel.source, "a WGSL program is not searched");
  check(searches.since().searched == 0, "nothing on WebGPU counts as searched");
  auto f = jit([w, b](const TensorList &in) { return layer(in, w, b); }, Device::webgpu(0));
  try {
    f.compile({{16, 32}});
  } catch (const std::exception &) {
  }
  check(f.traces() == 1, "compile(shapes) of a WebGPU function traces at once with the switch on");
  set_compile_search(std::nullopt);
}

// Kernel::compile of an expression: off leaves the generated source as it is;
// on selects a faster plan with the same bits, and a second compile finds it
// in the cache.
void compiled_expression(CompileOptions options, int n, const fs::path &cache, const std::string &tag) {
  nn::manual_seed(11);
  auto a = uniform({n, n}), b = uniform({n, n}), bias = uniform({n});
  auto expression = matmul(a, b) + bias;
  options = baseline(options);
  set_compile_search(std::nullopt);
  const Searches off;
  const Kernel plain = Kernel::compile(expression, options);
  GenerateOptions generated{plain.backend()};
  generated.schedule = ScheduleMode::Baseline;
  check(plain.generated().source == generate(expression, generated).source && !searched(plain.generated().plan) &&
            off.since().searched == 0,
        tag + ": with the switch off, Kernel::compile generates the plan it did before");
  const auto reference = run_poisoned(plain, tag);

  search_with(cache);
  const Searches on;
  const Kernel found = Kernel::compile(expression, options);
  const auto first = on.since();
  check(searched(found.generated().plan) && first.searched == 1 && first.measured > 1 && first.cache_hits == 0,
        tag + ": with the switch on, Kernel::compile searches and selects another plan: " +
            std::to_string(first.searched) + " searched, " + std::to_string(first.cache_hits) +
            " from the cache, " + std::to_string(first.measured) + " plans measured, selected " +
            schedule_text(found.generated().plan.stages[0].schedule));
  check(same_bits(run_poisoned(found, tag), reference), tag + ": the selected Baseline plan keeps every bit");
  const Searches again;
  const Kernel cached = Kernel::compile(expression, options);
  const auto hit = again.since();
  check(cached.generated().source == found.generated().source && hit.searched == 1 && hit.cache_hits == 1 &&
            hit.measured == 0,
        tag + ": the same compile again takes the selection from the cache and measures nothing");
  set_compile_search(std::nullopt);
}

void jit_function(CompileOptions options, int n, const fs::path &cache, const std::string &tag) {
  nn::manual_seed(13);
  auto x = uniform({n, n}), w = uniform({n, n}), b = uniform({n});
  options = baseline(options);
  const std::vector<std::vector<int>> shapes{{n, n}};
  auto fn = [w, b](const TensorList &in) { return layer(in, w, b); };
  auto selected = [&](const CompiledFunction &f) { return searched(*FunctionAccess::plan(f, shapes)); };

  set_compile_search(std::nullopt);
  const Searches off;
  auto plain = jit(fn, options);
  const auto reference = values(plain({x})[0]);
  check(!selected(plain) && off.since().searched == 0, tag + ": with the switch off, jit() searches nothing");

  search_with(cache);
  auto ahead = jit(fn, options);
  ahead.compile(shapes);
  check(ahead.traces() == 0, tag + ": with the switch on, compile(shapes) waits for a call's values");
  const Searches on;
  auto found = jit(fn, options);
  const auto result = values(found({x})[0]);
  const size_t first_run = on.since().searched;
  check(found.traces() == 1 && selected(found) && first_run >= 1 && on.since().measured > 1,
        tag + ": with the switch on, the first call searches the function's kernels");
  check(same_bits(result, reference), tag + ": the searched function keeps every bit");
  check(same_bits(values(found({x})[0]), reference), tag + ": and repeats it on the next call");

  const Searches again;
  auto second = jit(fn, options);
  const auto repeated = values(second({x})[0]);
  const auto hits = again.since();
  check(same_bits(repeated, reference) && selected(second) && hits.searched == first_run &&
            hits.cache_hits == hits.searched && hits.measured == 0,
        tag + ": a second run of the function finds every kernel in the cache and measures nothing: " +
            std::to_string(hits.cache_hits) + " of " + std::to_string(hits.searched) + " against " +
            std::to_string(first_run) + ", measuring " + std::to_string(hits.measured));
  set_compile_search(std::nullopt);
}

struct Regression {
  std::shared_ptr<Tensor> x, w, target;
  Regression() {
    nn::manual_seed(17);
    x = uniform({32, 64});
    w = uniform({64, 64});
    target = uniform({32, 64});
  }
  std::shared_ptr<Tensor> loss() const {
    auto residual = matmul(x, w) - target;
    return sum(residual * residual);
  }
};

size_t searched_compiles = 0;
std::uint64_t count_searched(const GeneratedKernel &kernel) {
  searched_compiles += searched(kernel.plan);
  return 0;
}

// Optimizer::compile and, where the backend allows one, nn::compile_resident:
// both steps lose and update exactly as they do with the switch off.
void training(CompileOptions options, const fs::path &cache, const std::string &tag, bool resident,
              bool selects) {
  options = baseline(options);
  auto run = [&](bool search, bool on_device) {
    if (search)
      search_with(cache);
    else
      set_compile_search(std::nullopt);
    Regression model;
    nn::SGD optimizer({model.w}, 0.001f);
    const Searches searches;
    searched_compiles = 0;
    source_capture::on_compile = count_searched;
    std::vector<float> losses;
    if (on_device) {
      auto step = nn::compile_resident(optimizer, model.loss(), options);
      for (int i = 0; i < 3; ++i)
        losses.push_back(step());
      step.download_state();
    } else {
      auto step = optimizer.compile(model.loss(), options);
      for (int i = 0; i < 3; ++i)
        losses.push_back(step());
    }
    source_capture::on_compile = nullptr;
    losses.insert(losses.end(), model.w->values().begin(), model.w->values().end());
    return std::tuple{losses, searches.since(), searched_compiles};
  };
  for (bool on_device : {false, true}) {
    if (on_device && !resident)
      continue;
    const std::string what = tag + (on_device ? ": compile_resident" : ": Optimizer::compile");
    const auto [reference, off, plain] = run(false, on_device);
    check(off.searched == 0 && plain == 0, what + " with the switch off searches nothing");
    const auto [losses, on, selected] = run(true, on_device);
    check(on.searched >= 1 && on.measured > 1, what + " with the switch on searches the step's kernels");
    check(!selects || selected > 0, what + " with the switch on runs a searched plan");
    check(same_bits(losses, reference), what + ": the searched step loses and updates bit for bit as before");
  }
  set_compile_search(std::nullopt);
}

void broken_plans_in_a_program(const JitOptions &cc) {
#ifndef _WIN32
  nn::manual_seed(13);
  auto x = uniform({128, 128}), w = uniform({128, 128}), b = uniform({128});
  const std::vector<std::vector<int>> shapes{{128, 128}};
  auto fn = [w, b](const TensorList &in) { return layer(in, w, b); };
  CompileOptions options = baseline(Device::cpu());
  options.native = cc;
  options.native.compile_cache_directory.clear();
  set_compile_search(std::nullopt);
  auto plain = jit(fn, options);
  const auto reference = values(plain({x})[0]);
  std::vector<std::string> requested;
  for (const auto &stage : FunctionAccess::plan(plain, shapes)->stages)
    requested.push_back(stage.kernel.source);
  search_with(cc.work_root / "broken-reference-cache");
  auto healthy = jit(fn, options);
  check(same_bits(values(healthy({x})[0]), reference), "the searched program keeps every bit");
  const auto *plan = FunctionAccess::plan(healthy, shapes);
  check(std::any_of(plan->stages.begin(), plan->stages.end(),
                    [](const auto &s) { return has_lanes(s.kernel.plan); }),
        "without a broken compiler the program selects a plan with unrolled lanes");

  struct Breakage {
    const char *name, *edit;
  };
  for (const Breakage &broken : {Breakage{"writes nothing", "s/output\\[/if (0) output[/g"},
                                 Breakage{"writes another result", "s/= 0\\.0f;/= 1.0f;/g"}}) {
    const fs::path dir = cc.work_root / "breaking-compiler";
    CompileOptions breaking = options;
    breaking.native.compiler = breaking_compiler(dir, cc.compiler, requested, broken.edit);
    search_with(cc.work_root / "broken-cache");
    auto f = jit(fn, breaking);
    const auto result = values(f({x})[0]);
    check(broken_modules(dir) > 0 && !searched(*FunctionAccess::plan(f, shapes)),
          std::string("a plan inside a program that ") + broken.name + " is not selected");
    check(same_bits(result, reference), std::string("the program keeps every bit when plans ") + broken.name);
    fs::remove_all(dir);
  }
  set_compile_search(std::nullopt);
#endif
}

void forget_checks(const fs::path &cache) {
  for (const auto &record : fs::directory_iterator(cache)) {
    std::ifstream in(record.path(), std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (bytes.find("intellect-schedule-check-1") != std::string::npos)
      fs::remove(record.path());
  }
}

// A Kernel::compile of several stages is searched a stage at a time, so each
// stage counts as a search of its own, and the stages' selections are checked
// together once more.
void staged_expression(const JitOptions &cc, const fs::path &work) {
  nn::manual_seed(19);
  auto a = uniform({128, 128}), b = uniform({128, 128}), bias = uniform({128});
  auto expression = sum(relu(matmul(a, b) + bias), {1});
  CompileOptions options = baseline(Device::cpu());
  options.native = cc;
  options.native.compile_cache_directory.clear();
  set_compile_search(std::nullopt);
  const Kernel plain = Kernel::compile(expression, options);
  const auto reference = run_poisoned(plain, "staged");
  check(plain.generated().plan.stages.size() >= 2, "the expression is a kernel of several stages");

  search_with(work / "staged-cache");
  const Searches searches;
  const Kernel found = Kernel::compile(expression, options);
  const auto first = searches.since();
  check(first.searched >= 2 && first.measured > 2 && searched(found.generated().plan) &&
            has_lanes(found.generated().plan),
        "a kernel of several stages is searched a stage at a time and takes their lanes");
  check(same_bits(run_poisoned(found, "staged searched"), reference), "and keeps every bit");
  const Searches again;
  const Kernel cached = Kernel::compile(expression, options);
  const auto hits = again.since();
  check(cached.generated().source == found.generated().source && hits.cache_hits == hits.searched &&
            hits.searched == first.searched && hits.measured == 0,
        "the same kernel again finds every stage in the cache");

  CompileOptions kept_modules = options;
  kept_modules.native.work_root = work / "staged-modules";
  kept_modules.native.keep_artifacts = true;
  auto modules_built = [&](const char *what) {
    fs::remove_all(kept_modules.native.work_root);
    fs::create_directories(kept_modules.native.work_root);
    const Kernel kernel = Kernel::compile(expression, kept_modules);
    check(same_bits(run_poisoned(kernel, what), reference), std::string(what) + " keeps every bit");
    const auto dirs = std::distance(fs::directory_iterator(kept_modules.native.work_root),
                                    fs::directory_iterator());
    return std::pair(dirs, kernel.generated().source);
  };
  const auto [warm, warm_source] = modules_built("staged warm");
  check(warm == 1 && warm_source == found.generated().source,
        "a compile that finds the stages and their check in the cache builds the selected kernel alone");

  ScheduleSearchOptions budget_0;
  budget_0.cache_directory = work / "staged-cache";
  budget_0.budget = std::chrono::milliseconds(0);
  forget_checks(budget_0.cache_directory);
  set_compile_search(budget_0);
  const auto [unchecked, unchecked_source] = modules_built("staged unchecked");
  check(unchecked == 1 && unchecked_source == plain.generated().source,
        "a budget of 0 does not check cached stages together and compiles the requested kernel");
  budget_0.cache_directory = work / "staged-empty-cache";
  fs::remove_all(budget_0.cache_directory);
  set_compile_search(budget_0);
  const auto [cold, cold_source] = modules_built("staged budget 0");
  check(cold == 1 && cold_source == plain.generated().source,
        "a budget of 0 without cached stages runs no stage and compiles the requested kernel");

#ifndef _WIN32
  const fs::path dir = work / "breaking-kernels";
  CompileOptions breaking = options;
  breaking.native.compiler = breaking_compiler(dir, cc.compiler, {plain.generated().source},
                                               "s/output\\[/if (0) output[/g", "_stage_1(");
  search_with(work / "staged-broken-cache");
  const Kernel kept = Kernel::compile(expression, breaking);
  check(broken_modules(dir) == 1 && kept.generated().source == plain.generated().source &&
            same_bits(run_poisoned(kept, "staged kept"), reference),
        "stages whose kernel together writes nothing are not selected");
  fs::remove_all(dir);

  const fs::path slow = work / "slow-checks", hang = slow / "hang";
  fs::remove_all(slow);
  fs::create_directories(slow);
  CompileOptions slowing = options;
  slowing.native.compiler = slow / "cc";
  std::ofstream(slowing.native.compiler)
      << "#!/bin/sh\nfor a; do case \"$a\" in *.c) [ -e '" << hang.string() << "' ] && grep -qFf '"
      << hang.string() << "' \"$a\" && exec sleep 60;; esac; done\nexec '" << cc.compiler.string()
      << "' \"$@\"\n";
  fs::permissions(slowing.native.compiler, fs::perms::owner_all);
  ScheduleSearchOptions timed;
  timed.cache_directory = work / "slow-checks-cache";
  timed.compile_timeout = std::chrono::seconds(5);
  fs::remove_all(timed.cache_directory);
  set_compile_search(timed);
  const Kernel selected = Kernel::compile(expression, slowing);
  std::istringstream lines(selected.generated().source);
  std::string selected_line;
  for (std::string line; selected_line.empty() && std::getline(lines, line);)
    if (!line.empty() && plain.generated().source.find(line) == std::string::npos)
      selected_line = line;
  check(searched(selected.generated().plan) && !selected_line.empty(),
        "the slow-check compiler selects stages whose kernel has a line the requested kernel lacks");
  forget_checks(timed.cache_directory);
  std::ofstream(hang) << selected_line << '\n';
  const Kernel timed_out = Kernel::compile(expression, slowing);
  check(timed_out.generated().source == plain.generated().source,
        "stages whose kernel together times out compiling are not selected");
  fs::remove(hang);
  const Kernel rechecked = Kernel::compile(expression, slowing);
  check(rechecked.generated().source == selected.generated().source &&
            same_bits(run_poisoned(rechecked, "staged rechecked"), reference),
        "a check that timed out is not cached, so a later compile checks the stages again and selects them");
  fs::remove_all(slow);
#endif
  set_compile_search(std::nullopt);
}

void traced(const JitOptions &cc, const fs::path &work) {
  nn::manual_seed(23);
  auto a = uniform({128, 128}), b = uniform({128, 128}), bias = uniform({128});
  CompileOptions options = baseline(Device::cpu());
  options.native = cc;
  viz::clear();
  viz::enable();
  search_with(work / "traced-cache");
  const Kernel found = Kernel::compile(matmul(a, b), options);
  found.run();
  auto f = jit([b, bias](const TensorList &in) { return layer(in, b, bias); }, options);
  f({a});
  const fs::path trace = work / "trace.json";
  viz::save(trace);
  viz::enable(false);
  viz::clear();
  std::ifstream in(trace);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  check(searched(found.generated().plan) && found.generated().viz_id != 0 &&
            text.find("compiled without a generate() trace") == std::string::npos,
        "a searched kernel keeps its generate() trace");
  const json::Value root = json::parse(text);
  std::set<double> kernels;
  for (const auto &kernel : root.find("kernels")->items)
    kernels.insert(kernel.find("id")->number);
  const auto *plan = FunctionAccess::plan(f, {{128, 128}});
  check(plan && plan->stages.size() >= 2, "the traced function runs as a program of several stages");
  std::set<double> searched_kernels;
  for (const auto &search : root.find("searches")->items)
    searched_kernels.insert(search.find("kernel")->number);
  bool every_stage = true;
  for (const auto &stage : plan->stages)
    every_stage = every_stage && searched_kernels.contains(double(stage.kernel.viz_id));
  check(searched_kernels.size() == 1 + plan->stages.size() && every_stage,
        "the kernel and each stage of the program have a schedule search");
  for (const auto &event : root.find("events")->items) {
    const auto *kernel = event.find("kernel");
    check(!kernel || kernels.contains(kernel->number),
          "every event names a recorded kernel: the search's trials are not traced");
  }
  set_compile_search(std::nullopt);
}

// The search runs each stage as a kernel with an output of its own, so a
// resident function searches a state's scatter as the stage that copies its
// table, and makes it in place afterwards.
void state_scatter_after_search(const CompileOptions &options, const fs::path &cache, const std::string &tag) {
  const auto decode = state_scatter::cases().at(1);
  check(decode.expected.in_place == 2, tag + ": the decode case updates its two caches in place");
  FunctionOptions function = baseline(options);
  function.in_place_states = true;
  search_with(cache);
  const Searches on;
  state_scatter::run(decode, function, true);
  check(on.since().searched > 0, tag + ": the step's stages were searched");
  set_compile_search(std::nullopt);
}

void native(const JitOptions &cc, const JitOptions &clang) {
  schedule_search_detail::test_time = lanes_clock;
  CompileOptions c = Device::cpu();
  c.native = cc;
  compiled_expression(c, 128, cc.work_root / "expression-c", "C");
  jit_function(c, 128, cc.work_root / "jit-c", "C");
  training(c, cc.work_root / "training-c", "C", true, true);
  state_scatter_after_search(c, cc.work_root / "scatter-c", "C");
  broken_plans_in_a_program(cc);
  staged_expression(cc, cc.work_root);
  traced(cc, cc.work_root);
  if (clang.compiler.empty())
    return;
  CompileOptions llvm = Device::cpu();
  llvm.backend = Backend::LLVM;
  llvm.native = clang;
  compiled_expression(llvm, 128, cc.work_root / "expression-llvm", "LLVM");
  jit_function(llvm, 128, cc.work_root / "jit-llvm", "LLVM");
  training(llvm, cc.work_root / "training-llvm", "LLVM", false, true);
}

int cuda(bool required, const fs::path &work_root) {
  const auto available = CudaJitKernel::availability();
  if (!available.available) {
    std::cout << available.reason << '\n';
    return required ? 1 : 77;
  }
  const CompileOptions options = Device::cuda(0);
  // Large enough that a CUDA matmul's time is its work, not its launch.
  compiled_expression(options, 512, work_root / "expression", "CUDA");
  jit_function(options, 512, work_root / "jit", "CUDA");
  training(options, work_root / "training", "CUDA", true, false);
  state_scatter_after_search(options, work_root / "scatter", "CUDA");
  return 0;
}
}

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
      check(!cc.work_root.empty(), "plan mode requires --work-root");
      switch_spelling();
      webgpu_is_not_searched(cc.work_root / "wgsl");
    }
    std::cout << "Compile search: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Compile search failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
