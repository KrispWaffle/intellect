#include "intellect.hpp"
#ifndef EXECUTION_HPP
#error "intellect.hpp must provide the execution API"
#endif
#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include "support/schedule_cases.hpp"
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

static_assert(std::is_same_v<Backend, genType>);
static_assert(static_cast<int>(Backend::LLVM) == 0 && static_cast<int>(Backend::C) == 1 &&
              static_cast<int>(Backend::ASM) == 2 && static_cast<int>(Backend::CUDA) == 3);
static_assert(!std::is_default_constructible_v<Kernel>);
static_assert(!std::is_copy_constructible_v<Kernel> && !std::is_copy_assignable_v<Kernel>);
static_assert(std::is_nothrow_move_constructible_v<Kernel> &&
              std::is_nothrow_move_assignable_v<Kernel> && std::is_nothrow_destructible_v<Kernel>);
static_assert(std::is_same_v<decltype(std::declval<Kernel &>().cuda()), const CudaJitKernel &>);
static_assert(std::is_same_v<decltype(std::declval<const Kernel &>().cuda()), const CudaJitKernel &>);
static_assert(std::is_convertible_v<Device, CompileOptions>);
static_assert(!std::is_default_constructible_v<Device>);
static_assert(noexcept(Device::cpu()) && Device::cpu().kind() == Device::Kind::CPU &&
              Device::cpu().ordinal() == 0);
static_assert(std::is_same_v<decltype(CompileOptions::backend), std::optional<Backend>>);
static_assert(std::is_same_v<decltype(CompileOptions::native), JitOptions>);
static_assert(std::is_same_v<decltype(Kernel::compile(std::declval<const std::shared_ptr<Tensor> &>())), Kernel>);
static_assert(std::is_same_v<decltype(Kernel::compile(std::declval<std::shared_ptr<Tensor>>(), {})), Kernel>);
static_assert(std::is_same_v<decltype(Kernel::compile(std::declval<std::shared_ptr<Tensor>>(), Device::cpu())), Kernel>);
static_assert(std::is_same_v<decltype(Kernel::compile(std::declval<GeneratedKernel>())), Kernel>);
static_assert(std::is_same_v<decltype(Kernel::compile(std::declval<GeneratedKernel>(), {})), Kernel>);
static_assert(std::is_same_v<decltype(Kernel::compile(std::declval<const GeneratedKernel &>(), Device::cuda(0))), Kernel>);

namespace {
template<class F> std::string config_error(F f, const std::string &what) {
  return rejects_exactly<std::invalid_argument>(f, what, "execution:");
}
template<class F, class G> void same_failure(F direct, G wrapped, const std::string &what) {
  auto capture = [&](auto f) {
    try { f(); } catch (const std::exception &e) {
      return std::pair<std::string, std::string>(typeid(e).name(), e.what());
    }
    throw std::runtime_error(what + ": accepted invalid operation");
  };
  auto a = capture(direct), b = capture(wrapped);
  check(a == b, what + ": " + a.first + " '" + a.second + "' became " + b.first + " '" + b.second + "'");
}
void same_generated(const GeneratedKernel &a, const GeneratedKernel &b, const std::string &what) {
  check(a.source == b.source, what + " source");
  check(a.kernel_name == b.kernel_name && a.backend == b.backend && a.x86_abi == b.x86_abi,
        what + " name/backend/ABI");
  check(a.bindings.size() == b.bindings.size() && a.launches.size() == b.launches.size(),
        what + " binding/launch counts");
  for (size_t i = 0; i < a.bindings.size(); ++i) {
    const auto &x = a.bindings[i], &y = b.bindings[i];
    check(x.argument_index == y.argument_index && x.role == y.role && x.shape == y.shape &&
          x.numel == y.numel && x.byte_size == y.byte_size && x.input == y.input,
          what + " binding " + std::to_string(i));
  }
  check(a.plan.stages.size() == b.plan.stages.size(), what + " plan stages");
  for (size_t i = 0; i < a.plan.stages.size(); ++i)
    check(a.plan.stages[i].schedule == b.plan.stages[i].schedule &&
          a.plan.stages[i].reason == b.plan.stages[i].reason, what + " stage " + std::to_string(i));
}
#ifdef _WIN32
constexpr size_t work_dirs_per_live_module = 1;
#else
constexpr size_t work_dirs_per_live_module = 0;
#endif
size_t entries(const fs::path &p) {
  return fs::exists(p) ? static_cast<size_t>(std::distance(fs::directory_iterator(p), fs::directory_iterator{})) : 0;
}
size_t input_index(const GeneratedKernel &g, const std::shared_ptr<Tensor> &t) {
  for (const auto &b : g.bindings) if (b.input == t) return b.argument_index;
  throw std::runtime_error("missing input binding");
}
std::string name(Backend b) {
  return b == Backend::C ? "C" : b == Backend::LLVM ? "LLVM" : b == Backend::ASM ? "ASM" : "CUDA";
}

struct Config {
  fs::path root, cc, clang, sleeper;
  bool required_llvm = false, default_cc = false, default_clang = false;
} config;

fs::path work() { return config.root / "work"; }
// Modules loaded from below work(): Linux maps name them after their files are
// gone, and Windows keeps their directories until the kernel goes. Elsewhere
// nothing shows them.
std::optional<size_t> mapped_module_files() {
#if defined(__linux__)
  std::ifstream maps("/proc/self/maps");
  std::set<std::string> files;
  const auto prefix = work().string() + "/";
  for (std::string line; std::getline(maps, line);)
    if (const auto at = line.find(prefix); at != line.npos) files.insert(line.substr(at));
  return files.size();
#elif defined(_WIN32)
  return entries(work());
#else
  return std::nullopt;
#endif
}
std::vector<Backend> native_backends() {
  std::vector<Backend> backends{Backend::C, Backend::ASM};
  if (!config.clang.empty()) backends.push_back(Backend::LLVM);
  return backends;
}
CompileOptions native(Backend backend) {
  CompileOptions o{Device::cpu()};
  o.backend = backend;
  o.native.compiler = backend == Backend::LLVM ? config.clang : config.cc;
  o.native.work_root = work();
  return o;
}
CompileOptions for_generated(Backend backend) {
  auto o = native(backend);
  o.device.reset();
  o.backend.reset();
  return o;
}
GenerateOptions gen(Backend backend) {
  GenerateOptions go;
  go.backend = backend;
  return go;
}

void descriptors() {
  auto cpu = Device::cpu();
  check(cpu == Device::cpu() && cpu.kind() == Device::Kind::CPU && cpu.ordinal() == 0, "CPU descriptor");
  auto zero = Device::cuda(), far = Device::cuda(INT_MAX);
  check(zero == Device::cuda(0) && zero.kind() == Device::Kind::CUDA && zero.ordinal() == 0,
        "default CUDA ordinal");
  check(far.kind() == Device::Kind::CUDA && far.ordinal() == INT_MAX, "large ordinal without runtime");
  check(!(zero == cpu) && !(Device::cuda(3) == Device::cuda(4)), "kind and ordinal equality");
  config_error([] { Device::cuda(-1); }, "negative CUDA ordinal");
  config_error([] { Device::cuda(INT_MIN); }, "minimum CUDA ordinal");
  config_error([] { Device::webgpu(-1); }, "negative WebGPU ordinal");

  CompileOptions o;
  check(!o.device && !o.backend && !o.graph, "unset selectors");
  check(o.native.compiler.empty() && o.native.work_root.empty() &&
        o.native.compile_timeout == 60000ms && !o.native.keep_artifacts &&
        o.native.compile_memory_limit == default_compile_memory_limit(), "native defaults");
  check(!o.cuda.context && o.cuda.reuse_device_buffers && !o.cuda.reuse_scratch &&
        !o.cuda.tune.enabled && o.cuda.tune.budget == 250ms && !o.cuda.graphs &&
        !o.cuda.stage_timing, "CUDA defaults");
  CompileOptions selected = Device::cuda(2);
  check(selected.device == Device::cuda(2) && !selected.backend && !selected.graph, "implicit device conversion");
  GraphCompileOptions graph;
  GenerateOptions go;
  check(graph.kernel_name == go.kernel_name && graph.optimize == go.optimize &&
        graph.x86_abi == go.x86_abi && graph.schedule == go.schedule, "graph defaults match generate");
}

void defaults() {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  const auto jit_dir = fs::temp_directory_path();
  if (config.default_cc) {
    auto expected = generate(graph);
    auto verify = [&](Kernel k, const std::string &what) {
      check(k.device() == Device::cpu() && k.backend() == Backend::C, what + " selects CPU/C");
      same_generated(k.generated(), expected, what);
      check(entries(jit_dir) == work_dirs_per_live_module, what + " uses the default work root");
      equal_bits(k.run(), {3, 4, 5}, what);
    };
    verify(Kernel::compile(graph), "omitted options");
    verify(Kernel::compile(graph, {}), "{} options");
    verify(Kernel::compile(graph, CompileOptions{}), "CompileOptions{}");
    verify(Kernel::compile(graph, Device::cpu()), "Device::cpu()");
    CompileOptions explicit_cpu;
    explicit_cpu.device = Device::cpu();
    explicit_cpu.backend = Backend::C;
    verify(Kernel::compile(graph, explicit_cpu), "explicit CPU/C");
    check(entries(jit_dir) == 0, "default work root cleaned");
    CompileOptions kept;
    kept.native.keep_artifacts = true;
    equal_bits(Kernel::compile(graph, kept).run(), {3, 4, 5}, "kept artifacts");
    check(entries(jit_dir) == 1, "the default work root is the temporary directory");
    fs::remove_all(fs::directory_iterator(jit_dir)->path());
  }
  for (auto backend : {Backend::C, Backend::ASM, Backend::LLVM}) {
    if (!(backend == Backend::LLVM ? config.default_clang : config.default_cc)) continue;
    auto g = generate(graph, gen(backend));
    for (int form = 0; form < 2; ++form) {
      auto k = form ? Kernel::compile(g, {}) : Kernel::compile(g);
      std::string what = name(backend) + (form ? " generated {}" : " generated omitted");
      check(k.device() == Device::cpu() && k.backend() == backend, what + " infers CPU");
      same_generated(k.generated(), g, what);
      equal_bits(k.run(), {3, 4, 5}, what);
    }
  }
  check(entries(jit_dir) == 0, "generated defaults cleaned");
}

std::set<std::string> kept_sources(const fs::path &root) {
  std::set<std::string> found;
  for (const auto &e : fs::recursive_directory_iterator(root))
    if (e.is_regular_file() && e.path().stem() == "kernel" && e.path().extension() != ".o" &&
        e.path().extension() != ".log")
      found.insert(e.path().filename().string());
  return found;
}

void dispatch() {
  auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto y = tensor({3, 2}, {2, 1, 3, 2, 4, 3});
  auto graph = sum(matmul(x + tensor(1.0f), y), {1}) + tensor(2.0f);
  auto expected = host_binary('+', host_reduce(host_matmul(
      host_binary('+', {{2, 3}, {1, 2, 3, 4, 5, 6}}, host_scalar(1)),
      {{3, 2}, {2, 1, 3, 2, 4, 3}}), ReduceKind::Sum, {1}, false), host_scalar(2)).values;
  for (auto backend : native_backends()) {
    auto o = native(backend);
    o.native.keep_artifacts = true;
    o.native.work_root = config.root / ("dispatch-" + name(backend));
    fs::remove_all(o.native.work_root);
    {
      auto k = Kernel::compile(graph, o);
      check(k.device() == Device::cpu() && k.backend() == backend, name(backend) + " inspection");
      same_generated(k.generated(), generate(graph, gen(backend)), name(backend) + " dispatch");
      equal_bits(k.run(), expected, name(backend) + " run");
      std::vector<float> out(expected.size());
      k.run_into(out);
      equal_bits(out, expected, name(backend) + " run_into");
    }
    const char *extension = backend == Backend::C ? "kernel.c" : backend == Backend::LLVM ? "kernel.ll" : "kernel.s";
    check(entries(o.native.work_root) == 1 && kept_sources(o.native.work_root) == std::set<std::string>{extension},
          name(backend) + " native artifact " + extension);
    fs::remove_all(o.native.work_root);
  }
  if (config.clang.empty()) check(!config.required_llvm, "required LLVM compiler absent");
}

void graph_options() {
  auto a = tensor({3}, {1, 2, 3});
  auto folded = a * (tensor(2.0f) + tensor(3.0f));
  auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto y = tensor({3, 2}, {2, 1, 3, 2, 4, 3});
  auto bias = tensor({2}, {0.5f, -0.5f});
  auto fused = matmul(x, y) + bias;
  auto fused_ref = host_binary('+', host_matmul({{2, 3}, {1, 2, 3, 4, 5, 6}}, {{3, 2}, {2, 1, 3, 2, 4, 3}}),
                               {{2}, {0.5f, -0.5f}}).values;
  for (auto backend : native_backends()) {
    auto label = name(backend);
    auto unoptimized = gen(backend); unoptimized.optimize = false;
    check(generate(folded, gen(backend)).source != generate(folded, unoptimized).source,
          label + " optimize fixture changes source");
    auto baseline = gen(backend); baseline.schedule = ScheduleMode::Baseline;
    auto policy = gen(backend); policy.schedule = ScheduleMode::Default; policy.optimize = false;
    check(generate(fused, policy).bindings.size() < generate(fused, baseline).bindings.size(),
          label + " Default fixture fuses the bias");

    auto o = native(backend);
    o.graph.emplace().kernel_name = "inference";
    auto named = gen(backend); named.kernel_name = "inference";
    auto k = Kernel::compile(folded, o);
    same_generated(k.generated(), generate(folded, named), label + " kernel_name");
    equal_bits(k.run(), {5, 10, 15}, label + " named run");

    o = native(backend);
    o.graph.emplace().optimize = false;
    k = Kernel::compile(folded, o);
    same_generated(k.generated(), generate(folded, unoptimized), label + " optimize=false");
    equal_bits(k.run(), {5, 10, 15}, label + " unoptimized run");

    o = native(backend);
    auto &g = o.graph.emplace();
    g.schedule = ScheduleMode::Default;
    g.optimize = false;
    k = Kernel::compile(fused, o);
    same_generated(k.generated(), generate(fused, policy), label + " Default schedule");
    equal_bits(k.run(), fused_ref, label + " Default run");

    auto optimized = gen(backend); optimized.schedule = ScheduleMode::Default;
    o = native(backend);
    k = Kernel::compile(fused, o);
    same_generated(k.generated(), generate(fused, optimized), label + " Default is the default schedule");
    same_generated(generate(fused, gen(backend)), generate(fused, optimized), label + " generate defaults to Default");
  }
  auto foreign = native_x86_abi == X86ABI::Windows ? X86ABI::SystemV : X86ABI::Windows;
  auto o = native(Backend::ASM);
  o.graph.emplace().x86_abi = native_x86_abi;
  check(Kernel::compile(a + tensor(1.0f), o).generated().x86_abi == native_x86_abi, "native ABI forwarded");
  o.graph->x86_abi = foreign;
  auto foreign_options = gen(Backend::ASM); foreign_options.x86_abi = foreign;
  check(generate(a + tensor(1.0f), foreign_options).x86_abi == foreign, "foreign ABI source generation");
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(a + tensor(1.0f), o); }, "foreign ASM execution", "jit:");

  auto bad = gen(Backend::C);
  auto wrapped = native(Backend::C);
  bad.kernel_name = wrapped.graph.emplace().kernel_name = "1bad";
  same_failure([&] { generate(folded, bad); }, [&] { Kernel::compile(folded, wrapped); }, "invalid kernel name");
  bad = gen(Backend::C); wrapped = native(Backend::C);
  bad.schedule = wrapped.graph.emplace().schedule = static_cast<ScheduleMode>(9);
  same_failure([&] { generate(folded, bad); }, [&] { Kernel::compile(folded, wrapped); }, "unknown schedule mode");
  same_failure([&] { generate(nullptr); }, [&] { Kernel::compile(std::shared_ptr<Tensor>{}, native(Backend::C)); },
               "null expression");
}

void invalid() {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto guarded = [](std::optional<Device> device, std::optional<Backend> backend) {
    CompileOptions o;
    o.device = device; o.backend = backend;
    if (!device || device->kind() == Device::Kind::CPU)
      o.native.compiler = config.root / "missing compiler.exe";
    return o;
  };
  auto expression = [&](const CompileOptions &o, const std::string &what) {
    config_error([&] { Kernel::compile(graph, o); }, what);
  };
  expression(guarded({}, Backend::CUDA), "CUDA backend without a device");
  expression(guarded(Device::cpu(), Backend::CUDA), "CPU with CUDA");
  for (auto backend : {Backend::C, Backend::LLVM, Backend::ASM})
    for (int ordinal : {0, 3})
      expression(guarded(Device::cuda(ordinal), backend), "CUDA with " + name(backend));
  for (int raw : {99, -1}) {
    auto unknown = static_cast<Backend>(raw);
    expression(guarded({}, unknown), "unknown backend");
    expression(guarded(Device::cpu(), unknown), "CPU unknown backend");
    expression(guarded(Device::cuda(0), unknown), "CUDA unknown backend");
  }
  using Mutation = std::function<void(CompileOptions &)>;
  const std::pair<const char *, Mutation> inactive_cuda[] = {
    {"reuse_device_buffers", [](auto &o) { o.cuda.reuse_device_buffers = false; }},
    {"reuse_scratch", [](auto &o) { o.cuda.reuse_scratch = true; }},
    {"tune.enabled", [](auto &o) { o.cuda.tune.enabled = true; }},
    {"tune.budget 0", [](auto &o) { o.cuda.tune.budget = 0ms; }},
    {"tune.budget 251", [](auto &o) { o.cuda.tune.budget = 251ms; }},
    {"graphs", [](auto &o) { o.cuda.graphs = true; }},
    {"stage_timing", [](auto &o) { o.cuda.stage_timing = true; }},
    {"compile_cache_directory", [](auto &o) { o.cuda.compile_cache_directory = config.root / "cuda cache"; }},
  };
  const std::pair<const char *, Mutation> inactive_native[] = {
    {"compiler", [](auto &o) { o.native.compiler = config.cc; }},
    {"work_root", [](auto &o) { o.native.work_root = work(); }},
    {"compile_timeout", [](auto &o) { o.native.compile_timeout = 1000ms; }},
    {"zero compile_timeout", [](auto &o) { o.native.compile_timeout = 0ms; }},
    {"compile_memory_limit", [](auto &o) { o.native.compile_memory_limit /= 2; }},
    {"zero compile_memory_limit", [](auto &o) { o.native.compile_memory_limit = 0; }},
    {"keep_artifacts", [](auto &o) { o.native.keep_artifacts = true; }},
    {"compile_cache_directory", [](auto &o) { o.native.compile_cache_directory = config.root / "cache"; }},
    {"shared_library", [](auto &o) { o.native.shared_library = true; }},
  };
  auto c_kernel = generate(graph);
  auto cuda_kernel = generate(graph, gen(Backend::CUDA));
  for (const auto &[field, mutate] : inactive_cuda) {
    for (auto device : {std::optional<Device>{}, std::optional<Device>{Device::cpu()}}) {
      auto o = guarded(device, {}); mutate(o);
      expression(o, std::string("CPU expression with cuda.") + field);
      config_error([&] { Kernel::compile(c_kernel, o); }, std::string("CPU artifact with cuda.") + field);
    }
  }
  for (const auto &[field, mutate] : inactive_cuda) {
    auto o = guarded(Device::webgpu(0), {}); mutate(o);
    expression(o, std::string("WebGPU expression with cuda.") + field);
  }
  for (const auto &[field, mutate] : inactive_native) {
    auto webgpu = guarded(Device::webgpu(0), {}); mutate(webgpu);
    expression(webgpu, std::string("WebGPU expression with native.") + field);
    auto o = guarded(Device::cuda(0), {}); mutate(o);
    expression(o, std::string("CUDA expression with native.") + field);
    config_error([&] { Kernel::compile(cuda_kernel, o); }, std::string("CUDA artifact with native.") + field);
    o.device.reset();
    config_error([&] { Kernel::compile(cuda_kernel, o); }, std::string("inferred CUDA artifact with native.") + field);
  }
  const std::pair<const char *, std::optional<Device>> not_nerve[] = {
    {"the default device", {}}, {"CPU", Device::cpu()}, {"CUDA", Device::cuda(0)}, {"WebGPU", Device::webgpu(0)}};
  for (const auto &[name, device] : not_nerve) {
    auto o = guarded(device, {});
    o.nerve.compile_cache_directory = config.root / "nerve cache";
    expression(o, std::string("nerve.compile_cache_directory on ") + name);
    auto timed = guarded(device, {});
    timed.nerve.stage_timing = true;
    expression(timed, std::string("nerve.stage_timing on ") + name);
  }

  auto artifact = [&](const GeneratedKernel &g, const CompileOptions &o, const std::string &what) {
    config_error([&] { Kernel::compile(g, o); }, what);
  };
  auto with_graph = guarded({}, {});
  with_graph.graph.emplace();
  artifact(c_kernel, with_graph, "default graph group on an artifact");
  with_graph.graph->schedule = ScheduleMode::Default;
  artifact(c_kernel, with_graph, "Default schedule on an artifact");
  auto cuda_graph = guarded(Device::cuda(0), {});
  cuda_graph.graph.emplace();
  artifact(cuda_kernel, cuda_graph, "graph group on a CUDA artifact");
  for (auto backend : {Backend::LLVM, Backend::ASM, Backend::CUDA})
    artifact(c_kernel, guarded({}, backend), "C artifact with explicit " + name(backend));
  artifact(generate(graph, gen(Backend::LLVM)), guarded({}, Backend::C), "LLVM artifact with explicit C");
  artifact(generate(graph, gen(Backend::ASM)), guarded(Device::cpu(), Backend::LLVM), "ASM artifact with explicit LLVM");
  artifact(c_kernel, guarded(Device::cuda(0), {}), "C artifact on CUDA");
  artifact(c_kernel, guarded(Device::cuda(0), Backend::C), "C artifact on CUDA with C");
  artifact(cuda_kernel, guarded(Device::cpu(), {}), "CUDA artifact on CPU");
  artifact(cuda_kernel, guarded({}, Backend::C), "CUDA artifact with C");
  artifact(cuda_kernel, guarded(Device::cuda(0), Backend::LLVM), "CUDA artifact with LLVM");
  for (int raw : {99, -1}) {
    auto unknown = c_kernel;
    unknown.backend = static_cast<genType>(raw);
    artifact(unknown, guarded({}, {}), "unknown artifact backend");
    artifact(unknown, guarded(Device::cpu(), {}), "unknown artifact backend on CPU");
    artifact(unknown, guarded({}, unknown.backend), "unknown artifact backend asserted");
    artifact(c_kernel, guarded({}, static_cast<Backend>(raw)), "unknown asserted backend");
  }

  auto defaults = native(Backend::C);
  defaults.cuda.reuse_device_buffers = true;
  defaults.cuda.reuse_scratch = false;
  defaults.cuda.tune.enabled = false;
  defaults.cuda.tune.budget = 250ms;
  defaults.cuda.graphs = false;
  defaults.cuda.stage_timing = false;
  equal_bits(Kernel::compile(graph, defaults).run(), {3, 4, 5}, "default inactive CUDA settings");
  auto inferred = for_generated(Backend::C);
  inferred.backend = Backend::C;
  equal_bits(Kernel::compile(c_kernel, inferred).run(), {3, 4, 5}, "matching artifact backend");
}

void artifacts() {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto named = gen(Backend::C); named.kernel_name = "custom_entry";
  auto custom = generate(graph, named);
  {
    auto k = Kernel::compile(custom, for_generated(Backend::C));
    check(k.device() == Device::cpu() && k.backend() == Backend::C, "custom artifact infers CPU/C");
    same_generated(k.generated(), custom, "custom name preserved");
    equal_bits(k.run(), {3, 4, 5}, "custom name run");
  }
  auto mutant = custom;
  mutant.source = "void " + mutant.kernel_name +
                  "(float *a, float *out) { for(int i=0;i<3;++i) out[i]=a[i]-2.0f; }";
  mutant.cpu_stages.clear();
  {
    auto k = Kernel::compile(mutant, for_generated(Backend::C));
    check(k.generated().source == mutant.source, "changed source preserved");
    equal_bits(k.run(), {-1, 0, 1}, "changed source result");
  }
  auto malformed = custom;
  malformed.source = "this is not valid C !!!";
  malformed.cpu_stages.clear();
  auto diagnostic = rejects_exactly<std::runtime_error>([&] { Kernel::compile(malformed, for_generated(Backend::C)); },
                                                "malformed source reaches the compiler", "jit:");
  check(diagnostic.find("custom_entry") != std::string::npos && diagnostic.size() > 40,
        "compiler diagnostic names the supplied kernel");
  auto metadata = custom;
  metadata.bindings[0].numel++;
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(metadata, for_generated(Backend::C)); },
                                 "executor metadata validation", "jit:");
  auto planless = custom;
  planless.plan = {};
  equal_bits(Kernel::compile(planless, for_generated(Backend::C)).run(), {3, 4, 5}, "planless artifact");

  auto asm_kernel = generate(graph, gen(Backend::ASM));
  {
    auto k = Kernel::compile(asm_kernel, for_generated(Backend::ASM));
    check(k.backend() == Backend::ASM && k.generated().x86_abi == native_x86_abi, "ASM artifact ABI");
    equal_bits(k.run(), {3, 4, 5}, "ASM artifact run");
  }
  auto foreign = asm_kernel;
  auto foreign_options = gen(Backend::ASM);
  foreign_options.x86_abi = native_x86_abi == X86ABI::Windows ? X86ABI::SystemV : X86ABI::Windows;
  foreign = generate(graph, foreign_options);
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(foreign, for_generated(Backend::ASM)); },
                                 "foreign ASM artifact", "jit:");

  std::vector<Backend> blocked{Backend::C};
  if (!config.clang.empty()) blocked.push_back(Backend::LLVM);
  std::vector<NumericCase> fixtures;
  for (auto &c : strict_schedule_cases())
    if (c.numeric.name == "strict_matmul_odd") fixtures.push_back(std::move(c.numeric));
  for (auto &c : lane_cases())
    if (c.numeric.name == "lanes_sum_specials_columns") fixtures.push_back(std::move(c.numeric));
  check(fixtures.size() == 2, "forced schedule fixtures found");
  for (const auto &c : fixtures) {
    const bool lanes = c.name.starts_with("lanes_");
    const int width = lanes ? 4 : 8;
    for (auto backend : blocked) {
      auto inputs = host_inputs(c);
      auto generated = generate(c.build(inputs), gen(backend));
      auto baseline = generated.source;
      check((lanes ? force_test_lanes(generated, width)
                   : force_test_blocks(generated, width)) == 1,
            c.name + " forced schedule");
      check(generated.source != baseline, c.name + " forced source differs");
      auto k = Kernel::compile(generated, for_generated(backend));
      same_generated(k.generated(), generated, c.name + " forced schedule preserved");
      size_t forced = 0;
      for (const auto &stage : k.generated().plan.stages)
        forced += lanes ? loop_nest(stage).lanes() == width
                        : is_cpu_block(stage.schedule, width);
      check(forced == 1, c.name + " executed forced schedule");
      exercise_inputs(k, c, inputs, equal_bits, check);
    }
  }
}

void bindings() {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto o = native(Backend::C);
  auto k = Kernel::compile(graph, o);
  auto idx = input_index(k.generated(), a);
  using IA = std::invalid_argument;
  std::vector<float> values{7, 8, 9};
  k.bind_input(idx, std::span<const float>(values));
  equal_bits(k.run(), {9, 10, 11}, "borrowed span");
  values[1] = 20;
  equal_bits(k.run(), {9, 22, 11}, "borrowed span mutation");
  rejects_exactly<IA>([&] { k.run_into(std::span<float>(values)); }, "borrowed overlap", "jit:");
  rejects_exactly<IA>([&] { k.run_into(std::span<float>(values.data() + 1, 2)); }, "short output", "jit:");
  rejects_exactly<IA>([&] { k.run_into(std::span<float>(static_cast<float *>(nullptr), 3)); }, "null output", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, std::span<const float>(values.data(), 2)); }, "short input", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, std::span<const float>(static_cast<const float *>(nullptr), 3)); },
              "null input span", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(k.generated().bindings.size(), std::span<const float>(values)); },
              "invalid index", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(k.generated().bindings.back().argument_index, std::span<const float>(values)); },
              "output binding", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, tensor({1, 3}, {1, 2, 3})); }, "wrong shape", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, std::shared_ptr<const Tensor>{}); }, "null Tensor", "jit:");
  auto placeholder = std::make_shared<Tensor>(Op::ARRAY, std::vector<int>{3});
  rejects_exactly<IA>([&] { k.bind_input(idx, placeholder); }, "placeholder Tensor", "jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, tensor(1.0f)); }, "scalar Tensor", "jit:");
  std::vector<float> overlapping{1, 2, 3, 4};
  k.bind_input(idx, std::span<const float>(overlapping.data(), 3));
  rejects_exactly<IA>([&] { k.run_into(std::span<float>(overlapping.data() + 1, 3)); }, "partial overlap", "jit:");
  k.reset_inputs();
  equal_bits(k.run(), {3, 4, 5}, "reset restores the original");
  check(k.generated().bindings[idx].input == a, "reset keeps original metadata");
  auto replacement = tensor({3}, {4, 5, 6});
  std::weak_ptr<Tensor> weak = replacement;
  k.bind_input(idx, replacement);
  replacement.reset();
  check(!weak.expired(), "replacement retained");
  equal_bits(k.run(), {6, 7, 8}, "replacement run");
  { auto owner = weak.lock(); owner->shape = {1, 3};
    rejects_exactly<IA>([&] { k.run(); }, "replacement owner mutation", "jit:"); owner->shape = {3}; }
  k.reset_inputs();
  check(weak.expired(), "replacement released by reset");
  equal_bits(k.run(), {3, 4, 5}, "second reset");
  rejects_exactly<IA>([&] { k.run_into(a->values()); }, "original overlap", "jit:");
  a->shape = {1, 3}; rejects_exactly<IA>([&] { k.run(); }, "original shape mutation", "jit:"); a->shape = {3};
  a->values()[0] = 10;
  equal_bits(k.run(), {12, 4, 5}, "original value mutation");
  a->values()[0] = 1;

  auto aliased = Kernel::compile(a + tensor({3}, {4, 5, 6}), o);
  for (const auto &b : aliased.generated().bindings)
    if (b.role == BufferRole::Input) aliased.bind_input(b.argument_index, std::span<const float>(values));
  equal_bits(aliased.run(), {14, 40, 18}, "input-input alias");
  auto mixed = Kernel::compile(sum(matmul(tensor({2, 3}, {1, 2, 3, 4, 5, 6}), tensor({3, 2}, {1, 0, 0, 1, 1, 1})), {1}) + tensor(1.0f), o);
  bool scratch = false;
  for (const auto &b : mixed.generated().bindings) if (b.role == BufferRole::Scratch) {
    scratch = true;
    std::vector<float> replacement_values(b.numel);
    rejects_exactly<IA>([&] { mixed.bind_input(b.argument_index, std::span<const float>(replacement_values)); },
                "scratch binding", "jit:");
  }
  check(scratch, "scratch fixture");
  equal_bits(Kernel::compile(sum(a), o).run(), {6}, "scalar output");
  auto empty = Kernel::compile(tensor({0, 3}, {}) + tensor({3}, {1, 2, 3}), o);
  equal_bits(empty.run(), {}, "empty output");
  empty.run_into({});
  check(std::isnan(Kernel::compile(mean(tensor({0}, {})), o).run().at(0)), "empty mean NaN");
}

void ownership() {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto o = native(Backend::C);
  o.native.shared_library = true;
  using LE = std::logic_error;
  {
    auto k = Kernel::compile(graph, o);
    rejects_exactly<LE>([&] { k.cuda(); }, "cuda() on a CPU kernel", "execution:");
    auto moved = std::move(k);
    equal_bits(moved.run(), {3, 4, 5}, "moved run");
    std::vector<float> values(3);
    rejects_exactly<LE>([&] { k.device(); }, "moved device");
    rejects_exactly<LE>([&] { k.backend(); }, "moved backend");
    rejects_exactly<LE>([&] { k.generated(); }, "moved generated");
    rejects_exactly<LE>([&] { k.bind_input(0, std::span<const float>(values)); }, "moved span bind");
    rejects_exactly<LE>([&] { k.bind_input(0, tensor({3}, {1, 2, 3})); }, "moved Tensor bind");
    rejects_exactly<LE>([&] { k.reset_inputs(); }, "moved reset");
    rejects_exactly<LE>([&] { k.run_into(values); }, "moved run_into");
    rejects_exactly<LE>([&] { k.run(); }, "moved run");
    rejects_exactly<LE>([&] { k.cuda(); }, "moved cuda()");
    auto &self = moved;
    moved = std::move(self);
    equal_bits(moved.run(), {3, 4, 5}, "self-move assignment");
    auto other = Kernel::compile(a * tensor(2.0f), o);
    const auto both = mapped_module_files();
    if (both) check(*both == 2, "two live modules");
    other = std::move(moved);
    const auto one = mapped_module_files();
    if (one) check(*one == 1, "move assignment releases the destination module");
    equal_bits(other.run(), {3, 4, 5}, "move-assigned run");
    k = std::move(other);
    equal_bits(k.run(), {3, 4, 5}, "assignment to a moved-from kernel");
  }
  check(entries(work()) == 0, "destruction cleanup");
  {
    auto input = tensor({2}, {8, 9});
    auto lifetime_graph = input + tensor(1.0f);
    std::weak_ptr<Tensor> weak = input;
    auto k = Kernel::compile(lifetime_graph, o);
    lifetime_graph.reset(); input.reset();
    check(!weak.expired(), "original input retained");
    equal_bits(k.run(), {9, 10}, "retained input run");
  }
  auto generated = generate(graph);
  auto missing = for_generated(Backend::C);
  missing.native.compiler = config.root / "nonexistent compiler &.exe";
  auto message = rejects_exactly<std::runtime_error>([&] { Kernel::compile(generated, missing); }, "missing compiler", "jit:");
  check(message.find("nonexistent compiler") != std::string::npos, "native compiler forwarded");
  auto zero = native(Backend::C);
  zero.native.compile_timeout = 0ms;
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(graph, zero); }, "zero compile timeout", "jit:");
  auto sleeper_dir = config.root / "sleeper dir";
  fs::create_directories(sleeper_dir);
  auto sleeper = sleeper_dir / config.sleeper.filename();
  fs::copy_file(config.sleeper, sleeper, fs::copy_options::overwrite_existing);
  auto timeout = for_generated(Backend::C);
  timeout.native.compiler = sleeper;
  timeout.native.compile_timeout = 200ms;
  auto start = std::chrono::steady_clock::now();
  message = rejects_exactly<std::runtime_error>([&] { Kernel::compile(generated, timeout); }, "compiler timeout", "jit:");
  check(std::chrono::steady_clock::now() - start < std::chrono::seconds(15), "timeout forwarded");
  check(message.find("time") != std::string::npos, "timeout diagnostic");
  fs::remove_all(sleeper_dir);
  check(entries(work()) == 0, "failure cleanup");
  auto keep = native(Backend::C);
  keep.native.keep_artifacts = true;
  { auto k = Kernel::compile(graph, keep); equal_bits(k.run(), {3, 4, 5}, "kept run"); }
  check(entries(work()) == 1, "keep_artifacts forwarded");
  auto bad = generated; bad.source = "not C at all !!!"; bad.cpu_stages.clear();
  auto keep_generated = for_generated(Backend::C);
  keep_generated.native.keep_artifacts = true;
  rejects_exactly<std::runtime_error>([&] { Kernel::compile(bad, keep_generated); }, "kept failed compile", "jit:");
  check(entries(work()) == 2, "failed artifacts kept");
  fs::remove_all(work());
}

void cuda_source_only() {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto g = generate(graph, {Backend::CUDA});
  check(g.backend == Backend::CUDA && g.source.find("__global__") != std::string::npos && !g.launches.empty(),
        "CUDA generation stays source-only");
#if !INTELLECT_ENABLE_CUDA
  auto jit_dir = fs::temp_directory_path();
  auto before = entries(jit_dir);
  auto disabled = [&](auto f, const std::string &what) {
    auto message = rejects_exactly<std::runtime_error>(f, what, "cuda jit:");
    check(message.find("CUDA runtime disabled") != std::string::npos, what + " reports the disabled runtime");
  };
  disabled([&] { Kernel::compile(graph, Device::cuda(0)); }, "disabled CUDA expression");
  disabled([&] { Kernel::compile(graph, Device::cuda(5)); }, "disabled CUDA ordinal 5");
  disabled([&] { Kernel::compile(g); }, "disabled CUDA artifact");
  disabled([&] { Kernel::compile(g, {}); }, "disabled CUDA artifact {}");
  disabled([&] { Kernel::compile(g, Device::cuda(2)); }, "disabled CUDA artifact ordinal 2");
  CompileOptions o{Device::cuda(0)};
  o.backend = Backend::CUDA;
  o.cuda.reuse_scratch = true;
  o.cuda.tune.enabled = true;
  o.graph.emplace().schedule = ScheduleMode::Default;
  disabled([&] { Kernel::compile(graph, o); }, "disabled CUDA with advanced options");
  for (auto budget : {-1ms, 5001ms}) {
    CompileOptions b{Device::cuda(0)};
    b.cuda.tune.budget = budget;
    rejects_exactly<std::invalid_argument>([&] { Kernel::compile(graph, b); }, "disabled build budget validation");
  }
  check(entries(jit_dir) == before, "disabled CUDA never compiles natively");
#else
  check(!CudaJitKernel::availability().available, "CUDA_VISIBLE_DEVICES=-1 hides every CUDA device");
  const auto before = entries(fs::temp_directory_path());
  auto unavailable = [](auto f, const std::string &what) {
    auto message = rejects_exactly<std::runtime_error>(f, what, "cuda device:");
    check(message.find("unavailable") != std::string::npos, what + " reports the missing driver");
  };
  unavailable([&] { Kernel::compile(graph, Device::cuda(0)); }, "CUDA expression without a device");
  unavailable([&] { Kernel::compile(g); }, "CUDA artifact without a device");
  check(entries(fs::temp_directory_path()) == before, "CUDA without a device never compiles natively");
#endif
}
}

int main(int argc, char **argv) {
  fs::path original;
  try {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--require-llvm") config.required_llvm = true;
      else if (a == "--default-cc") config.default_cc = true;
      else if (a == "--default-clang") config.default_clang = true;
      else if (i + 1 < argc && a == "--work-root") config.root = argv[++i];
      else if (i + 1 < argc && a == "--cc") config.cc = argv[++i];
      else if (i + 1 < argc && a == "--clang") config.clang = argv[++i];
      else if (i + 1 < argc && a == "--sleeper") config.sleeper = argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    check(!config.root.empty() && !config.cc.empty() && !config.sleeper.empty(), "required test arguments");
    config.root = fs::absolute(config.root);
    fs::remove_all(config.root);
    fs::create_directories(config.root / "cwd");
    original = fs::current_path();
    fs::current_path(config.root / "cwd");
    const auto default_work_root = config.root / "tmp";
    fs::create_directories(default_work_root);
#ifdef _WIN32
    _putenv_s("TMP", default_work_root.string().c_str());
    _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
#else
    setenv("TMPDIR", default_work_root.c_str(), 1);
    setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
#endif
    check(fs::equivalent(fs::temp_directory_path(), default_work_root), "the temporary directory follows the environment");
    descriptors();
    defaults();
    dispatch();
    graph_options();
    invalid();
    artifacts();
    bindings();
    ownership();
    cuda_source_only();
    check(entries(work()) == 0 && entries(fs::temp_directory_path()) == 0 && fs::is_empty(config.root / "cwd"),
          "final cleanup");
    fs::current_path(original);
    fs::remove_all(config.root);
    std::cout << "Execution: " << checks << " checks passed (default C "
              << (config.default_cc ? "on" : "off") << ", default LLVM " << (config.default_clang ? "on" : "off")
              << ", LLVM " << (config.clang.empty() ? "absent" : "on") << ", CUDA runtime "
              << (INTELLECT_ENABLE_CUDA ? "enabled" : "disabled") << ")\n";
    return 0;
  } catch (const std::exception &e) {
    if (!original.empty()) fs::current_path(original);
    std::cerr << "Execution failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
