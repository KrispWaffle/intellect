#include "intellect.hpp"
#ifndef EXECUTION_HPP
#error "intellect.hpp must provide the execution API"
#endif
#include "backends/cuda/runtime_test.hpp"
#include "tests_schedule.hpp"
#include <cuda.h>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>

using namespace cuda_detail::test;
using namespace std::chrono_literals;
static size_t checks = 0;
static void check(bool ok, const std::string &what) {
  ++checks; if (!ok) throw std::runtime_error(what);
}
template<class E, class F>
static std::string rejects(F f, const std::string &what, const std::string &prefix = {}) {
  try { f(); } catch (const std::exception &e) {
    std::string message = e.what();
    check(typeid(e) == typeid(E), what + ": expected " + typeid(E).name() + ", got " +
                                  typeid(e).name() + ": " + message);
    check(!message.empty(), what + ": empty diagnostic");
    check(message.rfind(prefix, 0) == 0, what + ": expected '" + prefix + "' diagnostic, got: " + message);
    return message;
  }
  throw std::runtime_error(what + ": accepted invalid operation");
}
static void equal_bits(const std::vector<float> &a, const std::vector<float> &b, const std::string &name) {
  check(a.size() == b.size(), name + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]), name + " element " + std::to_string(i));
}
static void same_generated(const GeneratedKernel &a, const GeneratedKernel &b, const std::string &what) {
  check(a.source == b.source, what + " source");
  check(a.kernel_name == b.kernel_name && a.backend == b.backend, what + " name/backend");
  check(a.bindings.size() == b.bindings.size(), what + " bindings");
  for (size_t i = 0; i < a.bindings.size(); ++i)
    check(a.bindings[i].role == b.bindings[i].role && a.bindings[i].shape == b.bindings[i].shape &&
          a.bindings[i].input == b.bindings[i].input, what + " binding " + std::to_string(i));
  check(a.launches.size() == b.launches.size(), what + " launch count");
  for (size_t i = 0; i < a.launches.size(); ++i) {
    const auto &x = a.launches[i], &y = b.launches[i];
    check(x.entry_name == y.entry_name && x.grid_x == y.grid_x && x.block_x == y.block_x &&
          x.shared_bytes == y.shared_bytes && x.schedule.kind == y.schedule.kind &&
          x.schedule.tile_k == y.schedule.tile_k && x.schedule.reduction_chunk == y.schedule.reduction_chunk &&
          x.read_buffers == y.read_buffers && x.destination_buffer == y.destination_buffer,
          what + " launch " + std::to_string(i));
  }
}
static void driver(CUresult result, const char *api) {
  if (result == CUDA_SUCCESS) return;
  const char *name = nullptr; cuGetErrorName(result, &name);
  throw std::runtime_error(std::string(api) + ": " + (name ? name : "CUDA error"));
}
static CUcontext current_context() {
  CUcontext c = nullptr; driver(cuCtxGetCurrent(&c), "cuCtxGetCurrent"); return c;
}
struct CallerContexts {
  CUcontext previous = nullptr, a = nullptr, b = nullptr;
  CallerContexts() {
    previous = current_context();
    CUdevice device; driver(cuDeviceGet(&device, 0), "cuDeviceGet");
    try {
      driver(cuCtxCreate(&a, 0, device), "cuCtxCreate A");
      driver(cuCtxCreate(&b, 0, device), "cuCtxCreate B");
    } catch (...) { if (b) cuCtxDestroy(b); if (a) cuCtxDestroy(a); throw; }
  }
  ~CallerContexts() noexcept { if (b) cuCtxDestroy(b); if (a) cuCtxDestroy(a); }
  void preserved(const std::string &what) const {
    check(current_context() == b, what + " current B");
    CUcontext p = nullptr; driver(cuCtxPopCurrent(&p), "cuCtxPopCurrent B");
    check(p == b && current_context() == a, what + " A below B");
    driver(cuCtxPopCurrent(&p), "cuCtxPopCurrent A");
    check(p == a && current_context() == previous, what + " entire caller stack");
    driver(cuCtxPushCurrent(a), "cuCtxPushCurrent A");
    driver(cuCtxPushCurrent(b), "cuCtxPushCurrent B");
  }
  CallerContexts(const CallerContexts &) = delete;
  CallerContexts &operator=(const CallerContexts &) = delete;
};
static uint64_t calls(const DriverCounters &c, DriverCall which) { return c.calls[static_cast<size_t>(which)]; }
static uint64_t delta(const DriverCounters &a, const DriverCounters &b, DriverCall which) {
  return calls(b, which) - calls(a, which);
}
static void no_runtime_work(const ScopedDriverProbe &probe, const std::string &what) {
  auto c = probe.counters();
  for (auto call : {DriverCall::ContextCreate, DriverCall::Compile, DriverCall::ModuleLoad,
                    DriverCall::Allocate, DriverCall::HtoD, DriverCall::Launch})
    check(!calls(c, call), what + " before any CUDA runtime work");
}
static std::vector<float> download(const CudaDeviceBuffer &b) {
  std::vector<float> v(b.numel()); b.download(v); return v;
}
static size_t input_index(const GeneratedKernel &g, const std::shared_ptr<Tensor> &t) {
  for (const auto &b : g.bindings) if (b.input == t) return b.argument_index;
  throw std::runtime_error("missing input binding");
}
static GenerateOptions cuda_options(bool optimize = true, ScheduleMode mode = ScheduleMode::Baseline) {
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = mode;
  return go;
}
static CompileOptions on_gpu(bool reuse) {
  CompileOptions o{Device::cuda(0)};
  o.cuda.reuse_device_buffers = reuse;
  return o;
}

static void descriptors() {
  CallerContexts caller;
  ScopedDriverProbe probe;
  auto zero = Device::cuda(0), far = Device::cuda(INT_MAX);
  CompileOptions selected = Device::cuda(3);
  check(zero.kind() == Device::Kind::CUDA && zero.ordinal() == 0 && far.ordinal() == INT_MAX &&
        !(zero == far) && selected.device == Device::cuda(3), "CUDA descriptors");
  rejects<std::invalid_argument>([] { Device::cuda(-1); }, "negative ordinal", "execution:");
  no_runtime_work(probe, "device descriptors");
  caller.preserved("device descriptors");
}

static void defaults(bool reuse) {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto expected = generate(graph, GenerateOptions{genType::CUDA});
  for (int form = 0; form < 3; ++form) {
    auto k = form == 0 ? Kernel::compile(graph, Device::cuda(0)) :
             form == 1 ? Kernel::compile(graph, Device::cuda()) : Kernel::compile(graph, on_gpu(reuse));
    check(k.device() == Device::cuda(0) && k.backend() == Backend::CUDA, "CUDA expression selection");
    same_generated(k.generated(), expected, "CUDA default generation");
    check(&k.generated() == &k.cuda().generated(), "generated() forwards to the executor");
    check(k.cuda().tuning().state == CudaTuneState::Disabled, "tuning disabled by default");
    check(k.cuda().context().device() == 0, "executor context ordinal");
    equal_bits(k.run(), {3, 4, 5}, "CUDA default run");
  }
  // Baseline stays scalar for a matmul the opt-in Default policy tiles, even with optimize=false.
  auto x = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto y = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto bias = std::make_shared<Tensor>(std::vector<int>{512}, std::vector<float>(512, -0.5f));
  auto big = matmul(x, y) + bias;
  {
    auto k = Kernel::compile(big, on_gpu(reuse));
    for (const auto &launch : k.generated().launches)
      check(launch.schedule.kind == ScheduleKind::Scalar, "Baseline default stays scalar");
  }
  auto o = on_gpu(reuse);
  auto &graph_options = o.graph.emplace();
  graph_options.optimize = false;
  graph_options.schedule = ScheduleMode::Default;
  graph_options.kernel_name = "tiled_forward";
  auto direct = cuda_options(false, ScheduleMode::Default);
  direct.kernel_name = "tiled_forward";
  auto k = Kernel::compile(big, o);
  same_generated(k.generated(), generate(big, direct), "Default schedule with optimize=false");
  check(k.generated().launches.size() == 1 && k.generated().launches[0].schedule.kind == ScheduleKind::CudaMatmul,
        "opt-in tiled fused dispatch");
  auto dot = host_matmul({{1, 512}, std::vector<float>(512, 1.0f)}, {{512, 1}, std::vector<float>(512, 1.0f)});
  equal_bits(k.run(), std::vector<float>(512 * 512, host_binary('+', dot, host_scalar(-0.5f)).values[0]),
             "opt-in tiled values");
}

static void bindings(bool reuse) {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto k = Kernel::compile(graph, on_gpu(reuse));
  auto idx = input_index(k.generated(), a);
  using IA = std::invalid_argument;
  std::vector<float> values{7, 8, 9};
  k.bind_input(idx, std::span<const float>(values)); equal_bits(k.run(), {9, 10, 11}, "borrow");
  values[1] = 20; equal_bits(k.run(), {9, 22, 11}, "fresh upload");
  std::vector<float> out(3);
  k.run_into(out); equal_bits(out, {9, 22, 11}, "run_into");
  rejects<IA>([&] { k.run_into(values); }, "alias", "cuda jit:");
  rejects<IA>([&] { k.run_into(std::span<float>(values.data(), 2)); }, "short output", "cuda jit:");
  rejects<IA>([&] { k.run_into(std::span<float>(static_cast<float *>(nullptr), 3)); }, "null output", "cuda jit:");
  rejects<IA>([&] { k.bind_input(idx, std::span<const float>(values.data(), 2)); }, "short input", "cuda jit:");
  rejects<IA>([&] { k.bind_input(k.generated().bindings.size(), values); }, "invalid input index", "cuda jit:");
  rejects<IA>([&] { k.bind_input(k.generated().bindings.back().argument_index, values); }, "output role", "cuda jit:");
  rejects<IA>([&] { k.bind_input(idx, tensor({1, 3}, {1, 2, 3})); }, "input shape", "cuda jit:");
  rejects<IA>([&] { k.bind_input(idx, std::shared_ptr<const Tensor>{}); }, "null input", "cuda jit:");
  auto replacement = tensor({3}, {4, 5, 6}); std::weak_ptr<Tensor> weak = replacement;
  k.bind_input(idx, replacement); replacement.reset(); check(!weak.expired(), "binding retained");
  equal_bits(k.run(), {6, 7, 8}, "owned binding");
  { auto owner = weak.lock(); owner->strides = {2};
    rejects<IA>([&] { k.run(); }, "mutated owner", "cuda jit:"); owner->strides = {1}; }
  k.reset_inputs(); check(weak.expired(), "binding released");
  equal_bits(k.run(), {3, 4, 5}, "reset");
  auto aliased = Kernel::compile(a + tensor({3}, {4, 5, 6}), on_gpu(reuse));
  for (const auto &b : aliased.generated().bindings)
    if (b.role == BufferRole::Input) aliased.bind_input(b.argument_index, std::span<const float>(values));
  equal_bits(aliased.run(), {14, 40, 18}, "input-input alias");
  equal_bits(Kernel::compile(sum(a), on_gpu(reuse)).run(), {6}, "scalar output");
  auto empty = Kernel::compile(tensor({0}, {}) + tensor(2.0f), on_gpu(reuse));
  check(empty.run().empty(), "empty output"); empty.run_into({});

  using LE = std::logic_error;
  auto moved = std::move(k);
  equal_bits(moved.run(), {3, 4, 5}, "move construction");
  rejects<LE>([&] { k.device(); }, "moved device"); rejects<LE>([&] { k.backend(); }, "moved backend");
  rejects<LE>([&] { k.generated(); }, "moved generated"); rejects<LE>([&] { k.cuda(); }, "moved cuda()");
  rejects<LE>([&] { k.bind_input(idx, values); }, "moved bind"); rejects<LE>([&] { k.reset_inputs(); }, "moved reset");
  rejects<LE>([&] { k.run(); }, "moved run"); rejects<LE>([&] { k.run_into(out); }, "moved run_into");
  auto &self = moved; moved = std::move(self);
  equal_bits(moved.run(), {3, 4, 5}, "self-move");
  auto other = Kernel::compile(graph, on_gpu(reuse));
  other = std::move(moved); equal_bits(other.run(), {3, 4, 5}, "move assignment");
  std::weak_ptr<Tensor> lifetime;
  { auto input = tensor({1}, {8}); lifetime = input;
    auto retained = Kernel::compile(input + tensor(1.0f), on_gpu(reuse));
    input.reset(); check(!lifetime.expired(), "original retained");
    equal_bits(retained.run(), {9}, "lifetime"); }
  check(lifetime.expired(), "original released");
}

static void artifacts(bool reuse) {
  auto a = tensor({3}, {1, 2, 3});
  auto g = generate(a + tensor(2.0f), {genType::CUDA});
  CompileOptions asserted; asserted.backend = Backend::CUDA;
  asserted.cuda.reuse_device_buffers = reuse;
  for (int form = 0; form < 4; ++form) {
    auto k = form == 0 ? Kernel::compile(g) : form == 1 ? Kernel::compile(g, {}) :
             form == 2 ? Kernel::compile(g, on_gpu(reuse)) : Kernel::compile(g, asserted);
    check(k.device() == Device::cuda(0) && k.backend() == Backend::CUDA, "artifact infers CUDA/0");
    same_generated(k.generated(), g, "artifact preserved");
    equal_bits(k.run(), {3, 4, 5}, "artifact run");
  }
  auto m = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
  auto n = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 2.0f));
  auto tiled = force_test_tiles(generate(matmul(m, n) + tensor(0.5f), cuda_options(true, ScheduleMode::Default)));
  check(tiled.launches.size() == 1 && tiled.launches[0].schedule.kind == ScheduleKind::CudaMatmul, "forced tile fixture");
  { auto k = Kernel::compile(tiled, on_gpu(reuse));
    same_generated(k.generated(), tiled, "forced tile preserved");
    equal_bits(k.run(), std::vector<float>(17 * 17, 34.5f), "forced tile values"); }
  auto planless = force_test_tiles(generate(matmul(m, m) + tensor(0.5f), {genType::CUDA}));
  planless.plan = {};
  equal_bits(Kernel::compile(planless, on_gpu(reuse)).run(), std::vector<float>(17 * 17, 17.5f),
             "planless tiled metadata");
  size_t reductions = 0;
  for (const auto &c : strict_schedule_cases()) if (c.numeric.name == "strict_sum_specials_suffix") {
    auto inputs = host_inputs(c.numeric);
    auto generated = generate(c.numeric.build(inputs), {genType::CUDA});
    auto baseline = generated.source;
    check(force_test_schedule(generated, cuda_reduction_schedule(32)) == 1 && generated.source != baseline,
          "forced reduction fixture");
    auto k = Kernel::compile(generated, on_gpu(reuse));
    same_generated(k.generated(), generated, "forced reduction preserved");
    check(k.generated().launches[0].shared_bytes == 4224 && k.generated().launches[0].block_x == 256,
          "forced reduction launch");
    exercise_inputs(k, c.numeric, inputs, equal_bits, check);
    ++reductions;
  }
  check(reductions == 1, "forced reduction case found");
  // A changed valid source must run as supplied, with or without opt-in tuning.
  auto altered = g;
  auto at = altered.source.find("__fadd_rn");
  check(at != std::string::npos, "altered source anchor");
  altered.source.replace(at, std::string("__fadd_rn").size(), "__fsub_rn");
  for (bool tune : {false, true}) {
    auto o = on_gpu(reuse); o.cuda.tune.enabled = tune;
    auto k = Kernel::compile(altered, o);
    check(k.generated().source == altered.source, "altered source preserved");
    check(k.cuda().tuning().state == (tune ? CudaTuneState::Skipped : CudaTuneState::Disabled),
          "altered source tuning state");
    equal_bits(k.run(), {-1, 0, 1}, "altered source result");
    check(k.generated().source == altered.source, "altered source still selected after run");
  }
  auto bad = g; bad.source = "invalid CUDA source !!!";
  auto message = rejects<std::runtime_error>([&] { Kernel::compile(bad, on_gpu(reuse)); }, "malformed CUDA source", "cuda jit:");
  check(message.find("nvrtcCompileProgram") != std::string::npos, "NVRTC diagnostic forwarded");
  auto metadata = g; metadata.launches[0].grid_x++;
  rejects<std::invalid_argument>([&] { Kernel::compile(metadata, on_gpu(reuse)); }, "launch metadata", "cuda jit:");
}

static void invalid() {
  auto context = CudaContext::create(0);
  auto moved_from = CudaContext::create(0);
  auto taken = std::move(moved_from);
  int count = 0;
  driver(cuDeviceGetCount(&count), "cuDeviceGetCount");
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto g = generate(graph, {genType::CUDA});
  auto c_kernel = generate(graph);
  CallerContexts caller;
  ScopedDriverProbe probe;
  auto config = [&](auto f, const std::string &what) {
    rejects<std::invalid_argument>(f, what, "execution:");
    no_runtime_work(probe, what); caller.preserved(what);
  };
  for (int ordinal : {1, 7, INT_MAX}) {
    CompileOptions o{Device::cuda(ordinal)}; o.cuda.context = context;
    config([&] { Kernel::compile(graph, o); }, "context mismatch expression " + std::to_string(ordinal));
    config([&] { Kernel::compile(g, o); }, "context mismatch artifact " + std::to_string(ordinal));
  }
  CompileOptions moved; moved.device = Device::cuda(0); moved.cuda.context = moved_from;
  rejects<std::logic_error>([&] { Kernel::compile(graph, moved); }, "moved context expression", "cuda device:");
  moved.device.reset();
  rejects<std::logic_error>([&] { Kernel::compile(g, moved); }, "moved context artifact", "cuda device:");
  no_runtime_work(probe, "moved contexts"); caller.preserved("moved contexts");
  for (auto device : {std::optional<Device>{}, std::optional<Device>{Device::cpu()}}) {
    CompileOptions o; o.device = device; o.cuda.context = context;
    config([&] { Kernel::compile(graph, o); }, "CPU expression with context");
    config([&] { Kernel::compile(c_kernel, o); }, "CPU artifact with context");
  }
  CompileOptions cpu_context{Device::cpu()}; cpu_context.cuda.context = moved_from;
  config([&] { Kernel::compile(graph, cpu_context); }, "CPU with moved context");
  using Mutation = std::function<void(CompileOptions &)>;
  const std::pair<const char *, Mutation> natives[] = {
    {"compiler", [](auto &o) { o.native.compiler = "gcc"; }},
    {"work_root", [](auto &o) { o.native.work_root = "work"; }},
    {"compile_timeout", [](auto &o) { o.native.compile_timeout = 1000ms; }},
    {"keep_artifacts", [](auto &o) { o.native.keep_artifacts = true; }},
  };
  for (const auto &[field, mutate] : natives) {
    CompileOptions o{Device::cuda(0)}; o.cuda.context = context; mutate(o);
    config([&] { Kernel::compile(graph, o); }, std::string("CUDA with native.") + field);
    config([&] { Kernel::compile(g, o); }, std::string("CUDA artifact with native.") + field);
  }
  for (auto budget : {-1ms, 5001ms}) for (bool enabled : {false, true}) {
    CompileOptions o{Device::cuda(0)}; o.cuda.tune.enabled = enabled; o.cuda.tune.budget = budget;
    rejects<std::invalid_argument>([&] { Kernel::compile(g, o); }, "tuning budget validation", "cuda jit:");
    no_runtime_work(probe, "tuning budget validation"); caller.preserved("tuning budget validation");
  }
  // A missing ordinal is the executor's error, never permission to fall back to device 0.
  rejects<std::invalid_argument>([&] { Kernel::compile(graph, Device::cuda(count)); }, "unavailable ordinal", "cuda jit:");
  rejects<std::invalid_argument>([&] { Kernel::compile(g, Device::cuda(count)); }, "unavailable artifact ordinal", "cuda jit:");
  no_runtime_work(probe, "unavailable ordinal"); caller.preserved("unavailable ordinal");
}

static void contexts(bool reuse) {
  auto a = tensor({3}, {1, 2, 3});
  auto graph = a + tensor(2.0f);
  auto g = generate(graph, {genType::CUDA});
  check(current_context() == nullptr, "context test starts without a current context");
  {
    CallerContexts caller;
    {
      auto k = Kernel::compile(graph, on_gpu(reuse));
      caller.preserved("expression compile");
      equal_bits(k.run(), {3, 4, 5}, "context run"); caller.preserved("run");
      std::vector<float> out(3); k.run_into(out); caller.preserved("run_into");
      rejects<std::invalid_argument>([&] { k.run_into({}); }, "context short output");
      caller.preserved("run validation failure");
      std::vector<float> values{4, 5, 6};
      k.bind_input(input_index(k.generated(), a), std::span<const float>(values));
      equal_bits(k.run(), {6, 7, 8}, "context bound run"); k.reset_inputs(); caller.preserved("bind/reset");
      auto moved = std::move(k); caller.preserved("move construction");
      auto other = Kernel::compile(g, on_gpu(reuse)); caller.preserved("artifact compile");
      other = std::move(moved); caller.preserved("move assignment destroys destination");
      equal_bits(other.run(), {3, 4, 5}, "moved run"); caller.preserved("moved run");
      auto bad = g; bad.source = "invalid CUDA source !!!";
      rejects<std::runtime_error>([&] { Kernel::compile(bad, on_gpu(reuse)); }, "context NVRTC failure");
      caller.preserved("NVRTC failure");
    }
    caller.preserved("destruction");
  }
  check(current_context() == nullptr, "context test leaves no current context");
}

// Resident chaining and every advanced control go through the const executor view.
static void resident() {
  CallerContexts caller;
  auto context = CudaContext::create(0);
  auto x = tensor({3}, {0, 0, 0}), y = tensor({3}, {0, 0, 0});
  CompileOptions o{Device::cuda(0)}; o.cuda.context = context;
  const auto producer = Kernel::compile(x * tensor(2.0f), o);
  const auto consumer = Kernel::compile(y + tensor(1.0f), o);
  caller.preserved("shared context compile");
  auto in = context.allocate({3}), mid = context.allocate({3}), out = context.allocate({3});
  in.upload(std::vector<float>{1, 2, 3});
  const CudaDeviceInput first[] = {{input_index(producer.generated(), x), &in}};
  const CudaDeviceInput second[] = {{input_index(consumer.generated(), y), &mid}};
  {
    ScopedDriverProbe probe;
    producer.cuda().run_device(first, mid);
    consumer.cuda().run_device(second, out);
    auto c = probe.counters();
    check(calls(c, DriverCall::Launch) == 2 && !calls(c, DriverCall::HtoD) && !calls(c, DriverCall::DtoH),
          "resident chain launches without host copies");
  }
  equal_bits(download(out), {3, 5, 7}, "resident chain values");
  caller.preserved("resident chain");
  const auto &timing = producer.cuda().timings();
  check(std::isfinite(timing.nvrtc_ms) && timing.nvrtc_ms > 0 && std::isfinite(timing.execution_ms) &&
        timing.execution_ms >= 0, "timings through cuda()");
  check(producer.cuda().context().device() == 0, "context through cuda()");
  auto copied = producer.cuda().context().allocate({3});
  producer.cuda().run_device(first, copied);
  equal_bits(download(copied), {2, 4, 6}, "kernel context accepts shared buffers");
  // Without the shared context the executor owns another one and rejects these buffers.
  auto isolated = Kernel::compile(x * tensor(2.0f), Device::cuda(0));
  rejects<std::invalid_argument>([&] { isolated.cuda().run_device(first, mid); }, "foreign context buffers");
  caller.preserved("foreign rejection");

  std::optional<Kernel> survivor;
  { auto local = CudaContext::create(0);
    CompileOptions l{Device::cuda(0)}; l.cuda.context = local;
    survivor.emplace(Kernel::compile(x * tensor(2.0f), l)); }
  auto owned_in = survivor->cuda().context().allocate({3}); owned_in.upload(std::vector<float>{4, 5, 6});
  auto owned_out = survivor->cuda().context().allocate({3});
  const CudaDeviceInput owned[] = {{input_index(survivor->generated(), x), &owned_in}};
  survivor->cuda().run_device(owned, owned_out);
  equal_bits(download(owned_out), {8, 10, 12}, "kernel retains its context");
  survivor.reset();
  caller.preserved("context lifetime");

  auto x2 = std::make_shared<Tensor>(std::vector<int>{4, 37}, std::vector<float>(148, 1.0f));
  auto v = sum(x2, {1}, true);
  for (int i = 0; i < 3; ++i) v = sum(v, {1}, true);
  auto chain = generate(v, cuda_options(false));
  for (bool sharing : {false, true}) {
    CompileOptions s{Device::cuda(0)}; s.cuda.reuse_scratch = sharing;
    CudaJitOptions legacy; legacy.reuse_scratch = sharing;
    auto k = Kernel::compile(chain, s);
    auto reference = CudaJitKernel::compile(chain, legacy);
    const auto &mine = k.cuda().scratch_info(), &theirs = reference.scratch_info();
    check(mine.verified_access == sharing && mine.logical_bytes == theirs.logical_bytes &&
          mine.physical_bytes == theirs.physical_bytes && mine.allocations == theirs.allocations &&
          mine.verified_access == theirs.verified_access, "reuse_scratch forwarded");
    check(sharing ? mine.physical_bytes < mine.logical_bytes : mine.physical_bytes == mine.logical_bytes,
          "scratch sharing changes storage");
    equal_bits(k.run(), std::vector<float>(4, 37.0f), "scratch chain values");
  }
  for (bool retain : {false, true}) {
    auto g = generate(x + tensor(2.0f), {genType::CUDA});
    CudaJitOptions legacy; legacy.reuse_device_buffers = retain;
    auto k = Kernel::compile(g, on_gpu(retain));
    auto reference = CudaJitKernel::compile(g, legacy);
    k.run(); reference.run();
    ScopedDriverProbe probe;
    auto before = probe.counters(); k.run(); auto middle = probe.counters(); reference.run();
    auto after = probe.counters();
    auto mine = delta(before, middle, DriverCall::Allocate), theirs = delta(middle, after, DriverCall::Allocate);
    check(mine == theirs && (retain ? mine == 0 : mine > 0), "reuse_device_buffers forwarded");
  }
  caller.preserved("advanced controls");
}

static void tuning() {
  HostRandom rng(20261020);
  auto lhs = host_random(rng, {3, 17}), rhs = host_random(rng, {17, 5});
  auto l = std::make_shared<Tensor>(lhs.shape, lhs.values), r = std::make_shared<Tensor>(rhs.shape, rhs.values);
  auto graph = matmul(l, r) + tensor(0.375f);
  auto expected = host_binary('+', host_matmul(lhs, rhs), host_scalar(0.375f)).values;
  auto artifact = generate(graph, cuda_options(false, ScheduleMode::Default));
  {
    auto off = Kernel::compile(artifact, Device::cuda(0));
    check(off.cuda().tuning().state == CudaTuneState::Disabled, "tuning off");
    equal_bits(off.run(), expected, "tuning off values");
    check(off.generated().source == artifact.source, "tuning off keeps the artifact");
  }
  CompileOptions o{Device::cuda(0)};
  auto &g = o.graph.emplace(); g.optimize = false; g.schedule = ScheduleMode::Default;
  o.cuda.tune.enabled = true; o.cuda.tune.budget = 5000ms;
  auto k = Kernel::compile(graph, o);
  check(k.cuda().tuning().state == CudaTuneState::Pending, "eligible tuning pending: " + k.cuda().tuning().reason);
  equal_bits(k.run(), expected, "tuned first run");
  check(k.cuda().tuning().state == CudaTuneState::Measured, "tuning measured: " + k.cuda().tuning().reason);
  check(&k.generated() == &k.cuda().generated(), "selected metadata refreshed through generated()");
  equal_bits(k.run(), expected, "tuned repeat");
  CompileOptions hit_options{Device::cuda(0)}; hit_options.cuda.tune = o.cuda.tune;
  auto hit = Kernel::compile(artifact, hit_options);
  check(hit.cuda().tuning().state == CudaTuneState::CacheHit, "cache hit through the wrapper: " + hit.cuda().tuning().reason);
  check(&hit.generated() == &hit.cuda().generated() && hit.generated().launches.size() == k.generated().launches.size(),
        "cache hit selected metadata");
  equal_bits(hit.run(), expected, "cache hit values");
}

int main(int argc, char **argv) {
  try {
    bool required = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else throw std::runtime_error("unknown argument: " + std::string(argv[i]));
    }
    auto available = CudaJitKernel::availability();
    if (!available.available) { std::cout << available.reason << '\n'; return required ? 1 : 77; }
    descriptors();
    invalid();
    for (bool reuse : {false, true}) {
      contexts(reuse);
      defaults(reuse);
      bindings(reuse);
      artifacts(reuse);
    }
    resident();
    tuning();
    std::cout << "Execution CUDA: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Execution CUDA failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
