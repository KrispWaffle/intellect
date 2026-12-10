#include "intellect.hpp"
#ifndef EXECUTION_HPP
#error "intellect.hpp must provide the execution API"
#endif
#include "backends/cuda/runtime_test.hpp"
#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include "support/schedule_cases.hpp"
#include "support/cuda_contexts.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <typeinfo>

using namespace cuda_detail::test;
using namespace std::chrono_literals;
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
          x.shared_bytes == y.shared_bytes && x.schedule == y.schedule &&
          x.read_buffers == y.read_buffers && x.destination_buffer == y.destination_buffer,
          what + " launch " + std::to_string(i));
  }
}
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
  rejects_exactly<std::invalid_argument>([] { Device::cuda(-1); }, "negative ordinal", "execution:");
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
    check(k.cuda().context().device() == 0, "executor context ordinal");
    equal_bits(k.run(), {3, 4, 5}, "CUDA default run");
  }
  auto x = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto y = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto bias = std::make_shared<Tensor>(std::vector<int>{512}, std::vector<float>(512, -0.5f));
  auto big = matmul(x, y) + bias;
  {
    auto scalar = on_gpu(reuse);
    scalar.graph.emplace().schedule = ScheduleMode::Baseline;
    auto k = Kernel::compile(big, scalar);
    for (const auto &launch : k.generated().launches)
      check(launch.schedule == StageSchedule{}, "Baseline stays scalar");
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
  check(k.generated().launches.size() == 1 && block_local(k.generated().launches[0].schedule) &&
            k.generated().launches[0].block_x == 256 && k.generated().launches[0].grid_x == 64 &&
            k.generated().launches[0].shared_bytes == 2 * 1024 * sizeof(float),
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
  rejects_exactly<IA>([&] { k.run_into(values); }, "alias", "cuda jit:");
  rejects_exactly<IA>([&] { k.run_into(std::span<float>(values.data(), 2)); }, "short output", "cuda jit:");
  rejects_exactly<IA>([&] { k.run_into(std::span<float>(static_cast<float *>(nullptr), 3)); }, "null output", "cuda jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, std::span<const float>(values.data(), 2)); }, "short input", "cuda jit:");
  rejects_exactly<IA>([&] { k.bind_input(k.generated().bindings.size(), values); }, "invalid input index", "cuda jit:");
  rejects_exactly<IA>([&] { k.bind_input(k.generated().bindings.back().argument_index, values); }, "output role", "cuda jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, tensor({1, 3}, {1, 2, 3})); }, "input shape", "cuda jit:");
  rejects_exactly<IA>([&] { k.bind_input(idx, std::shared_ptr<const Tensor>{}); }, "null input", "cuda jit:");
  auto replacement = tensor({3}, {4, 5, 6}); std::weak_ptr<Tensor> weak = replacement;
  k.bind_input(idx, replacement); replacement.reset(); check(!weak.expired(), "binding retained");
  equal_bits(k.run(), {6, 7, 8}, "owned binding");
  { auto owner = weak.lock(); owner->shape = {1, 3};
    rejects_exactly<IA>([&] { k.run(); }, "mutated owner", "cuda jit:"); owner->shape = {3}; }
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
  rejects_exactly<LE>([&] { k.device(); }, "moved device"); rejects_exactly<LE>([&] { k.backend(); }, "moved backend");
  rejects_exactly<LE>([&] { k.generated(); }, "moved generated"); rejects_exactly<LE>([&] { k.cuda(); }, "moved cuda()");
  rejects_exactly<LE>([&] { k.bind_input(idx, values); }, "moved bind"); rejects_exactly<LE>([&] { k.reset_inputs(); }, "moved reset");
  rejects_exactly<LE>([&] { k.run(); }, "moved run"); rejects_exactly<LE>([&] { k.run_into(out); }, "moved run_into");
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
  check(tiled.launches.size() == 1 && tiled_schedule(tiled.launches[0].schedule), "forced tile fixture");
  { auto k = Kernel::compile(tiled, on_gpu(reuse));
    same_generated(k.generated(), tiled, "forced tile preserved");
    equal_bits(k.run(), std::vector<float>(17 * 17, 34.5f), "forced tile values"); }
  auto planless = force_test_tiles(generate(matmul(m, m) + tensor(0.5f), {genType::CUDA}));
  planless.plan = {};
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(planless, on_gpu(reuse)); }, "planless tiled metadata", "cuda jit:");
  size_t reductions = 0;
  for (const auto &c : strict_schedule_cases()) if (c.numeric.name == "strict_sum_specials_suffix") {
    auto inputs = host_inputs(c.numeric);
    auto generated = generate(c.numeric.build(inputs), {genType::CUDA});
    auto baseline = generated.source;
    check(force_test_schedule(generated, cuda_reduction_tile()) == 1 && generated.source != baseline,
          "forced reduction fixture");
    auto k = Kernel::compile(generated, on_gpu(reuse));
    same_generated(k.generated(), generated, "forced reduction preserved");
    check(k.generated().launches[0].shared_bytes == 8192 && k.generated().launches[0].block_x == 64,
          "forced reduction launch");
    exercise_inputs(k, c.numeric, inputs, equal_bits, check);
    ++reductions;
  }
  check(reductions == 1, "forced reduction case found");
  auto altered = g;
  auto at = altered.source.find("__fadd_rn");
  check(at != std::string::npos, "altered source anchor");
  altered.source.replace(at, std::string("__fadd_rn").size(), "__fsub_rn");
  {
    auto k = Kernel::compile(altered, on_gpu(reuse));
    check(k.generated().source == altered.source, "altered source preserved");
    equal_bits(k.run(), {-1, 0, 1}, "altered source result");
  }
  auto bad = g; bad.source = "invalid CUDA source !!!";
  auto message = rejects_exactly<std::runtime_error>([&] { Kernel::compile(bad, on_gpu(reuse)); }, "malformed CUDA source", "cuda jit:");
  check(message.find("nvrtcCompileProgram") != std::string::npos, "NVRTC diagnostic forwarded");
  auto metadata = g; metadata.launches[0].grid_x++;
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(metadata, on_gpu(reuse)); }, "launch metadata", "cuda jit:");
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
    rejects_exactly<std::invalid_argument>(f, what, "execution:");
    no_runtime_work(probe, what); caller.preserved(what);
  };
  for (int ordinal : {1, 7, INT_MAX}) {
    CompileOptions o{Device::cuda(ordinal)}; o.cuda.context = context;
    config([&] { Kernel::compile(graph, o); }, "context mismatch expression " + std::to_string(ordinal));
    config([&] { Kernel::compile(g, o); }, "context mismatch artifact " + std::to_string(ordinal));
  }
  CompileOptions moved; moved.device = Device::cuda(0); moved.cuda.context = moved_from;
  rejects_exactly<std::logic_error>([&] { Kernel::compile(graph, moved); }, "moved context expression", "cuda device:");
  moved.device.reset();
  rejects_exactly<std::logic_error>([&] { Kernel::compile(g, moved); }, "moved context artifact", "cuda device:");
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
    {"compile_memory_limit", [](auto &o) { o.native.compile_memory_limit /= 2; }},
    {"keep_artifacts", [](auto &o) { o.native.keep_artifacts = true; }},
    {"shared_library", [](auto &o) { o.native.shared_library = true; }},
  };
  for (const auto &[field, mutate] : natives) {
    CompileOptions o{Device::cuda(0)}; o.cuda.context = context; mutate(o);
    config([&] { Kernel::compile(graph, o); }, std::string("CUDA with native.") + field);
    config([&] { Kernel::compile(g, o); }, std::string("CUDA artifact with native.") + field);
  }
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(graph, Device::cuda(count)); }, "unavailable ordinal", "cuda jit:");
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(g, Device::cuda(count)); }, "unavailable artifact ordinal", "cuda jit:");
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
      rejects_exactly<std::invalid_argument>([&] { k.run_into({}); }, "context short output");
      caller.preserved("run validation failure");
      std::vector<float> values{4, 5, 6};
      k.bind_input(input_index(k.generated(), a), std::span<const float>(values));
      equal_bits(k.run(), {6, 7, 8}, "context bound run"); k.reset_inputs(); caller.preserved("bind/reset");
      auto moved = std::move(k); caller.preserved("move construction");
      auto other = Kernel::compile(g, on_gpu(reuse)); caller.preserved("artifact compile");
      other = std::move(moved); caller.preserved("move assignment destroys destination");
      equal_bits(other.run(), {3, 4, 5}, "moved run"); caller.preserved("moved run");
      auto bad = g; bad.source = "invalid CUDA source !!!";
      rejects_exactly<std::runtime_error>([&] { Kernel::compile(bad, on_gpu(reuse)); }, "context NVRTC failure");
      caller.preserved("NVRTC failure");
    }
    caller.preserved("destruction");
  }
  check(current_context() == nullptr, "context test leaves no current context");
}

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
  auto isolated = Kernel::compile(x * tensor(2.0f), Device::cuda(0));
  rejects_exactly<std::invalid_argument>([&] { isolated.cuda().run_device(first, mid); }, "foreign context buffers");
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

static std::shared_ptr<Tensor> ramp(std::vector<int> shape, float scale) {
  std::vector<float> v(static_cast<size_t>(checked_numel(shape)));
  for (size_t i = 0; i < v.size(); ++i) v[i] = scale * static_cast<float>(static_cast<int>(i % 7) - 3);
  return std::make_shared<Tensor>(std::move(shape), std::move(v));
}

static void graphs() {
  CallerContexts caller;
  auto x = ramp({4, 8}, 0.25f);
  auto expr = nn::log_softmax(x * tensor(0.5f));
  auto auto_graphed = Kernel::compile(expr, Device::cuda(0));
  check(auto_graphed.generated().launches.size() > 1, "graph test program has several launches");
  auto expected = auto_graphed.run();
  check(auto_graphed.cuda().graphs().captures == 1 && auto_graphed.cuda().graphs().replays == 1,
        "multi-stage kernels enable graphs by default");
  auto direct_opts = on_gpu(true); direct_opts.cuda.graphs = false;
  auto direct = Kernel::compile(expr, direct_opts);
  equal_bits(direct.run(), expected, "explicit graphs=false matches default graph result");
  check(!direct.cuda().graphs().captures && !direct.cuda().graphs().replays, "explicit graphs=false disables graphs");
  for (bool reuse : {true, false}) {
    auto o = on_gpu(reuse); o.cuda.graphs = true;
    auto k = Kernel::compile(expr, o);
    check(!k.cuda().graphs().captures, "compile does not capture");
    ScopedDriverProbe probe;
    for (int i = 0; i < 4; ++i) equal_bits(k.run(), expected, "graph replay " + std::to_string(i));
    auto c = probe.counters();
    const auto &g = k.cuda().graphs();
    check(!calls(c, DriverCall::Launch), "graph runs never launch kernels directly");
    check(calls(c, DriverCall::GraphLaunch) == 4 && g.replays == 4, "one graph launch per run");
    check(calls(c, DriverCall::GraphCapture) == g.captures && g.captures >= 1 && g.updates < g.captures,
          "captures counted");
    if (reuse) check(g.captures == 1 && !g.updates, "retained buffers capture once");
    auto idx = input_index(k.generated(), x);
    auto y = ramp({4, 8}, -0.5f);
    k.bind_input(idx, y);
    auto rebound = Kernel::compile(nn::log_softmax(y * tensor(0.5f)), Device::cuda(0)).run();
    equal_bits(k.run(), rebound, "graph replay of rebound input");
    if (reuse) check(k.cuda().graphs().captures == 1, "rebinding host inputs keeps the graph");
    caller.preserved("graph replay");
  }

  auto context = CudaContext::create(0);
  CompileOptions o{Device::cuda(0)}; o.cuda.context = context; o.cuda.graphs = true;
  auto k = Kernel::compile(expr, o);
  auto in = context.allocate({4, 8}), first = context.allocate({4, 8}), second = context.allocate({4, 8});
  in.upload(x->values());
  const CudaDeviceInput inputs[] = {{input_index(k.generated(), x), &in}};
  k.cuda().run_device(inputs, first);
  k.cuda().run_device(inputs, first);
  check(k.cuda().graphs().captures == 1 && k.cuda().graphs().replays == 2, "resident replay");
  k.cuda().run_device(inputs, second);
  check(k.cuda().graphs().captures == 2 && k.cuda().graphs().updates == 1, "moved output updates the graph");
  equal_bits(download(first), expected, "resident graph first output");
  equal_bits(download(second), expected, "resident graph second output");
  k.cuda().run_device(inputs, first);
  check(k.cuda().graphs().captures == 3 && k.cuda().graphs().updates == 2, "moving back updates again");
  caller.preserved("resident graphs");

  auto failing = Kernel::compile(expr, [] { auto f = on_gpu(true); f.cuda.graphs = true; return f; }());
  {
    ScopedDriverProbe probe; probe.fail_on(FaultPoint::Launch);
    rejects<std::runtime_error>([&] { failing.run(); }, "capture launch failure");
    check(probe.counters().injected_failures == 1 && !failing.cuda().graphs().captures &&
          !calls(probe.counters(), DriverCall::GraphLaunch), "failed capture leaves no graph");
    caller.preserved("failed capture");
    equal_bits(failing.run(), expected, "run after a failed capture");
    check(failing.cuda().graphs().captures == 1 && failing.cuda().graphs().replays == 1, "recapture after failure");
    probe.fail_on(FaultPoint::Launch);
    rejects<std::runtime_error>([&] { failing.run(); }, "graph launch failure");
    equal_bits(failing.run(), expected, "replay after a failed graph launch");
    check(failing.cuda().graphs().captures == 1, "a failed launch keeps the graph");
  }

  auto l = ramp({5, 19}, 0.125f), r = ramp({19, 7}, -0.25f);
  auto mm = matmul(l, r) + tensor(0.375f);
  CompileOptions t{Device::cuda(0)};
  auto &tg = t.graph.emplace(); tg.optimize = false; tg.schedule = ScheduleMode::Default;
  auto plain = Kernel::compile(mm, t).run();
  t.cuda.graphs = true;
  auto scheduled = Kernel::compile(mm, t);
  equal_bits(scheduled.run(), plain, "scheduled graph first run");
  equal_bits(scheduled.run(), plain, "scheduled graph replay");
  check(scheduled.cuda().graphs().captures == 1 && scheduled.cuda().graphs().replays == 2,
        "a scheduled matmul replays its graph");
}

static void stage_timing() {
  CallerContexts caller;
  auto x = ramp({4, 8}, 0.25f);
  auto expr = nn::log_softmax(x * tensor(0.5f));
  auto direct = Kernel::compile(expr, Device::cuda(0));
  auto expected = direct.run();
  check(direct.cuda().timings().stage_ms.empty(), "stage timing is opt-in");
  auto o = on_gpu(true); o.cuda.stage_timing = true;
  auto k = Kernel::compile(expr, o);
  for (int i = 0; i < 2; ++i) {
    equal_bits(k.run(), expected, "stage-timed run " + std::to_string(i));
    const auto &t = k.cuda().timings();
    check(t.stage_ms.size() == k.generated().launches.size(), "one time per launch");
    double total = 0;
    for (double ms : t.stage_ms) { check(ms >= 0, "stage time is nonnegative"); total += ms; }
    check(std::abs(total - t.execution_ms) <= 1e-3 + 1e-3 * t.execution_ms, "stage times sum to execution");
  }
  auto context = CudaContext::create(0);
  o = CompileOptions{Device::cuda(0)}; o.cuda.context = context; o.cuda.stage_timing = true;
  auto resident = Kernel::compile(expr, o);
  auto in = context.allocate({4, 8}), out = context.allocate({4, 8});
  in.upload(x->values());
  const CudaDeviceInput inputs[] = {{input_index(resident.generated(), x), &in}};
  resident.cuda().run_device(inputs, out);
  equal_bits(download(out), expected, "stage-timed resident run");
  check(resident.cuda().timings().stage_ms.size() == resident.generated().launches.size(),
        "resident runs time each launch");
  o.cuda.graphs = true;
  rejects_exactly<std::invalid_argument>([&] { Kernel::compile(expr, o); }, "stage timing with graphs",
                                         "cuda jit:");
  caller.preserved("stage timing");
}

static void function_graphs() {
  CallerContexts caller;
  auto w = ramp({8}, 0.5f);
  FunctionOptions fo; fo.compile = Device::cuda(0); fo.compile.cuda.graphs = true;
  auto f = jit([&](const TensorList &in) -> TensorList {
    return {nn::log_softmax(in.at(0) * w), sum(in.at(0))};
  }, fo);
  auto host = [](const std::shared_ptr<Tensor> &t) {
    auto v = t->values(); return std::vector<float>(v.begin(), v.end());
  };
  for (int call = 0; call < 3; ++call) {
    auto x = ramp({4, 8}, 0.25f * static_cast<float>(call + 1));
    auto out = f({x});
    equal_bits(host(out[0]), Kernel::compile(nn::log_softmax(x * w), Device::cuda(0)).run(),
               "jit log_softmax " + std::to_string(call));
    equal_bits(host(out[1]), Kernel::compile(sum(x), Device::cuda(0)).run(), "jit sum " + std::to_string(call));
  }
  check(f.traces() == 1, "GPU function traced once");
  const auto *graphs = f.cuda_graphs({{4, 8}});
  check(graphs && graphs->captures == 1 && graphs->replays == 3 && graphs->updates == 0,
        "one program capture replays on every call");
  f({ramp({2, 8}, 1.0f)});
  check(f.traces() == 2 && f.specializations() == 2, "new shape specializes on the GPU");
  check(f.cuda_graphs({{4, 8}})->replays == 3 && f.cuda_graphs({{2, 8}})->replays == 1,
        "each specialization owns its graph");
  caller.preserved("function graphs");

  auto wr = nn::kaiming_uniform({4, 16});
  FunctionOptions options{Device::cuda(0)};
  options.compile.cuda.graphs = true;
  auto forward = jit([&](const TensorList &in) -> TensorList {
    return {nn::log_softmax(matmul(in.at(0), transpose(wr)))};
  }, options);
  auto probs = forward({nn::rand({8, 16})});
  probs = forward({nn::rand({8, 16})});
  forward({nn::rand({32, 16})});
  check(probs[0]->shape == std::vector<int>{8, 4} && forward.traces() == 2, "README function example");
  check(forward.cuda_graphs({{8, 16}})->replays == 2, "README example replays");
}

static std::vector<float> values_of(const std::shared_ptr<Tensor> &t) {
  auto v = t->values(); return std::vector<float>(v.begin(), v.end());
}

static void function_program() {
  CallerContexts caller;
  auto w = ramp({16, 64}, 0.125f);
  auto f = jit([&](const TensorList &in) -> TensorList {
    auto y = matmul(in.at(0), w);
    return {y, sum(y), y, in.at(1), sum(in.at(1), {1}), in.at(2) * in.at(2)};
  }, Device::cuda(0));
  const std::vector<std::vector<int>> shapes{{1024, 16}, {1024, 128}, {0, 3}};
  TensorList outputs;
  for (const auto &shape : std::vector<std::vector<int>>{{1024, 64}, {}, {1024, 64}, {1024, 128}, {1024}, {0, 3}})
    outputs.push_back(zeros(shape));
  for (int call = 0; call < 3; ++call) {
    const std::string name = " call " + std::to_string(call);
    auto x = ramp(shapes[0], 0.25f * static_cast<float>(call + 1));
    auto z = ramp(shapes[1], 0.5f + static_cast<float>(call));
    auto e = zeros(shapes[2]);
    w->values()[0] = static_cast<float>(call) - 1.5f;
    for (const auto &out : outputs)
      for (float &v : out->values()) v = std::nanf("");
    const auto uses = x.use_count();
    ScopedDriverProbe probe;
    f.call_into({x, z, e}, outputs);
    const auto c = probe.counters();
    check(calls(c, DriverCall::HtoD) == 3 && c.htod_bytes == (16384 + 1024 + 131072) * sizeof(float),
          "one upload per nonempty input and captured tensor" + name);
    check(calls(c, DriverCall::DtoH) == 5, "one download per nonempty output" + name);
    check(x.use_count() == uses, "plan does not retain the caller input" + name);
    const auto y = Kernel::compile(matmul(x, w), Device::cuda(0)).run();
    equal_bits(values_of(outputs[0]), y, "matmul output" + name);
    equal_bits(values_of(outputs[1]), Kernel::compile(sum(matmul(x, w)), Device::cuda(0)).run(),
               "sum of shared matmul" + name);
    equal_bits(values_of(outputs[2]), y, "repeated root" + name);
    equal_bits(values_of(outputs[3]), values_of(z), "input passthrough" + name);
    equal_bits(values_of(outputs[4]), Kernel::compile(sum(z, {1}), Device::cuda(0)).run(),
               "row sum" + name);
  }
  check(f.traces() == 1, "CUDA function traced once");
  const auto *timings = f.cuda_timings(shapes);
  check(timings && timings->upload_ms > 0 && timings->execution_ms == 0,
        "untimed program records upload timing without event execution timing");

  auto g = jit([&](const TensorList &in) -> TensorList { return {in.at(0) + w}; }, Device::cuda(0));
  auto x = ramp({16, 64}, 1.0f);
  g({x});
  {
    ScopedDriverProbe probe;
    rejects_exactly<std::invalid_argument>([&] { g.call_into({x}, {x}); }, "output overlaps a caller input",
                                           "function jit:");
    rejects_exactly<std::invalid_argument>([&] { g.call_into({x}, {w}); }, "output overlaps a captured tensor",
                                           "function jit:");
    check(!calls(probe.counters(), DriverCall::HtoD) && !calls(probe.counters(), DriverCall::Launch),
          "rejected calls do no device work");
  }

  FunctionOptions lru{Device::cuda(0)};
  lru.max_specializations = 2;
  auto h = jit([](const TensorList &in) -> TensorList { return {in.at(0) * in.at(0)}; }, lru);
  for (int n : {1, 2, 1, 3}) h({ramp({n}, 1.0f)});
  check(h.specializations() == 2 && h.cuda_graphs({{1}}) && h.cuda_graphs({{3}}) && !h.cuda_graphs({{2}}),
        "least recently called CUDA plan evicted");
  caller.preserved("function program");
}

static void changed_inputs() {
  auto x = ramp({8, 256}, 0.25f), w = ramp({256, 128}, 0.125f), b = ramp({128}, 1.0f);
  const uint64_t x_bytes = 8 * 256 * sizeof(float), w_bytes = 256 * 128 * sizeof(float),
                 b_bytes = 128 * sizeof(float);
  auto graph = matmul(x, w) + b;
  auto k = Kernel::compile(graph, Device::cuda(0));
  auto reference = Kernel::compile(graph, on_gpu(false));
  const auto w_index = input_index(k.generated(), w);
  auto step = [&](uint64_t uploaded, const std::string &what, std::optional<std::vector<float>> expected = {}) {
    ScopedDriverProbe probe;
    const auto got = k.run();
    const auto bytes = probe.counters().htod_bytes;
    check(bytes == uploaded, what + ": uploaded " + std::to_string(bytes) + " bytes, expected " +
          std::to_string(uploaded));
    equal_bits(got, expected ? *expected : reference.run(), what);
  };
  step(x_bytes + w_bytes + b_bytes, "first run uploads every input");
  step(0, "unchanged inputs stay on the device");
  w->values()[5] += 1.0f;
  step(w_bytes, "edit through values()");
  auto kept = b->values();
  step(b_bytes, "values() marks the tensor changed without a write");
  const auto before_write = reference.run();
  kept[0] = 9.0f;
  step(0, "a write through a span kept across runs goes unseen", before_write);
  b->values();
  step(b_bytes, "values() uploads what the kept span wrote");
  x->values()[3] = -0.0f;
  step(x_bytes, "an edit of one input uploads only that input");
  auto rebound = std::make_shared<Tensor>(w->shape, values_of(w));
  k.bind_input(w_index, rebound);
  step(w_bytes, "rebinding to another tensor uploads it");
  step(0, "an unchanged rebound tensor stays on the device");
  rebound->values()[2] = 7.0f;
  reference.bind_input(w_index, rebound);
  step(w_bytes, "an edit of the rebound tensor");
  std::vector<float> borrowed = values_of(w);
  borrowed[11] = 4.0f;
  k.bind_input(w_index, std::span<const float>(borrowed));
  reference.bind_input(w_index, std::span<const float>(borrowed));
  step(w_bytes, "rebinding to a borrowed span");
  step(w_bytes, "a borrowed span uploads on every run");
  borrowed[12] = -4.0f;
  step(w_bytes, "edit of the borrowed span");
  k.reset_inputs();
  reference.reset_inputs();
  step(w_bytes, "reset to the original tensor");
  step(0, "the original tensor stays on the device after a reset");
  {
    ScopedDriverProbe probe;
    reference.run();
    reference.run();
    check(probe.counters().htod_bytes == 2 * (x_bytes + w_bytes + b_bytes),
          "without retained buffers every run uploads every input");
  }

  auto f = jit([&](const TensorList &in) -> TensorList { return {matmul(in.at(0), w) + b}; },
               Device::cuda(0));
  auto call = [&](const std::shared_ptr<Tensor> &input, uint64_t uploaded, const std::string &what) {
    ScopedDriverProbe probe;
    const auto out = f({input});
    const auto bytes = probe.counters().htod_bytes;
    check(bytes == uploaded, "jit " + what + ": uploaded " + std::to_string(bytes) + " bytes, expected " +
          std::to_string(uploaded));
    equal_bits(values_of(out[0]), Kernel::compile(matmul(input, w) + b, on_gpu(false)).run(), "jit " + what);
  };
  call(x, x_bytes + w_bytes + b_bytes, "first call uploads the input and captured tensors");
  call(x, x_bytes, "a call uploads its input but no unchanged captured tensor");
  w->values()[9] = 3.0f;
  call(x, x_bytes + w_bytes, "values() marks a captured weight changed");
  x->values()[1] = 5.0f;
  call(x, x_bytes, "edited input");
  auto wide = ramp({16, 256}, 0.5f);
  const uint64_t wide_bytes = 16 * 256 * sizeof(float);
  call(wide, wide_bytes, "a second shape shares the first one's copies of the captured tensors");
  b->values()[4] = -2.0f;
  call(x, x_bytes + b_bytes, "an edited captured tensor uploads once");
  call(wide, wide_bytes, "for every shape");

  FunctionOptions one{Device::cuda(0)};
  one.max_specializations = 1;
  auto g = jit([&](const TensorList &in) -> TensorList { return {matmul(in.at(0), w) + b}; }, one);
  g({x});
  g({wide});
  {
    ScopedDriverProbe probe;
    const auto out = g({x});
    check(g.specializations() == 1 && probe.counters().htod_bytes == x_bytes,
          "an evicted plan's copies stay with the plan that shares them");
    equal_bits(values_of(out[0]), Kernel::compile(matmul(x, w) + b, on_gpu(false)).run(), "jit after eviction");
  }

  auto h = jit([&](const TensorList &in) -> TensorList { return {matmul(in.at(0), w) + b}; },
               Device::cuda(0));
  h({x});
  {
    ScopedDriverProbe probe;
    probe.fail_on(FaultPoint::ExecutionSync);
    rejects<std::runtime_error>([&] { h({x}); }, "a jit call whose execution fails");
  }
  rejects<std::runtime_error>([&] { h({x}); }, "the failure poisons the function's context");
  h.clear();
  equal_bits(values_of(h({x})[0]), Kernel::compile(matmul(x, w) + b, on_gpu(false)).run(),
             "clear() drops the poisoned context with the plans");

  auto total = tensor({1}, {0.0f});
  FunctionOptions accumulate{Device::cuda(0)};
  accumulate.write_back = {total};
  auto add = jit([&](const TensorList &in) -> TensorList { return {sum(in.at(0)), total + sum(in.at(0))}; },
                 accumulate);
  std::vector<uint64_t> allocations;
  for (const auto &values : std::vector<std::vector<float>>{{1, 2}, {3, 4, 5}, {6, 7}}) {
    ScopedDriverProbe probe;
    add({tensor({static_cast<int>(values.size())}, values)});
    allocations.push_back(calls(probe.counters(), DriverCall::Allocate));
  }
  check(allocations[1] + 1 == allocations[0],
        "a second shape shares the first one's copy of a write_back tensor");
  check(values_of(total)[0] == 28.0f, "a write_back tensor that two shapes share sees every call's update");
}

static void ptx_cache(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  const auto directory = root / "ptx";
  fs::remove_all(directory);
  fs::create_directories(root);
  auto x = ramp({64}, 0.5f);
  auto graph = x * x + tensor(1.0f);
  CompileOptions cached{Device::cuda(0)};
  cached.cuda.compile_cache_directory = directory;
  ScopedDriverProbe probe;
  auto compiles = [&] { return calls(probe.counters(), DriverCall::Compile); };
  auto first = Kernel::compile(graph, cached);
  check(!first.cuda().timings().nvrtc_cache_hit && compiles() == 1, "an empty PTX cache compiles");
  const auto expected = first.run();
  auto hit = Kernel::compile(graph, cached);
  check(hit.cuda().timings().nvrtc_cache_hit && compiles() == 1,
        "Kernel::compile reads PTX through options.cuda.compile_cache_directory");
  equal_bits(hit.run(), expected, "cached PTX values");

  for (const auto &entry : fs::directory_iterator(directory)) {
    std::fstream damaged(entry.path(), std::ios::binary | std::ios::in | std::ios::out);
    damaged.seekg(-2, std::ios::end);
    const char byte = static_cast<char>(damaged.get() ^ 1);
    damaged.seekp(-2, std::ios::end);
    damaged.put(byte);
  }
  auto repaired = Kernel::compile(graph, cached);
  check(!repaired.cuda().timings().nvrtc_cache_hit && compiles() == 2, "a damaged PTX entry compiles again");
  equal_bits(repaired.run(), expected, "values after a damaged PTX entry");
  check(Kernel::compile(graph, cached).cuda().timings().nvrtc_cache_hit,
        "the compile replaces the damaged PTX entry");

  CompileOptions blocked = cached;
  blocked.cuda.compile_cache_directory = root / "ptx-is-a-file";
  std::ofstream(blocked.cuda.compile_cache_directory) << "not a directory";
  equal_bits(Kernel::compile(graph, blocked).run(), expected, "an unusable PTX cache directory still compiles");

  auto square = [](const TensorList &in) -> TensorList { return {in.at(0) * in.at(0), sum(in.at(0))}; };
  const auto before = compiles();
  auto missed = jit(square, cached);
  missed({x});
  const auto programs = compiles() - before;
  auto reused = jit(square, cached);
  reused({x});
  check(programs > 0 && compiles() - before == programs,
        "a CUDA program reads PTX through options.cuda.compile_cache_directory");
  check(!missed.cuda_timings({{64}})->nvrtc_cache_hit && reused.cuda_timings({{64}})->nvrtc_cache_hit,
        "a CUDA program reports whether every stage's PTX came from the cache");
  fs::remove_all(directory);
}

static void function_download_timing() {
  auto both = jit([](const TensorList &in) -> TensorList {
    return {in.at(0) * tensor(2.0f), sum(in.at(0))};
  }, Device::cuda(0));
  auto large = jit([](const TensorList &in) -> TensorList { return {in.at(0) * tensor(2.0f)}; },
                   Device::cuda(0));
  const std::vector<std::vector<int>> shapes{{4 << 20}};
  auto x = ramp(shapes[0], 1.0f);
  double both_ms = INFINITY, large_ms = INFINITY;
  for (int call = 0; call < 5; ++call) {
    both({x});
    both_ms = std::min(both_ms, both.cuda_timings(shapes)->download_ms);
    large({x});
    large_ms = std::min(large_ms, large.cuda_timings(shapes)->download_ms);
  }
  check(large_ms > 0 && both_ms >= 0.5 * large_ms,
        "download_ms sums all outputs: " + std::to_string(both_ms) + " ms with a trailing scalar, " +
            std::to_string(large_ms) + " ms for the large output alone");
}

static void default_graphs_timing_and_call_into() {
  CallerContexts caller;
  auto x = ramp({4, 8}, 0.25f);
  auto single = Kernel::compile(x * tensor(2.0f) + tensor(1.0f), Device::cuda(0));
  check(single.generated().launches.size() == 1, "single-stage test kernel has one launch");
  {
    ScopedDriverProbe probe;
    const auto out = single.run();
    equal_bits(out, Kernel::compile(x * tensor(2.0f) + tensor(1.0f), Device::cpu()).run(),
               "single-stage default run matches CPU");
    check(!single.cuda().graphs().captures && !single.cuda().graphs().replays,
          "single-stage kernel does not capture a graph by default");
    check(calls(probe.counters(), DriverCall::EventSync) == 0 &&
              single.cuda().timings().execution_ms == 0.0,
          "single-stage default run skips timing events");
  }

  auto multi_expr = nn::log_softmax(x * tensor(0.5f));
  auto multi = Kernel::compile(multi_expr, Device::cuda(0));
  check(multi.generated().launches.size() > 1, "multi-stage default kernel has several launches");
  {
    ScopedDriverProbe probe;
    const auto first = multi.run();
    const auto second = multi.run();
    equal_bits(first, second, "default graphed kernel repeats deterministically");
    check(multi.cuda().graphs().captures == 1 && multi.cuda().graphs().replays == 2,
          "multi-stage kernel captures once and replays by default");
    check(calls(probe.counters(), DriverCall::EventSync) == 0 &&
              multi.cuda().timings().execution_ms == 0.0,
          "multi-stage default kernel skips timing events");
  }

  CompileOptions timed_opts{Device::cuda(0)};
  timed_opts.cuda.timing = true;
  auto timed = Kernel::compile(multi_expr, timed_opts);
  {
    ScopedDriverProbe probe;
    timed.run();
    check(calls(probe.counters(), DriverCall::EventSync) == 1 &&
              timed.cuda().timings().execution_ms > 0.0,
          "explicit timing=true records GPU execution_ms");
  }

  CompileOptions stage_opts{Device::cuda(0)};
  stage_opts.cuda.stage_timing = true;
  auto staged = Kernel::compile(multi_expr, stage_opts);
  staged.run();
  check(!staged.cuda().graphs().captures && !staged.cuda().graphs().replays &&
            staged.cuda().timings().stage_ms.size() == staged.generated().launches.size(),
        "stage_timing with unset graphs falls back to direct launches");

  {
    auto batched_k = Kernel::compile(multi_expr, Device::cuda(0));
    std::vector<float> out(static_cast<size_t>(x->numel()), 0.0f);
    std::vector<float> single_out = multi.run();
    batched_k.cuda().run_batched_into(out, 3);
    equal_bits(out, single_out, "run_batched_into falls back cleanly when graphs is unset");
    CompileOptions explicit_g{Device::cuda(0)};
    explicit_g.cuda.graphs = true;
    auto graphed_k = Kernel::compile(multi_expr, explicit_g);
    rejects<std::invalid_argument>([&] { graphed_k.cuda().run_batched_into(out, 3); },
                                   "run_batched_into still rejects explicit graphs=true");
  }

  std::vector<std::shared_ptr<Tensor>> caps;
  caps.reserve(32);
  for (int i = 0; i < 32; ++i)
    caps.push_back(ramp({4, 8}, 0.0625f * static_cast<float>(i + 1)));
  auto state0 = ramp({4, 8}, -0.25f);
  auto state1 = ramp({4, 8}, 0.125f);
  for (bool resident : {true, false}) {
    const std::string tag = resident ? "resident" : "nonresident";
    FunctionOptions fo{Device::cuda(0)};
    fo.write_back = {state0, state1};
    fo.resident = resident;
    auto fn = jit([&](const TensorList &in) -> TensorList {
      auto acc = in.at(0) + state0 + state1;
      for (const auto &c : caps) acc = acc + c;
      auto probs = nn::log_softmax(acc);
      return {probs, state0 + tensor(0.01f), state1 - tensor(0.01f)};
    }, fo);
    auto unused = ramp({4, 8}, 2.0f);
    auto out = zeros({4, 8});
    fn.call_into({x, unused}, {out});
    {
      ScopedDriverProbe probe;
      fn.call_into({x, unused}, {out});
      const auto c = probe.counters();
      check(calls(c, DriverCall::ContextPush) == 1 && calls(c, DriverCall::ContextPop) == 1,
            tag + " call_into uses a single ContextOperation");
      check(calls(c, DriverCall::EventSync) == 0,
            tag + " default call_into skips timing events");
      check(fn.cuda_timings({{4, 8}, {4, 8}})->execution_ms == 0.0,
            tag + " default call_into leaves execution_ms zero");
    }
    const auto *gi = fn.cuda_graphs({{4, 8}, {4, 8}});
    check(gi && gi->captures >= 1 && gi->replays >= 2,
          tag + " multi-stage function enables graphs by default");

    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {caps.front()}); },
                                   tag + " rejects output aliasing first captured tensor");
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {caps[16]}); },
                                   tag + " rejects output aliasing middle captured tensor");
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {caps.back()}); },
                                   tag + " rejects output aliasing last captured tensor");
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {state0}); },
                                   tag + " rejects output aliasing write_back tensor");
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {x}); },
                                   tag + " rejects output aliasing read input");
    fn.call_into({x, unused}, {unused});

    caps[15]->shape = {8, 4};
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {out}); },
                                   tag + " rejects mutated captured shape after cache warm");
    caps[15]->shape = {4, 8};
    caps[15]->op = Op::ADD;
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {out}); },
                                   tag + " rejects mutated captured op after cache warm");
    caps[15]->op = Op::ARRAY;
    state1->shape = {8, 4};
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {out}); },
                                   tag + " rejects mutated write_back shape after cache warm");
    state1->shape = {4, 8};
    state1->op = Op::ADD;
    rejects<std::invalid_argument>([&] { fn.call_into({x, unused}, {out}); },
                                   tag + " rejects mutated write_back op after cache warm");
    state1->op = Op::ARRAY;
    fn.call_into({x, unused}, {out});
  }

  FunctionOptions timed_fn_opts{Device::cuda(0)};
  timed_fn_opts.compile.cuda.timing = true;
  auto timed_fn = jit([&](const TensorList &in) -> TensorList {
    return {nn::log_softmax(in.at(0) * tensor(0.5f))};
  }, timed_fn_opts);
  auto out = zeros({4, 8});
  timed_fn.call_into({x}, {out});
  {
    ScopedDriverProbe probe;
    timed_fn.call_into({x}, {out});
    check(calls(probe.counters(), DriverCall::EventSync) == 1 &&
              timed_fn.cuda_timings({{4, 8}})->execution_ms > 0.0,
          "CompiledFunction with cuda.timing=true records execution_ms");
  }

  {
    constexpr size_t n3 = 768u << 10;
    auto big = tensor({static_cast<int>(n3)}, std::vector<float>(n3, 3.5f));
    auto k = Kernel::compile(big * tensor(2.0f), Device::cuda(0));
    std::vector<float> big_out(n3, -9.0f);
    {
      ScopedDriverProbe probe;
      probe.fail_on(FaultPoint::ExecutionSync);
      rejects<std::runtime_error>([&] { k.run_into(big_out); },
                                  "large > 2 MiB Kernel::run_into surfaces ExecutionSync fault");
      check(probe.counters().dtoh_bytes == 0,
            "large > 2 MiB Kernel::run_into skips DtoH on ExecutionSync failure");
    }
    check(big_out.front() == -9.0f && big_out.back() == -9.0f,
          "large > 2 MiB Kernel::run_into leaves caller span untouched on ExecutionSync failure");
  }

  {
    std::unique_ptr<CompiledFunction> reentrant;
    bool triggered = false;
    reentrant = std::make_unique<CompiledFunction>(
        [&](const TensorList &in) -> TensorList {
          if (in[0]->shape[0] == 8 && !triggered) {
            triggered = true;
            auto inner = tensor({4}, {100.0f, 100.0f, 100.0f, 100.0f});
            (*reentrant)({inner});
          }
          return {in[0] + tensor(1.0f)};
        },
        FunctionOptions{Device::cuda(0)});
    auto outer_in = tensor({8}, {1, 2, 3, 4, 5, 6, 7, 8});
    const auto res = (*reentrant)({outer_in});
    equal_bits(values_of(res[0]), {2, 3, 4, 5, 6, 7, 8, 9},
               "reentrant trace preserves outer input spans");
    triggered = false;
    reentrant->clear();
    rejects<std::invalid_argument>([&] { reentrant->call_into({outer_in}, {outer_in}); },
                                   "reentrant trace still rejects output aliasing outer input");
  }

  {
    auto st = tensor({1024}, std::vector<float>(1024, 1.0f));
    auto inp = tensor({1024}, std::vector<float>(1024, 2.0f));
    auto out_buf = zeros({1024});
    FunctionOptions wb_opts{Device::cuda(0)};
    wb_opts.write_back = {st};
    auto wb = jit([&](const TensorList &in) -> TensorList {
      return {st + in[0], st + tensor(1.0f)};
    }, wb_opts);
    wb.call_into({inp}, {out_buf});
    wb.call_into({inp}, {out_buf});
    {
      ScopedDriverProbe probe;
      wb.call_into({inp}, {out_buf});
      check(calls(probe.counters(), DriverCall::StreamSync) == 1,
            "nonresident write_back upload staging grows to avoid mid-call sync");
    }
  }

  {
    std::unique_ptr<CompiledFunction> inner_read, inner_wb;
    auto outer = jit([&](const TensorList &in) -> TensorList {
      inner_read = std::make_unique<CompiledFunction>(
          [p = in[0]](const TensorList &) -> TensorList { return {p + tensor(1.0f)}; },
          FunctionOptions{Device::cuda(0)});
      inner_read->compile({});
      FunctionOptions wb_opts{Device::cuda(0)};
      wb_opts.write_back = {in[0]};
      wb_opts.resident = true;
      inner_wb = std::make_unique<CompiledFunction>(
          [p = in[0]](const TensorList &) -> TensorList { return {p + tensor(1.0f), p + tensor(2.0f)}; },
          wb_opts);
      inner_wb->compile({});
      return {in[0] * tensor(2.0f)};
    }, Device::cuda(0));
    outer.compile({{16}});
    rejects<std::invalid_argument>([&] { (*inner_read)({}); },
                                   "released placeholder captured input is rejected");
    rejects<std::invalid_argument>([&] { (*inner_wb)({}); },
                                   "released placeholder write_back tensor is rejected");
  }

  {
    auto x_mut = tensor({4}, {1, 2, 3, 4});
    auto mut_shape = jit([&](const TensorList &in) -> TensorList {
      x_mut->shape = {2, 2};
      return {in[0] + tensor(1.0f)};
    }, Device::cuda(0));
    rejects<std::invalid_argument>([&] { mut_shape({x_mut}); },
                                   "input shape mutated during trace is rejected");
    x_mut->shape = {4};
    auto mut_op = jit([&](const TensorList &in) -> TensorList {
      x_mut->op = Op::ADD;
      return {in[0] + tensor(1.0f)};
    }, Device::cuda(0));
    rejects<std::invalid_argument>([&] { mut_op({x_mut}); },
                                   "input op mutated during trace is rejected");
    x_mut->op = Op::ARRAY;

    TensorList grow_list{tensor({4}, {1, 2, 3, 4})};
    auto grow_fn = jit([&](const TensorList &in) -> TensorList {
      grow_list.push_back(tensor({4}, {5, 6, 7, 8}));
      return {in[0] * tensor(2.0f)};
    }, Device::cuda(0));
    rejects<std::invalid_argument>([&] { grow_fn(grow_list); },
                                   "trace growing caller input list is rejected");

    TensorList shrink_list{tensor({4}, {1, 2, 3, 4}), tensor({4}, {5, 6, 7, 8})};
    auto shrink_fn = jit([&](const TensorList &in) -> TensorList {
      shrink_list.pop_back();
      return {in[0] + in[1]};
    }, Device::cuda(0));
    rejects<std::invalid_argument>([&] { shrink_fn(shrink_list); },
                                   "trace shrinking caller input list is rejected");

    auto reshape_ph = jit([](const TensorList &in) -> TensorList {
      in[0]->shape = {2, 2};
      return {sum(in[0], {1})};
    }, Device::cuda(0));
    rejects<std::invalid_argument>([&] { reshape_ph({tensor({4}, {1, 2, 3, 4})}); },
                                   "trace mutating placeholder shape in place is rejected");
  }
  caller.preserved("default graphs, timing, and call_into");
}

int main(int argc, char **argv) {
  try {
    bool required = false;
    std::filesystem::path work;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else if (std::string(argv[i]) == "--work-root" && i + 1 < argc) work = argv[++i];
      else throw std::runtime_error("unknown argument: " + std::string(argv[i]));
    }
    auto available = CudaJitKernel::availability();
    if (!available.available) { std::cout << available.reason << '\n'; return required ? 1 : 77; }
    cuda_detail::test::poison_device_memory(true);
    descriptors();
    invalid();
    for (bool reuse : {false, true}) {
      contexts(reuse);
      defaults(reuse);
      bindings(reuse);
      artifacts(reuse);
    }
    resident();
    graphs();
    stage_timing();
    function_graphs();
    function_program();
    changed_inputs();
    function_download_timing();
    default_graphs_timing_and_call_into();
    if (work.empty()) throw std::runtime_error("missing --work-root");
    ptx_cache(work);
    std::cout << "Execution CUDA: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Execution CUDA failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
