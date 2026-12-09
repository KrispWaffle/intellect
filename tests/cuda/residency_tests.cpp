#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include "support/poison.hpp"
#include "support/numeric_cases.hpp"
#include "support/schedule_cases.hpp"
#include "support/strict_sums.hpp"
#include "support/cuda_contexts.hpp"
#include "compiler/kernel_internal.hpp"
#include "frontend/resident_training.hpp"
#include <bit>
#include <climits>
#include <cmath>
#include <chrono>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <thread>
#include <type_traits>

using namespace cuda_detail::test;
static uint64_t calls(const DriverCounters &c, DriverCall which) {
  return c.calls[static_cast<size_t>(which)];
}
static uint64_t delta(const DriverCounters &a, const DriverCounters &b, DriverCall which) {
  return calls(b,which) - calls(a,which);
}
static std::vector<float> download(const CudaDeviceBuffer &b) {
  std::vector<float> values(b.numel()); b.download(values); return values;
}
static size_t input_index(const GeneratedKernel &g, const std::shared_ptr<Tensor> &t) {
  for (const auto &b : g.bindings) if (b.input == t) return b.argument_index;
  throw std::runtime_error("input not in fixture");
}
struct Inputs {
  std::vector<CudaDeviceBuffer> buffers;
  std::vector<CudaDeviceInput> args;
  Inputs(const CudaContext &c, const GeneratedKernel &g) {
    buffers.reserve(g.bindings.size());
    for (const auto &b : g.bindings) if (b.role == BufferRole::Input) {
      buffers.push_back(c.allocate(b.shape));
      const auto p = b.input->values().data();
      buffers.back().upload(std::span<const float>(p,b.numel));
    }
    size_t i = 0;
    for (const auto &b : g.bindings) if (b.role == BufferRole::Input)
      args.push_back({b.argument_index,&buffers[i++]});
  }
};
static GeneratedKernel chain() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4,37},std::vector<float>(148,1.0f));
  auto v = sum(x,{1},true);
  for (int i = 0; i < 3; ++i) v = sum(v,{1},true);
  GenerateOptions o{genType::CUDA}; o.optimize = false;
  return generate(v,o);
}
static void batched_host_launches() {
  ScopedDriverProbe probe;
  auto generated = chain();
  auto kernel = CudaJitKernel::compile(generated);
  equal_bits(kernel.run(),std::vector<float>(4,37.0f),"chain sums its rows");
  auto input = std::make_shared<Tensor>(std::vector<int>{4,37},std::vector<float>(148,1.0f));
  std::vector<float> output(4), expected;
  for (const auto &b : generated.bindings)
    if (b.role == BufferRole::Input) kernel.bind_input(b.argument_index, input);
  for (size_t repetitions : {size_t(1), size_t(3)}) {
    const auto values = input->values();
    values[0] = static_cast<float>(repetitions) + 1.0f;
    expected.assign(4, 0.0f);
    for (size_t i = 0; i < values.size(); ++i) expected[i / 37] += values[i];
    std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
    auto before = probe.counters();
    kernel.run_batched_into(output,repetitions);
    auto after = probe.counters();
    equal_bits(output,expected,"batch preserves dependent-stage results");
    check(delta(before,after,DriverCall::Launch) == generated.launches.size() * repetitions,
          "batch submits the complete program for each repetition");
    check(delta(before,after,DriverCall::HtoD) == 1 && delta(before,after,DriverCall::DtoH) == 1,
          "batch uploads and downloads once");
    check(delta(before,after,DriverCall::EventSync) == 1 && delta(before,after,DriverCall::StreamSync) == 2,
          "batch synchronizes once at event completion, once after upload, and once after async download");
    check(kernel.timings().execution_ms >= 0 && kernel.timings().stage_ms.empty(),
          "batch exposes total event timing without per-stage events");
  }
  auto before = probe.counters();
  kernel.run_batched_into(output,1);
  auto after = probe.counters();
  check(delta(before,after,DriverCall::HtoD) == 0 && delta(before,after,DriverCall::StreamSync) == 1 &&
        delta(before,after,DriverCall::EventSync) == 1,
        "a run with unchanged inputs waits for its event and async download");
  equal_bits(output,expected,"unchanged inputs keep dependent-stage results");
  before = probe.counters();
  rejects<std::invalid_argument>([&] { kernel.run_batched_into(output,0); },"zero batch repetitions");
  rejects<std::invalid_argument>([&] { kernel.run_batched_into(output,1000001); },"excessive batch repetitions");
  check(probe.counters().calls == before.calls,"invalid batch does not call the driver");
  probe.fail_on(FaultPoint::Launch,generated.launches.size() + 1);
  rejects<std::runtime_error>([&] { kernel.run_batched_into(output,3); },"failure inside later batch repetition");
  kernel.run_batched_into(output,3);
  equal_bits(output,expected,"batch recovers after a launch submission failure");
  for (int mode = 0; mode < 2; ++mode) {
    CudaJitOptions options;
    options.graphs = mode == 0;
    options.stage_timing = mode == 1;
    auto unsupported = CudaJitKernel::compile(generated,options);
    auto before_invalid = probe.counters();
    rejects<std::invalid_argument>([&] { unsupported.run_batched_into(output,1); },
                                  "unsupported batch execution mode");
    check(probe.counters().calls == before_invalid.calls,"unsupported batch does not call the driver");
  }
}
static void buffers() {
  ScopedDriverProbe probe;
  rejects<std::logic_error>([&] { ScopedDriverProbe nested; },"nested driver probe");
  rejects<std::invalid_argument>([&] { probe.fail_on(FaultPoint::Allocation,0); },"zero fault occurrence");
  rejects<std::invalid_argument>([] { CudaContext::create(-1); },"negative context device");
  auto c = CudaContext::create();
  check(c.device() == 0,"context device");
  auto copy = c;
  auto zero = c.allocate({2,0,3});
  check(zero.shape() == std::vector<int>({2,0,3}) && zero.numel() == 0 &&
        zero.byte_size() == 0 && zero.dtype() == Dtype::FLOAT && zero.initialized(),"zero shaped buffer");
  zero.upload({}); zero.download({});
  auto before = probe.counters();
  check(!calls(before,DriverCall::ContextCreate) && !calls(before,DriverCall::Allocate) &&
        !calls(before,DriverCall::HtoD) && !calls(before,DriverCall::DtoH),"zero buffer creates no physical work");
  rejects<std::invalid_argument>([&] { c.allocate({-1}); },"negative allocation shape");
  rejects<std::invalid_argument>([&] { c.allocate({INT_MAX,2}); },"overflow allocation shape");
  auto scalar = copy.allocate({});
  check(scalar.numel() == 1 && scalar.byte_size() == 4 && !scalar.initialized(),"rank-zero scalar allocation");
  std::vector<float> one{std::bit_cast<float>(0x80000000u)};
  rejects<std::logic_error>([&] { scalar.download(one); },"uninitialized download");
  rejects<std::invalid_argument>([&] { scalar.upload({}); },"short upload");
  rejects<std::invalid_argument>([&] { scalar.upload(std::span<const float>(static_cast<const float *>(nullptr),1)); },"null upload");
  scalar.upload(one);
  equal_bits(download(scalar),one,"scalar signed zero");
  rejects<std::invalid_argument>([&] { scalar.download({}); },"short download");
  rejects<std::invalid_argument>([&] { scalar.download(std::span<float>(static_cast<float *>(nullptr),1)); },"null download");
  auto after = probe.counters();
  check(delta(before,after,DriverCall::Allocate) == 1 && delta(before,after,DriverCall::HtoD) == 1 &&
        delta(before,after,DriverCall::DtoH) == 1 && after.htod_bytes - before.htod_bytes == 4 &&
        after.dtoh_bytes - before.dtoh_bytes == 4,"buffer actual transfer calls and bytes");
  auto moved = std::move(scalar);
  rejects<std::logic_error>([&] { scalar.shape(); },"moved buffer shape");
  rejects<std::logic_error>([&] { scalar.dtype(); },"moved buffer dtype");
  rejects<std::logic_error>([&] { scalar.numel(); },"moved buffer numel");
  rejects<std::logic_error>([&] { scalar.byte_size(); },"moved buffer bytes");
  rejects<std::logic_error>([&] { scalar.initialized(); },"moved buffer readiness");
  rejects<std::logic_error>([&] { scalar.upload(one); },"moved upload");
  rejects<std::logic_error>([&] { scalar.download(one); },"moved download");
  moved = std::move(moved); equal_bits(download(moved),one,"buffer self-move");
  auto moved_context = std::move(c);
  rejects<std::logic_error>([&] { c.device(); },"moved context device");
  rejects<std::logic_error>([&] { c.allocate({1}); },"moved context allocate");
  moved_context = std::move(moved_context);
  check(moved_context.device() == 0,"context self-move");
  CudaJitOptions invalid; invalid.context = std::move(c);
  rejects<std::logic_error>([&] { CudaJitKernel::compile(generate(tensor(1.0f),{genType::CUDA}),invalid); },"moved explicit context");
}
static void descriptors() {
  auto a = tensor({3},{1,2,3}), b = tensor({3},{4,5,6});
  auto g = generate(a+b,{genType::CUDA});
  auto c = CudaContext::create();
  CudaJitOptions o; o.context = c; o.device = INT_MAX;
  auto k = CudaJitKernel::compile(g,o);
  Inputs in(c,g); auto out = c.allocate({3});
  std::vector<float> sentinel{91,92,93}; out.upload(sentinel);
  auto failure = [&](std::vector<CudaDeviceInput> args, CudaDeviceBuffer &output, const std::string &name) {
    ScopedDriverProbe probe;
    auto was_ready = output.initialized();
    auto was = was_ready ? download(output) : std::vector<float>{};
    auto before = probe.counters();
    rejects<std::invalid_argument>([&] { k.run_device(args,output); },name);
    auto after = probe.counters();
    check(delta(before,after,DriverCall::Allocate) == 0 && delta(before,after,DriverCall::Launch) == 0 &&
          delta(before,after,DriverCall::HtoD) == 0 && delta(before,after,DriverCall::DtoH) == 0,
          name + " rejects before submission");
    check(output.initialized() == was_ready,name + " preserves readiness");
    if (was_ready) equal_bits(download(output),was,name + " preserves contents");
  };
  auto args = in.args; std::reverse(args.begin(),args.end());
  k.run_device(args,out); equal_bits(download(out),{5,7,9},"unordered complete inputs");
  args = in.args; args.pop_back(); failure(args,out,"missing input");
  args = in.args; args.push_back(args[0]); failure(args,out,"duplicate input");
  args = in.args; args[0].buffer = nullptr; failure(args,out,"null input");
  args = in.args; args[0].argument_index = g.bindings.size(); failure(args,out,"input index out of range");
  args = in.args; args[0].argument_index = g.bindings.back().argument_index; failure(args,out,"output in input list");
  auto wrong_shape = c.allocate({1,3}); wrong_shape.upload(sentinel);
  args = in.args; args[0].buffer = &wrong_shape; failure(args,out,"same numel wrong input shape");
  failure(in.args,wrong_shape,"same numel wrong output shape");
  auto unready = c.allocate({3});
  args = in.args; args[0].buffer = &unready; failure(args,out,"uninitialized input");
  auto fresh = CudaContext::create(c.device());
  auto foreign = fresh.allocate({3}); foreign.upload(sentinel);
  args = in.args; args[0].buffer = &foreign; failure(args,out,"same device different context input");
  failure(in.args,foreign,"same device different context output");
  auto owner = std::move(unready);
  args = in.args; args[0].buffer = &unready;
  rejects<std::logic_error>([&] { k.run_device(args,out); },"moved buffer input");
  rejects<std::logic_error>([&] { k.run_device(in.args,unready); },"moved buffer output");
  equal_bits(download(out),{5,7,9},"moved descriptor preserves output");
  failure(in.args,in.buffers[0],"output input alias");
  args = in.args; for (auto &arg : args) arg.buffer = &in.buffers[0];
  k.run_device(args,out); equal_bits(download(out),{2,4,6},"input input alias is legal");
  auto copied = k.context();
  auto owned = copied.allocate({3});
  k.run_device(in.args,owned); equal_bits(download(owned),{5,7,9},"kernel context handle identity");
  auto moved = std::move(k);
  rejects<std::logic_error>([&] { k.context(); },"moved kernel context");
  rejects<std::logic_error>([&] { k.scratch_info(); },"moved kernel scratch info");
  rejects<std::logic_error>([&] { k.run_device(in.args,out); },"moved resident kernel");
  moved = std::move(moved); moved.run_device(in.args,out);
  equal_bits(download(out),{5,7,9},"kernel self-move");
}
static void unread_and_empty() {
  auto a = tensor({3,0},{}), b = tensor({0,4},{});
  auto g = generate(matmul(a,b),{genType::CUDA});
  check(!g.launches.empty(),"K0 has nonempty output work");
  auto c = CudaContext::create(); CudaJitOptions o; o.context = c; o.reuse_scratch = true;
  auto k = CudaJitKernel::compile(g,o); Inputs inputs(c,g); auto out = c.allocate({3,4});
  check(inputs.args.size() == 2 && g.launches[0].read_buffers.empty(),"K0 unread input bindings retained");
  rejects<std::invalid_argument>([&] { k.run_device({},out); },"K0 unread inputs still required");
  {
    ScopedDriverProbe probe; k.run_device(inputs.args,out);
    auto p = probe.counters();
    check(calls(p,DriverCall::GraphLaunch) == 1 && !calls(p,DriverCall::Launch) &&
          !calls(p,DriverCall::EventSync) && !calls(p,DriverCall::HtoD) &&
          !calls(p,DriverCall::DtoH),"K0 replays graph without event sync or copies");
  }
  equal_bits(download(out),std::vector<float>(12,0.0f),"K0 +0 output");
  auto empty = generate(tensor({0},{})+tensor(2.0f),{genType::CUDA});
  ScopedDriverProbe probe;
  auto lazy = CudaContext::create(); o.context = lazy;
  auto ek = CudaJitKernel::compile(empty,o); Inputs ein(lazy,empty); auto eout = lazy.allocate({0});
  ek.run_device(ein.args,eout); eout.download({});
  check(eout.initialized() && ek.scratch_info().verified_access,"verified empty resident output");
  auto counts = probe.counters();
  check(!calls(counts,DriverCall::ContextCreate) && !calls(counts,DriverCall::ModuleLoad) &&
        !calls(counts,DriverCall::Allocate) && !calls(counts,DriverCall::HtoD) &&
        !calls(counts,DriverCall::DtoH) && !calls(counts,DriverCall::Launch),"empty program no physical GPU work");
  if (!ein.args.empty()) rejects<std::invalid_argument>([&] { ek.run_device({},eout); },"empty validates missing inputs");
  auto wrong = lazy.allocate({0,1});
  rejects<std::invalid_argument>([&] { ek.run_device(ein.args,wrong); },"empty validates output shape");
}
static void empty_output_with_scratch(bool retain, bool sharing) {
  CallerContexts caller;
  {
    auto a = tensor({2,4},{1,2,3,4,5,6,7,8}), empty = tensor({0,4},{});
    GenerateOptions go{genType::CUDA}; go.optimize = false;
    auto g = generate(sum(a,{0},true)+empty,go);
    check(g.bindings.back().byte_size == 0 && g.launches.size() == 1 &&
          g.bindings[g.launches[0].destination_buffer].role == BufferRole::Scratch,
          "empty output retains nonempty scratch launch");
    auto c = CudaContext::create(); CudaJitOptions o; o.context = c;
    o.reuse_device_buffers = retain; o.reuse_scratch = sharing; o.timing = true;
    auto k = CudaJitKernel::compile(g,o), peer = CudaJitKernel::compile(g,o);
    Inputs inputs(c,g); auto out = c.allocate(g.bindings.back().shape);
    check(out.initialized(),"empty scratch output initially initialized");
    caller.preserved("empty scratch setup");
    ScopedDriverProbe probe;
    auto transfers = [&] {
      auto before = probe.counters();
      out.download({}); out.upload({}); out.download({});
      check(out.initialized(),"empty transfers preserve readiness");
      auto after = probe.counters();
      check(delta(before,after,DriverCall::HtoD) == 0 && delta(before,after,DriverCall::DtoH) == 0 &&
            delta(before,after,DriverCall::ContextCreate) == 0 &&
            delta(before,after,DriverCall::ContextPush) == 0 && delta(before,after,DriverCall::ContextPop) == 0,
            "empty scratch transfers perform no GPU work");
      caller.preserved("empty scratch transfers");
    };
    transfers();
    rejects<std::invalid_argument>([&] { k.run_device({},out); },"empty scratch missing inputs");
    std::vector<float> one{1};
    rejects<std::invalid_argument>([&] { out.upload(one); },"empty scratch oversized upload");
    rejects<std::invalid_argument>([&] { out.download(one); },"empty scratch oversized download");
    check(out.initialized(),"empty scratch validation preserves readiness");
    caller.preserved("empty scratch validation");
    auto before = probe.counters(); k.run_device(inputs.args,out); auto after = probe.counters();
    check(out.initialized() &&
          (retain ? delta(before,after,DriverCall::GraphLaunch) : delta(before,after,DriverCall::Launch)) == 1,
          "empty output successful scratch submission");
    caller.preserved("empty scratch success"); transfers();
    probe.fail_on(FaultPoint::Launch); before = probe.counters();
    rejects<std::runtime_error>([&] { k.run_device(inputs.args,out); },"empty scratch recoverable launch failure");
    after = probe.counters();
    check(after.injected_failures == 1 && delta(before,after,DriverCall::Launch) == 0 &&
          delta(before,after,DriverCall::StreamSync) >= 1,"empty scratch launch failure drains");
    check(out.initialized(),"empty output stays initialized after failed scratch submission");
    caller.preserved("empty scratch launch failure"); transfers();
    peer.run_device(inputs.args,out); k.run_device(inputs.args,out);
    check(out.initialized(),"empty scratch peer and kernel recover");
    caller.preserved("empty scratch recovery"); transfers();
    probe.fail_on(FaultPoint::ExecutionSync); before = probe.counters();
    rejects<std::runtime_error>([&] { k.run_device(inputs.args,out); },"empty scratch fatal execution failure");
    after = probe.counters();
    check(out.initialized() && after.injected_failures == 2 &&
          delta(before,after,DriverCall::EventSync) == 1,"empty output remains vacuously initialized after fatal drain");
    caller.preserved("empty scratch fatal execution"); before = probe.counters();
    rejects<std::runtime_error>([&] { peer.run_device(inputs.args,out); },"empty scratch poisoned peer");
    rejects<std::runtime_error>([&] { out.upload({}); },"poisoned empty upload");
    rejects<std::runtime_error>([&] { out.download({}); },"poisoned empty download");
    rejects<std::runtime_error>([&] { c.allocate({0}); },"poisoned empty allocation");
    after = probe.counters();
    check(delta(before,after,DriverCall::Launch) == 0 && delta(before,after,DriverCall::HtoD) == 0 &&
          delta(before,after,DriverCall::DtoH) == 0 && delta(before,after,DriverCall::Allocate) == 0,
          "empty scratch poison rejects before GPU work");
    caller.preserved("empty scratch poison rejection");
  }
  caller.preserved("empty scratch owner destruction");
}
static void provenance_and_unread() {
  auto a = tensor({3},{1,2,3}), b = tensor({3},{4,5,6});
  auto c = CudaContext::create(); CudaJitOptions o; o.context = c; o.reuse_scratch = true;
  auto raw = generate(a+b,{genType::CUDA});
  check(raw.bindings.size() == 3 && raw.launches.size() == 1,"manual unread fixture");
  raw.plan = {}; raw.launches[0].read_buffers = {0};
  raw.source = "extern \"C\" __global__ void kernel_stage_0(float *a, float *unused, float *out) { "
               "if (blockIdx.x == 0 && threadIdx.x == 0) for(int i=0;i<3;++i) out[i]=a[i]; }";
  auto k = CudaJitKernel::compile(raw,o);
  check(!k.scratch_info().verified_access,"manual source has no sharing proof");
  Inputs in(c,raw); auto out = c.allocate({3}); out.upload(std::vector<float>{91,92,93});
  auto args = in.args; args.pop_back();
  rejects<std::invalid_argument>([&] { k.run_device(args,out); },"unread nonempty binding still required");
  auto unread = c.allocate({3}); args = in.args; args[1].buffer = &unread;
  rejects<std::invalid_argument>([&] { k.run_device(args,out); },"unread nonempty binding still initialized");
  equal_bits(download(out),{91,92,93},"unread validation preserves output");
  k.run_device(in.args,out); equal_bits(download(out),{1,2,3},"manual source executed as submitted");

  auto altered = generate(a+tensor(2.0f),{genType::CUDA});
  auto at = altered.source.find("__fadd_rn"); check(at != std::string::npos,"altered source anchor");
  altered.source.replace(at,std::string("__fadd_rn").size(),"__fsub_rn");
  auto changed = CudaJitKernel::compile(altered,o); Inputs ci(c,altered);
  check(!changed.scratch_info().verified_access && changed.generated().source == altered.source,
        "valid altered source accepted byte-for-byte without verification");
  changed.run_device(ci.args,out); equal_bits(download(out),{-1,0,1},"runtime does not substitute regenerated source");

  auto g = chain(); auto prepared = CudaJitKernel::compile(g,o); Inputs pi(c,g);
  auto po = c.allocate(g.bindings.back().shape);
  g.plan.root->shape = {-1}; g.plan.root->src.clear();
  for (auto &stage : g.plan.stages) { stage.read_buffers.clear(); stage.schedule = {}; }
  g.plan.buffer_specs.clear(); g.plan.stages.clear();
  prepared.run_device(pi.args,po);
  equal_bits(download(po),std::vector<float>(4,37),"runtime access facts survive mutable public plan nodes");
}
static std::filesystem::path nvrtc_cache;
static void source_kernels() {
  auto c = CudaContext::create(); CudaJitOptions o; o.context = c;
  const CudaSourceKernel axpy{
      "extern \"C\" __global__ void axpy(const float *x, const float *y, float *out) {\n"
      "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (i < 300) out[i] = 2.0f * x[i] + y[i];\n}\n",
      "axpy", {{3,100},{300}}, {300}, 4, 96};
  std::vector<float> x(300), y(300), expected(300);
  for (size_t i = 0; i < 300; ++i) {
    x[i] = static_cast<float>(i) * 0.37f - 20.0f; y[i] = 1.0f / static_cast<float>(i + 1);
    float doubled = 2.0f * x[i]; expected[i] = doubled + y[i];
  }
  auto dx = c.allocate({3,100}), dy = c.allocate({300}), out = c.allocate({300});
  dx.upload(x); dy.upload(y);
  const std::vector<CudaDeviceInput> args{{0,&dx},{1,&dy}};
  auto device_run = [&](const CudaJitKernel &k, const std::string &what) {
    return poisoned(out.numel(), what, [&](std::span<float> host) {
      out.upload(host); k.run_device(args,out); out.download(host);
    });
  };
  auto k = CudaJitKernel::compile_source(axpy,o);
  check(!k.scratch_info().verified_access && k.generated().launches[0].entry_name == "axpy",
        "hand-written kernel compiled unverified under its own entry");
  equal_bits(device_run(k,"hand-written kernel"),expected,"hand-written kernel on device buffers");

  auto idle = axpy; idle.source = "extern \"C\" __global__ void axpy(const float *x, const float *y, float *out) {}";
  auto silent = CudaJitKernel::compile_source(idle,o);
  auto unwritten = rejects<std::runtime_error>([&] { device_run(silent,"idle kernel"); },"a kernel that writes nothing");
  check(unwritten.find("not written") != std::string::npos,"poisoned output catches a kernel that writes nothing");

  {
    ScopedDriverProbe probe;
    auto before = probe.counters();
    auto unbound = rejects_exactly<std::invalid_argument>([&] { k.run(); },"run before bind_input","cuda jit: ");
    check(unbound.find("input binding 0 has no tensor") != std::string::npos,"run names the unbound input");
    check(probe.counters().calls == before.calls,"unbound run rejects before driver work");
  }
  k.bind_input(0,std::span<const float>(x)); k.bind_input(1,std::span<const float>(y));
  equal_bits(k.run(),expected,"host run after bind_input");
  k.reset_inputs();
  rejects<std::invalid_argument>([&] { k.run(); },"run after reset_inputs");

  const CudaSourceKernel reverse{
      "extern \"C\" __global__ void reverse(const float *x, float *out) {\n"
      "  extern __shared__ float tile[];\n"
      "  unsigned t = threadIdx.x, base = blockIdx.x * blockDim.x;\n"
      "  tile[t] = x[base + t];\n  __syncthreads();\n"
      "  out[base + t] = tile[blockDim.x - 1 - t];\n}\n",
      "reverse", {{128}}, {128}, 2, 64, 64 * sizeof(float)};
  auto r = CudaJitKernel::compile_source(reverse,o);
  auto rin = c.allocate({128}), rout = c.allocate({128});
  rin.upload(std::span<const float>(x.data(),128));
  auto reversed = poisoned(128,"shared memory kernel",[&](std::span<float> host) {
    rout.upload(host); r.run_device(std::vector<CudaDeviceInput>{{0,&rin}},rout); rout.download(host);
  });
  std::vector<float> flipped(128);
  for (size_t i = 0; i < 128; ++i) flipped[i] = x[i / 64 * 64 + 63 - i % 64];
  equal_bits(reversed,flipped,"dynamic shared memory sized by shared_bytes");

  auto broken = axpy; broken.source.insert(broken.source.find("if (i"),"out[0] = undefined_name;\n");
  auto log = rejects_exactly<std::runtime_error>([&] { CudaJitKernel::compile_source(broken,o); },
                                                 "NVRTC syntax error","cuda jit: nvrtcCompileProgram");
  check(log.find("undefined_name") != std::string::npos,"NVRTC error carries its log");

  auto mangled = axpy; mangled.source.erase(0,std::string("extern \"C\" ").size());
  auto missing = rejects_exactly<std::invalid_argument>([&] { CudaJitKernel::compile_source(mangled,o); },
                                                        "entry without C linkage","cuda jit: ");
  check(missing.find("extern \"C\" __global__ function axpy") != std::string::npos,"missing entry is named");
  equal_bits(device_run(CudaJitKernel::compile_source(axpy,o),"after missing entry"),expected,
             "a missing entry leaves the context usable");

  auto fewer = axpy; fewer.inputs.pop_back();
  auto integer = fewer;
  integer.source = "extern \"C\" __global__ void axpy(int n, float *out) { if (threadIdx.x < n) out[threadIdx.x] = 1.0f; }";
  auto wide = fewer;
  wide.source = "extern \"C\" __global__ void axpy(const float *x, double *out) { out[threadIdx.x] = x[threadIdx.x]; }";
  for (const auto &[name, refused, pointers] : {std::tuple{"fewer buffers than parameters", fewer, "2 float pointers"},
                                                std::tuple{"an integer parameter", integer, "2 float pointers"},
                                                std::tuple{"a double pointer", wide, "2 float pointers"}}) {
    auto log = rejects_exactly<std::runtime_error>([&] { CudaJitKernel::compile_source(refused,o); },
                                                   name,"cuda jit: nvrtcCompileProgram");
    check(log.find(std::string("axpy must take ") + pointers + ": one per input, then the output") != std::string::npos,
          std::string(name) + " is refused by NVRTC: " + log);
  }
  auto macro = axpy;
  macro.source = "#define KERNEL(name) extern \"C\" __global__ void name /* entry */ "
                 "(const float *x, const float *y, float *out)\nKERNEL(axpy) " +
                 axpy.source.substr(axpy.source.find('{'));
  equal_bits(device_run(CudaJitKernel::compile_source(macro,o),"macro entry"),expected,
             "an entry defined through a macro runs");
  auto macros = axpy;
  macros.source = "#define N 300\n#define T float\n#define F 2.0f\n#define P x\n#define value 1\n"
                  "extern \"C\" __global__ void axpy(const T *P, const T *y, T *out) {\n"
                  "  int i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < N) out[i] = F * P[i] + y[i];\n}\n";
  equal_bits(device_run(CudaJitKernel::compile_source(macros,o),"common macro names"),expected,
             "macros named N, T, F, P and value leave the appended check intact");

  auto bounded = axpy; bounded.source.replace(bounded.source.find("void"),4,"__launch_bounds__(64) void");
  auto statics = reverse;
  statics.source.replace(statics.source.find("extern __shared__"),std::string("extern __shared__ float tile[];").size(),
                         "__shared__ float tile[8256];");
  statics.shared_bytes = 32 * 1024;
  for (const auto &[name, refused] : {std::pair{"block above __launch_bounds__", bounded},
                                      std::pair{"static and dynamic shared memory", statics}}) {
    auto limit = rejects_exactly<std::invalid_argument>([&] { CudaJitKernel::compile_source(refused,o); },
                                                        name,"cuda jit: launch " + refused.entry);
    check(limit.find("loaded-function limits") != std::string::npos,std::string(name) + " is refused by the device");
  }

  auto go = o; go.graphs = true;
  auto graphed = CudaJitKernel::compile_source(axpy,go);
  equal_bits(device_run(graphed,"graph replay"),expected,"graph replays of a hand-written kernel");
  check(graphed.graphs().replays == 2,"both checked runs replayed the graph");

  auto cached = o; cached.compile_cache_directory = nvrtc_cache;
  check(!CudaJitKernel::compile_source(axpy,cached).timings().nvrtc_cache_hit,"first compile fills the PTX cache");
  auto hit = CudaJitKernel::compile_source(axpy,cached);
  check(hit.timings().nvrtc_cache_hit,"second compile loads cached PTX");
  equal_bits(device_run(hit,"cached PTX"),expected,"cached PTX runs the hand-written kernel");
}
static void cross_product(bool retain, bool sharing) {
  auto g = chain(); auto c = CudaContext::create();
  CudaJitOptions o; o.context = c; o.reuse_device_buffers = retain; o.reuse_scratch = sharing;
  std::optional<CudaJitKernel> k(CudaJitKernel::compile(g,o));
  const auto info = k->scratch_info();
  check(info.verified_access == sharing && info.logical_bytes == 48 &&
        info.physical_bytes == (sharing ? 32u : 48u) && info.allocations == (sharing ? 2u : 3u),
        "sharing/retention planned storage");
  Inputs inputs(c,g); auto out = c.allocate(g.bindings.back().shape);
  ScopedDriverProbe probe; auto before = probe.counters();
  for (int i = 0; i < 3; ++i) k->run_device(inputs.args,out);
  auto after = probe.counters();
  check(delta(before,after,DriverCall::Allocate) == info.allocations * (retain ? 1 : 3),"resident allocation retention count");
  check(delta(before,after,DriverCall::Free) == info.allocations * (retain ? 0 : 3),"resident scratch freed once per physical slot");
  check((retain ? delta(before,after,DriverCall::GraphLaunch) == 3 && delta(before,after,DriverCall::Launch) == 0
                : delta(before,after,DriverCall::Launch) == 3 * g.launches.size() && delta(before,after,DriverCall::GraphLaunch) == 0) &&
        delta(before,after,DriverCall::EventSync) == 0 &&
        delta(before,after,DriverCall::HtoD) == 0 && delta(before,after,DriverCall::DtoH) == 0 &&
        after.htod_bytes == 0 && after.dtoh_bytes == 0,"repeated resident launches have no hidden transfers");
  equal_bits(download(out),std::vector<float>(4,37.0f),"resident shared values");
  check(k->timings().upload_ms == 0 && k->timings().download_ms == 0,"resident transfer timing reset");
  auto before_destroy = probe.counters(); k.reset(); auto after_destroy = probe.counters();
  check(delta(before_destroy,after_destroy,DriverCall::Free) == (retain ? info.allocations : 0),"retained scratch destruction frees slots once");
  check(delta(before_destroy,after_destroy,DriverCall::ContextDestroy) == 0,"kernel does not destroy shared context");
  equal_bits(download(out),std::vector<float>(4,37.0f),"output survives producer destruction");
}
static void host_observation() {
  auto a = tensor({3},{1,2,3});
  auto c = CudaContext::create(); CudaJitOptions o; o.context = c; o.reuse_scratch = true;
  auto k = CudaJitKernel::compile(a+tensor(2.0f),{genType::CUDA},o);
  Inputs inputs(c,k.generated()); auto out = c.allocate({3});
  const auto index = input_index(k.generated(),a);
  std::vector<float> replacement{7,8,9}; k.bind_input(index,std::span<const float>(replacement));
  a->values()[0] = 100;
  k.run_device(inputs.args,out); equal_bits(download(out),{3,4,5},"resident sees uploaded snapshot not host mutation");
  {
    ScopedDriverProbe probe; equal_bits(k.run(),{9,10,11},"host replacement survives resident call");
    auto p = probe.counters();
    check(calls(p,DriverCall::HtoD) == 1 && calls(p,DriverCall::DtoH) == 1 &&
          p.htod_bytes == 12 && p.dtoh_bytes == 12,"host run actual current uploads and download");
  }
  replacement[1] = 20;
  k.run_device(inputs.args,out);
  equal_bits(k.run(),{9,22,11},"borrowed mutation observed after device run");
  k.reset_inputs(); equal_bits(k.run(),{102,4,5},"reset returns to mutated original");
  auto owner = tensor({3},{4,5,6}); k.bind_input(index,owner);
  owner->shape = {1,3};
  k.run_device(inputs.args,out); equal_bits(download(out),{3,4,5},"resident never validates host replacement storage");
  rejects<std::invalid_argument>([&] { k.run(); },"host still validates malformed replacement");
  owner->shape = {3}; equal_bits(k.run(),{6,7,8},"owned replacement observed");
  a->shape = {1,3};
  k.reset_inputs(); k.run_device(inputs.args,out);
  rejects<std::invalid_argument>([&] { k.run(); },"host validates original after resident call");
  a->shape = {3};
  std::vector<float> fresh{11,12,13}; inputs.buffers[0].upload(fresh);
  k.run_device(inputs.args,out); equal_bits(download(out),{13,14,15},"explicit upload updates resident snapshot");
}
static void faults(bool retain, bool sharing) {
  auto c = CudaContext::create(); auto g = chain();
  CudaJitOptions o; o.context = c; o.reuse_device_buffers = retain; o.reuse_scratch = sharing;
  o.graphs = false; o.timing = true;
  auto k = CudaJitKernel::compile(g,o); auto peer = CudaJitKernel::compile(g,o);
  Inputs inputs(c,g); auto out = c.allocate(g.bindings.back().shape);
  std::vector<float> sentinel(4,99); out.upload(sentinel);
  ScopedDriverProbe probe;
  probe.fail_on(FaultPoint::Allocation,2);
  auto before = probe.counters();
  rejects<std::runtime_error>([&] { k.run_device(inputs.args,out); },"injected scratch OOM");
  auto after = probe.counters();
  check(delta(before,after,DriverCall::Allocate) == 1 && delta(before,after,DriverCall::Free) == 1 &&
        delta(before,after,DriverCall::Launch) == 0 && after.injected_failures == 1,
        "OOM checkpoint preserves actual-call accounting and rollback");
  check(out.initialized(),"OOM before submission preserves readiness");
  equal_bits(download(out),sentinel,"OOM preserves output contents");
  peer.run_device(inputs.args,out); equal_bits(download(out),std::vector<float>(4,37),"peer recovers after OOM");
  probe.fail_on(FaultPoint::Launch,2); before = probe.counters();
  rejects<std::runtime_error>([&] { k.run_device(inputs.args,out); },"injected recoverable launch failure");
  after = probe.counters();
  check(delta(before,after,DriverCall::Launch) == 1 && after.injected_failures == 2,
        "launch checkpoint counts only actual submitted launches");
  check(delta(before,after,DriverCall::StreamSync) >= 1,"recoverable submission failure drains queued work");
  check(!out.initialized(),"submitted failure invalidates output");
  rejects<std::logic_error>([&] { download(out); },"failed output cannot download");
  peer.run_device(inputs.args,out); equal_bits(download(out),std::vector<float>(4,37),"recoverable launch failure does not poison peers");
  k.run_device(inputs.args,out); equal_bits(download(out),std::vector<float>(4,37),"failed kernel can recover");
  probe.fail_on(FaultPoint::ExecutionSync); before = probe.counters();
  rejects<std::runtime_error>([&] { k.run_device(inputs.args,out); },"injected fatal execution failure");
  after = probe.counters();
  check(delta(before,after,DriverCall::EventSync) == 1 && delta(before,after,DriverCall::StreamSync) >= 1,
        "fatal synthetic failure follows a real execution drain");
  check(!out.initialized() && after.injected_failures == 3,"fatal failure invalidates output");
  before = probe.counters();
  rejects<std::runtime_error>([&] { peer.run_device(inputs.args,out); },"shared context poisoned peer");
  rejects<std::runtime_error>([&] { inputs.buffers[0].upload(std::vector<float>(148,1)); },"shared poison reaches buffers");
  rejects<std::runtime_error>([&] { c.allocate({1}); },"shared poison reaches context");
  after = probe.counters();
  check(delta(before,after,DriverCall::Launch) == 0 && delta(before,after,DriverCall::Allocate) == 0 &&
        delta(before,after,DriverCall::HtoD) == 0,"poison rejects before more GPU work");
  auto other = CudaContext::create(); auto healthy = other.allocate({1});
  healthy.upload(std::vector<float>{7}); equal_bits(download(healthy),{7},"fatal poison is context-local");
}
static void chaining_and_lifetime() {
  std::optional<CudaDeviceBuffer> survivor;
  ScopedDriverProbe probe;
  {
    auto c = CudaContext::create(); CudaJitOptions o; o.context = c;
    auto a = tensor({3},{1,2,3});
    auto first = CudaJitKernel::compile(a+tensor(2.0f),{genType::CUDA},o);
    auto second = CudaJitKernel::compile(a*tensor(3.0f),{genType::CUDA},o);
    Inputs inputs(c,first.generated()); auto middle = c.allocate({3}); survivor.emplace(c.allocate({3}));
    CudaDeviceInput next[] = {{input_index(second.generated(),a),&middle}};
    auto before = probe.counters();
    for (int i = 0; i < 2; ++i) {
      first.run_device(inputs.args,middle); second.run_device(next,*survivor);
    }
    auto after = probe.counters();
    check(delta(before,after,DriverCall::HtoD) == 0 && delta(before,after,DriverCall::DtoH) == 0 &&
          delta(before,after,DriverCall::EventSync) == 0 && delta(before,after,DriverCall::StreamSync) == 0 &&
          delta(before,after,DriverCall::GraphLaunch) == 4 && delta(before,after,DriverCall::Launch) == 0,
          "resident kernel chaining has no transfers or host syncs");
    equal_bits(download(*survivor),{9,12,15},"chained values");
  }
  check(calls(probe.counters(),DriverCall::ContextCreate) == 1 &&
        calls(probe.counters(),DriverCall::ContextDestroy) == 0 &&
        calls(probe.counters(),DriverCall::ModuleLoad) == 2 &&
        calls(probe.counters(),DriverCall::ModuleUnload) == 2,"buffers outlive kernel and context handles");
  equal_bits(download(*survivor),{9,12,15},"survivor after all public owners destroyed");
  survivor.reset();
  check(calls(probe.counters(),DriverCall::ContextDestroy) == 1 &&
        calls(probe.counters(),DriverCall::Allocate) == calls(probe.counters(),DriverCall::Free),
        "last owner destroys shared context and frees every allocation once");
}
static void numeric_residency(bool retain, bool sharing) {
  auto c = CudaContext::create(); CudaJitOptions o; o.context = c;
  o.reuse_device_buffers = retain; o.reuse_scratch = sharing;
  std::map<std::string,size_t> expected;
  for (const char *kind : {"sum","mean","min","max"})
    for (const char *layout : {"suffix","prefix","middle_keepdims"})
      expected[std::string("strict_") + kind + "_specials_" + layout] = 2;
  for (const char *name : {"strict_matmul_order_specials","strict_mixed_matmul_reductions",
                           "strict_reduce_of_reduce","strict_mean_empty_domain"}) expected[name] = 2;
  for (const char *name : {"schedule_no_fma","schedule_cancellation","schedule_subnormal","schedule_signed_zero",
                           "schedule_nonfinite","schedule_k0_bias_right","schedule_batch_bias_left"}) expected[name] = 1;
  std::map<std::string,size_t> ran;
  auto run = [&](const NumericCase &test, const GeneratedKernel &g) {
    auto k = CudaJitKernel::compile(g,o); Inputs inputs(c,g); auto out = c.allocate(g.bindings.back().shape);
    auto actual = poisoned(g.bindings.back().numel, test.name, [&](std::span<float> host) {
      out.upload(host); k.run_device(inputs.args,out); out.download(host);
    });
    equal_bits(actual,test.ref(test.inputs).values,test.name);
    ++ran[test.name];
  };
  for (const auto &test : strict_schedule_cases()) {
    if (!expected.count(test.numeric.name)) continue;
    for (bool tile : {false, true}) {
      auto tensors = host_inputs(test.numeric);
      GenerateOptions scalar{genType::CUDA}; scalar.schedule = ScheduleMode::Baseline;
      auto g = generate(test.numeric.build(tensors),scalar);
      if (tile)
        check(force_test_schedule(g,cuda_reduction_tile()) == test.cuda_tiles,
              test.numeric.name + " forced tiled reductions");
      run(test.numeric,g);
    }
  }
  for (const auto &test : schedule_cases()) {
    if (!expected.count(test.numeric.name)) continue;
    auto tensors = host_inputs(test.numeric);
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
    run(test.numeric,force_test_tiles(generate(test.numeric.build(tensors),go)));
  }
  for (const auto &[name,runs] : expected)
    check(ran[name] == runs,name + " resident runs: " + std::to_string(ran[name]) + " of " + std::to_string(runs));
}
static void one_output_residency() {
  auto c = CudaContext::create(); CudaJitOptions o; o.context = c;
  std::map<std::string,size_t> expected;
  for (const char *name : {"one_sum_1","one_sum_7","one_sum_4095","one_sum_4096","one_sum_4097",
                           "one_sum_order","one_sum_nan_tail","one_sum_infinities_boundary",
                           "one_sum_signed_zero","one_mean_signed_zero","one_sum_subnormal","one_mean_odd",
                           "one_mean_pow2_keepdims","one_sum_nonadjacent_keepdims","one_min_1",
                           "one_min_tie_boundary","one_max_tie_boundary","one_max_nan_boundary",
                           "one_mean_sqrt_epilogue","one_sum_noncommutative_epilogue","one_sum_permuted",
                           "one_sum_random_terms","one_mean_fused_short","one_sum_fused_nonadjacent"})
    expected[name] = 1;
  std::map<std::string,size_t> ran;
  auto run = [&](const GeneratedKernel &g, const std::string &what) {
    auto k = CudaJitKernel::compile(g,o); Inputs inputs(c,g); auto out = c.allocate(g.bindings.back().shape);
    return poisoned(g.bindings.back().numel, what, [&](std::span<float> host) {
      out.upload(host); k.run_device(inputs.args,out); out.download(host);
    });
  };
  for (const auto &test : one_output_cases()) {
    const auto &name = test.numeric.name;
    auto tensors = host_inputs(test.numeric);
    auto root = test.numeric.build(tensors);
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Baseline;
    auto baseline = generate(root,go);
    for (const auto &l : baseline.launches)
      check(l.schedule.kind == ScheduleKind::Scalar && l.block_x == 256,name + " Baseline scalar256");
    go.schedule = ScheduleMode::Default;
    auto selected = generate(root,go);
    check(groups_steps(selected.plan.stages.back().schedule) == test.tree &&
          selected.launches.back().output_numel == 1,name + " Default folds 32 or more terms as a tree");
    const auto want = run(baseline,name + " Baseline");
    equal_bits(want,test.numeric.ref(test.numeric.inputs).values,name + " Baseline host reference");
    equal_bits(run(strict_sums(selected),name + " strict sums"),want,name + " strict sums versus Baseline");
    const auto got = run(selected,name + " Default");
    check(got.size() == 1 && want.size() == 1,name + " one output");
    if (test.reorder == 0 || !std::isfinite(want[0]))
      equal_bits(got,want,name + " Default versus Baseline");
    else
      check(std::fabs(double(got[0]) - want[0]) <= test.reorder + 4 * 0x1p-24 * std::fabs(double(want[0])),
            name + " Default within its reordering bound of Baseline");
    ++ran[name];
  }
  check(ran.size() == expected.size(),"one-output cases are all listed");
  for (const auto &[name,runs] : expected)
    check(ran[name] == runs,name + " one-output runs: " + std::to_string(ran[name]) + " of " + std::to_string(runs));
}
static void contexts() {
  check(current_context() == nullptr,"context tests start empty");
  {
    CallerContexts caller;
    {
      ScopedDriverProbe probe;
      auto c = CudaContext::create(); caller.preserved("logical context create");
      auto a = tensor({3},{1,2,3}); auto g = generate(a+tensor(2.0f),{genType::CUDA});
      CudaJitOptions o; o.context = c;
      auto k = CudaJitKernel::compile(g,o); caller.preserved("shared compile");
      Inputs inputs(c,g); auto out = c.allocate({3}); caller.preserved("allocate and upload");
      k.run_device(inputs.args,out); caller.preserved("resident success");
      equal_bits(download(out),{3,4,5},"stack download"); caller.preserved("download");
      rejects<std::invalid_argument>([&] { k.run_device({},out); },"stack validation failure");
      caller.preserved("validation failure");
      auto invalid = g; invalid.source = "invalid CUDA source !!!";
      rejects<std::runtime_error>([&] { CudaJitKernel::compile(invalid,o); },"recoverable compile failure");
      caller.preserved("compile failure");
      probe.fail_on(FaultPoint::Launch);
      rejects<std::runtime_error>([&] { k.run_device(inputs.args,out); },"stack launch failure");
      caller.preserved("launch failure");
      k.run_device(inputs.args,out); caller.preserved("launch recovery");
      auto destination = c.allocate({3}); destination = std::move(out);
      caller.preserved("move-assignment cleanup");
      destination = std::move(destination); c = std::move(c); k = std::move(k);
      caller.preserved("all self-moves");
      std::exception_ptr error;
      std::thread worker([kernel=std::move(k),context=std::move(c),buffer=std::move(destination),
                          &error]() mutable {
        try {
          CallerContexts nested;
          {
            ScopedDriverProbe local_probe;
            auto moved = std::move(kernel); auto moved_context = std::move(context);
            auto moved_buffer = std::move(buffer);
            auto g = moved.generated(); Inputs in(moved_context,g);
            moved.run_device(in.args,moved_buffer);
            equal_bits(download(moved_buffer),{3,4,5},"cross-thread resident values");
            nested.preserved("cross-thread resident success");
            moved_buffer = std::move(moved_buffer); moved = std::move(moved);
            nested.preserved("cross-thread self move");
          }
          nested.preserved("cross-thread destruction");
        } catch (...) { error = std::current_exception(); }
      });
      worker.join(); if (error) std::rethrow_exception(error);
      caller.preserved("origin after cross-thread moves");
      {
        auto isolated = CudaContext::create(); CudaJitOptions fault_options;
        fault_options.context = isolated; fault_options.timing = true;
        auto staged = chain(); auto failing = CudaJitKernel::compile(staged,fault_options);
        Inputs fin(isolated,staged); auto fout = isolated.allocate(staged.bindings.back().shape);
        probe.fail_on(FaultPoint::Allocation);
        rejects<std::runtime_error>([&] { failing.run_device(fin.args,fout); },"stack allocation failure");
        caller.preserved("allocation failure");
        failing.run_device(fin.args,fout);
        probe.fail_on(FaultPoint::ExecutionSync);
        rejects<std::runtime_error>([&] { failing.run_device(fin.args,fout); },"stack fatal execution failure");
        caller.preserved("fatal execution failure");
      }
      caller.preserved("poisoned owners destruction");
    }
    caller.preserved("shared owner destruction");
  }
  check(current_context() == nullptr,"context tests restore empty caller stack");
}
static void qualified_inputs(bool retain, bool sharing) {
  HostTensor h{{17,17}, std::vector<float>(17 * 17)};
  for (size_t i = 0; i < h.values.size(); ++i) h.values[i] = float(i % 7) - 3.0f;
  auto a = std::make_shared<Tensor>(h.shape,h.values);
  auto b = std::make_shared<Tensor>(h.shape,h.values);
  auto c = CudaContext::create();
  auto input = c.allocate(h.shape); input.upload(h.values);
  for (int path = 0; path < 5; ++path) {
    auto graph = path == 0 ? a + b : path == 1 ? matmul(a,b) :
                 path == 2 ? sum(a,{1}) : path == 3 ? sum(a + b,{1}) : matmul(a,a);
    auto expected = path == 0 ? host_binary('+',h,h) :
                    path == 1 || path == 4 ? host_matmul(h,h) :
                    host_reduce(path == 2 ? h : host_binary('+',h,h),ReduceKind::Sum,{1},false);
    auto g = generate(graph,{genType::CUDA});
    if (path == 3) g = kernel_detail::render_plan(unfused(g.plan,genType::CUDA),{genType::CUDA});
    if (path == 1 || path == 4) g = force_test_tiles(std::move(g));
    if (path == 2 || path == 3)
      check(force_test_schedule(g,cuda_reduction_tile()) == 1,"qualified tiled reduction selected");
    if (path == 1 || path == 4)
      check(tiled_schedule(g.launches.back().schedule),"qualified tiled matmul selected");
    CudaJitOptions o; o.context = c; o.reuse_device_buffers = retain; o.reuse_scratch = sharing;
    auto k = CudaJitKernel::compile(g,o);
    auto output = c.allocate(g.bindings.back().shape);
    std::vector<CudaDeviceInput> args;
    for (const auto &binding : g.bindings)
      if (binding.role == BufferRole::Input) args.push_back({binding.argument_index,&input});
    for (int repeat = 0; repeat < 2; ++repeat) {
      k.run_device(args,output);
      equal_bits(download(output),expected.values,"qualified shared/repeated input path " + std::to_string(path));
    }
  }
}
static std::vector<float> values(const std::shared_ptr<Tensor> &t) {
  return {t->values().begin(), t->values().end()};
}
static void host_train_step() {
  struct Model {
    std::shared_ptr<Tensor> x = zeros({64,256}), w = zeros({256,4}), b = zeros({4});
    nn::SGD sgd{std::vector<std::shared_ptr<Tensor>>{w,b},0.05f};
    std::shared_ptr<Tensor> loss = [&] { auto y = matmul(x,w) + b; return mean(y * y); }();
    Model() {
      for (int i = 0; i < w->numel(); ++i) w->values()[i] = 0.01f * float(i % 17) - 0.08f;
      for (int i = 0; i < b->numel(); ++i) b->values()[i] = 0.25f * float(i);
    }
    void batch(int call) {
      for (int i = 0; i < x->numel(); ++i) x->values()[i] = std::sin(0.37f * float(i) + float(call));
    }
  };
  Model host, resident;
  const CompileOptions options{Device::cuda()};
  auto step = host.sgd.compile(host.loss,options);
  auto reference = nn::compile_resident(resident.sgd,resident.loss,options);
  const uint64_t changing_bytes = (host.x->numel() + host.w->numel() + host.b->numel()) * sizeof(float);
  std::vector<float> losses;
  for (int call = 0; call < 6; ++call) {
    host.batch(call); resident.batch(call);
    ScopedDriverProbe probe;
    const float loss = step();
    const auto p = probe.counters();
    const uint64_t expected = changing_bytes + (call ? 0 : sizeof(float));
    check(p.htod_bytes == expected,"host step uploads each changed array once, call " +
          std::to_string(call) + ": " + std::to_string(p.htod_bytes) + " != " +
          std::to_string(expected) + " bytes");
    losses.push_back(loss);
    equal_bits({reference()},{loss},"host step loss equals resident, call " + std::to_string(call));
    reference.download_state();
    equal_bits(values(host.w),values(resident.w),"host step weight equals resident, call " + std::to_string(call));
    equal_bits(values(host.b),values(resident.b),"host step bias equals resident, call " + std::to_string(call));
  }
  check(losses.back() < losses.front(),"host step trains");
  {
    Model failing, fresh;
    auto failing_step = failing.sgd.compile(failing.loss,options);
    auto fresh_step = fresh.sgd.compile(fresh.loss,options);
    failing.batch(0); fresh.batch(0);
    const auto w = values(failing.w), b = values(failing.b);
    {
      ScopedDriverProbe probe; probe.fail_on(FaultPoint::ProgramDownload,3);
      rejects<std::runtime_error>([&] { failing_step(); },"host step download failure");
      check(probe.counters().injected_failures == 1,"host step reached the injected download failure");
    }
    equal_bits(values(failing.w),w,"failed download leaves the weight unchanged");
    equal_bits(values(failing.b),b,"failed download leaves the bias unchanged");
    const float retried = failing_step();
    equal_bits({retried},{fresh_step()},"retried host step loss equals a fresh step");
    equal_bits(values(failing.w),values(fresh.w),"retried host step weight equals a fresh step");
    equal_bits(values(failing.b),values(fresh.b),"retried host step bias equals a fresh step");
  }
  {
    Model llvm;
    CompileOptions mismatched{Device::cuda(0)}; mismatched.backend = Backend::LLVM;
    const auto message = rejects<std::invalid_argument>(
        [&] { llvm.sgd.compile(llvm.loss,mismatched); },"host step rejects LLVM on CUDA");
    check(message.find("cannot run on") != std::string::npos,"LLVM on CUDA rejects with Kernel::compile's message: " + message);
  }
  nn::SGD other({zeros({4})});
  CompileOptions transient{Device::cuda()}; transient.cuda.reuse_device_buffers = false;
  rejects<std::invalid_argument>([&] { other.compile(sum(other.parameters()[0]),transient); },
                                "host step rejects non-persistent CUDA buffers");
}
int main(int argc, char **argv) {
  try {
    bool required = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else if (std::string(argv[i]) == "--nvrtc-cache" && i + 1 < argc)
        nvrtc_cache = std::filesystem::path(argv[++i]) /
            ("run-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
      else throw std::invalid_argument("unknown argument: " + std::string(argv[i]));
    }
    if (nvrtc_cache.empty()) throw std::invalid_argument("missing --nvrtc-cache <directory>");
    struct Cleanup {
      ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(nvrtc_cache,ignored); }
    } cleanup;
    auto available = CudaJitKernel::availability();
    if (!available.available) { std::cout << available.reason << '\n'; return required ? 1 : 77; }
    poison_device_memory(true);
    buffers(); descriptors(); unread_and_empty(); provenance_and_unread(); host_observation(); chaining_and_lifetime(); contexts();
    batched_host_launches();
    source_kernels();
    one_output_residency();
    host_train_step();
    for (bool retain : {false,true}) for (bool sharing : {false,true}) {
      empty_output_with_scratch(retain,sharing);
      qualified_inputs(retain,sharing);
      cross_product(retain,sharing); faults(retain,sharing); numeric_residency(retain,sharing);
    }
    std::cout << "CUDA residency: " << checks << " checks passed\n"; return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA residency failure after " << checks << " checks: " << e.what() << '\n'; return 1;
  }
}
