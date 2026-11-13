#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "support/check.hpp"
#include "support/numeric_cases.hpp"
#include "support/schedule_cases.hpp"
#include "support/strict_sums.hpp"
#include "backends/cuda/driver_compat.hpp"
#include "compiler/kernel_internal.hpp"
#include "frontend/resident_training.hpp"
#include <bit>
#include <climits>
#include <cmath>
#include <exception>
#include <iostream>
#include <map>
#include <optional>
#include <thread>
#include <type_traits>

using namespace cuda_detail::test;
static void equal_bits(const std::vector<float> &a, const std::vector<float> &b, const std::string &name) {
  check(a.size() == b.size(),name + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),name + " element " + std::to_string(i));
}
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
// Hardware coverage for the diagnostic API, excluded from GPU-free test runs.
static void batched_host_launches() {
  ScopedDriverProbe probe;
  auto generated = chain();
  auto kernel = CudaJitKernel::compile(generated);
  auto expected = kernel.run();
  std::vector<float> output(expected.size());
  // Each batch reads new bytes with the same row sums, so it must upload.
  std::vector<float> input(148, 1.0f);
  for (const auto &b : generated.bindings)
    if (b.role == BufferRole::Input) kernel.bind_input(b.argument_index, std::span<const float>(input));
  for (size_t repetitions : {size_t(1), size_t(3)}) {
    input[0] = input[0] == 2.0f ? 0.0f : 2.0f;
    input[1] = 2.0f - input[0];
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
          "batch synchronizes once at event completion plus upload and final cleanup");
    check(kernel.timings().execution_ms >= 0 && kernel.timings().stage_ms.empty(),
          "batch exposes total event timing without per-stage events");
  }
  auto before = probe.counters();
  rejects<std::invalid_argument>([&] { kernel.run_batched_into(output,0); },"zero batch repetitions");
  rejects<std::invalid_argument>([&] { kernel.run_batched_into(output,1000001); },"excessive batch repetitions");
  check(probe.counters().calls == before.calls,"invalid batch does not call the driver");
  probe.fail_on(FaultPoint::Launch,generated.launches.size() + 1);
  rejects<std::runtime_error>([&] { kernel.run_batched_into(output,3); },"failure inside later batch repetition");
  kernel.run_batched_into(output,3);
  equal_bits(output,expected,"batch recovers after a launch submission failure");
  for (int mode = 0; mode < 3; ++mode) {
    CudaJitOptions options;
    options.graphs = mode == 0;
    options.stage_timing = mode == 1;
    options.tune.enabled = mode == 2;
    auto unsupported = CudaJitKernel::compile(generated,options);
    auto before_invalid = probe.counters();
    rejects<std::invalid_argument>([&] { unsupported.run_batched_into(output,1); },
                                  "unsupported batch execution mode");
    check(probe.counters().calls == before_invalid.calls,"unsupported batch does not call the driver");
  }
}
static void driver(CUresult result, const char *api) {
  if (result == CUDA_SUCCESS) return;
  const char *name = nullptr; cuGetErrorName(result,&name);
  throw std::runtime_error(std::string(api) + ": " + (name ? name : "CUDA error"));
}
static CUcontext current_context() {
  CUcontext c = nullptr; driver(cuCtxGetCurrent(&c),"cuCtxGetCurrent"); return c;
}
struct CallerContexts {
  CUcontext previous = nullptr, a = nullptr, b = nullptr;
  CallerContexts() {
    previous = current_context();
    CUdevice device; driver(cuDeviceGet(&device,0),"cuDeviceGet");
    try {
      driver(cuda_detail::create_context(&a,0,device),"cuCtxCreate A");
      driver(cuda_detail::create_context(&b,0,device),"cuCtxCreate B");
    } catch (...) { if (b) cuCtxDestroy(b); if (a) cuCtxDestroy(a); throw; }
  }
  ~CallerContexts() noexcept { if (b) cuCtxDestroy(b); if (a) cuCtxDestroy(a); }
  void preserved(const std::string &what) const {
    check(current_context() == b,what + " current B");
    CUcontext p = nullptr; driver(cuCtxPopCurrent(&p),"cuCtxPopCurrent B");
    check(p == b && current_context() == a,what + " A below B");
    driver(cuCtxPopCurrent(&p),"cuCtxPopCurrent A");
    check(p == a && current_context() == previous,what + " entire caller stack");
    driver(cuCtxPushCurrent(a),"cuCtxPushCurrent A");
    driver(cuCtxPushCurrent(b),"cuCtxPushCurrent B");
  }
};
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
    check(calls(p,DriverCall::Launch) == g.launches.size() && !calls(p,DriverCall::HtoD) &&
          !calls(p,DriverCall::DtoH),"K0 launches without copies");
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
    o.reuse_device_buffers = retain; o.reuse_scratch = sharing;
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
    check(out.initialized() && delta(before,after,DriverCall::Launch) == 1,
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
  check(delta(before,after,DriverCall::Launch) == 3 * g.launches.size() &&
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
          delta(before,after,DriverCall::Launch) == 4,"resident kernel chaining has no transfers");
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
  // Independent inventory: runs per case, so a case that is renamed, removed or
  // skipped fails here instead of shrinking the matrix.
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
    // Baseline's scalar stages, then the 32x32 tile wherever it is legal.
    for (bool tile : {false, true}) {
      auto tensors = host_inputs(test.numeric);
      GenerateOptions scalar{genType::CUDA}; scalar.schedule = ScheduleMode::Baseline;
      auto g = generate(test.numeric.build(tensors),scalar);
      if (tile)
        check(force_test_schedule(g,cuda_reduction_schedule()) == test.cuda_tiles,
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
// Independent inventory: a renamed or skipped case fails here.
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
    // Default's partition and fusion with the terms back in index order.
    equal_bits(run(strict_sums(selected),name + " strict sums"),want,name + " strict sums versus Baseline");
    const auto got = run(selected,name + " Default");
    check(got.size() == 1 && want.size() == 1,name + " one output");
    if (test.reorder == 0 || !std::isfinite(want[0]))
      equal_bits(got,want,name + " Default versus Baseline");
    else
      // 4 ulp for the division and epilogue rounding of the moved sum.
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
        fault_options.context = isolated;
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
// Use the same device allocation for distinct input bindings, including tiled
// operands. A repeated Tensor operand also exercises one binding loaded twice.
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
    // The tile reads a stored a + b, not a fused prologue.
    if (path == 3) g = kernel_detail::render_plan(unfused(g.plan,genType::CUDA),{genType::CUDA});
    if (path == 1 || path == 4) g = force_test_tiles(std::move(g));
    if (path == 2 || path == 3)
      check(force_test_schedule(g,cuda_reduction_schedule()) == 1,"qualified tiled reduction selected");
    if (path == 1 || path == 4)
      check(g.launches.back().schedule.kind == ScheduleKind::CudaMatmul,"qualified tiled matmul selected");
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
// One host step computes the loss, gradients and updates together, so each
// array it reads crosses to the GPU at most once per call. The batch and the
// updated parameters change every call; the learning rate uploads only once.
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
    // The batch download copies the loss, then w's update, then b's: failing
    // the third follows a successful weight copy.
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
  CompileOptions tuning{Device::cuda()}; tuning.cuda.tune.enabled = true;
  rejects<std::invalid_argument>([&] { other.compile(sum(other.parameters()[0]),tuning); },"host step rejects CUDA tuning");
  CompileOptions transient{Device::cuda()}; transient.cuda.reuse_device_buffers = false;
  rejects<std::invalid_argument>([&] { other.compile(sum(other.parameters()[0]),transient); },
                                "host step rejects non-persistent CUDA buffers");
}
int main(int argc, char **argv) {
  try {
    bool required = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else throw std::invalid_argument("unknown argument: " + std::string(argv[i]));
    }
    auto available = CudaJitKernel::availability();
    if (!available.available) { std::cout << available.reason << '\n'; return required ? 1 : 77; }
    buffers(); descriptors(); unread_and_empty(); provenance_and_unread(); host_observation(); chaining_and_lifetime(); contexts();
    batched_host_launches();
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
