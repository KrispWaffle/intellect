#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "backends/cuda/tune_test.hpp"
#include "backends/cuda/tune_cache.hpp"
#include "support/check.hpp"
#include "support/schedule_cases.hpp"
#include "backends/cuda/driver_compat.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <string>

using namespace cuda_detail::test;
using namespace std::chrono_literals;
static size_t measured = 0, cache_hits = 0;
static void equal_bits(const std::vector<float> &a, const std::vector<float> &b,
                       const std::string &name, bool nan_equal = true) {
  check(a.size() == b.size(),name + " size");
  for (size_t i = 0; i < a.size(); ++i)
    check((nan_equal && std::isnan(a[i]) && std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i]) == std::bit_cast<uint32_t>(b[i]),
          name + " element " + std::to_string(i));
}
static uint64_t calls(const DriverCounters &c, DriverCall which) {
  return c.calls[static_cast<size_t>(which)];
}
static uint64_t delta(const DriverCounters &a, const DriverCounters &b, DriverCall which) {
  return calls(b,which) - calls(a,which);
}
static uint64_t visits(const TuneCounters &c, TuneCheckpoint p) {
  return c.checkpoints[static_cast<size_t>(p)];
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
  void preserved(const std::string &name) const {
    check(current_context() == b,name + " current B");
    CUcontext popped = nullptr; driver(cuCtxPopCurrent(&popped),"pop B");
    check(popped == b && current_context() == a,name + " A below B");
    driver(cuCtxPopCurrent(&popped),"pop A");
    check(popped == a && current_context() == previous,name + " entire caller stack");
    driver(cuCtxPushCurrent(a),"push A"); driver(cuCtxPushCurrent(b),"push B");
  }
};
static CudaJitOptions options(bool sharing = false) {
  CudaJitOptions o; o.reuse_scratch = sharing; o.tune.enabled = true;
  o.tune.budget = 5000ms; return o;
}
static NumericCase basic(int tag, std::vector<int> a = {3,17}, std::vector<int> b = {17,5}) {
  HostRandom rng(179 + tag);
  const float bias = static_cast<float>(tag) / 32.0f;
  return {"tune_" + std::to_string(tag), {host_random(rng,a),host_random(rng,b)},
          [bias](const Tensors &t) { return matmul(t[0],t[1]) + tensor(bias); },
          [bias](const Hosts &h) { return host_binary('+',host_matmul(h[0],h[1]),host_scalar(bias)); }};
}
struct Fixture {
  NumericCase numeric;
  Tensors tensors;
  GeneratedKernel generated;
  explicit Fixture(NumericCase c, ScheduleMode mode = ScheduleMode::Default)
      : numeric(std::move(c)), tensors(host_inputs(numeric)) {
    GenerateOptions go{genType::CUDA}; go.optimize = false; go.schedule = mode;
    generated = generate(numeric.build(tensors),go);
  }
  std::vector<float> expected() const { return numeric.ref(numeric.inputs).values; }
};
struct Inputs {
  std::vector<CudaDeviceBuffer> buffers;
  std::vector<CudaDeviceInput> args;
  std::vector<std::vector<float>> original;
  Inputs(const CudaContext &c, const GeneratedKernel &g) {
    buffers.reserve(g.bindings.size());
    for (const auto &b : g.bindings) if (b.role == BufferRole::Input) {
      const auto p = b.input->values().data();
      original.emplace_back();
      if (b.numel) original.back().assign(p,p + b.numel);
      buffers.push_back(c.allocate(b.shape)); buffers.back().upload(original.back());
    }
    size_t i = 0;
    for (const auto &b : g.bindings) if (b.role == BufferRole::Input)
      args.push_back({b.argument_index,&buffers[i++]});
  }
};
static std::vector<float> download(const CudaDeviceBuffer &b) {
  std::vector<float> v(b.numel()); b.download(v); return v;
}
static bool same_schedule(const StageSchedule &a, const StageSchedule &b) {
  return a.kind == b.kind && a.tile_m == b.tile_m && a.tile_n == b.tile_n &&
         a.tile_k == b.tile_k && a.output_block == b.output_block &&
         a.reduction_chunk == b.reduction_chunk;
}
static bool tiled(const GeneratedKernel &g) {
  for (const auto &l : g.launches) if (l.schedule.kind == ScheduleKind::CudaMatmul) return true;
  return false;
}
static void no_trials(const TuneCounters &c, const std::string &name, bool publication = false) {
  check(!c.candidate_compiles && !c.validation_runs && !c.warmups && !c.samples &&
        !c.trial_executions && c.publications == static_cast<uint64_t>(publication),name + " no optional trials");
  check(!c.live_trial_bytes && !c.peak_trial_bytes && !c.host_staging_bytes,
        name + " no optional workspace");
}
static void bounds(const TuneCounters &c, const std::string &name) {
  check(c.candidate_compiles <= 2 && c.peak_modules <= 3,name + " compile/module bounds");
  check(c.validation_runs <= 4 && c.warmups <= 2 && c.samples <= 6 &&
        c.trial_executions <= 12 && c.warmups + c.samples <= 8,name + " trial bounds");
  check(c.peak_trial_bytes <= 64u * 1024u * 1024u &&
        c.host_staging_bytes <= 64u * 1024u * 1024u,name + " byte bounds");
  check(!c.live_trial_bytes && !c.host_staging_bytes,name + " trial workspace released");
}
static void no_leaks(const TuneCounters &t, const DriverCounters &d, const std::string &name) {
  bounds(t,name);
  check(!t.live_modules,name + " no abandoned modules");
  check(calls(d,DriverCall::Allocate) == calls(d,DriverCall::Free),name + " every allocation freed");
  check(calls(d,DriverCall::ModuleLoad) == calls(d,DriverCall::ModuleUnload),name + " every module unloaded");
}
static void complete(const CudaJitKernel &k, const TuneCounters &c, bool tile, const std::string &name) {
  const auto &t = k.tuning();
  check(t.state == CudaTuneState::Measured,name + " measured");
  check(t.extra_compiles == c.candidate_compiles && t.validation_runs == c.validation_runs,
        name + " reported actual work");
  check(c.validation_runs >= 2 && c.warmups == 2 && c.samples == 6 &&
        c.trial_executions == c.validation_runs + 8,name + " complete bounded comparison");
  check(c.publications == 1 && c.reservations == 1,name + " one publication and lease");
  check(c.sample_tile16 == std::array<bool,6>{true,false,false,true,true,false},
        name + " T/S S/T T/S sample order");
  check(t.measurements.size() == 2,name + " two medians");
  for (const auto &m : t.measurements)
    check(m.samples == 3 && std::isfinite(m.execution_ms) && m.execution_ms >= 0,name + " finite three-sample median");
  check(!t.budget_exceeded && std::isfinite(t.elapsed_ms) && t.elapsed_ms >= 0,name + " finite active budget");
  check(tiled(k.generated()) == tile,name + " selected schedule");
  bounds(c,name); ++measured;
}
static void terminal(CudaJitKernel &k, ScopedTuneProbe &probe, const std::vector<float> &expected,
                     const std::string &name) {
  const auto before = probe.counters(); const auto state = k.tuning().state;
  equal_bits(k.run(),expected,name + " repeat output");
  const auto after = probe.counters();
  check(k.tuning().state == state && after.candidate_compiles == before.candidate_compiles &&
        after.generations == before.generations && after.reservations == before.reservations &&
        after.trial_executions == before.trial_executions && after.cache_lookups == before.cache_lookups,
        name + " terminal attempt never retries");
}
static void disabled_and_skipped() {
  CallerContexts caller;
  for (bool enabled : {false,true}) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(enabled ? 2 : 1)); auto o = options(); o.tune.enabled = enabled;
      if (enabled) o.tune.budget = 0ms;
      auto k = CudaJitKernel::compile(f.generated,o);
      if (!enabled) check(k.tuning().state == CudaTuneState::Disabled,"disabled compile state");
      equal_bits(k.run(),f.expected(),"disabled/zero miss values");
      check(k.tuning().state == (enabled ? CudaTuneState::Fallback : CudaTuneState::Disabled),
            "disabled/zero miss terminal state");
      auto c = tune.counters(); no_trials(c,"disabled/zero miss");
      check(!c.generations && !visits(c,TuneCheckpoint::BeforeSnapshot),"disabled/zero no optional generation/snapshot");
      if (!enabled) check(!c.cache_lookups && !k.scratch_info().verified_access,"disabled no cache or optional verification");
      check(calls(d.counters(),DriverCall::Compile) == 1,"disabled/zero single mandatory compile");
      caller.preserved("disabled/zero execution");
    }
    no_leaks(tune.counters(),d.counters(),"disabled/zero destruction");
  }
  Fixture f(basic(3));
  for (bool enabled : {false,true}) for (auto budget : {-1ms,5001ms}) {
    auto o = options(); o.tune.enabled = enabled; o.tune.budget = budget;
    ScopedDriverProbe d;
    rejects<std::invalid_argument>([&] { CudaJitKernel::compile(f.generated,o); },"invalid budget");
    check(!calls(d.counters(),DriverCall::Compile) && !calls(d.counters(),DriverCall::ModuleLoad),
          "invalid budget rejects before compiler"); caller.preserved("invalid budget");
  }
  {
    ScopedTuneProbe tune;
    rejects<std::logic_error>([] { ScopedTuneProbe nested; },"nested tune probe");
    rejects<std::invalid_argument>([&] { tune.advance_clock(TuneCheckpoint::Begin,-1ms); },"negative probe clock");
    rejects<std::invalid_argument>([&] { tune.fail_candidate_compile(0); },"zero compile occurrence");
  }
  std::vector<NumericCase> excluded;
  for (const auto &c : schedule_cases())
    if (c.numeric.name == "schedule_vector_lhs" || c.numeric.name == "schedule_vector_rhs" ||
        c.numeric.name == "schedule_k0" || c.numeric.name == "schedule_m0" ||
        c.numeric.name == "schedule_n0" || c.numeric.name == "schedule_batch0") excluded.push_back(c.numeric);
  excluded.push_back({"elementwise", {{{3},{1,2,3}}},
      [](const Tensors &t) { return t[0] + tensor(2.0f); },
      [](const Hosts &h) { return host_binary('+',h[0],host_scalar(2.0f)); }});
  for (const auto &c : excluded) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(c); auto k = CudaJitKernel::compile(f.generated,options());
      check(k.tuning().state == CudaTuneState::Skipped,"ineligible skipped " + c.name);
      equal_bits(k.run(),f.expected(),c.name); no_trials(tune.counters(),c.name);
      check(!tune.counters().cache_lookups,"ineligible no cache");
      if (f.generated.launches.empty()) check(!calls(d.counters(),DriverCall::ContextCreate) &&
          !calls(d.counters(),DriverCall::ModuleLoad) && !calls(d.counters(),DriverCall::Launch),"empty stays lazy");
      caller.preserved(c.name);
    }
    no_leaks(tune.counters(),d.counters(),c.name);
  }
  for (bool manual : {false,true}) {
    ScopedTuneProbe tune; Fixture f(basic(manual ? 5 : 4));
    if (manual) f.generated.plan = {};
    else f.generated.source += "\n";
    auto k = CudaJitKernel::compile(f.generated,options(true));
    check(k.tuning().state == CudaTuneState::Skipped && !k.scratch_info().verified_access,
          "manual/changed source not authorized");
    check(k.generated().source == f.generated.source,"manual/changed source preserved");
    equal_bits(k.run(),f.expected(),"manual/changed source execution");
    no_trials(tune.counters(),"manual/changed");
    check(!tune.counters().cache_lookups && !tune.counters().generations,"unverified source no key/cache/candidates");
    caller.preserved("manual/changed source");
  }
}
static void selection_and_cache() {
  struct Trial { int tag; std::array<double,6> samples; bool tile; double scalar, tiled; };
  const Trial trials[] = {
    {10,{1,2,2,1,1,2},true,2,1},
    {11,{2,2,2,2,2,2},false,2,2},
    {12,{0.995,1,1,0.995,0.995,1},false,1,0.995},
    {13,{0.98,1,1,0.98,0.98,1},true,1,0.98},
    {14,{0,0,0,0,0,0},false,0,0},
    {15,{0,1,1,0,0,1},true,1,0},
    {16,{10,9,1,1,2,3},true,3,2},
    {20,{0.99,1,1,0.99,0.99,1},true,1,0.99},
    {21,{1,0,0,1,1,0},false,0,1}
  };
  CallerContexts caller;
  for (const auto &t : trials) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(t.tag)); tune.sample_durations(t.samples);
      auto k = CudaJitKernel::compile(f.generated,options());
      check(k.tuning().state == CudaTuneState::Pending,"fresh sample fixture pending");
      equal_bits(k.run(),f.expected(),"sample selection values");
      complete(k,tune.counters(),t.tile,"script " + std::to_string(t.tag));
      check(calls(d.counters(),DriverCall::Launch) ==
            (tune.counters().trial_executions + 1) * k.generated().launches.size(),
            "private trials followed by exactly one final requested execution");
      for (const auto &m : k.tuning().measurements)
        check(m.execution_ms == (m.tile16 ? t.tiled : t.scalar),"median uses execution order");
      check(calls(d.counters(),DriverCall::Compile) == 1 + tune.counters().candidate_compiles,
            "actual mandatory and candidate NVRTC calls");
      terminal(k,tune,f.expected(),"measured"); caller.preserved("measured selection");
    }
    no_leaks(tune.counters(),d.counters(),"selection"); caller.preserved("selection destruction");
  }
  // Names, values and context handles are deliberately different, but the key is the same.
  for (auto budget : {0ms,5000ms}) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(10));
      for (auto &h : f.numeric.inputs) for (float &v : h.values) v *= -0.5f;
      for (size_t i = 0; i < f.tensors.size(); ++i)
        std::copy(f.numeric.inputs[i].values.begin(),f.numeric.inputs[i].values.end(),f.tensors[i]->values().begin());
      f.generated.kernel_name = "different_cache_name";
      render_test_plan(f.generated);
      auto o = options(); o.tune.budget = budget; o.context = CudaContext::create();
      auto k = CudaJitKernel::compile(f.generated,o);
      check(k.tuning().state == CudaTuneState::CacheHit && tiled(k.generated()),"fresh context/value/name cache hit");
      check(k.tuning().measurements.empty() && !k.tuning().extra_compiles && !k.tuning().validation_runs,
            "cache hit reports no old trial work");
      equal_bits(k.run(),f.expected(),"cache module regenerated for current inputs/name");
      auto c = tune.counters(); no_trials(c,"cache hit",true);
      check(c.cache_lookups == 1 && c.cache_hits == 1 && !c.reservations &&
            calls(d.counters(),DriverCall::Compile) == 1 && calls(d.counters(),DriverCall::ModuleLoad) == 1,
            "cache hit exactly one selected compile/load and zero trials");
      check(k.generated().kernel_name == "different_cache_name" &&
            k.generated().launches[0].entry_name.find("different_cache_name") == 0,"cached entry names regenerated");
      caller.preserved("cache hit"); ++cache_hits;
    }
    no_leaks(tune.counters(),d.counters(),"cache hit");
  }
  for (double bad : {-1.0,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}) {
    ScopedTuneProbe tune; Fixture f(basic(bad < 0 ? 17 : std::isnan(bad) ? 18 : 19));
    tune.sample_durations({bad,1,1,1,1,1});
    auto k = CudaJitKernel::compile(f.generated,options()); equal_bits(k.run(),f.expected(),"invalid sample fallback");
    check(k.tuning().state == CudaTuneState::Fallback && k.tuning().measurements.empty() &&
          !tune.counters().publications,"invalid sample terminal without publication");
    terminal(k,tune,f.expected(),"invalid sample"); caller.preserved("invalid sample");
  }
}
static NumericCase sharing_case(int tag) {
  auto c = basic(tag,{4,17},{17,5});
  auto build = c.build; auto ref = c.ref;
  c.build = [build](const Tensors &t) {
    auto v = build(t); for (int i = 0; i < 4; ++i) v = sum(v,{1},true); return v;
  };
  c.ref = [ref](const Hosts &h) {
    auto v = ref(h); for (int i = 0; i < 4; ++i) v = host_reduce(v,ReduceKind::Sum,{1},true); return v;
  };
  return c;
}
static void sharing_and_frozen() {
  CallerContexts caller;
  for (bool sharing : {false,true}) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(sharing_case(30)); auto o = options(sharing); tune.sample_durations({1,2,2,1,1,2});
      auto k = CudaJitKernel::compile(f.generated,o);
      check(k.tuning().state == CudaTuneState::Pending && k.scratch_info().verified_access,
            "tuning verifies independently of scratch sharing");
      auto before = k.scratch_info();
      check(sharing ? before.physical_bytes < before.logical_bytes : before.physical_bytes == before.logical_bytes,
            "verification does not silently enable sharing");
      equal_bits(k.run(),f.expected(),"shared versus distinct independent reference");
      complete(k,tune.counters(),true,"sharing");
      check(tune.counters().validation_runs == (sharing ? 4u : 2u),"distinct scalar reference plus mapping validation");
      terminal(k,tune,f.expected(),"sharing"); caller.preserved("sharing");
    }
    no_leaks(tune.counters(),d.counters(),"sharing");
  }
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(31)); auto k = CudaJitKernel::compile(f.generated,options());
      const auto expected = f.expected();
      f.generated.plan.root->shape = {-1}; f.generated.plan.root->src.clear();
      for (auto &s : f.generated.plan.stages) { s.schedule = {}; s.read_buffers.clear(); }
      k.generated().plan.root->shape = {-7}; k.generated().plan.root->src.clear();
      for (const auto &s : k.generated().plan.stages) if (s.compute) s.compute->shape = {-3};
      tune.sample_durations({1,2,2,1,1,2});
      equal_bits(k.run(),expected,"frozen candidates ignore original/public mutation");
      complete(k,tune.counters(),true,"frozen semantics");
      check(k.generated().plan.root->shape == std::vector<int>({3,5}),"selected public plan is a valid independent clone");
      k.generated().plan.root->shape = {-9}; k.generated().plan.root->src.clear();
      equal_bits(k.run(),expected,"selected executable ignores presentation mutation");
      caller.preserved("frozen graph");
    }
    no_leaks(tune.counters(),d.counters(),"frozen graph");
  }
  {
    ScopedTuneProbe tune; Fixture fresh(basic(31));
    auto k = CudaJitKernel::compile(fresh.generated,options());
    check(k.tuning().state == CudaTuneState::CacheHit && tiled(k.generated()),"frozen key survives both public mutations");
    equal_bits(k.run(),fresh.expected(),"frozen key fresh graph execution"); no_trials(tune.counters(),"frozen hit",true); ++cache_hits;
  }
}
static Fixture mixed(int tag) {
  HostRandom rng(tag);
  NumericCase c{"mixed", {host_random(rng,{3,17}),host_random(rng,{17,7}),
                         host_random(rng,{7,5}),host_random(rng,{3,37})},
      [tag](const Tensors &t) { return sum(matmul(matmul(t[0],t[1]),t[2]),{1},true) +
                                      mean(t[3],{1},true) + tensor(static_cast<float>(tag)); },
      [tag](const Hosts &h) { return host_binary('+',host_binary('+',
          host_reduce(host_matmul(host_matmul(h[0],h[1]),h[2]),ReduceKind::Sum,{1},true),
          host_reduce(h[3],ReduceKind::Mean,{1},true)),host_scalar(static_cast<float>(tag))); }};
  // This fixture exercises fixed unfused reductions while only matmuls are
  // tuned: the sum in the 32x32 tile and the mean's three outputs in one block
  // of the scalar path. Start from Baseline so row epilogues remain separate.
  Fixture f(std::move(c), ScheduleMode::Baseline); size_t mm = 0;
  for (auto &s : f.generated.plan.stages) {
    if (s.compute && s.compute->op == Op::MATMUL && ++mm == 2) s.schedule = {ScheduleKind::CudaMatmul,16,16,16};
    if (s.compute && s.compute->op == Op::REDUCE) {
      if (s.compute->reduction.kind == ReduceKind::Sum) s.schedule = cuda_reduction_schedule();
      else s.schedule = {ScheduleKind::Scalar,0,0,0,0,0,{{TransformKind::Local,0,3}}};
    }
  }
  check(mm == 2,"mixed fallback has two matmuls"); render_test_plan(f.generated); return f;
}
static void mixed_fallback() {
  CallerContexts caller;
  for (bool mismatch : {false,true}) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      auto f = mixed(mismatch ? 41 : 40); auto k = CudaJitKernel::compile(f.generated,options(true));
      if (mismatch) tune.force_mismatch(); else tune.sample_durations({2,1,1,2,2,1});
      equal_bits(k.run(),f.expected(),"mixed matmul and fixed reduction values");
      if (mismatch) {
        check(k.tuning().state == CudaTuneState::Fallback && !tune.counters().publications &&
              tune.counters().forced_mismatches == 1,"mixed mismatch preserves original fallback");
        for (size_t i = 0; i < f.generated.launches.size(); ++i)
          check(same_schedule(k.generated().launches[i].schedule,f.generated.launches[i].schedule),"mixed original tuples preserved");
      } else {
        complete(k,tune.counters(),false,"mixed complete");
        check(tune.counters().candidate_compiles == 2 && tune.counters().peak_modules == 3,
              "mixed fallback needs exactly two extra compiles and three live modules");
      }
      for (size_t i = 0; i < f.generated.launches.size(); ++i)
        if (f.generated.launches[i].schedule.kind == ScheduleKind::CudaReduction ||
            block_local(f.generated.launches[i].schedule))
          check(same_schedule(k.generated().launches[i].schedule,f.generated.launches[i].schedule),"fixed reductions preserved");
      terminal(k,tune,f.expected(),"mixed"); caller.preserved("mixed");
    }
    no_leaks(tune.counters(),d.counters(),"mixed"); caller.preserved("mixed destruction");
  }
}
static void argument_admission() {
  CallerContexts caller; ScopedTuneProbe tune; ScopedDriverProbe d;
  Fixture f(basic(50,{3,17},{17,17})); auto o = options(); o.context = CudaContext::create();
  auto k = CudaJitKernel::compile(f.generated,o); Inputs in(*o.context,f.generated);
  auto out = o.context->allocate(f.generated.bindings.back().shape);
  std::vector<float> sentinel(out.numel(),91); out.upload(sentinel);
  auto before = tune.counters();
  rejects<std::invalid_argument>([&] { k.run_into({}); },"pending short host output");
  k.bind_input(in.args[0].argument_index,std::span<const float>(in.original[0]));
  rejects<std::invalid_argument>([&] { k.run_into(std::span<float>(in.original[0])); },"pending host alias");
  rejects<std::invalid_argument>([&] { k.run_device({},out); },"pending missing resident input");
  auto args = in.args; args.push_back(args[0]);
  rejects<std::invalid_argument>([&] { k.run_device(args,out); },"pending duplicate descriptor");
  rejects<std::invalid_argument>([&] { k.run_device(in.args,in.buffers[0]); },"pending resident output alias");
  check(k.tuning().state == CudaTuneState::Pending && tune.counters().trial_executions == before.trial_executions &&
        tune.counters().generations == before.generations && !tune.counters().reservations,
        "argument rejection leaves Pending and attempt unconsumed");
  check(out.initialized(),"pending invalid arguments preserve ready output");
  equal_bits(download(out),sentinel,"pending argument validation leaves output unchanged");
  tune.sample_durations({1,2,2,1,1,2}); k.run_device(in.args,out);
  equal_bits(download(out),f.expected(),"first admitted resident call"); complete(k,tune.counters(),true,"admitted");
  auto after = tune.counters(); auto transfers = d.counters();
  k.run_device(in.args,out);
  check(tune.counters().trial_executions == after.trial_executions &&
        delta(transfers,d.counters(),DriverCall::Launch) == k.generated().launches.size(),"later resident call only final execution");
  caller.preserved("argument admission");
}
static void budget_boundaries() {
  const TuneCheckpoint points[] = {TuneCheckpoint::Begin,TuneCheckpoint::BeforeGeneration,
    TuneCheckpoint::AfterGeneration,TuneCheckpoint::BeforeCompile,TuneCheckpoint::AfterCompile,
    TuneCheckpoint::BeforeAllocate,TuneCheckpoint::AfterAllocate,TuneCheckpoint::BeforeSnapshot,
    TuneCheckpoint::AfterSnapshot,TuneCheckpoint::BeforeValidation,TuneCheckpoint::AfterValidation,
    TuneCheckpoint::BeforeWarmup,TuneCheckpoint::AfterWarmup,TuneCheckpoint::BeforeSample,
    TuneCheckpoint::AfterSample,TuneCheckpoint::BeforeCleanup,TuneCheckpoint::AfterCleanup};
  int tag = 60;
  CallerContexts caller;
  for (auto p : points) for (size_t occurrence : {1u,2u,6u}) {
    bool second = p == TuneCheckpoint::AfterGeneration || p == TuneCheckpoint::AfterAllocate ||
                  p == TuneCheckpoint::AfterValidation;
    if (occurrence != 1 && !(occurrence == 2 && second) &&
        !(occurrence == 6 && p == TuneCheckpoint::AfterSample)) continue;
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(tag++)); tune.advance_clock(p,6000ms,occurrence);
      auto k = CudaJitKernel::compile(f.generated,options());
      equal_bits(k.run(),f.expected(),"budget fallback final values");
      const auto c = tune.counters(); const auto &info = k.tuning();
      check(visits(c,p) >= occurrence,"budget reaches named checkpoint occurrence");
      check(info.state == CudaTuneState::Fallback && info.budget_exceeded &&
            info.elapsed_ms >= 6000 && info.measurements.empty() && !c.publications,
            "budget overrun terminal, no partial winner");
      check(!tiled(k.generated()),"budget keeps original scalar fallback");
      if (p == TuneCheckpoint::Begin || p == TuneCheckpoint::BeforeGeneration)
        check(!c.generations && !c.candidate_compiles && !c.trial_executions,"pre-generation budget stops optional work");
      if (p == TuneCheckpoint::BeforeCompile)
        check(!c.candidate_compiles && !c.trial_executions,"pre-compile budget stops compile");
      if (p == TuneCheckpoint::AfterCompile)
        check(c.candidate_compiles == 1 && !c.trial_executions,"post-compile budget counts real returned compile");
      if (p == TuneCheckpoint::BeforeValidation)
        check(!c.validation_runs,"pre-validation budget does not submit validation");
      if (p == TuneCheckpoint::AfterAllocate && occurrence == 2)
        check(c.peak_trial_bytes > 0,"post-device-allocation overrun releases real private allocation");
      if (p == TuneCheckpoint::AfterValidation)
        check(c.validation_runs == occurrence,"post-validation budget counts drained run");
      if (p == TuneCheckpoint::BeforeSample)
        check(!c.samples,"pre-sample budget does not submit sample");
      if (p == TuneCheckpoint::AfterSample)
        check(c.samples == occurrence,"post-sample budget counts drained sample");
      terminal(k,tune,f.expected(),"over budget"); caller.preserved("budget checkpoint");
      // An unsuccessful attempt must not leave a decision for a future compilation.
      auto fresh = CudaJitKernel::compile(f.generated,options());
      check(fresh.tuning().state == CudaTuneState::Pending,"budget did not cache partial result");
    }
    no_leaks(tune.counters(),d.counters(),"budget destruction"); caller.preserved("budget destruction");
  }
}
static void recoverable_and_busy() {
  CallerContexts caller;
  for (int failure = 0; failure < 4; ++failure) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      auto f = failure == 3 ? mixed(93) : Fixture(basic(90 + failure));
      auto o = options(); o.context = CudaContext::create();
      auto k = CudaJitKernel::compile(f.generated,o);
      Inputs in(*o.context,f.generated); auto out = o.context->allocate(f.generated.bindings.back().shape);
      out.upload(std::vector<float>(out.numel(),91));
      if (failure == 0) tune.fail_candidate_compile();
      if (failure == 1) tune.force_mismatch();
      if (failure == 2) d.fail_on(FaultPoint::Allocation);
      if (failure == 3) tune.fail_candidate_compile(2);
      auto before = d.counters(); k.run_device(in.args,out); auto after = d.counters();
      equal_bits(download(out),f.expected(),"recoverable optional failure final execution");
      const auto c = tune.counters();
      check(k.tuning().state == CudaTuneState::Fallback && k.tuning().measurements.empty() && !c.publications,
            "recoverable failure terminal fallback");
      if (failure == 0) check(c.injected_compile_failures == 1 && c.candidate_compiles == 1 &&
          !delta(before,after,DriverCall::Compile),"pre-NVRTC failure counts attempt not driver compile");
      if (failure == 1) check(c.forced_mismatches == 1 && c.validation_runs >= 2,"mismatch after actual reference and candidate drain");
      if (failure == 2) check(after.injected_failures == 1,"actual private allocation OOM injected");
      if (failure == 3) check(c.injected_compile_failures == 1 && c.candidate_compiles == 2 &&
          delta(before,after,DriverCall::Compile) == 1,"second candidate compile failure preserves first module cleanup");
      bounds(c,"recoverable");
      terminal(k,tune,f.expected(),"recoverable");
      auto peer_options = o; peer_options.tune.enabled = false;
      auto peer = CudaJitKernel::compile(f.generated,peer_options);
      equal_bits(peer.run(),f.expected(),"healthy peer after optional failure");
      auto fresh = CudaJitKernel::compile(f.generated,o);
      check(fresh.tuning().state == CudaTuneState::Pending,"failed tuning never cached");
      caller.preserved("recoverable failure");
    }
    no_leaks(tune.counters(),d.counters(),"recoverable destruction"); caller.preserved("recoverable destruction");
  }
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      CUdevice device; driver(cuDeviceGet(&device,0),"cuDeviceGet"); CUuuid uuid{};
      driver(cuDeviceGetUuid(&uuid,device),"cuDeviceGetUuid");
      cuda_detail::CudaDeviceIdentity id{}; std::memcpy(id.data(),uuid.bytes,id.size());
      cuda_detail::CudaSemanticKey dummy{{0x7a,0x19,0x83}};
      auto lease = cuda_detail::cuda_tune_cache().try_begin(dummy,id);
      check(lease.has_value(),"test reserves real device nonblocking lease");
      Fixture f(basic(94)); auto k = CudaJitKernel::compile(f.generated,options());
      equal_bits(k.run(),f.expected(),"busy device fallback");
      check(k.tuning().state == CudaTuneState::Fallback,"busy device terminal");
      no_trials(tune.counters(),"busy device"); lease.reset();
      terminal(k,tune,f.expected(),"released busy device still terminal"); caller.preserved("busy lease");
    }
    no_leaks(tune.counters(),d.counters(),"busy destruction");
  }
  {
    ScopedTuneProbe tune;
    Fixture f(basic(95)); auto pending = CudaJitKernel::compile(f.generated,options());
    auto winner = CudaJitKernel::compile(f.generated,options()); tune.sample_durations({1,2,2,1,1,2});
    equal_bits(winner.run(),f.expected(),"intervening publication");
    const auto before = tune.counters(); equal_bits(pending.run(),f.expected(),"pending after another publication");
    const auto after = tune.counters();
    check(pending.tuning().state == CudaTuneState::Fallback && after.candidate_compiles == before.candidate_compiles &&
          after.trial_executions == before.trial_executions && after.cache_hits == before.cache_hits,
          "Pending does not acquire late cache-hit compilation path");
    terminal(pending,tune,f.expected(),"late publication fallback"); caller.preserved("late publication");
  }
}
static void resident_snapshot_and_isolation() {
  CallerContexts caller;
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(100)); auto o = options(true); o.context = CudaContext::create();
      auto k = CudaJitKernel::compile(f.generated,o); Inputs in(*o.context,f.generated);
      auto out = o.context->allocate(f.generated.bindings.back().shape); out.upload(std::vector<float>(out.numel(),93));
      const auto original_shape = f.tensors[0]->shape;
      std::fill_n(f.tensors[0]->values().begin(),f.numeric.inputs[0].values.size(),37.0f);
      f.tensors[0]->shape = {17};
      Hosts changed = f.numeric.inputs;
      for (float &v : changed[0].values) v *= 0.5f;
      k.bind_input(in.args[0].argument_index,std::span<const float>(changed[0].values));
      tune.sample_durations({1,2,2,1,1,2}); auto before = d.counters();
      k.run_device(in.args,out); auto after = d.counters();
      equal_bits(download(out),f.expected(),"resident uses admitted device snapshot, no host Tensor validation");
      check(after.dtod_bytes - before.dtod_bytes >= in.buffers[0].byte_size() + in.buffers[1].byte_size(),
            "resident private snapshot copies actual inputs DtoD");
      complete(k,tune.counters(),true,"resident");
      for (size_t i = 0; i < in.buffers.size(); ++i)
        equal_bits(download(in.buffers[i]),in.original[i],"resident input bits untouched",false);
      f.tensors[0]->shape = original_shape;
      before = d.counters(); equal_bits(k.run(),f.numeric.ref(changed).values,"host replacement after resident tuning");
      after = d.counters();
      size_t bytes = 0; for (const auto &h : changed) bytes += h.values.size() * sizeof(float);
      check(after.htod_bytes - before.htod_bytes == bytes && !delta(before,after,DriverCall::DtoD),
            "host call uploads current replacements once without new private copies");
      changed[0].values[0] += 2; equal_bits(k.run(),f.numeric.ref(changed).values,"fresh borrowed values after tuned resident");
      caller.preserved("resident snapshot");
    }
    no_leaks(tune.counters(),d.counters(),"resident snapshot destruction");
  }
  // A first-validation drain failure occurs before the final submission can touch caller output.
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(101)); auto o = options(); o.context = CudaContext::create();
      auto k = CudaJitKernel::compile(f.generated,o);
      auto peer_options = o; peer_options.tune.enabled = false;
      auto peer = CudaJitKernel::compile(f.generated,peer_options);
      Inputs in(*o.context,f.generated); auto out = o.context->allocate(f.generated.bindings.back().shape);
      const std::vector<float> sentinel(out.numel(),97); out.upload(sentinel);
      d.fail_on(FaultPoint::ExecutionSync); auto before = d.counters();
      rejects<std::runtime_error>([&] { k.run_device(in.args,out); },"fatal private validation drain");
      const auto after = d.counters();
      check(out.initialized(),"private fatal trial does not invalidate public output readiness");
      check(delta(before,after,DriverCall::EventSync) == 1 && delta(before,after,DriverCall::StreamSync) >= 1,
            "fatal optional error follows actual drain");
      check(!tune.counters().publications,"fatal trial never publishes fallback/winner");
      before = d.counters();
      rejects<std::runtime_error>([&] { peer.run_device(in.args,out); },"fatal tuning poison reaches peer");
      rejects<std::runtime_error>([&] { download(out); },"fatal tuning poison reaches public output");
      rejects<std::runtime_error>([&] { o.context->allocate({1}); },"fatal tuning poison reaches context");
      check(!delta(before,d.counters(),DriverCall::Launch),"poison forbids later GPU submission");
      caller.preserved("fatal tuning poison");
    }
    no_leaks(tune.counters(),d.counters(),"fatal tuning destruction"); caller.preserved("poisoned owner destruction");
  }
  // Force final scratch allocation to fail only after private trials have been skipped.
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(sharing_case(102)); auto o = options(); o.context = CudaContext::create();
      auto k = CudaJitKernel::compile(f.generated,o); Inputs in(*o.context,f.generated);
      auto out = o.context->allocate(f.generated.bindings.back().shape);
      const std::vector<float> sentinel(out.numel(),99); out.upload(sentinel);
      tune.advance_clock(TuneCheckpoint::Begin,6000ms); d.fail_on(FaultPoint::Allocation);
      rejects<std::runtime_error>([&] { k.run_device(in.args,out); },"final allocation before submission");
      check(out.initialized(),"pre-final allocation failure preserves ready output");
      equal_bits(download(out),sentinel,"pre-final allocation failure leaves public contents unchanged");
      check(k.tuning().state == CudaTuneState::Fallback,"failed final call retains terminal tune state");
      terminal(k,tune,f.expected(),"final allocation recovery"); caller.preserved("final allocation failure");
    }
    no_leaks(tune.counters(),d.counters(),"final allocation destruction");
  }
}
static void numeric_candidates() {
  CallerContexts caller;
  const std::vector<std::string> names = {"schedule_tile_15","schedule_tile_17","schedule_batch_lhs",
      "schedule_batch_rhs","schedule_batch_broadcast","schedule_batch_bias_left","schedule_batch_bias_right",
      "schedule_bias_1_left","schedule_bias_1_right","schedule_no_fma","schedule_cancellation",
      "schedule_subnormal","schedule_signed_zero","schedule_nonfinite"};
  size_t cases = 0;
  for (const auto &test : schedule_cases()) {
    if (std::find(names.begin(),names.end(),test.numeric.name) == names.end()) continue;
    auto c = test.numeric;
    // Separate otherwise identical numeric graphs without changing their strict results.
    auto build = c.build; auto ref = c.ref; const size_t zeros = ++cases;
    c.build = [build,zeros](const Tensors &t) {
      auto v = build(t); for (size_t i = 0; i < zeros; ++i) v = v - tensor(0.0f); return v;
    };
    c.ref = [ref,zeros](const Hosts &h) {
      auto v = ref(h); for (size_t i = 0; i < zeros; ++i) v = host_binary('-',v,host_scalar(0.0f)); return v;
    };
    // Noncanonical NaN payloads make input-preservation comparisons stricter than output comparisons.
    if (c.name == "schedule_nonfinite") c.inputs[0].values[30 + 14] = std::bit_cast<float>(0x7fc12345u);
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(std::move(c)); auto o = options(cases % 2 != 0); o.context = CudaContext::create();
      tune.sample_durations({1,2,2,1,1,2});
      auto k = CudaJitKernel::compile(f.generated,o);
      check(k.tuning().state == CudaTuneState::Pending,"strict numeric fixture uses new semantic key");
      Inputs in(*o.context,f.generated); auto out = o.context->allocate(f.generated.bindings.back().shape);
      k.run_device(in.args,out); equal_bits(download(out),f.expected(),f.numeric.name);
      complete(k,tune.counters(),true,f.numeric.name);
      for (size_t i = 0; i < in.buffers.size(); ++i)
        equal_bits(download(in.buffers[i]),in.original[i],f.numeric.name + " exact input payload",false);
      check(k.generated().launches.size() == f.generated.launches.size(),"candidate keeps partition/fusion");
      caller.preserved(f.numeric.name);
    }
    no_leaks(tune.counters(),d.counters(),"numeric destruction"); caller.preserved("numeric destruction");
  }
  check(cases == names.size(),"all strict numeric candidate fixtures found");
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      Fixture f(basic(110)); f.generated = force_test_tiles(std::move(f.generated));
      tune.sample_durations({2,1,1,2,2,1}); auto k = CudaJitKernel::compile(f.generated,options());
      equal_bits(k.run(),f.expected(),"tile fallback selects scalar"); complete(k,tune.counters(),false,"tile fallback");
      check(tune.counters().candidate_compiles == 1 && tune.counters().peak_modules == 2,
            "requested tile module reused, no redundant candidate compile");
    }
    no_leaks(tune.counters(),d.counters(),"tile fallback destruction");
  }
}
static void admission_limits() {
  CallerContexts caller;
  {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      auto c = basic(120,{2,3},{3,2}); auto build = c.build; auto ref = c.ref;
      c.build = [build](const Tensors &t) {
        auto v = build(t); for (int i = 0; i < 65; ++i) v = sum(v,{1},true); return v;
      };
      c.ref = [ref](const Hosts &h) {
        auto v = ref(h); for (int i = 0; i < 65; ++i) v = host_reduce(v,ReduceKind::Sum,{1},true); return v;
      };
      Fixture f(std::move(c)); check(f.generated.launches.size() > 64,"launch-cap fixture exceeds candidate cap");
      auto k = CudaJitKernel::compile(f.generated,options()); equal_bits(k.run(),f.expected(),"launch admission ordinary execution");
      check(k.tuning().state == CudaTuneState::Skipped || k.tuning().state == CudaTuneState::Fallback,"launch admission terminal skip");
      no_trials(tune.counters(),"launch cap"); check(!tune.counters().generations,"launch cap checked before candidate emission");
      caller.preserved("launch cap");
    }
    no_leaks(tune.counters(),d.counters(),"launch admission destruction");
  }
  for (int m : {2561,4097}) {
    ScopedTuneProbe tune; ScopedDriverProbe d;
    {
      constexpr int ksize = 4096;
      NumericCase c{"workspace_cap", {{{m,ksize},std::vector<float>(size_t(m) * ksize,1.0f)},
                                      {{ksize,1},std::vector<float>(ksize,1.0f)}},
          [](const Tensors &t) { return matmul(t[0],t[1]); },
          [m](const Hosts &) {
            float acc = 0; for (int i = 0; i < ksize; ++i) acc = acc + 1.0f;
            return HostTensor{{m,1},std::vector<float>(m,acc)};
          }};
      Fixture f(std::move(c)); auto k = CudaJitKernel::compile(f.generated,options());
      equal_bits(k.run(),f.expected(),"workspace cap ordinary execution");
      check(k.tuning().state == CudaTuneState::Skipped || k.tuning().state == CudaTuneState::Fallback,"workspace admission terminal skip");
      no_trials(tune.counters(),"workspace cap");
      check(!tune.counters().generations && !tune.counters().candidate_compiles,
            "workspace cap checked before optional emission/allocation/compile");
      caller.preserved("workspace cap");
    }
    no_leaks(tune.counters(),d.counters(),"workspace admission destruction");
  }
}
static void final_submission_failure() {
  CallerContexts caller; ScopedTuneProbe tune; ScopedDriverProbe d;
  Fixture f(basic(130)); auto k = CudaJitKernel::compile(f.generated,options());
  check(f.generated.launches.size() == 1,"single launch final-failure fixture");
  tune.sample_durations({1,2,2,1,1,2});
  // Two distinct validations plus eight drained warmup/sample launches precede the final call.
  d.fail_on(FaultPoint::Launch,11);
  std::vector<float> output(f.generated.bindings.back().numel,117);
  rejects<std::runtime_error>([&] { k.run_into(output); },"final submission after successful tuning");
  equal_bits(output,std::vector<float>(output.size(),117),"private trials never wrote public host output",false);
  complete(k,tune.counters(),true,"final submission failure");
  check(calls(d.counters(),DriverCall::Launch) == 10 && d.counters().injected_failures == 1,
        "only ten private trial launches submitted before failed final call");
  terminal(k,tune,f.expected(),"final submission recovery"); caller.preserved("final submission failure");
}
static uint64_t outstanding(const DriverCounters &c) {
  return calls(c,DriverCall::Allocate) - c.released;
}
static void release_failure() {
  CallerContexts caller; ScopedTuneProbe tune; ScopedDriverProbe d;
  {
    Fixture f(basic(140)); auto k = CudaJitKernel::compile(f.generated,options());
    check(k.tuning().state == CudaTuneState::Pending,"release fixture uses new semantic key");
    const auto requested = k.generated().source;
    tune.sample_durations({1,2,2,1,1,2});
    // The tuned run's first free is a private workspace slot; host buffers stay retained.
    d.fail_on(FaultPoint::Free); auto before = d.counters();
    std::vector<float> output(f.generated.bindings.back().numel,131);
    rejects<std::runtime_error>([&] { k.run_into(output); },"failed trial workspace release");
    auto after = d.counters();
    equal_bits(output,std::vector<float>(output.size(),131),"release failure precedes public output",false);
    check(after.injected_failures == 1 && calls(after,DriverCall::Launch) == 10,
          "release failure follows complete private trials only");
    check(delta(before,after,DriverCall::Free) == after.released - before.released + 1,
          "exactly one attempted workspace release did not release");
    check(!tune.counters().publications && k.tuning().state == CudaTuneState::Fallback &&
          k.tuning().reason == "trial workspace release failed" && k.tuning().measurements.empty(),
          "unresolved release never commits or publishes a winner");
    check(k.generated().source == requested && !tiled(k.generated()),"requested executable stays selected");
    caller.preserved("release failure");
    const auto held = outstanding(after);
    before = d.counters();
    equal_bits(k.run(),f.expected(),"release failure recovery output");
    after = d.counters();
    check(outstanding(after) + 1 == held && delta(before,after,DriverCall::Free) == 1 &&
          after.released == before.released + 1,"retained workspace allocation released by next operation");
    terminal(k,tune,f.expected(),"release failure terminal"); caller.preserved("release recovery");
    auto fresh = CudaJitKernel::compile(f.generated,options());
    check(fresh.tuning().state == CudaTuneState::Pending,"failed release cached no decision");
    tune.sample_durations({1,2,2,1,1,2});
    equal_bits(fresh.run(),f.expected(),"healthy retune output");
    check(fresh.tuning().state == CudaTuneState::Measured && tiled(fresh.generated()) &&
          tune.counters().publications == 1 && tune.counters().reservations == 2,
          "healthy retune measures and publishes once"); ++measured;
    check(CudaJitKernel::compile(f.generated,options()).tuning().state == CudaTuneState::CacheHit,
          "healthy retune publishes normally");
    ++cache_hits; caller.preserved("healthy retune");
  }
  const auto c = d.counters();
  check(!outstanding(c) && calls(c,DriverCall::Free) == calls(c,DriverCall::Allocate) + 1,
        "every allocation released once after one failed attempt");
  check(calls(c,DriverCall::ModuleLoad) == calls(c,DriverCall::ModuleUnload),"release failure modules unloaded");
  caller.preserved("release failure destruction");
}
static void retained_release_admission() {
  CallerContexts caller; ScopedTuneProbe tune; ScopedDriverProbe d;
  for (auto point : {FaultPoint::Free, FaultPoint::Unload}) {
    const bool memory = point == FaultPoint::Free;
    const std::string name = memory ? "retained memory" : "retained module";
    const int base = memory ? 150 : 160;
    {
      auto o = options(); o.context = CudaContext::create();
      auto peer_o = o; peer_o.tune.enabled = false;
      Fixture peer_f(basic(base)); auto peer = CudaJitKernel::compile(peer_f.generated,peer_o);
      Fixture cached(basic(base + 1));
      {
        auto k = CudaJitKernel::compile(cached.generated,o); tune.sample_durations({1,2,2,1,1,2});
        equal_bits(k.run(),cached.expected(),name + " healthy publication");
        check(k.tuning().state == CudaTuneState::Measured,name + " publishes before failure"); ++measured;
      }
      Fixture late_f(basic(base + 8)); auto late = CudaJitKernel::compile(late_f.generated,o);
      check(late.tuning().state == CudaTuneState::Pending,name + " healthy compile stays pending");
      d.retained_releases(RetainedRelease::Recoverable);
      std::optional<CudaJitKernel> failed;
      {
        Fixture f(basic(base + 2)); failed.emplace(CudaJitKernel::compile(f.generated,o));
        // Scalar wins, so the losing tile module is unloaded before commit.
        tune.sample_durations({2,1,1,2,2,1}); d.fail_on(point);
        std::vector<float> output(f.generated.bindings.back().numel,131);
        rejects<std::runtime_error>([&] { failed->run_into(output); },name + " failed release");
        equal_bits(output,std::vector<float>(output.size(),131),name + " failed release output",false);
        check(failed->tuning().state == CudaTuneState::Fallback && d.held_releases() == 1,
              name + " one retained handle");
      }
      const auto failed_tune = tune.counters();
      auto blocked = [&](int tag, const std::string &what) {
        Fixture f(basic(tag)); auto k = CudaJitKernel::compile(f.generated,o);
        equal_bits(k.run(),f.expected(),what + " ordinary output");
        check(k.tuning().state == CudaTuneState::Fallback &&
              k.tuning().reason == "unreleased CUDA resources on context",what + " blocked fallback");
      };
      equal_bits(late.run(),late_f.expected(),name + " pending kernel output");
      check(late.tuning().state == CudaTuneState::Fallback &&
            late.tuning().reason == "unreleased CUDA resources on context",name + " pending kernel blocked at run");
      // A live owner keeps a failed module on its deferred list.
      for (int i = 0; i < 3; ++i) blocked(base + 3 + i,name + " live owner attempt " + std::to_string(i));
      failed.reset();
      blocked(base + 6,name + " destroyed owner");
      const auto lookups = tune.counters().cache_lookups;
      auto hit = CudaJitKernel::compile(cached.generated,o);
      check(hit.tuning().state == CudaTuneState::Fallback && tune.counters().cache_lookups == lookups,
            name + " cached selection waits for cleanup");
      equal_bits(hit.run(),cached.expected(),name + " blocked cache output");
      equal_bits(peer.run(),peer_f.expected(),name + " healthy peer while held");
      const auto t = tune.counters();
      check(t.reservations == failed_tune.reservations && t.generations == failed_tune.generations &&
            t.candidate_compiles == failed_tune.candidate_compiles &&
            t.trial_executions == failed_tune.trial_executions && t.publications == failed_tune.publications &&
            t.cache_hits == failed_tune.cache_hits,name + " no trial, cache hit or publication while held");
      check(d.held_releases() == 1,name + " no new retained handle");
      caller.preserved(name + " blocked");
      d.retained_releases(RetainedRelease::Succeed);
      equal_bits(peer.run(),peer_f.expected(),name + " runtime retry");
      check(!d.held_releases(),name + " runtime released retained handle");
      check(CudaJitKernel::compile(cached.generated,o).tuning().state == CudaTuneState::CacheHit,
            name + " cache hit after cleanup"); ++cache_hits;
      Fixture f(basic(base + 7)); auto k = CudaJitKernel::compile(f.generated,o);
      tune.sample_durations({1,2,2,1,1,2});
      equal_bits(k.run(),f.expected(),name + " retune output");
      check(k.tuning().state == CudaTuneState::Measured,name + " tunes after cleanup"); ++measured;
      caller.preserved(name + " recovered");
    }
    check(!tune.counters().live_modules,name + " module accounting after delayed unload");
    check(!outstanding(d.counters()),name + " every allocation released");
  }
}
static void fatal_retained_retry() {
  CallerContexts caller; ScopedTuneProbe tune; ScopedDriverProbe d;
  auto o = options(); o.context = CudaContext::create();
  auto peer_o = o; peer_o.tune.enabled = false;
  Fixture peer_f(basic(170)); auto peer = CudaJitKernel::compile(peer_f.generated,peer_o);
  Fixture f(basic(171)); auto k = CudaJitKernel::compile(f.generated,o);
  tune.sample_durations({2,1,1,2,2,1});
  d.retained_releases(RetainedRelease::Recoverable); d.fail_on(FaultPoint::Free);
  rejects<std::runtime_error>([&] { k.run(); },"retained release before fatal retry");
  d.retained_releases(RetainedRelease::Fatal);
  std::vector<float> output(peer_f.generated.bindings.back().numel,137);
  const auto before = d.counters();
  rejects<std::runtime_error>([&] { peer.run_into(output); },"fatal retained retry rejects work");
  const auto after = d.counters();
  for (auto call : {DriverCall::Launch, DriverCall::Allocate, DriverCall::HtoD, DriverCall::DtoH})
    check(!delta(before,after,call),"fatal retained retry submits no work");
  check(delta(before,after,DriverCall::ContextPush) == 1 && delta(before,after,DriverCall::ContextPop) == 1,
        "fatal retained retry pops its push");
  equal_bits(output,std::vector<float>(output.size(),137),"fatal retained retry output unchanged",false);
  caller.preserved("fatal retained retry");
  rejects<std::runtime_error>([&] { peer.run(); },"poisoned context stays rejected");
  caller.preserved("poisoned rejection");
}
int main(int argc, char **argv) {
  try {
    bool required = false; std::string group;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--require") required = true;
      else if (std::string(argv[i]) == "--group" && i + 1 < argc) group = argv[++i];
      else throw std::invalid_argument("unknown argument: " + std::string(argv[i]));
    }
    auto available = CudaJitKernel::availability();
    if (!available.available) { std::cout << available.reason << '\n'; return required ? 1 : 77; }
    bool found = group.empty();
    auto run = [&](const char *name, auto test) {
      if (!group.empty() && group != name) return;
      found = true; std::cout << "CUDA tuning group: " << name << '\n' << std::flush; test();
    };
    run("disabled",disabled_and_skipped); run("selection",selection_and_cache);
    run("frozen",sharing_and_frozen); run("mixed",mixed_fallback); run("arguments",argument_admission);
    run("budget",budget_boundaries); run("recoverable",recoverable_and_busy);
    run("resident",resident_snapshot_and_isolation); run("numeric",numeric_candidates);
    run("limits",admission_limits); run("final",final_submission_failure);
    run("release",release_failure); run("retained",retained_release_admission);
    run("fatal",fatal_retained_retry);
    check(found,"known tuning test group");
    check(current_context() == nullptr,"tuning tests restore empty caller stack");
    std::cout << "CUDA tuning: " << measured << " measured comparisons, " << cache_hits
              << " cache hits, " << checks << " checks passed\n"; return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA tuning failure after " << checks << " checks: " << e.what() << '\n'; return 1;
  }
}
