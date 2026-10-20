#include "numeric_cases.hpp"
#include "backends/cuda/jit.hpp"
#include "tests_schedule.hpp"
#include <cuda.h>
#include <bit>
#include <cmath>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>

static size_t checks=0;
static void check(bool ok, const std::string &what) {
  ++checks; if (!ok) throw std::runtime_error(what);
}
template<class F> static void rejects(F f, const std::string &what) {
  try { f(); } catch(const std::exception &e) { check(*e.what()!='\0',what); return; }
  throw std::runtime_error("accepted " + what);
}
static void equal_bits(const std::vector<float> &a,const std::vector<float> &b,const std::string &name) {
  check(a.size()==b.size(),name+" size");
  for(size_t i=0;i<a.size();++i)
    check((std::isnan(a[i])&&std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i])==std::bit_cast<uint32_t>(b[i]),name+" element "+std::to_string(i));
}
static void driver(CUresult result, const char *api) {
  if(result==CUDA_SUCCESS) return;
  const char *name=nullptr; cuGetErrorName(result,&name);
  throw std::runtime_error(std::string(api)+": "+(name?name:"CUDA error"));
}
static CUcontext current_context() {
  CUcontext context=nullptr; driver(cuCtxGetCurrent(&context),"cuCtxGetCurrent");
  return context;
}
struct CallerContexts {
  CUcontext previous=nullptr, a=nullptr, b=nullptr;
  CallerContexts() {
    previous=current_context();
    CUdevice device; driver(cuDeviceGet(&device,0),"cuDeviceGet");
    try {
      driver(cuCtxCreate(&a,0,device),"cuCtxCreate A");
      driver(cuCtxCreate(&b,0,device),"cuCtxCreate B");
    } catch(...) {
      if(b) cuCtxDestroy(b);
      if(a) cuCtxDestroy(a);
      throw;
    }
  }
  ~CallerContexts() noexcept { if(b) cuCtxDestroy(b); if(a) cuCtxDestroy(a); }
  void preserved(const std::string &what) const {
    check(current_context()==b,what+" current B");
    CUcontext popped=nullptr; driver(cuCtxPopCurrent(&popped),"cuCtxPopCurrent B");
    check(popped==b,what+" pops B");
    check(current_context()==a,what+" preserves caller stack A below B");
    driver(cuCtxPopCurrent(&popped),"cuCtxPopCurrent A");
    check(popped==a,what+" pops A");
    check(current_context()==previous,what+" preserves stack below A");
    driver(cuCtxPushCurrent(a),"cuCtxPushCurrent A");
    driver(cuCtxPushCurrent(b),"cuCtxPushCurrent B");
  }
  CallerContexts(const CallerContexts &)=delete;
  CallerContexts &operator=(const CallerContexts &)=delete;
};
template<class F> static void fails_with(F f, const std::string &api) {
  try { f(); } catch(const std::exception &e) {
    check(std::string(e.what()).find(api)!=std::string::npos,"expected "+api+": "+e.what());
    return;
  }
  throw std::runtime_error("accepted "+api+" failure");
}
static void contexts(bool reuse) {
  CudaJitOptions options; options.reuse_device_buffers=reuse;
  auto generated=generate(tensor({3},{1,2,3})+tensor(2.0f),{genType::CUDA});
  check(current_context()==nullptr,"context test starts without a current context");
  {
    CallerContexts caller;
    {
      auto k=CudaJitKernel::compile(generated,options);
      caller.preserved("compile");
      for(int i=0;i<2;++i) {
        equal_bits(k.run(),{3,4,5},"context run");
        caller.preserved("run");
      }
      rejects([&]{k.run_into({});},"context short output");
      caller.preserved("run validation failure");
      auto moved=std::move(k);
      caller.preserved("move construction");
      auto other=CudaJitKernel::compile(generated,options);
      other=std::move(moved);
      caller.preserved("move assignment destroys destination");
      equal_bits(other.run(),{3,4,5},"context moved run");
      caller.preserved("moved run");
    }
    caller.preserved("destruction");
    {
      auto bad=generated; bad.launches[0].grid_x++;
      rejects([&]{CudaJitKernel::compile(bad,options);},"context metadata failure");
      caller.preserved("compile validation failure");
      bad=generated; bad.source="invalid CUDA source !!!";
      fails_with([&]{CudaJitKernel::compile(bad,options);},"nvrtcCompileProgram");
      caller.preserved("NVRTC compile failure");
      bad.source="extern \"C\" __global__ void unrelated() {}";
      fails_with([&]{CudaJitKernel::compile(bad,options);},"cuModuleGetFunction");
      caller.preserved("module entry failure");
    }
    {
      auto limited=generated;
      auto pos=limited.source.find("__global__ void");
      check(pos!=std::string::npos,"context launch failure fixture");
      // Loaded-function limits are checked at compile, before any launch.
      limited.source.replace(pos,15,"__global__ __launch_bounds__(128) void");
      for(int i=0;i<2;++i) {
        fails_with([&]{CudaJitKernel::compile(limited,options);},"loaded-function limits");
        caller.preserved("loaded-function limit failure");
      }
    }
    caller.preserved("after loaded-function limit failure");
    {
      auto empty=generate(tensor({0},{})+tensor(2.0f),{genType::CUDA});
      auto k=CudaJitKernel::compile(empty,options);
      caller.preserved("empty compile");
      check(k.run().empty(),"empty context run");
      caller.preserved("empty run");
    }
    caller.preserved("empty destruction");
    {
      auto k=CudaJitKernel::compile(generated,options);
      caller.preserved("compile before cross-thread move");
      std::exception_ptr error;
      std::thread worker([k=std::move(k),&generated,&options,&error]() mutable {
        try {
          CallerContexts nested;
          {
            auto moved=std::move(k);
            equal_bits(moved.run(),{3,4,5},"cross-thread run");
            nested.preserved("cross-thread run");
            auto other=CudaJitKernel::compile(generated,options);
            other=std::move(moved);
            nested.preserved("cross-thread move assignment");
            equal_bits(other.run(),{3,4,5},"cross-thread assigned run");
            nested.preserved("cross-thread assigned run");
          }
          nested.preserved("cross-thread destruction");
        } catch(...) { error=std::current_exception(); }
      });
      worker.join();
      if(error) std::rethrow_exception(error);
      caller.preserved("origin after cross-thread move");
    }
    caller.preserved("moved-from destruction");
  }
  check(current_context()==nullptr,"caller contexts released");
  {
    std::optional<CudaJitKernel> k(CudaJitKernel::compile(generated,options));
    check(current_context()==nullptr,"compile without caller");
    CallerContexts caller;
    equal_bits(k->run(),{3,4,5},"run under later caller contexts");
    caller.preserved("run under later caller contexts");
    k.reset();
    caller.preserved("destruction under later caller contexts");
  }
  check(current_context()==nullptr,"context test leaves no current context");
}
static void api(bool reuse) {
  CudaJitOptions options; options.reuse_device_buffers=reuse;
  auto a=tensor({3},{1,2,3}); auto graph=a+tensor(2.0f);
  auto k=CudaJitKernel::compile(graph,{genType::CUDA},options);
  size_t idx=0;
  for(const auto &b:k.generated().bindings) if(b.input==a) idx=b.argument_index;
  std::vector<float> values{7,8,9};
  k.bind_input(idx,std::span<const float>(values)); equal_bits(k.run(),{9,10,11},"borrow");
  values[1]=20; equal_bits(k.run(),{9,22,11},"fresh upload");
  rejects([&]{k.run_into(values);},"alias");
  std::vector<float> overlapping{1,2,3,4};
  k.bind_input(idx,std::span<const float>(overlapping.data(),3));
  rejects([&]{k.run_into(std::span<float>(overlapping.data()+1,3));},"partial alias");
  k.bind_input(idx,std::span<const float>(values));
  rejects([&]{k.run_into(std::span<float>(values.data(),2));},"short output");
  rejects([&]{k.bind_input(idx,std::span<const float>(values.data(),2));},"short input");
  rejects([&]{k.bind_input(k.generated().bindings.size(),values);},"invalid input index");
  rejects([&]{k.bind_input(idx,tensor({1,3},{1,2,3}));},"input shape");
  rejects([&]{k.bind_input(idx,std::shared_ptr<const Tensor>{});},"null input");
  auto replacement=tensor({3},{4,5,6}); std::weak_ptr<Tensor> weak=replacement;
  k.bind_input(idx,replacement); replacement.reset(); check(!weak.expired(),"binding retained");
  equal_bits(k.run(),{6,7,8},"owned binding");
  {auto owner=weak.lock(); owner->strides={2}; rejects([&]{k.run();},"mutated owner"); owner->strides={1};}
  k.reset_inputs(); check(weak.expired(),"binding released"); equal_bits(k.run(),{3,4,5},"reset");
  auto moved=std::move(k); equal_bits(moved.run(),{3,4,5},"move");
  rejects([&]{k.run();},"moved run"); rejects([&]{k.generated();},"moved generated");
  rejects([&]{k.timings();},"moved timings"); rejects([&]{k.reset_inputs();},"moved reset");
  auto other=CudaJitKernel::compile(graph,{genType::CUDA},options);
  other=std::move(moved); equal_bits(other.run(),{3,4,5},"move assignment");
  auto aliased=CudaJitKernel::compile(a+tensor({3},{4,5,6}),{genType::CUDA},options);
  for(const auto &binding:aliased.generated().bindings)
    if(binding.role==BufferRole::Input) aliased.bind_input(binding.argument_index,std::span<const float>(values));
  equal_bits(aliased.run(),{14,40,18},"input-input alias");
  rejects([&]{CudaJitKernel::compile(generate(graph),options);},"native backend rejected");
  const auto &timing=other.timings();
  check(std::isfinite(timing.execution_ms) && timing.execution_ms>=0 &&
        std::isfinite(timing.upload_ms) && timing.upload_ms>=0 &&
        std::isfinite(timing.allocation_ms) && timing.allocation_ms>=0 &&
        std::isfinite(timing.download_ms) && timing.download_ms>=0 &&
        std::isfinite(timing.nvrtc_ms) && timing.nvrtc_ms>0 &&
        std::isfinite(timing.module_load_ms) && timing.module_load_ms>=0,"finite timings");
  auto staged=generate(sum(a)+mean(a),{genType::CUDA});
  check(staged.launches.size()>=3,"runtime staged plan");
  staged.launches.front().read_buffers={staged.launches[1].destination_buffer};
  rejects([&]{CudaJitKernel::compile(staged,options);},"runtime forward scratch producer");
  auto generated=generate(graph,{genType::CUDA});
  { auto bad=generated; bad.source="invalid CUDA source !!!";
    rejects([&]{CudaJitKernel::compile(bad,options);},"NVRTC compile failure"); }

  for(int mutation=0;mutation<7;++mutation) {
    auto bad=generated;
    if(mutation==0) bad.bindings[0].numel++;
    if(mutation==1) bad.bindings[0].byte_size++;
    if(mutation==2) bad.launches[0].grid_x++;
    if(mutation==3) bad.launches[0].output_numel++;
    if(mutation==4) bad.launches[0].destination_buffer=0;
    if(mutation==5) bad.launches[0].read_buffers={bad.bindings.size()};
    if(mutation==6) bad.launches.clear();
    rejects([&]{CudaJitKernel::compile(bad,options);},"launch metadata "+std::to_string(mutation));
  }
  std::weak_ptr<Tensor> lifetime;
  {auto input=tensor({1},{8}); lifetime=input;
   auto retained=CudaJitKernel::compile(input+tensor(1.0f),{genType::CUDA},options);
   input.reset(); check(!lifetime.expired(),"original retained"); equal_bits(retained.run(),{9},"lifetime");}
  check(lifetime.expired(),"original released");
}
static void scheduled_case(const ScheduleCase &test, bool optimize, ScheduleMode mode, bool reuse) {
  const auto &c = test.numeric;
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = mode; go.kernel_name = "test_" + c.name;
  auto generated = force_test_tiles(generate(c.build(inputs), go));
  size_t tiles = 0;
  for (const auto &launch : generated.launches) tiles += launch.schedule.kind == ScheduleKind::CudaMatmul;
  check(tiles == test.tiled_stages, c.name + " actual tile dispatch");
  if (test.fewer_stages && mode == ScheduleMode::Default) {
    auto baseline_options = go; baseline_options.schedule = ScheduleMode::Baseline;
    auto baseline = generate(c.build(inputs), baseline_options);
    check(generated.launches.size() < baseline.launches.size(), c.name + " fused launch count");
    auto scratch = [](const auto &g) {
      size_t count = 0;
      for (const auto &binding : g.bindings) count += binding.role == BufferRole::Scratch;
      return count;
    };
    check(scratch(generated) < scratch(baseline), c.name + " fused scratch count");
  }
  CudaJitOptions options; options.reuse_device_buffers = reuse;
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  exercise_inputs(kernel, c, inputs, equal_bits, check);
}
static size_t strict_case(const StrictCase &test, bool optimize, bool reuse, int chunk) {
  const auto &c = test.numeric;
  auto inputs = host_inputs(c);
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = optimize ? ScheduleMode::Default : ScheduleMode::Baseline;
  go.kernel_name = "strict_" + std::to_string(chunk);
  auto generated = generate(c.build(inputs), go);
  size_t forced = force_test_schedule(generated, cuda_reduction_schedule(chunk));
  check(forced == (chunk ? test.cuda_shared : test.cuda_reductions), c.name + " forced reductions");
  size_t dispatched = 0;
  for (const auto &launch : generated.launches)
    dispatched += launch.schedule.kind == ScheduleKind::CudaReduction &&
                  launch.block_x == (chunk ? 256u : 32u) && launch.shared_bytes == (chunk ? 4224u : 0u);
  check(dispatched == forced, c.name + " actual reduction dispatch");
  CudaJitOptions options; options.reuse_device_buffers = reuse;
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  exercise_inputs(kernel, c, inputs, equal_bits, check);
  return forced;
}
// Corpus special values (NaN rows, signed-zero columns, empty domains) under forced reductions.
static size_t corpus_reductions(const std::vector<NumericCase> &cases, bool reuse) {
  size_t runs = 0;
  for (const auto &c : cases) for (int chunk : {0, 32}) {
    auto inputs = host_inputs(c);
    GenerateOptions go{genType::CUDA}; go.kernel_name = "corpus";
    auto generated = generate(c.build(inputs), go);
    if (!force_test_schedule(generated, cuda_reduction_schedule(chunk))) continue;
    CudaJitOptions options; options.reuse_device_buffers = reuse;
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    auto expected = c.ref(c.inputs).values;
    equal_bits(kernel.run(), expected, c.name + " forced reduction");
    equal_bits(kernel.run(), expected, c.name + " forced reduction repeat");
    ++runs;
  }
  return runs;
}
// One staged suffix sum and one 32-thread nonadjacent max in the same kernel.
static GeneratedKernel mixed_reductions() {
  HostRandom rng(77);
  auto x = host_random(rng, {70, 40}), z = host_random(rng, {3, 70, 5});
  auto graph = sum(std::make_shared<Tensor>(x.shape, x.values), {1}) +
               (max)(std::make_shared<Tensor>(z.shape, z.values), {0, 2});
  auto generated = generate(graph, {genType::CUDA});
  for (auto &stage : generated.plan.stages)
    if (stage.compute && stage.compute->op == Op::REDUCE)
      stage.schedule = cuda_reduction_schedule(stage.compute->reduction.kind == ReduceKind::Sum ? 32 : 0);
  render_test_plan(generated);
  return generated;
}
static void reduction_metadata() {
  auto generated = mixed_reductions();
  check(generated.launches.size() == 3 && generated.launches[0].shared_bytes == 4224 &&
        generated.launches[1].block_x == 32 && generated.launches[2].schedule.kind == ScheduleKind::Scalar,
        "mixed reduction fixture");
  {
    auto kernel = CudaJitKernel::compile(generated);
    HostRandom rng(77);
    auto x = host_random(rng, {70, 40}), z = host_random(rng, {3, 70, 5});
    equal_bits(kernel.run(), host_binary('+', host_reduce(x, ReduceKind::Sum, {1}, false),
                                         host_reduce(z, ReduceKind::Max, {0, 2}, false)).values,
               "mixed reduction fixture values");
  }
  using Mutation = std::function<void(GeneratedKernel &)>;
  auto &staged = generated.launches[0];
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"missing reduction plan", [](auto &g) { g.plan = {}; }},
    {"plan schedule cleared", [](auto &g) { g.plan.stages[0].schedule = {}; }},
    {"plan staged nonadjacent", [](auto &g) {
       g.plan.stages[1].schedule = g.launches[1].schedule = cuda_reduction_schedule(32);
       g.launches[1].block_x = 256; g.launches[1].shared_bytes = 4224; }},
    {"launch kind scalar", [](auto &g) { g.launches[0].schedule.kind = ScheduleKind::Scalar; }},
    {"launch kind tile", [](auto &g) { g.launches[1].schedule.kind = ScheduleKind::CudaMatmul; }},
    {"launch kind CPU", [](auto &g) { g.launches[1].schedule.kind = ScheduleKind::CpuOutputBlock; }},
    {"launch fields zero", [](auto &g) { g.launches[0].schedule = {}; }},
    {"staged chunk 0", [](auto &g) { g.launches[0].schedule.reduction_chunk = 0; }},
    {"scalar CTA chunk 32", [](auto &g) { g.launches[1].schedule.reduction_chunk = 32; }},
    {"output block 64", [](auto &g) { g.launches[0].schedule.output_block = 64; }},
    {"reduction tile field", [](auto &g) { g.launches[1].schedule.tile_n = 16; }},
    {"scalar output block", [](auto &g) { g.launches[2].schedule.output_block = 32; }},
    {"scalar chunk", [](auto &g) { g.launches[2].schedule.reduction_chunk = 32; }},
    {"staged grid +1", [](auto &g) { ++g.launches[0].grid_x; }},
    {"staged grid -1", [](auto &g) { --g.launches[0].grid_x; }},
    {"scalar CTA 256-thread grid", [](auto &g) { g.launches[1].grid_x = 1; }},
    {"staged block 32", [](auto &g) { g.launches[0].block_x = 32; }},
    {"staged block 128", [](auto &g) { g.launches[0].block_x = 128; }},
    {"scalar CTA block 256", [](auto &g) { g.launches[1].block_x = 256; }},
    {"staged shared 0", [](auto &g) { g.launches[0].shared_bytes = 0; }},
    {"staged shared 4228", [](auto &g) { g.launches[0].shared_bytes = 4228; }},
    {"scalar CTA shared", [](auto &g) { g.launches[1].shared_bytes = 4224; }},
    {"staged lhs", [](auto &g) { g.launches[0].lhs_buffer = 1; }},
    {"scalar CTA rhs", [](auto &g) { g.launches[1].rhs_buffer = 1; }},
    {"staged missing read", [](auto &g) { g.launches[0].read_buffers.clear(); }},
    {"scalar CTA extra read", [](auto &g) { g.launches[1].read_buffers.insert(g.launches[1].read_buffers.begin(), 0); }},
    {"staged destination", [](auto &g) { g.launches[0].destination_buffer = g.launches[1].destination_buffer; }},
    {"staged output count", [](auto &g) { ++g.launches[0].output_numel; }},
    {"plan and launch reads", [](auto &g) { g.plan.stages[0].read_buffers.clear(); g.launches[0].read_buffers.clear(); }},
  };
  check(staged.read_buffers.size() == 1 && generated.launches[1].read_buffers.size() == 1 &&
        staged.read_buffers != generated.launches[1].read_buffers, "reduction fixture read sets");
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad); }, name);
  }
  // Only the new kinds need a plan; metadata-only Scalar and tiled callers stay accepted.
  {
    auto a = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
    auto legacy = force_test_tiles(generate(matmul(a, a) + tensor(0.5f), {genType::CUDA}));
    check(legacy.launches.size() == 2 && legacy.launches[0].schedule.kind == ScheduleKind::CudaMatmul &&
          legacy.launches[1].schedule.kind == ScheduleKind::Scalar, "legacy metadata fixture");
    legacy.plan = {};
    equal_bits(CudaJitKernel::compile(std::move(legacy)).run(), std::vector<float>(17 * 17, 17.5f),
               "metadata-only Scalar and tiled launches");
  }
  // Loaded-function limits are checked at compile, before any launch.
  auto limited = [&](size_t launch, const std::string &insert, const std::string &after_anchor) {
    auto bad = generated;
    const auto &entry = bad.launches[launch].entry_name;
    auto pos = bad.source.find("__global__ void " + entry + "(");
    check(pos != std::string::npos, entry + " limit fixture");
    if (after_anchor.empty()) bad.source.insert(pos + 11, insert);
    else {
      auto at = bad.source.find(after_anchor, pos);
      check(at != std::string::npos, entry + " limit anchor");
      bad.source.insert(at + after_anchor.size(), insert);
    }
    fails_with([&] { CudaJitKernel::compile(bad); }, "loaded-function limits");
  };
  limited(0, "__launch_bounds__(128) ", "");
  limited(1, "__launch_bounds__(16) ", "");
  limited(0, "  __shared__ float pad[11264];\n  ((volatile float *)pad)[threadIdx.x] = 0.0f;\n",
          "extern __shared__ float tile[];\n");
}
// Value mutants of the staged source must miscompare on the rows designed to expose them.
static void reduction_negative_controls() {
  struct Mutant { const char *name, *before, *after; };
  const Mutant mutants[] = {
    {"strict_sum_specials_suffix", "for (int p = 0; p < valid; p++)\n        acc = __fadd_rn(",
                                   "for (int p = valid - 1; p >= 0; p--)\n        acc = __fadd_rn("},
    {"strict_sum_specials_suffix", "float acc = __uint_as_float(0u);", "float acc = __uint_as_float(0x80000000u);"},
    {"strict_sum_specials_suffix", "acc = __fadd_rn(acc, tile[t * 33u + p]);",
                                   "acc = __fadd_rn(acc, test_ftz(tile[t * 33u + p]));"},
    {"strict_max_specials_suffix", " || acc != acc) ? acc : v;", ") ? acc : v;"},
    {"strict_min_specials_suffix", "(acc < v || acc != acc)", "(acc <= v || acc != acc)"},
    {"strict_min_specials_suffix", "        acc = tile[t * 33u];\n", ""},
    {"strict_max_specials_suffix", "(int)(37ull - base) : 32;", "32 : 32;"},
    {"strict_mean_suffix_keepdims", "__fdiv_rn(acc, __uint_as_float(0x42140000u))",
                                    "__fdiv_rn(acc, __uint_as_float(0x42100000u))"},
  };
  for (const auto &m : mutants) {
    bool found = false;
    for (const auto &c : strict_schedule_cases()) if (c.numeric.name == m.name) {
      found = true;
      auto inputs = host_inputs(c.numeric);
      auto generated = generate(c.numeric.build(inputs), {genType::CUDA});
      check(force_test_schedule(generated, cuda_reduction_schedule(32)) == 1, c.numeric.name + " staged mutant fixture");
      auto pos = generated.source.find(m.before);
      check(pos != std::string::npos, c.numeric.name + " mutant anchor " + m.before);
      generated.source.replace(pos, std::string(m.before).size(), m.after);
      generated.source = "__device__ float test_ftz(float x) { unsigned b = __float_as_uint(x); "
                         "return __uint_as_float((b & 0x7f800000u) ? b : b & 0x80000000u); }\n" + generated.source;
      auto wrong = CudaJitKernel::compile(std::move(generated));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " mutant"); },
                 c.numeric.name + " mutant element");
    }
    check(found, std::string(m.name) + " reduction negative case found");
  }
}
static void reduction_contexts(bool reuse) {
  CudaJitOptions options; options.reuse_device_buffers = reuse;
  auto generated = mixed_reductions();
  check(current_context() == nullptr, "reduction context test starts without a current context");
  {
    CallerContexts caller;
    {
      auto k = CudaJitKernel::compile(generated, options);
      caller.preserved("reduction compile");
      auto first = k.run();
      caller.preserved("reduction run");
      equal_bits(k.run(), first, "reduction rerun");
      caller.preserved("reduction rerun");
      auto bad = generated; bad.launches[0].grid_x++;
      rejects([&] { CudaJitKernel::compile(bad, options); }, "reduction context metadata failure");
      caller.preserved("reduction metadata failure");
    }
    caller.preserved("reduction destruction");
  }
  check(current_context() == nullptr, "reduction context test leaves no current context");
}
static void automatic_tile(bool reuse) {
  auto a = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 1.0f));
  auto bias = std::make_shared<Tensor>(std::vector<int>{512}, std::vector<float>(512, -0.5f));
  GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
  auto generated = generate(matmul(a, b) + bias, go);
  check(generated.launches.size() == 1 && generated.launches[0].schedule.kind == ScheduleKind::CudaMatmul,
        "automatic tiled fused dispatch");
  auto dot = host_matmul({{1, 512}, std::vector<float>(512, 1.0f)},
                        {{512, 1}, std::vector<float>(512, 1.0f)});
  auto expected = host_binary('+', dot, host_scalar(-0.5f)).values[0];
  CudaJitOptions options; options.reuse_device_buffers = reuse;
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  equal_bits(kernel.run(), std::vector<float>(512 * 512, expected), "automatic tiled fused values");
}
static void tile_negative_controls() {
  struct Mutant {
    const char *name;
    const char *before;
    const char *after;
  };
  const Mutant mutants[] = {
    {"schedule_no_fma", "acc = __fadd_rn(acc, __fmul_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx]));",
                        "acc = __fmaf_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx], acc);"},
    {"schedule_cancellation", "for (int p = 0; p < valid; p++)",
                              "for (int p = valid - 1; p >= 0; p--)"},
    {"schedule_tile_17", "p < valid;", "p < valid - 1;"},
    {"schedule_subnormal", "__fmul_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx])",
                           "test_ftz(__fmul_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx]))"},
    {"schedule_bias_1_right", "acc = __fadd_rn(acc, buf", "acc = __fsub_rn(acc, buf"},
  };
  for (const auto &mutation : mutants) {
    bool found = false;
    for (const auto &c : schedule_cases()) if (c.numeric.name == mutation.name) {
      found = true;
      Tensors inputs;
      for (const auto &h : c.numeric.inputs)
        inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Default;
      auto generated = force_test_tiles(generate(c.numeric.build(inputs), options));
      auto pos = generated.source.find(mutation.before);
      check(pos != std::string::npos, c.numeric.name + " mutant anchor");
      generated.source.replace(pos, std::string(mutation.before).size(), mutation.after);
      if (c.numeric.name == "schedule_subnormal")
        generated.source = "__device__ float test_ftz(float x) { unsigned b = __float_as_uint(x); "
                           "return __uint_as_float((b & 0x7f800000u) ? b : b & 0x80000000u); }\n" + generated.source;
      auto wrong = CudaJitKernel::compile(std::move(generated));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " mutant"); },
                 c.numeric.name + " mutant element");
    }
    check(found, std::string(mutation.name) + " negative case found");
  }
}
static void tiled_metadata() {
  auto a = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 2.0f));
  GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Default;
  auto generated = force_test_tiles(generate(matmul(a, b) + tensor(0.5f), options));
  check(generated.launches.size() == 1 && generated.launches[0].schedule.kind == ScheduleKind::CudaMatmul,
        "tiled metadata fixture");
  using Mutation = std::function<void(GeneratedKernel &)>;
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"unknown launch schedule", [](auto &g) { g.launches[0].schedule.kind = static_cast<ScheduleKind>(99); }},
    {"invalid launch tile", [](auto &g) { g.launches[0].schedule.tile_k = 8; }},
    {"launch plan mismatch", [](auto &g) { g.launches[0].schedule = {}; }},
    {"shared memory bytes", [](auto &g) { ++g.launches[0].shared_bytes; }},
    {"missing shared memory", [](auto &g) { g.launches[0].shared_bytes = 0; }},
    {"tiled grid", [](auto &g) { ++g.launches[0].grid_x; }},
    {"tiled block", [](auto &g) { g.launches[0].block_x = 128; }},
    {"forged lhs", [](auto &g) { g.launches[0].lhs_buffer = g.launches[0].rhs_buffer; }},
    {"forged rhs", [](auto &g) { g.launches[0].rhs_buffer = g.launches[0].destination_buffer; }},
    {"tiled missing read", [](auto &g) { g.launches[0].read_buffers.pop_back(); }},
    {"tiled unsorted reads", [](auto &g) { std::reverse(g.launches[0].read_buffers.begin(), g.launches[0].read_buffers.end()); }},
    {"tiled output capacity", [](auto &g) { ++g.bindings.back().numel; }},
    {"tiled destination", [](auto &g) { g.launches[0].destination_buffer = 0; }},
    {"forged plan compute", [](auto &g) { g.plan.stages[0].compute = std::make_shared<IOp>(*g.plan.stages[0].compute); }},
    {"missing plan compute", [](auto &g) { g.plan.stages[0].compute.reset(); }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad); }, name);
  }
}
int main(int argc,char **argv) {
  static_assert(!std::is_copy_constructible_v<CudaJitKernel>);
  static_assert(std::is_nothrow_move_constructible_v<CudaJitKernel>);
  static_assert(std::is_nothrow_move_assignable_v<CudaJitKernel>);
  try {
    bool required=false, context_only=false, schedule_only=false;
    for(int i=1;i<argc;++i) {
      if(std::string(argv[i])=="--require") required=true;
      else if(std::string(argv[i])=="--context-only") context_only=true;
      else if(std::string(argv[i])=="--schedule-only") schedule_only=true;
      else throw std::runtime_error("unknown argument: "+std::string(argv[i]));
    }
    auto available=CudaJitKernel::availability();
    if(!available.available) {std::cout<<available.reason<<'\n'; return required?1:77;}
    if (!schedule_only) for(bool reuse:{false,true}) contexts(reuse);
    if (!schedule_only) std::cout<<"CUDA context stacks: 2 reuse modes, "<<checks<<" checks passed\n";
    if(context_only) return 0;
    size_t runs=0, reductions=0; auto cases=numeric_cases(); auto schedules=schedule_cases();
    auto stricts=strict_schedule_cases();
    for(bool reuse:{false,true}) {
      if (!schedule_only) api(reuse);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for(bool optimize:{false,true}) if (!schedule_only) for(const auto &c:cases) {
        Tensors inputs;
        for(const auto &h:c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape,h.values));
        GenerateOptions go{genType::CUDA}; go.optimize=optimize; go.schedule=mode; go.kernel_name="test_"+c.name;
        CudaJitOptions options; options.reuse_device_buffers=reuse;
        auto k=CudaJitKernel::compile(c.build(inputs),go,options);
        auto expected=c.ref(c.inputs);
        equal_bits(k.run(),expected.values,c.name);
        equal_bits(k.run(),expected.values,c.name+" repeat");
        ++runs;
      }
      automatic_tile(reuse);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (bool optimize : {false, true}) for (const auto &c : schedules) {
          scheduled_case(c, optimize, mode, reuse);
          ++runs;
        }
      for (bool optimize : {false, true}) for (const auto &c : stricts) for (int chunk : {0, 32}) {
        reductions += strict_case(c, optimize, reuse, chunk);
        ++runs;
      }
      if (!schedule_only) runs += corpus_reductions(cases, reuse);
      reduction_contexts(reuse);
    }
    tiled_metadata();
    tile_negative_controls();
    reduction_metadata();
    reduction_negative_controls();
    std::cout<<"CUDA hardware: "<<(schedule_only?0:cases.size())<<" corpus cases, "
             <<schedules.size()<<" schedule cases, "<<stricts.size()<<" strict cases, "<<runs
             <<" configurations, "<<reductions<<" forced reduction stages, 2 automatic tile runs, "
             <<checks<<" checks passed\n";
    return 0;
  } catch(const std::exception &e) {std::cerr<<"CUDA failure after "<<checks<<" checks: "<<e.what()<<'\n'; return 1;}
}
