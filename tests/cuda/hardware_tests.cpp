#include "support/check.hpp"
#include "support/numeric_cases.hpp"
#include "support/cuda_division_cases.hpp"
#include "backends/cuda/jit.hpp"
#include "support/schedule_cases.hpp"
#include "support/strict_sums.hpp"
#include "backends/cuda/driver_compat.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "compiler/kernel_internal.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>

// Forced schedules replace scalar stages, so their fixtures start from Baseline.
static const GenerateOptions scalar_cuda = [] {
  GenerateOptions o{genType::CUDA};
  o.schedule = ScheduleMode::Baseline;
  return o;
}();
// The numerical checks share one CUDA context: a compile without one creates
// and destroys its own, which costs several times more than NVRTC.
static std::filesystem::path nvrtc_cache;
static CudaJitOptions shared_options(bool reuse) {
  static const CudaContext context = CudaContext::create();
  CudaJitOptions options;
  options.reuse_device_buffers = reuse;
  options.context = context;
  options.compile_cache_directory = nvrtc_cache;
  return options;
}

class ConstantDivisionHardwareTests {
  static void exact(const std::vector<float> &actual, const std::vector<float> &expected,
                    const std::string &name) {
    check(actual.size() == expected.size(), name + " size");
    for (size_t i = 0; i < actual.size(); ++i)
      check(std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]),
            name + " exact bits at " + std::to_string(i));
  }
public:
  static void run() {
    for (bool optimize : {false, true}) {
      for (const auto &divisor : CudaDivisionCases::divisors()) {
        auto reference = CudaDivisionCases::division(divisor, optimize, ScheduleMode::Baseline, true);
        check(reference.source.find("__fdiv_rn(") != std::string::npos,
              "scalar reference must execute division");
        auto expected = CudaJitKernel::compile(std::move(reference), shared_options(true)).run();
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto generated = CudaDivisionCases::division(divisor, optimize, mode);
          exact(CudaJitKernel::compile(std::move(generated), shared_options(true)).run(), expected,
                std::string(divisor.name) + (optimize ? " optimized" : " unoptimized") +
                " schedule " + std::to_string(static_cast<int>(mode)));
        }
      }
      for (int columns : {3, 10, 32, 64}) {
        auto reference = CudaDivisionCases::mean(columns, {}, optimize, false, true);
        check(reference.source.find("__fdiv_rn(") != std::string::npos,
              "scalar mean reference must divide by runtime count");
        auto expected = CudaJitKernel::compile(std::move(reference), shared_options(true)).run();
        for (const auto &schedule : CudaDivisionCases::schedules()) {
          auto generated = CudaDivisionCases::mean(columns, schedule, optimize);
          exact(CudaJitKernel::compile(std::move(generated), shared_options(true)).run(), expected,
                "mean " + std::to_string(columns) + " " + schedule_name(schedule.kind));
        }
        auto fused_reference = CudaDivisionCases::mean(columns, {}, optimize, true, true);
        auto fused_expected = CudaJitKernel::compile(std::move(fused_reference), shared_options(true)).run();
        for (const auto &schedule : {StageSchedule{}, tree_reduction_schedule(64)}) {
          auto fused = CudaDivisionCases::mean(columns, schedule, optimize, true);
          exact(CudaJitKernel::compile(std::move(fused), shared_options(true)).run(), fused_expected,
                "fused mean " + std::to_string(columns) + " " + schedule_name(schedule.kind));
        }
      }
    }
  }
};

static void equal_bits(const std::vector<float> &a,const std::vector<float> &b,const std::string &name) {
  check(a.size()==b.size(),name+" size");
  for(size_t i=0;i<a.size();++i)
    check((std::isnan(a[i])&&std::isnan(b[i])) ||
          std::bit_cast<uint32_t>(a[i])==std::bit_cast<uint32_t>(b[i]),name+" element "+std::to_string(i));
}
static void matches(const std::vector<float> &got, const std::vector<float> &want, float tolerance,
                    const std::string &name) {
  check(got.size() == want.size(), name + " size");
  for (size_t i = 0; i < got.size(); ++i)
    check(host_matches(got[i], want[i], tolerance), name + " element " + std::to_string(i));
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
      driver(cuda_detail::create_context(&a,0,device),"cuCtxCreate A");
      driver(cuda_detail::create_context(&b,0,device),"cuCtxCreate B");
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
  {auto owner=weak.lock(); owner->shape={1,3}; rejects([&]{k.run();},"mutated owner"); owner->shape={3};}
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
  auto staged=generate(sum(a)+mean(a),scalar_cuda);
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
static void scheduled_case(const ScheduleCase &test, bool optimize, ScheduleMode mode, bool reuse,
                           int tile) {
  const auto &c = test.numeric;
  Tensors inputs;
  for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = mode; go.kernel_name = "test_" + c.name;
  auto generated = force_test_tiles(generate(c.build(inputs), go), tile);
  size_t tiles = 0;
  for (const auto &launch : generated.launches) tiles += tiled_schedule(launch.schedule);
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
  auto options = shared_options(reuse);
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  exercise_inputs(kernel, c, inputs, equal_bits, check);
}
static size_t strict_case(const StrictCase &test, bool optimize, bool reuse) {
  const auto &c = test.numeric;
  auto inputs = host_inputs(c);
  GenerateOptions go{genType::CUDA};
  go.optimize = optimize; go.schedule = optimize ? ScheduleMode::Default : ScheduleMode::Baseline;
  go.kernel_name = "strict_tile";
  auto generated = generate(c.build(inputs), go);
  // Default's partition and fusion with every reduction on the scalar
  // schedule, so the kernel keeps the host reference's bits.
  scalar_reductions(generated);
  const auto tile = cuda_reduction_tile();
  size_t forced = force_test_schedule(generated, tile);
  size_t expected = test.cuda_tiles;
  // Subtract fused stages from the Baseline inventory: the tile runs neither
  // a prologue nor an epilogue.
  for (const auto &actual : generated.plan.stages)
    if (actual.compute && actual.compute->op == Op::REDUCE) {
      auto stage = actual;
      stage.value = stage.compute;
      if (strict_schedule_legal(stage, genType::CUDA, tile) &&
          !strict_schedule_legal(actual, genType::CUDA, tile, &generated.plan)) {
        check(expected > 0, c.name + " fused reduction is in the Baseline inventory");
        --expected;
      }
    }
  check(forced == expected, c.name + " forced reductions");
  size_t dispatched = 0;
  for (const auto &launch : generated.launches) {
    const auto geometry = expected_reduction_geometry(launch.output_numel);
    dispatched += launch.schedule == cuda_tile_transforms(static_cast<int>(launch.output_numel)) &&
                  launch.block_x == geometry.block_x && launch.shared_bytes == geometry.shared_bytes &&
                  launch.grid_x == geometry.grid_x;
  }
  check(dispatched == forced, c.name + " actual reduction dispatch");
  auto options = shared_options(reuse);
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  exercise_inputs(kernel, c, inputs, equal_bits, check);
  return forced;
}
// What Default plans for one reduction, written out by hand; the schedule
// tests' reduction_launch_policy holds the rule.
struct Planned {
  enum Layout { Scalar256, Blocks32, Tree } layout;
  int threads = 0, blocks = 1;
};
// How far two orders of each output's sum may round apart: 2 n u times the
// sum of its terms' magnitudes, u = 2^-24. A mean divides the sum by n, and
// the bound with it.
static std::vector<double> reorder_bound(const HostTensor &x, ReduceKind kind, const std::vector<int> &axes) {
  auto magnitude = x;
  for (float &v : magnitude.values) v = std::fabs(v);
  const auto total = host_reduce(magnitude, ReduceKind::Sum, axes, false);
  const double n = static_cast<double>(x.values.size()) / static_cast<double>(total.values.size());
  std::vector<double> moved;
  for (float t : total.values)
    moved.push_back(2.0 * n * 0x1p-24 * t / (kind == ReduceKind::Mean ? n : 1.0));
  return moved;
}
// One reduction stage under Default against Baseline. The scalar path, in
// 256-thread or 32-thread blocks, adds in index order: it has Baseline's bits
// and the host reference's. A tree adds a sum's or mean's terms in another
// order. Back on the scalar schedule its plan has Baseline's bits; the tree
// itself gives the same bits every call and, where the caller knows the terms,
// lands within moved[i] of Baseline's output i.
static void automatic_reduction_case(const NumericCase &c, bool reuse, const Planned &planned,
                                     const std::vector<double> &moved = {}, bool rebind = false) {
  auto inputs = host_inputs(c);
  auto root = c.build(inputs);
  auto expected = c.ref(c.inputs);
  auto runtime = shared_options(reuse);
  GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Baseline;
  auto baseline = CudaJitKernel::compile(root, options, runtime);
  for (const auto &launch : baseline.generated().launches)
    check(launch.schedule.kind == ScheduleKind::Scalar && launch.block_x == 256 &&
          launch.shared_bytes == 0, c.name + " Baseline scalar256 dispatch");
  auto baseline_values = baseline.run();
  equal_bits(baseline_values, expected.values, c.name + " Baseline host reference");

  options.schedule = ScheduleMode::Default;
  auto kernel = CudaJitKernel::compile(root, options, runtime);
  const auto &generated = kernel.generated();
  check(generated.plan.stages.size() == 1 && generated.launches.size() == 1,
        c.name + " Default one reduction launch including epilogue");
  const auto &stage = generated.plan.stages[0];
  const auto &launch = generated.launches[0];
  const size_t outputs = expected.values.size();
  check(stage.compute && stage.compute->op == Op::REDUCE &&
        stage.value->shape == expected.shape && launch.output_numel == outputs,
        c.name + " reduction output shape");
  const bool tree = planned.layout == Planned::Tree;
  check(stage.schedule == (tree ? tree_reduction_schedule(planned.threads, planned.blocks)
                           : planned.layout == Planned::Blocks32 ? cuda_thread_blocks() : StageSchedule{}) &&
        launch.schedule == stage.schedule, c.name + " Default plans " + schedule_text(stage.schedule));
  // A 32-lane tree packs eight outputs into a 256-thread block.
  const unsigned threads = planned.layout == Planned::Blocks32 ? 32u
                           : tree && planned.threads != 32     ? static_cast<unsigned>(planned.threads)
                                                               : 256u;
  const size_t grid = !tree                 ? (outputs + threads - 1) / threads
                      : planned.threads == 32 ? (outputs + 7) / 8
                                              : outputs * static_cast<size_t>(planned.blocks);
  check(launch.block_x == threads && launch.shared_bytes == 0 && launch.grid_x == grid,
        c.name + " Default actual dispatch");
  auto first = kernel.run();
  if (!tree) {
    equal_bits(first, baseline_values, c.name + " Default versus Baseline");
    equal_bits(first, expected.values, c.name + " Default host reference");
    if (rebind) {
      exercise_inputs(baseline, c, inputs, equal_bits, check);
      exercise_inputs(kernel, c, inputs, equal_bits, check);
    } else {
      equal_bits(kernel.run(), first, c.name + " Default repeat");
    }
    return;
  }
  equal_bits(kernel.run(), first, c.name + " Default repeat");
  if (!moved.empty()) {
    check(moved.size() == outputs && first.size() == outputs, c.name + " reordering bound per output");
    for (size_t i = 0; i < outputs; ++i) {
      const double want = baseline_values[i];
      // A NaN, an infinity and a sum of zeros come out the same in any order.
      // 4 ulp cover the rounding of a division or epilogue on the moved sum.
      const bool ok = moved[i] == 0 || !std::isfinite(want)
                          ? (std::isnan(first[i]) && std::isnan(want)) ||
                                std::bit_cast<uint32_t>(first[i]) == std::bit_cast<uint32_t>(baseline_values[i])
                          : std::fabs(first[i] - want) <= moved[i] + 4 * 0x1p-24 * std::fabs(want);
      check(ok, c.name + " Default within its reordering bound of Baseline at " + std::to_string(i));
    }
  }
  auto strict = CudaJitKernel::compile(strict_sums(generated), runtime);
  equal_bits(strict.run(), baseline_values, c.name + " strict sums versus Baseline");
  if (rebind) {
    exercise_inputs(baseline, c, inputs, equal_bits, check);
    exercise_inputs(strict, c, inputs, equal_bits, check);
  }
}
static size_t automatic_reductions(bool reuse) {
  HostRandom rng(20261029);
  struct ReductionCase {
    const char *name;
    std::vector<int> shape;
    ReduceKind kind;
    std::vector<int> axes;
    bool keepdims;
    Planned planned;
  };
  using K = ReduceKind;
  using P = Planned;
  const ReductionCase cases[] = {
    // Trailing axes with 32 or more terms: a tree, 64 lanes wide from 512 terms
    // while outputs x lanes x 2 stays within 65,536.
    {"odd row sum keepdims", {257, 513}, K::Sum, {1}, true, {P::Tree, 64}},
    {"odd row mean", {257, 513}, K::Mean, {1}, false, {P::Tree, 64}},
    {"square row sum", {1024, 1024}, K::Sum, {1}, false, {P::Tree, 64}},
    {"square row mean", {1024, 1024}, K::Mean, {1}, true, {P::Tree, 64}},
    {"short row sum", {1023, 33}, K::Sum, {1}, false, {P::Tree, 32}},
    {"short row mean", {1025, 33}, K::Mean, {1}, true, {P::Tree, 32}},
    {"row sum of 65,536 outputs", {65536, 64}, K::Sum, {1}, false, {P::Tree, 32}},
    {"row mean of 65,537 outputs", {65537, 64}, K::Mean, {1}, true, {P::Tree, 32}},
    // Other axes: a tree up to 1,024 outputs, of 32 lanes from 256 outputs.
    {"odd column sum", {257, 513}, K::Sum, {0}, false, {P::Tree, 32}},
    {"odd column mean keepdims", {257, 513}, K::Mean, {0}, true, {P::Tree, 32}},
    {"square column sum", {1024, 1024}, K::Sum, {0}, false, {P::Tree, 32}},
    {"column mean of 1,023 outputs", {33, 1023}, K::Mean, {0}, true, {P::Tree, 32}},
    // The scalar path: past 1,024 outputs over other axes, or below 32 terms.
    // 32-thread blocks up to 4,096 outputs that fill whole blocks.
    {"column sum of 1,025 outputs", {33, 1025}, K::Sum, {0}, false, {P::Scalar256}},
    {"column sum of 4,096 outputs", {64, 4096}, K::Sum, {0}, false, {P::Blocks32}},
    {"column mean of 4,097 outputs", {64, 4097}, K::Mean, {0}, true, {P::Scalar256}},
    {"16-term row sum", {1024, 16}, K::Sum, {1}, false, {P::Blocks32}},
    {"16-term row mean of 1,025 outputs", {1025, 16}, K::Mean, {1}, true, {P::Scalar256}},
    {"nonadjacent mean keepdims", {3, 33, 5}, K::Mean, {0, 2}, true, {P::Scalar256}},
  };
  size_t runs = 0;
  for (const auto &c : cases) {
    auto x = host_random(rng, c.shape);
    const auto moved = reorder_bound(x, c.kind, c.axes);
    NumericCase numeric{c.name, {std::move(x)},
      [=](const Tensors &t) { return reduce(t[0], c.kind, c.axes, c.keepdims); },
      [=](const Hosts &h) { return host_reduce(h[0], c.kind, c.axes, c.keepdims); }};
    automatic_reduction_case(numeric, reuse, c.planned, moved);
    ++runs;
  }

  // 33 outputs of 37 terms over the leading axis: a 32-lane tree. The special
  // rows cancel in index order only, and the epilogue divides by what is
  // left, so no bound holds for the tree itself.
  auto columns = host_random(rng, {37, 33});
  auto bias = host_random(rng, {1, 33});
  auto specials = strict_special_rows();
  for (size_t o = 0; o < specials.size(); ++o) {
    bias.values[o] = -0.0f;
    for (size_t r = 0; r < specials[o].size(); ++r)
      columns.values[r * 33 + o] = specials[o][r];
  }
  NumericCase column_epilogue{"column sum noncommutative epilogue",
    {std::move(columns), std::move(bias)},
    [](const Tensors &t) { return tensor(3.0f) / (t[1] - sum(t[0], {0}, true)); },
    [](const Hosts &h) {
      return host_binary('/', host_scalar(3.0f),
                         host_binary('-', h[1], host_reduce(h[0], K::Sum, {0}, true)));
    }};
  automatic_reduction_case(column_epilogue, reuse, {P::Tree, 32}, {}, true);
  ++runs;

  auto positive = host_random(rng, {33, 65});
  for (float &v : positive.values) v = std::fabs(v) + 0.25f;
  // The square root's slope is below 1 from 0.25 up, so the mean's bound holds
  // for the result.
  const auto positive_moved = reorder_bound(positive, K::Mean, {1});
  NumericCase row_epilogue{"row mean sqrt epilogue", {std::move(positive)},
    [](const Tensors &t) { return sqrt(mean(t[0], {1}, true) + tensor(0.25f)); },
    [](const Hosts &h) {
      auto result = host_reduce(h[0], K::Mean, {1}, true);
      for (float &v : result.values) v = std::sqrt(v + 0.25f);
      return result;
    }};
  automatic_reduction_case(row_epilogue, reuse, {P::Tree, 32}, positive_moved, true);
  return runs + 1;
}
// Sums and means that Default leaves on the scalar path in 32-thread blocks:
// fewer than 32 terms, or more than 1,024 outputs over the leading axis. Each
// thread adds its output's terms in index order, so the results equal
// Baseline's and the host reference's bit for bit, under a fused epilogue too.
// Each call reads the other input set than the call before it, so a launch
// that writes nothing leaves the other set's result. silent makes the kernel
// return before it writes.
static void thread_block_reductions(bool reuse, bool silent = false) {
  HostRandom rng(331);
  struct Case { const char *name; std::vector<int> shape; int axis; };
  const Case cases[] = {{"16-term rows", {1024, 16}, 1}, {"2,048 columns", {64, 2048}, 0}};
  for (const auto &c : cases)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Mean}) for (bool epilogue : {false, true}) {
      const std::string name = std::string("32-thread blocks, ") + c.name +
                               (kind == ReduceKind::Mean ? " mean" : " sum") + (epilogue ? " under an epilogue" : "");
      const HostTensor hosts[2] = {host_random(rng, c.shape), host_random(rng, c.shape)};
      const std::shared_ptr<const Tensor> sets[2] = {std::make_shared<Tensor>(hosts[0].shape, hosts[0].values),
                                                     std::make_shared<Tensor>(hosts[1].shape, hosts[1].values)};
      auto x = std::make_shared<Tensor>(hosts[0].shape, hosts[0].values);
      TensorPtr root = reduce(x, kind, std::vector<int>{c.axis}, false);
      if (epilogue) root = tensor(3.0f) / (root - tensor(0.5f));
      std::vector<float> expected[2];
      for (int set : {0, 1}) {
        auto reduced = host_reduce(hosts[set], kind, {c.axis}, false);
        if (epilogue)
          reduced = host_binary('/', host_scalar(3.0f), host_binary('-', reduced, host_scalar(0.5f)));
        expected[set] = std::move(reduced.values);
      }
      check(expected[0] != expected[1], name + " sets differ");
      auto generated = generate(root, {genType::CUDA});
      const size_t outputs = expected[0].size();
      check(generated.plan.stages.size() == 1 && generated.launches.size() == 1 &&
            generated.plan.stages[0].schedule == cuda_thread_blocks() &&
            (generated.plan.stages[0].compute != generated.plan.stages[0].value) == epilogue &&
            generated.launches[0].block_x == 32 && generated.launches[0].grid_x == outputs / 32 &&
            generated.launches[0].shared_bytes == 0, name + " planned by Default");
      if (silent) {
        const auto body = generated.source.find('{', generated.source.find("__global__ void"));
        check(body != std::string::npos, name + " silent fixture");
        generated.source.insert(body + 1, " return; ");
      }
      auto baseline = CudaJitKernel::compile(root, scalar_cuda, shared_options(reuse));
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      auto bind = [&](CudaJitKernel &k, int set) {
        const auto &binding = k.generated().bindings.at(0);
        check(binding.role == BufferRole::Input, name + " input binding");
        k.bind_input(binding.argument_index, sets[set]);
      };
      for (int call = 0; call < 4; ++call) {
        bind(kernel, call % 2);
        bind(baseline, call % 2);
        const auto got = kernel.run();
        equal_bits(got, expected[call % 2], name + " host reference call " + std::to_string(call));
        equal_bits(got, baseline.run(), name + " versus Baseline call " + std::to_string(call));
      }
    }
}
// Corpus special values (NaN rows, signed-zero columns, empty domains) under forced reductions.
static size_t corpus_reductions(const std::vector<NumericCase> &cases, bool reuse) {
  size_t runs = 0;
  for (const auto &c : cases) {
    auto inputs = host_inputs(c);
    GenerateOptions go{genType::CUDA}; go.kernel_name = "corpus"; go.schedule = ScheduleMode::Baseline;
    auto generated = generate(c.build(inputs), go);
    if (!force_test_schedule(generated, cuda_reduction_tile())) continue;
    auto options = shared_options(reuse);
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    auto expected = c.ref(c.inputs).values;
    matches(kernel.run(), expected, c.tolerance(), c.name + " forced reduction");
    matches(kernel.run(), expected, c.tolerance(), c.name + " forced reduction repeat");
    ++runs;
  }
  return runs;
}
// One tiled suffix sum and one max over nonadjacent axes in 32-thread blocks
// of the scalar path, in the same kernel.
static GeneratedKernel mixed_reductions() {
  HostRandom rng(77);
  auto x = host_random(rng, {64, 40}), z = host_random(rng, {3, 64, 5});
  auto graph = sum(std::make_shared<Tensor>(x.shape, x.values), {1}) +
               (max)(std::make_shared<Tensor>(z.shape, z.values), {0, 2});
  auto generated = generate(graph, scalar_cuda);
  for (auto &stage : generated.plan.stages)
    if (stage.compute && stage.compute->op == Op::REDUCE)
      stage.schedule = stage.compute->reduction.kind == ReduceKind::Sum ? cuda_tile_transforms(64)
                                                                        : cuda_thread_blocks();
  render_test_plan(generated);
  return generated;
}
static void reduction_metadata() {
  auto generated = mixed_reductions();
  // The sum's 64 outputs are one block of the tile: 64 threads, 64 by 32 floats.
  check(generated.launches.size() == 3 && generated.launches[0].shared_bytes == 8192 &&
        generated.launches[0].block_x == 64 &&
        generated.launches[0].grid_x == 1 && generated.launches[1].schedule == cuda_thread_blocks() &&
        generated.launches[1].block_x == 32 && generated.launches[1].grid_x == 2 &&
        generated.launches[2].schedule == StageSchedule{}, "mixed reduction fixture");
  {
    auto kernel = CudaJitKernel::compile(generated, shared_options(true));
    HostRandom rng(77);
    auto x = host_random(rng, {64, 40}), z = host_random(rng, {3, 64, 5});
    equal_bits(kernel.run(), host_binary('+', host_reduce(x, ReduceKind::Sum, {1}, false),
                                         host_reduce(z, ReduceKind::Max, {0, 2}, false)).values,
               "mixed reduction fixture values");
  }
  using Mutation = std::function<void(GeneratedKernel &)>;
  auto &tiled = generated.launches[0];
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"missing reduction plan", [](auto &g) { g.plan = {}; }},
    {"plan schedule cleared", [](auto &g) { g.plan.stages[0].schedule = {}; }},
    {"plan tiled nonadjacent", [](auto &g) {
       g.plan.stages[1].schedule = g.launches[1].schedule = cuda_tile_transforms(64);
       g.launches[1].block_x = 64; g.launches[1].grid_x = 1; g.launches[1].shared_bytes = 8192; }},
    {"launch kind row", [](auto &g) { g.launches[0].schedule.kind = ScheduleKind::CudaTreeRow; }},
    {"launch kind CPU", [](auto &g) { g.launches[1].schedule.kind = ScheduleKind::CpuScatter; }},
    {"launch fields zero", [](auto &g) { g.launches[0].schedule = {}; }},
    {"tile chunk field", [](auto &g) { g.launches[0].schedule.reduction_chunk = 32; }},
    {"tile chunks of 16 beside the plan's 32", [](auto &g) { g.launches[0].schedule.transforms.back().amount = 16; }},
    {"tile launch without its shared chunk", [](auto &g) {
       g.launches[0].schedule.transforms.pop_back(); g.launches[0].shared_bytes = 0; }},
    {"thread blocks chunk 32", [](auto &g) { g.launches[1].schedule.reduction_chunk = 32; }},
    {"scalar chunk", [](auto &g) { g.launches[2].schedule.reduction_chunk = 32; }},
    {"tile grid +1", [](auto &g) { ++g.launches[0].grid_x; }},
    {"tile grid -1", [](auto &g) { --g.launches[0].grid_x; }},
    {"thread blocks grid of 256-thread blocks", [](auto &g) { g.launches[1].grid_x = 1; }},
    {"tile block 32", [](auto &g) { g.launches[0].block_x = 32; }},
    {"tile block 128", [](auto &g) { g.launches[0].block_x = 128; }},
    {"thread blocks block 256", [](auto &g) { g.launches[1].block_x = 256; }},
    {"tile shared 0", [](auto &g) { g.launches[0].shared_bytes = 0; }},
    {"tile shared 8196", [](auto &g) { g.launches[0].shared_bytes = 8196; }},
    {"thread blocks shared", [](auto &g) { g.launches[1].shared_bytes = 8192; }},
    {"tile missing read", [](auto &g) { g.launches[0].read_buffers.clear(); }},
    {"thread blocks extra read", [](auto &g) { g.launches[1].read_buffers.insert(g.launches[1].read_buffers.begin(), 0); }},
    {"tile destination", [](auto &g) { g.launches[0].destination_buffer = g.launches[1].destination_buffer; }},
    {"tile output count", [](auto &g) { ++g.launches[0].output_numel; }},
    {"plan and launch reads", [](auto &g) { g.plan.stages[0].read_buffers.clear(); g.launches[0].read_buffers.clear(); }},
    {"thread blocks of 64 beside the plan's 32", [](auto &g) {
       g.launches[1].schedule.transforms[0].amount = 64; g.launches[1].block_x = 64; g.launches[1].grid_x = 1; }},
    {"thread blocks without their plan's transformation", [](auto &g) {
       g.launches[1].schedule = {}; g.launches[1].block_x = 256; g.launches[1].grid_x = 1; }},
  };
  check(tiled.read_buffers.size() == 1 && generated.launches[1].read_buffers.size() == 1 &&
        tiled.read_buffers != generated.launches[1].read_buffers, "reduction fixture read sets");
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad, shared_options(true)); }, name);
  }
  // Only the new kinds need a plan; metadata-only Scalar and tiled callers stay accepted.
  {
    auto a = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
    auto legacy = force_test_tiles(generate(matmul(a, a) + tensor(0.5f), scalar_cuda));
    check(legacy.launches.size() == 2 && tiled_schedule(legacy.launches[0].schedule) &&
          legacy.launches[1].schedule.kind == ScheduleKind::Scalar, "legacy metadata fixture");
    // A tile's blocks and threads follow its stage's nest, so it needs its plan.
    legacy.plan = {};
    rejects([&] { CudaJitKernel::compile(legacy, shared_options(true)); }, "metadata-only tiled launch");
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
    fails_with([&] { CudaJitKernel::compile(bad, shared_options(true)); }, "loaded-function limits");
  };
  limited(0, "__launch_bounds__(32) ", "");
  limited(1, "__launch_bounds__(16) ", "");
  limited(0, "  __shared__ float pad[11264];\n  ((volatile float *)pad)[threadIdx.x] = 0.0f;\n",
          "extern __shared__ float shared[];\n");
}
// Value mutants of the tiled source must miscompare on the rows designed to
// expose them. A mutant rewrites every match of its pattern, so both the
// loop over whole chunks and the last short chunk change.
static void reduction_negative_controls() {
  struct Mutant { const char *name, *pattern, *replacement; };
  const Mutant mutants[] = {
    // The steps of every chunk, and the chunks, in falling order.
    {"strict_sum_specials_suffix", R"(for \(int (i\d+) = 0; \1 < (\d+); \1\+\+\) \{)",
                                   "for (int r$1 = 0; r$1 < $2; r$1++) { const int $1 = $2 - 1 - r$1;"},
    {"strict_sum_specials_suffix", R"(__uint_as_float\(0x00000000u\))", "__uint_as_float(0x80000000u)"},
    {"strict_sum_specials_suffix", R"(__fadd_rn\()", "test_ftz_add("},
    // No store: the output keeps what the device buffer held.
    {"strict_sum_specials_suffix", R"(output\[)", "if (false) output["},
    {"strict_max_specials_suffix", R"( \|\| (v\d+) != \1\) \?)", ") ?"},
    {"strict_min_specials_suffix", R"(\((v\d+) < (v\d+) \|\|)", "($1 <= $2 ||"},
    // A seed of +0 in place of each row's first term.
    {"strict_min_specials_suffix", R"(= buf0\[v\d+\];(\n\s*float v\d+ = v\d+;))", "= __uint_as_float(0x00000000u);$1"},
    {"strict_mean_suffix_keepdims", R"(__uint_as_float\(0x42140000u\))", "__uint_as_float(0x42100000u)"},
  };
  for (const auto &m : mutants) {
    bool found = false;
    for (const auto &c : strict_schedule_cases()) if (c.numeric.name == m.name) {
      found = true;
      auto inputs = host_inputs(c.numeric);
      auto generated = generate(c.numeric.build(inputs), scalar_cuda);
      check(force_test_schedule(generated, cuda_reduction_tile()) == 1, c.numeric.name + " tiled mutant fixture");
      const std::string mutated = std::regex_replace(generated.source, std::regex(m.pattern), m.replacement);
      check(mutated != generated.source, c.numeric.name + " mutant anchor " + m.pattern);
      generated.source = "__device__ float test_ftz(float x) { unsigned b = __float_as_uint(x); "
                         "return __uint_as_float((b & 0x7f800000u) ? b : b & 0x80000000u); }\n"
                         "__device__ float test_ftz_add(float a, float b) { return __fadd_rn(a, test_ftz(b)); }\n" +
                         mutated;
      auto wrong = CudaJitKernel::compile(std::move(generated), shared_options(true));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " mutant"); },
                 c.numeric.name + " mutant element");
    }
    check(found, std::string(m.name) + " reduction negative case found");
  }
}
// The reduction tile, reduction_tile(stage): blocks of 64 outputs, a thread
// each, that copy chunks of 32 terms to shared memory and add them in index
// order. Its results equal Baseline's and the host reference's bit for bit
// for every kind: below, at and above one chunk and two, over output counts
// that 64 does and does not divide, rank-3 inputs and kept dimensions. Each
// call reads the other input set than the call before it, so a launch that
// writes nothing leaves the other set's result. silent makes every kernel
// skip its stores.
static size_t reduction_tiles(bool reuse, bool silent = false) {
  HostRandom rng(641);
  using T = TransformKind;
  struct Case {
    const char *name;
    std::vector<int> shape, axes;
    bool keepdims;
    // Written out by hand: the tile's transformations and its launch.
    std::vector<Transform> transforms;
    uint32_t grid;
  };
  const std::vector<Transform> one_block{{T::Local, 0, 64}, {T::Share, 1, 32}},
      blocks{{T::Local, 0, 64}, {T::Share, 2, 32}},
      padded_block{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}},
      padded_blocks{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 2, 32}};
  const Case cases[] = {
    {"128 rows of 10 terms", {128, 10}, {1}, false, blocks, 2},
    {"64 rows of 32 terms", {64, 32}, {1}, false, one_block, 1},
    {"128 rows of 33 terms", {128, 33}, {1}, false, blocks, 2},
    {"192 rows of 64 terms", {192, 64}, {1}, false, blocks, 3},
    {"64 rows of 100 terms", {64, 100}, {1}, false, one_block, 1},
    {"1 row of 70 terms", {1, 70}, {1}, false, padded_block, 1},
    {"all 77 terms", {7, 11}, {0, 1}, false, padded_block, 1},
    {"33 rows of 70 terms", {33, 70}, {1}, false, padded_block, 1},
    {"65 rows of 32 terms", {65, 32}, {1}, false, padded_blocks, 2},
    {"257 rows of 40 terms, kept", {257, 40}, {1}, true, padded_blocks, 5},
    {"rank 3 over the last axis", {4, 32, 40}, {2}, false, blocks, 2},
    {"rank 3 over the last axis, ragged", {5, 13, 34}, {2}, false, padded_blocks, 2},
    {"rank 3 over the last two axes", {70, 5, 9}, {1, 2}, false, padded_blocks, 2},
    {"rank 3 over the last two axes, kept", {64, 8, 8}, {1, 2}, true, one_block, 1},
    {"rank 3 before an axis of 1", {3, 44, 1}, {1}, false, padded_block, 1},
  };
  size_t runs = 0;
  for (const auto &c : cases)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Min, ReduceKind::Max}) {
      const char *kinds[] = {"sum", "mean", "min", "max"};
      const std::string name = std::string("reduction tile, ") + c.name + ", " + kinds[static_cast<int>(kind)];
      HostTensor hosts[2] = {host_random(rng, c.shape), host_random(rng, c.shape)};
      // The first set's leading rows hold the values a min or max must keep
      // the bits of: a NaN first, in the middle and last, two NaNs of which
      // the first wins, both infinities, and zeros of both signs.
      size_t terms = 1;
      for (int axis : c.axes) terms *= static_cast<size_t>(c.shape[axis]);
      const size_t rows = hosts[0].values.size() / terms;
      auto term = [&](size_t row, size_t at) -> float & { return hosts[0].values[row * terms + at]; };
      constexpr float inf = std::numeric_limits<float>::infinity();
      term(0, 0) = std::bit_cast<float>(0x7fc01234u);
      if (rows > 1) term(1, terms / 2) = std::bit_cast<float>(0xffc00042u);
      if (rows > 2) term(2, terms - 1) = std::bit_cast<float>(0x7fc0beefu);
      if (rows > 3) { term(3, 1) = std::bit_cast<float>(0x7fd00001u); term(3, 2) = std::bit_cast<float>(0xffe00002u); }
      if (rows > 4) { term(4, 0) = inf; term(4, terms - 1) = -inf; }
      if (rows > 5) for (size_t at = 0; at < terms; ++at) term(5, at) = at % 2 ? -0.0f : 0.0f;
      const std::shared_ptr<const Tensor> sets[2] = {std::make_shared<Tensor>(hosts[0].shape, hosts[0].values),
                                                     std::make_shared<Tensor>(hosts[1].shape, hosts[1].values)};
      auto x = std::make_shared<Tensor>(hosts[0].shape, hosts[0].values);
      TensorPtr root = reduce(x, kind, c.axes, c.keepdims);
      std::vector<float> expected[2];
      for (int set : {0, 1}) expected[set] = host_reduce(hosts[set], kind, c.axes, c.keepdims).values;
      check(expected[0] != expected[1], name + " sets differ");
      auto generated = generate(root, scalar_cuda);
      check(generated.plan.stages.size() == 1, name + " is one stage");
      generated.plan.stages[0].schedule = reduction_tile(generated.plan.stages[0]);
      render_test_plan(generated);
      const size_t outputs = expected[0].size();
      check(generated.plan.stages[0].schedule.transforms == c.transforms &&
            generated.plan.stages[0].schedule.kind == ScheduleKind::Scalar &&
            generated.launches.size() == 1 && generated.launches[0].block_x == 64 &&
            generated.launches[0].grid_x == c.grid && generated.launches[0].shared_bytes == 8192 &&
            generated.launches[0].output_numel == outputs,
            name + " plans " + schedule_text(generated.plan.stages[0].schedule));
      if (silent) {
        const std::string stored = std::regex_replace(generated.source, std::regex(R"(output\[)"), "if (false) output[");
        check(stored != generated.source, name + " silent fixture");
        generated.source = stored;
      }
      auto baseline = CudaJitKernel::compile(root, scalar_cuda, shared_options(reuse));
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      auto bind = [&](CudaJitKernel &k, int set) {
        const auto &binding = k.generated().bindings.at(0);
        check(binding.role == BufferRole::Input, name + " input binding");
        k.bind_input(binding.argument_index, sets[set]);
      };
      for (int call = 0; call < 4; ++call) {
        bind(kernel, call % 2);
        bind(baseline, call % 2);
        const auto got = kernel.run(), strict = baseline.run();
        equal_bits(got, expected[call % 2], name + " host reference call " + std::to_string(call));
        equal_bits(got, strict, name + " versus Baseline call " + std::to_string(call));
        // A min or max selects a term, so it keeps that term's bits, a NaN's
        // payload and sign included.
        if (kind == ReduceKind::Min || kind == ReduceKind::Max)
          for (size_t i = 0; i < got.size(); ++i)
            check(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(strict[i]),
                  name + " Baseline's bits at " + std::to_string(i) + " call " + std::to_string(call));
      }
      ++runs;
    }
  // One row of ones behind a quiet NaN: a min or max seeded from an infinity
  // instead of the row's first term returned 0x7fffffff here.
  for (int terms : {17, 31})
    for (auto kind : {ReduceKind::Min, ReduceKind::Max}) {
      const std::string name = "reduction tile, a NaN before " + std::to_string(terms - 1) + " ones, " +
                               (kind == ReduceKind::Min ? "min" : "max");
      std::vector<float> values(static_cast<size_t>(terms), 1.0f);
      values[0] = std::bit_cast<float>(0x7fc00000u);
      TensorPtr root = reduce(std::make_shared<Tensor>(std::vector<int>{1, terms}, values), kind, std::vector<int>{1}, false);
      auto generated = generate(root, scalar_cuda);
      generated.plan.stages.at(0).schedule = reduction_tile(generated.plan.stages[0]);
      render_test_plan(generated);
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      const auto got = kernel.run();
      const auto strict = CudaJitKernel::compile(root, scalar_cuda, shared_options(reuse)).run();
      check(got.size() == 1 && strict.size() == 1 && std::bit_cast<uint32_t>(strict[0]) == 0x7fc00000u &&
                std::bit_cast<uint32_t>(got[0]) == 0x7fc00000u,
            name + " keeps the NaN's bits");
      ++runs;
    }
  return runs;
}
// One warp per output, wider single-block outputs, and splits: 4 blocks of 128 lanes leave many
// lanes without terms on short rows, and 32 blocks of 1024 lanes reach the widest fold.
static const StageSchedule tree_configs[] = {
  tree_reduction_schedule(32), tree_reduction_schedule(64), tree_reduction_schedule(1024),
  tree_reduction_schedule(128, 4), tree_reduction_schedule(1024, 32)};
static std::string tree_label(const StageSchedule &s) {
  return "tree " + std::to_string(cuda_tree(s)->threads) + "x" + std::to_string(cuda_tree(s)->blocks);
}
// Forces s on legal reductions, or only on min/max, whose trees must stay exact.
static size_t force_tree(GeneratedKernel &generated, const StageSchedule &s, bool exact_only) {
  size_t forced = 0;
  for (auto &stage : generated.plan.stages) {
    if (!strict_schedule_legal(stage, generated.backend, s, &generated.plan)) continue;
    auto kind = stage.compute->reduction.kind;
    if (exact_only && kind != ReduceKind::Min && kind != ReduceKind::Max) continue;
    stage.schedule = s;
    stage.reason = "test-selected " + tree_label(s);
    ++forced;
  }
  if (forced) render_test_plan(generated);
  return forced;
}
// Update when the corpus changes: a case that stops taking lanes fails here.
static constexpr size_t expected_laned_stages = 107;
// Lanes on CUDA give each thread several outputs. Forced on every matmul and
// reduction of the corpus with an output axis the width divides, they must
// equal the scalar reference bit for bit, call after call.
static size_t lanes_exact(bool reuse) {
  auto cases = numeric_cases();
  for (const auto &c : schedule_cases()) cases.push_back(c.numeric);
  for (const auto &c : strict_schedule_cases()) cases.push_back(c.numeric);
  for (const auto &c : lane_cases()) cases.push_back(c.numeric);
  size_t forced = 0;
  for (const auto &c : cases) for (int width : {4, 8}) {
    auto inputs = host_inputs(c);
    auto generated = generate(c.build(inputs), scalar_cuda);
    const auto scalar_source = generated.source;
    size_t n = force_test_lanes(generated, width);
    if (!n) continue;
    forced += n;
    const std::string name = c.name + " " + std::to_string(width) + " lanes";
    check(generated.source != scalar_source, name + " change the source");
    for (size_t k = 0, launch = 0; k < generated.plan.stages.size(); ++k) {
      const auto &stage = generated.plan.stages[k];
      const size_t numel = static_cast<size_t>(checked_numel(stage.value->shape));
      if (!numel) continue;
      const size_t lanes = static_cast<size_t>(loop_nest(stage).lanes());
      if (lanes > 1)
        check(generated.launches.at(launch).grid_x == (numel / lanes + 255) / 256,
              name + " launch one thread per group of lanes");
      ++launch;
    }
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    auto expected = c.ref(c.inputs).values;
    for (int call = 0; call < 2; ++call)
      matches(kernel.run(), expected, c.tolerance(), name + " call " + std::to_string(call));
  }
  return forced;
}
// The output blocks Default picks for sums of products run on the device and
// match Baseline, whose stages run one thread per output, bit for bit.
static void automatic_output_blocks(bool reuse) {
  HostRandom rng(93);
  auto input = [&](std::vector<int> shape) {
    const auto h = host_random(rng, std::move(shape));
    return std::make_shared<Tensor>(h.shape, h.values);
  };
  const std::pair<const char *, TensorPtr> cases[] = {
    {"3x3 convolution", nn::conv2d(input({2, 8, 128, 128}), input({16, 8, 3, 3}), input({16}), 1, 1)},
    {"strided grouped convolution", nn::conv2d(input({1, 16, 96, 96}), input({32, 8, 3, 3}), nullptr, 2, 1, 1, 2)},
    {"batched products", sum(input({4, 128, 256, 1}) * input({4, 1, 256, 128}), {2})},
  };
  for (const auto &[name, out] : cases) {
    GenerateOptions selected{genType::CUDA}, reference{genType::CUDA};
    reference.schedule = ScheduleMode::Baseline;
    auto generated = generate(out, selected);
    size_t blocks = 0;
    for (const auto &stage : generated.plan.stages) blocks += !stage.schedule.transforms.empty();
    check(blocks == 1, std::string(name) + " takes one output block");
    auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
    auto baseline = CudaJitKernel::compile(generate(out, reference), shared_options(reuse));
    const auto expected = baseline.run();
    for (int call = 0; call < 2; ++call)
      equal_bits(kernel.run(), expected, std::string(name) + " output block call " + std::to_string(call));
  }
  // The same sums over no terms have nothing to share and stay scalar.
  const std::pair<const char *, TensorPtr> empty[] = {
    {"sum over no terms", sum(input({4, 128, 0, 1}) * input({4, 1, 0, 128}), {2})},
    {"mean over no terms", mean(input({4, 128, 0, 1}) * input({4, 1, 0, 128}), {2})},
  };
  for (const auto &[name, out] : empty) {
    auto kernel = CudaJitKernel::compile(generate(out, {genType::CUDA}), shared_options(reuse));
    const float fill = name[0] == 's' ? 0.0f : std::numeric_limits<float>::quiet_NaN();
    equal_bits(kernel.run(), std::vector<float>(4 * 128 * 128, fill), name);
  }
}
// A tree sum's rounding is its groups': each thread adds its partial's terms from +0, and the
// partials fold within each warp, then across a block's warps, then across blocks. Rows of
// 3000 terms leave the 1024-lane trees partials with no term and the split ones whole blocks.
// A kernel keeps its device output between calls, so each call reads the other of two input
// sets than the call before it: one that launched nothing would return the other set's sums.
static void tree_sum_order(bool reuse) {
  HostRandom rng(193);
  const HostTensor hosts[2] = {host_random(rng, {5, 3000}), host_random(rng, {5, 3000})};
  const std::shared_ptr<const Tensor> sets[2] = {std::make_shared<Tensor>(hosts[0].shape, hosts[0].values),
                                                 std::make_shared<Tensor>(hosts[1].shape, hosts[1].values)};
  auto x = std::make_shared<Tensor>(hosts[0].shape, hosts[0].values);
  for (const auto &s : tree_configs)
    for (bool mean_of : {false, true}) {
      auto generated = generate(mean_of ? mean(x, {1}) : sum(x, {1}), scalar_cuda);
      check(force_tree(generated, s, false) == 1, tree_label(s) + " sum order fixture");
      std::vector<size_t> groups;
      for (const Transform &t : s.transforms) groups.push_back(static_cast<size_t>(t.amount));
      std::vector<float> expected[2];
      for (int set : {0, 1})
        for (size_t row = 0; row < 5; ++row) {
          const auto first = hosts[set].values.begin() + row * 3000;
          const float total = host_group_sum(std::vector<float>(first, first + 3000), groups);
          expected[set].push_back(mean_of ? total / 3000.0f : total);
        }
      check(expected[0] != expected[1], tree_label(s) + " sum order sets differ");
      const size_t argument = generated.bindings.at(0).argument_index;
      check(generated.bindings.at(0).role == BufferRole::Input, tree_label(s) + " sum order input binding");
      auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
      for (int call = 0; call < 3; ++call) {
        kernel.bind_input(argument, sets[call % 2]);
        equal_bits(kernel.run(), expected[call % 2],
                   tree_label(s) + (mean_of ? " mean" : " sum") + " order call " + std::to_string(call));
      }
    }
}
// Matmul tiles written as transformations: a block's threads are the low 16 rows and columns
// (Local), with lanes 16 apart (Unroll), and stage each chunk of K in shared memory (Share).
// Every output adds its products in ascending K, so results equal the scalar stage's bit for
// bit: with K a multiple of the chunk or not, in batches, under a fused epilogue, and with a
// broadcast or constant operand. Each call reads the other input set than the call before it.
static void shared_tiles(bool reuse) {
  HostRandom rng(293);
  auto random = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  // blocks is the launch's grid: a block per tile of the output, of the
  // output padded to whole tiles where the tile does not divide M or N.
  struct Case { const char *name; std::vector<int> a, b; int lanes, steps; uint32_t blocks; bool epilogue = false; };
  const Case cases[] = {
    {"16x16 tile", {32, 48}, {48, 64}, 1, 16, 8},
    {"16x16 tile, K below one chunk", {16, 5}, {5, 32}, 1, 16, 2},
    {"16x16 tile, ragged K", {48, 37}, {37, 16}, 1, 16, 3},
    {"32x32 register tile", {64, 40}, {40, 96}, 2, 16, 6},
    {"64x64 register tile", {128, 50}, {50, 64}, 4, 16, 2},
    {"64x64 register tile, chunks of 5", {64, 23}, {23, 128}, 4, 5, 2},
    {"64x64 register tile, chunks of 64", {64, 100}, {100, 64}, 4, 64, 1},
    {"batched 32x32 register tile", {3, 64, 24}, {3, 24, 32}, 2, 16, 6},
    {"batch broadcast over one matrix", {5, 32, 20}, {20, 48}, 1, 8, 30},
    {"tile under bias and relu", {64, 30}, {30, 64}, 4, 16, 1, true},
    {"16x16 tile, ragged M", {20, 48}, {48, 32}, 1, 16, 4},
    {"64x64 register tile, ragged N", {64, 40}, {40, 70}, 4, 16, 2},
    {"64x64 register tile, ragged M and N", {100, 50}, {50, 130}, 4, 16, 6},
    {"16x16 tile, ragged M and N, K below one chunk", {33, 5}, {5, 17}, 1, 16, 6},
    {"32x32 register tile, ragged M, N and K", {65, 37}, {37, 81}, 2, 16, 9},
    {"16x16 tile, ragged, one step in the last chunk", {65, 65}, {65, 81}, 1, 16, 30},
    {"16x16 tile, ragged, K of one step", {65, 1}, {1, 81}, 1, 16, 30},
    {"32x32 register tile, ragged, chunks of 5", {40, 23}, {23, 70}, 2, 5, 6},
    {"64x64 register tile, output smaller than one tile", {5, 3}, {3, 2}, 4, 16, 1},
    {"3 lanes, ragged", {50, 20}, {20, 100}, 3, 16, 6},
    {"5 lanes, ragged", {70, 9}, {9, 90}, 5, 16, 2},
    {"6 lanes, ragged", {100, 9}, {9, 200}, 6, 16, 6},
    {"7 lanes, ragged", {113, 9}, {9, 112}, 7, 16, 2},
    {"8 lanes, an output of 2 rows", {2, 40}, {40, 300}, 8, 16, 3},
    {"ragged batch", {3, 20, 7}, {3, 7, 70}, 1, 16, 30},
    {"ragged batch broadcast over one matrix", {4, 33, 20}, {20, 50}, 2, 16, 16},
    {"ragged tile under bias and relu", {65, 30}, {30, 81}, 4, 16, 4, true},
  };
  // Blocks need not be tiles: two rows of 128 columns each, and blocks of 16
  // outputs that cross the ends of rows of 100, without shared chunks there.
  // Padded, the rows of 100 take blocks of 16 columns; lanes divide columns
  // of 6 padded to 8; a pad alone only launches more threads; and a shared
  // chunk serves blocks with lanes along padded columns only.
  using T = TransformKind;
  struct Free { const char *name; std::vector<int> a, b; std::vector<Transform> transforms; uint32_t grid, block, shared; };
  const Free free_blocks[] = {
    {"blocks of two rows", {64, 40}, {40, 128}, {{T::Local, 0, 256}, {T::Share, 2, 16}}, 32, 256, 4 * (32 + 2048)},
    {"blocks across row ends", {48, 40}, {40, 100}, {{T::Local, 0, 16}}, 300, 16, 0},
    {"padded blocks of 16 columns", {48, 40}, {40, 100}, {{T::Split, 0, 100}, {T::Pad, 1, 16}, {T::Local, 1, 16}},
     336, 16, 0},
    {"lanes along padded columns", {5, 7}, {7, 6}, {{T::Split, 0, 6}, {T::Pad, 1, 4}, {T::Unroll, 1, 4}}, 1, 256, 0},
    {"a pad alone", {5, 7}, {7, 6}, {{T::Pad, 0, 256}}, 1, 256, 0},
    {"a shared chunk with lanes along padded columns", {32, 40}, {40, 50},
     {{T::Split, 0, 50}, {T::Pad, 1, 32}, {T::Local, 0, 16}, {T::Local, 2, 16}, {T::Unroll, 2, 2}, {T::Share, 5, 16}},
     4, 256, 4 * (256 + 512)},
  };
  for (const auto &c : free_blocks) {
    auto x = std::make_shared<Tensor>(c.a, random(c.a).values), y = std::make_shared<Tensor>(c.b, random(c.b).values);
    auto generated = generate(matmul(x, y), scalar_cuda), scalar = generated;
    generated.plan.stages.at(0).schedule.transforms = c.transforms;
    render_test_plan(generated);
    const auto &launch = generated.launches.at(0);
    check(launch.grid_x == c.grid && launch.block_x == c.block && launch.shared_bytes == c.shared,
          std::string(c.name) + " launch");
    equal_bits(CudaJitKernel::compile(generated, shared_options(reuse)).run(),
               CudaJitKernel::compile(scalar, shared_options(reuse)).run(), c.name);
  }
  // A pad is a transformation of any stage: an elementwise stage in blocks of
  // 4 rows by 16 columns of its padded [6, 10] output, a sum with 4 lanes
  // along 9 columns padded to 12, and 32 sums in blocks of 5.
  {
    auto u = std::make_shared<Tensor>(std::vector<int>{6, 10}, random({6, 10}).values);
    auto v = std::make_shared<Tensor>(std::vector<int>{6, 10}, random({6, 10}).values);
    auto w = std::make_shared<Tensor>(std::vector<int>{7, 9, 5}, random({7, 9, 5}).values);
    auto z = std::make_shared<Tensor>(std::vector<int>{32, 20}, random({32, 20}).values);
    struct Padded { const char *name; TensorPtr out; std::vector<Transform> transforms; uint32_t grid, block; };
    const Padded padded[] = {
      {"padded elementwise blocks", u * v + u,
       {{T::Split, 0, 10}, {T::Pad, 1, 16}, {T::Pad, 0, 4}, {T::Local, 0, 4}, {T::Local, 2, 16}}, 2, 64},
      {"sum lanes along padded columns", sum(w, {2}), {{T::Split, 0, 9}, {T::Pad, 1, 4}, {T::Unroll, 1, 4}}, 1, 256},
      {"sums in padded blocks of 5", sum(z, {1}), {{T::Pad, 0, 5}, {T::Local, 0, 5}}, 7, 5},
    };
    for (const auto &c : padded) {
      auto generated = generate(c.out, scalar_cuda), scalar = generated;
      check(generated.plan.stages.size() == 1, std::string(c.name) + " is one stage");
      generated.plan.stages.at(0).schedule.transforms = c.transforms;
      render_test_plan(generated);
      const auto &launch = generated.launches.at(0);
      check(launch.grid_x == c.grid && launch.block_x == c.block && launch.shared_bytes == 0,
            std::string(c.name) + " launch");
      equal_bits(CudaJitKernel::compile(generated, shared_options(reuse)).run(),
                 CudaJitKernel::compile(scalar, shared_options(reuse)).run(), c.name);
    }
  }
  for (const auto &c : cases) {
    const HostTensor a[2] = {random(c.a), random(c.a)}, b[2] = {random(c.b), random(c.b)};
    const HostTensor bias = random({c.b.back()});
    const std::shared_ptr<const Tensor> sets[2][2] = {
      {std::make_shared<Tensor>(a[0].shape, a[0].values), std::make_shared<Tensor>(b[0].shape, b[0].values)},
      {std::make_shared<Tensor>(a[1].shape, a[1].values), std::make_shared<Tensor>(b[1].shape, b[1].values)}};
    auto x = std::make_shared<Tensor>(a[0].shape, a[0].values), y = std::make_shared<Tensor>(b[0].shape, b[0].values);
    TensorPtr out = matmul(x, y);
    if (c.epilogue) out = relu(out + std::make_shared<Tensor>(bias.shape, bias.values));
    GenerateOptions tiled{genType::CUDA};
    auto generated = generate(out, tiled), scalar = generated;
    size_t matmuls = 0;
    for (size_t k = 0; k < generated.plan.stages.size(); ++k) {
      auto &stage = generated.plan.stages[k];
      if (!stage.compute || stage.compute->op != Op::MATMUL) continue;
      ++matmuls;
      scalar.plan.stages[k].schedule = {};
      stage.schedule = shared_tile(stage, c.lanes, c.steps);
      check(c.epilogue == (stage.compute != stage.value), std::string(c.name) + " epilogue fusion");
    }
    check(matmuls == 1, std::string(c.name) + " has one matmul stage");
    render_test_plan(generated);
    render_test_plan(scalar);
    const auto &launch = generated.launches.at(0);
    check(launch.block_x == 256 && launch.shared_bytes != 0 && launch.grid_x == c.blocks,
          std::string(c.name) + " launches one block of 256 threads per tile");
    auto kernel = CudaJitKernel::compile(generated, shared_options(reuse));
    auto reference = CudaJitKernel::compile(scalar, shared_options(reuse));
    auto bind = [&](CudaJitKernel &k, int set) {
      for (const auto &binding : generated.bindings) {
        if (binding.role != BufferRole::Input || (binding.input != x && binding.input != y)) continue;
        k.bind_input(binding.argument_index, sets[set][binding.input == y]);
      }
    };
    std::vector<float> expected[2];
    for (int set : {0, 1}) {
      bind(reference, set);
      expected[set] = reference.run();
    }
    check(expected[0] != expected[1], std::string(c.name) + " input sets differ");
    for (int call = 0; call < 3; ++call) {
      bind(kernel, call % 2);
      equal_bits(kernel.run(), expected[call % 2], std::string(c.name) + " call " + std::to_string(call));
    }
  }
  // Operands read in place through a transposed or permuted view. A transposed right operand's
  // columns lie K floats apart, so its tile is stored with the thread's column innermost and
  // turned by the step; a transposed left operand's tile keeps the operand's order.
  struct View { const char *name; std::vector<int> a, b; bool left, right; int lanes, steps; };
  const View views[] = {
    {"transposed right operand, 64x64 tile", {128, 40}, {64, 40}, false, true, 4, 16},
    {"transposed right operand, 16x16 tile, ragged K", {32, 21}, {48, 21}, false, true, 1, 16},
    {"transposed right operand, chunks of 5", {64, 23}, {64, 23}, false, true, 2, 5},
    {"transposed left operand, 64x64 tile", {40, 128}, {40, 64}, true, false, 4, 16},
    {"both operands transposed", {37, 64}, {64, 37}, true, true, 4, 16},
    {"permuted right operand of a batch", {4, 256, 64}, {4, 256, 64}, false, true, 4, 16},
    {"transposed right operand, ragged 64x64 tile", {100, 40}, {70, 40}, false, true, 4, 16},
    {"transposed left operand, ragged 16x16 tile", {40, 33}, {40, 50}, true, false, 1, 16},
    {"both operands transposed, ragged 32x32 tile", {37, 65}, {70, 37}, true, true, 2, 16},
    {"permuted right operand of a ragged batch", {4, 250, 64}, {4, 270, 64}, false, true, 4, 16},
  };
  for (const auto &c : views) {
    const HostTensor a[2] = {random(c.a), random(c.a)}, b[2] = {random(c.b), random(c.b)};
    const std::shared_ptr<const Tensor> sets[2][2] = {
      {std::make_shared<Tensor>(a[0].shape, a[0].values), std::make_shared<Tensor>(b[0].shape, b[0].values)},
      {std::make_shared<Tensor>(a[1].shape, a[1].values), std::make_shared<Tensor>(b[1].shape, b[1].values)}};
    auto x = std::make_shared<Tensor>(a[0].shape, a[0].values), y = std::make_shared<Tensor>(b[0].shape, b[0].values);
    auto turned = [](const TensorPtr &t) { return t->shape.size() == 3 ? permute(t, {0, 2, 1}) : transpose(t); };
    const TensorPtr out = matmul(c.left ? turned(x) : x, c.right ? turned(y) : y);
    GenerateOptions in_place{genType::CUDA};
    auto generated = generate(out, in_place);
    check(generated.plan.stages.size() == 1 && generated.plan.stages[0].read_buffers == std::vector<size_t>{0, 1},
          std::string(c.name) + " reads its views in place");
    generated.plan.stages[0].schedule = {};
    generated.plan.stages[0].schedule = shared_tile(generated.plan.stages[0], c.lanes, c.steps);
    render_test_plan(generated);
    auto kernel = CudaJitKernel::compile(generated, shared_options(reuse));
    auto reference = CudaJitKernel::compile(generate(out, scalar_cuda), shared_options(reuse));
    auto bind = [&](CudaJitKernel &k) { return [&](int set) {
      for (const auto &binding : k.generated().bindings) {
        if (binding.role != BufferRole::Input || (binding.input != x && binding.input != y)) continue;
        k.bind_input(binding.argument_index, sets[set][binding.input == y]);
      }
    }; };
    std::vector<float> expected[2];
    for (int set : {0, 1}) {
      bind(reference)(set);
      expected[set] = reference.run();
    }
    check(expected[0] != expected[1], std::string(c.name) + " input sets differ");
    for (int call = 0; call < 3; ++call) {
      bind(kernel)(call % 2);
      equal_bits(kernel.run(), expected[call % 2], std::string(c.name) + " call " + std::to_string(call));
    }
  }
  // Local axes alone give a block its outputs and change no result: a matmul and a row sum.
  auto x = std::make_shared<Tensor>(std::vector<int>{32, 20}, random({32, 20}).values);
  auto y = std::make_shared<Tensor>(std::vector<int>{20, 64}, random({20, 64}).values);
  for (const TensorPtr &out : {matmul(x, y), sum(matmul(x, y), {1})}) {
    auto generated = generate(out, scalar_cuda), scalar = generated;
    auto &stage = generated.plan.stages.back();
    const int outputs = checked_numel(stage.value->shape);
    stage.schedule.transforms = {{TransformKind::Local, 0, 16}};
    if (outputs > 32) stage.schedule.transforms = {{TransformKind::Split, 0, 64}, {TransformKind::Local, 0, 8},
                                                   {TransformKind::Local, 2, 32}};
    render_test_plan(generated);
    const auto &launch = generated.launches.back();
    check(launch.shared_bytes == 0 && launch.block_x * launch.grid_x == static_cast<size_t>(outputs),
          "a block-local stage launches a thread per output");
    equal_bits(CudaJitKernel::compile(generated, shared_options(reuse)).run(),
               CudaJitKernel::compile(scalar, shared_options(reuse)).run(), "block-local stage without shared tiles");
  }
}
// Min/max trees on the corpus and the special rows (NaN at chunk edges, signed-zero ties won by
// the last value) must equal the sequential reference bit for bit, call after call.
static size_t tree_exact(bool reuse) {
  auto cases = numeric_cases();
  for (const auto &c : strict_schedule_cases()) cases.push_back(c.numeric);
  size_t forced = 0;
  for (const auto &c : cases) for (const auto &s : tree_configs) {
    auto inputs = host_inputs(c);
    auto generated = generate(c.build(inputs), scalar_cuda);
    size_t n = force_tree(generated, s, true);
    if (!n) continue;
    forced += n;
    auto options = shared_options(reuse);
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    auto expected = c.ref(c.inputs).values;
    for (int call = 0; call < 3; ++call)
      matches(kernel.run(), expected, c.tolerance(),
              c.name + " " + tree_label(s) + " call " + std::to_string(call));
  }
  return forced;
}
// Small integers keep every partial sum exact, so any association must reproduce the host
// reference bit for bit; a dropped or repeated term cannot hide inside a rounding tolerance.
static HostTensor integer_values(HostRandom &rng, std::vector<int> shape) {
  HostTensor t{std::move(shape), {}};
  t.values.resize(host_count(t.shape));
  for (float &v : t.values) v = static_cast<float>(rng.below(17) - 8);
  return t;
}
static size_t tree_sums(bool reuse) {
  HostRandom rng(20261027);
  struct SumCase {
    const char *name; HostTensor x; ReduceKind kind; std::vector<int> axes; bool keepdims, tree;
  };
  using K = ReduceKind;
  // Strided layouts get a tree only while their outputs leave the GPU underused.
  const SumCase cases[] = {
    {"suffix sum", integer_values(rng, {33, 70}), K::Sum, {1}, false, true},
    {"prefix sum", integer_values(rng, {70, 33}), K::Sum, {0}, false, true},
    {"wide prefix sum", integer_values(rng, {40, 2048}), K::Sum, {0}, false, false},
    {"middle mean", integer_values(rng, {3, 70, 5}), K::Mean, {1}, true, true},
    {"nonadjacent sum", integer_values(rng, {4, 70, 9}), K::Sum, {0, 2}, false, true},
    {"full sum", integer_values(rng, {700, 900}), K::Sum, {0, 1}, false, true},
    {"long-row mean", integer_values(rng, {4, 65536}), K::Mean, {1}, false, true},
  };
  size_t forced = 0;
  for (const auto &c : cases) {
    auto x = std::make_shared<Tensor>(c.x.shape, c.x.values);
    auto expected = host_reduce(c.x, c.kind, c.axes, c.keepdims).values;
    auto automatic = generate(reduce(x, c.kind, c.axes, c.keepdims), {genType::CUDA});
    check(automatic.launches.size() == 1, std::string(c.name) + " one launch");
    check((groups_steps(automatic.launches[0].schedule)) == c.tree,
          std::string(c.name) + " tree policy");
    std::vector<std::pair<std::string, GeneratedKernel>> variants{{"automatic", automatic}};
    for (const auto &s : tree_configs) {
      auto g = generate(reduce(x, c.kind, c.axes, c.keepdims), scalar_cuda);
      if (!force_tree(g, s, false)) continue;
      ++forced;
      variants.emplace_back(tree_label(s), std::move(g));
    }
    for (auto &[label, g] : variants) {
      auto options = shared_options(reuse);
      auto kernel = CudaJitKernel::compile(std::move(g), options);
      // Repeats also prove a split rearms its completion counts.
      for (int call = 0; call < 3; ++call)
        equal_bits(kernel.run(), expected, std::string(c.name) + " " + label + " call " + std::to_string(call));
    }
  }
  // Rounded sums: a fixed association gives the same bits every call and stays near the reference.
  auto values = host_random(rng, {1000, 1000});
  auto x = std::make_shared<Tensor>(values.shape, values.values);
  auto kernel = CudaJitKernel::compile(sum(x), {genType::CUDA}, shared_options(true));
  check(cuda_tree(kernel.generated().plan.stages[0].schedule).value_or(CudaTree{}).blocks > 1,
        "rounded full sum splits");
  auto first = kernel.run();
  double exact = 0, magnitude = 0;
  for (float v : values.values) { exact += v; magnitude += std::fabs(v); }
  check(std::fabs(first[0] - exact) <= 1e-6 * magnitude, "rounded full sum error bound");
  for (int call = 0; call < 3; ++call) equal_bits(kernel.run(), first, "rounded full sum determinism");
  return forced;
}
static void tree_epilogues(bool reuse) {
  auto runtime = shared_options(reuse);
  auto compare = [&](const TensorPtr &root, const std::vector<float> &expected,
                     bool exact, const std::string &name) {
    auto kernel = CudaJitKernel::compile(root, {genType::CUDA}, runtime);
    auto first = kernel.run();
    if (exact) equal_bits(first, expected, name + " host reference");
    else {
      // The host library rounds log its own way: the corpus tolerance for
      // math-library cases.
      check(first.size() == expected.size(), name + " size");
      for (size_t i = 0; i < first.size(); ++i)
        check(std::isfinite(first[i]) &&
              std::fabs(first[i] - expected[i]) <= 1e-6f * (1 + std::fabs(expected[i])),
              name + " host tolerance " + std::to_string(i));
    }
    for (int call = 0; call < 3; ++call)
      equal_bits(kernel.run(), first, name + " deterministic epilogue");
  };
  // Sixteenths add without rounding, so a tree's order gives the scalar sum
  // and the host reference's bits.
  HostTensor h{{3, 37}, std::vector<float>(3 * 37)};
  for (size_t i = 0; i < h.values.size(); ++i)
    h.values[i] = static_cast<float>(i % 13 + 1) / 16.0f;
  auto x = std::make_shared<Tensor>(h.shape, h.values);
  auto means = host_reduce(h, ReduceKind::Mean, {1}, true);
  auto denominator = means, ordered = means;
  for (size_t i = 0; i < means.values.size(); ++i) {
    denominator.values[i] = std::sqrt(means.values[i] + 0.25f);
    ordered.values[i] = 3.0f / (8.0f - means.values[i]);
  }
  compare(sqrt(mean(x, {1}, true) + tensor(0.25f)), denominator.values, true, "row sqrt mean");
  compare(tensor(3.0f) / (tensor(8.0f) - mean(x, {1}, true)), ordered.values, true,
          "noncommutative row epilogue");
  compare(x / sqrt(mean(x, {1}, true) + tensor(0.25f)),
          host_binary('/', h, denominator).values, true, "row epilogue then broadcast");
  auto sums = host_reduce(h, ReduceKind::Sum, {1}, true);
  for (float &v : sums.values) v = std::log(v);
  compare(log(sum(x, {1}, true)), sums.values, false, "row log sum");

  // A reciprocal exposes the selected sign of a zero; NaNs must survive the epilogue.
  size_t specials = 0;
  for (const auto &c : strict_schedule_cases())
    if (c.numeric.name == "strict_max_specials_suffix" ||
        c.numeric.name == "strict_min_specials_prefix") {
      auto inputs = host_inputs(c.numeric);
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      for (float &v : expected) v = 2.0f / v;
      compare(tensor(2.0f) / c.numeric.build(inputs), expected, true, c.numeric.name + " epilogue");
      ++specials;
    }
  check(specials == 2, "both min/max special epilogues exercised");
  auto empty = std::make_shared<Tensor>(std::vector<int>{3, 0}, std::vector<float>{});
  compare(sqrt(sum(empty, {1}) + tensor(0.25f)), std::vector<float>(3, 0.5f), true,
          "empty-domain sum epilogue");
  compare(sqrt(mean(empty, {1}) + tensor(0.25f)),
          std::vector<float>(3, std::numeric_limits<float>::quiet_NaN()), true,
          "empty-domain mean epilogue");
  auto no_rows = std::make_shared<Tensor>(std::vector<int>{0, 64}, std::vector<float>{});
  compare(sqrt(sum(no_rows, {1}) + tensor(0.25f)), {}, true, "empty-output epilogue");

  // Non-power-of-two values exercise rounding; split completion is rearmed on every call.
  HostTensor long_rows{{2, 65536}, std::vector<float>(2 * 65536)};
  std::vector<double> exact(2);
  for (size_t i = 0; i < long_rows.values.size(); ++i) {
    float value = 0.1f + static_cast<float>(i % 23) / 31.0f;
    long_rows.values[i] = value;
    exact[i / 65536] += value;
  }
  auto large = std::make_shared<Tensor>(long_rows.shape, long_rows.values);
  auto generated = generate(log(sum(large, {1}, true)), {genType::CUDA});
  const auto tree = cuda_tree(generated.plan.stages.at(0).schedule).value_or(CudaTree{});
  check(generated.plan.stages.size() == 1 && generated.launches.size() == 1 &&
        generated.plan.stages[0].compute->op == Op::REDUCE &&
        generated.plan.stages[0].value->op == Op::LOG && tree.blocks > 1,
        "split reduction and row log share one launch");
  auto kernel = CudaJitKernel::compile(std::move(generated), runtime);
  auto first = kernel.run();
  // A positive term passes through the additions of its lane and one per fold
  // of the partials, each within u = 2^-24 of its result, so the sum is within
  // that many u of the exact one and its log that far off in absolute terms.
  // 4 ulp of the log cover its own rounding.
  const double partials = static_cast<double>(tree.threads) * tree.blocks;
  const double additions = 65536.0 / partials + std::log2(partials);
  for (size_t i = 0; i < exact.size(); ++i)
    check(std::fabs(first[i] - std::log(exact[i])) <= (additions + 4 * std::log(exact[i])) * 0x1p-24,
          "split row epilogue double reference");
  for (int call = 0; call < 4; ++call)
    equal_bits(kernel.run(), first, "split row epilogue deterministic replay");
}
// Launch metadata of a split sum and a one-warp max must agree with their plan.
static void tree_metadata() {
  HostRandom rng(9);
  auto x = host_random(rng, {64, 4096}), y = host_random(rng, {40, 33});
  // A producer shared by two reductions stays a scalar launch, so scalar
  // metadata mutations remain exercised even when single-consumer producers
  // and the final ADD fuse into reductions.
  auto scaled = std::make_shared<Tensor>(x.shape, x.values) * tensor(0.5f);
  auto graph = sum(scaled) + sum((max)(std::make_shared<Tensor>(y.shape, y.values), {1})) +
               (max)(scaled);
  auto generated = generate(graph, {genType::CUDA});
  const StageSchedule *split = nullptr, *warp = nullptr;
  size_t split_at = 0, warp_at = 0;
  for (size_t i = 0; i < generated.launches.size(); ++i) {
    const auto &s = generated.launches[i].schedule;
    if (!groups_steps(s)) continue;
    if (cuda_tree(s)->blocks > 1 && !split) { split = &s; split_at = i; }
    if (cuda_tree(s)->threads == 32 && generated.launches[i].output_numel == 40) { warp = &s; warp_at = i; }
  }
  check(split && warp, "tree metadata fixture has a split and a one-warp launch");
  check(generated.launches[split_at].grid_x == static_cast<unsigned>(cuda_tree(*split)->blocks) &&
        generated.launches[split_at].block_x == 1024 && generated.launches[warp_at].block_x == 256 &&
        generated.launches[warp_at].grid_x == 5 && !generated.launches[warp_at].shared_bytes,
        "tree launch geometry");
  {
    auto kernel = CudaJitKernel::compile(generated, shared_options(true));
    double expected = 0;
    for (float v : x.values) expected += v * 0.5f;
    auto maxima = host_reduce(y, ReduceKind::Max, {1}, false).values;
    for (float v : maxima) expected += v;
    expected += *std::max_element(x.values.begin(), x.values.end()) * 0.5f;
    auto got = kernel.run();
    check(std::fabs(got[0] - expected) <= 1e-3 * (1 + std::fabs(expected)), "tree metadata fixture value");
  }
  using Mutation = std::function<void(GeneratedKernel &)>;
  const size_t s = split_at, w = warp_at;
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"missing tree plan", [](auto &g) { g.plan = {}; }},
    {"split grid +1", [s](auto &g) { ++g.launches[s].grid_x; }},
    {"split grid without split", [s](auto &g) { g.launches[s].grid_x = 1; }},
    {"split launch blocks", [s](auto &g) { g.launches[s].schedule.transforms.at(2).amount /= 2; }},
    {"split launch blocks 64", [s](auto &g) {
       g.launches[s].schedule.transforms.at(2).amount = 64; g.launches[s].grid_x = 64; }},
    {"split block 512", [s](auto &g) { g.launches[s].block_x = 512; }},
    {"split shared bytes", [s](auto &g) { g.launches[s].shared_bytes = 4; }},
    {"warp lanes 64", [w](auto &g) { g.launches[w].schedule.transforms.at(0).amount = 64; }},
    {"warp chunk field", [w](auto &g) { g.launches[w].schedule.reduction_chunk = 32; }},
    {"warp of 2 warps", [w](auto &g) {
       g.launches[w].schedule.transforms.push_back({TransformKind::Group, 1, 2}); }},
    {"warp grid -1", [w](auto &g) { --g.launches[w].grid_x; }},
    {"warp block 32", [w](auto &g) { g.launches[w].block_x = 32; }},
    {"warp kind scalar", [w](auto &g) { g.launches[w].schedule = {}; }},
    {"scalar launch with a group", [](auto &g) {
       for (auto &l : g.launches)
         if (l.schedule == StageSchedule{}) { l.schedule.transforms = {{TransformKind::Group, 1, 32}}; return; }
       throw std::runtime_error("tree metadata fixture has no scalar launch"); }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = generated;
    mutate(bad);
    rejects([&] { CudaJitKernel::compile(bad, shared_options(true)); }, name);
  }
}
// Tie-breaking and NaN mutants must miscompare on the special rows. With 64 lanes, lanes past
// the 37 terms keep the step-0 seed, so preferring earlier ties returns the first signed zero,
// and NaN at steps 31, 32 and 36 never reaches lane 0 through its own terms.
static void tree_negative_controls() {
  struct Mutant { const char *name, *before, *after; };
  const Mutant mutants[] = {
    {"strict_max_specials_suffix", "other_at > ", "other_at < "},
    {"strict_min_specials_prefix", "other_at > ", "other_at < "},
    {"strict_max_specials_suffix", "other != other ?", "false ?"},
    {"strict_min_specials_suffix", "other != other ?", "false ?"},
  };
  for (const auto &m : mutants) {
    bool found = false;
    for (const auto &c : strict_schedule_cases()) if (c.numeric.name == m.name) {
      found = true;
      auto inputs = host_inputs(c.numeric);
      auto generated = generate(c.numeric.build(inputs), scalar_cuda);
      check(force_tree(generated, tree_reduction_schedule(64), true) == 1, c.numeric.name + " tree mutant fixture");
      // Every fold: the in-warp and cross-warp shuffles.
      size_t replaced = 0;
      for (auto pos = generated.source.find(m.before); pos != std::string::npos;
           pos = generated.source.find(m.before, pos + std::string(m.after).size())) {
        generated.source.replace(pos, std::string(m.before).size(), m.after);
        ++replaced;
      }
      check(replaced == 2, c.numeric.name + " tree mutant anchors " + m.before);
      auto wrong = CudaJitKernel::compile(std::move(generated), shared_options(true));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " tree mutant"); },
                 c.numeric.name + " tree mutant element");
    }
    check(found, std::string(m.name) + " tree negative case found");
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
  check(generated.launches.size() == 1 && cuda_tile_of(generated.plan.stages.at(0)) == 64 &&
            block_local(generated.launches[0].schedule),
        "automatic tiled fused dispatch");
  auto dot = host_matmul({{1, 512}, std::vector<float>(512, 1.0f)},
                        {{512, 1}, std::vector<float>(512, 1.0f)});
  auto expected = host_binary('+', dot, host_scalar(-0.5f)).values[0];
  auto options = shared_options(reuse);
  auto kernel = CudaJitKernel::compile(std::move(generated), options);
  equal_bits(kernel.run(), std::vector<float>(512 * 512, expected), "automatic tiled fused values");
}
// Default tiles a matmul this large and reads transposed operands in place.
// 520x500x517 leaves partial tiles on every axis.
static void automatic_view_tiles(bool reuse) {
  HostRandom rng(29);
  const int m = 520, k = 500, n = 517;
  const auto a = host_random(rng, {m, k}), b = host_random(rng, {k, n});
  const auto expected = host_matmul(a, b).values;
  for (bool left : {false, true})
    for (bool right : {false, true}) {
      if (!left && !right) continue;
      const auto stored_a = left ? host_permute(a, {1, 0}) : a;
      const auto stored_b = right ? host_permute(b, {1, 0}) : b;
      auto x = std::make_shared<Tensor>(stored_a.shape, stored_a.values);
      auto y = std::make_shared<Tensor>(stored_b.shape, stored_b.values);
      GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
      auto generated = generate(matmul(left ? transpose(x) : x, right ? transpose(y) : y), go);
      const std::string tag = std::string("automatic view tile") + (left ? " lhs" : "") + (right ? " rhs" : "");
      // 9 by 9 tiles of 64x64 cover the padded output.
      check(generated.launches.size() == 1 && tiled_schedule(generated.launches[0].schedule) &&
            generated.launches[0].grid_x == 81 &&
            generated.launches[0].read_buffers == std::vector<size_t>{0, 1}, tag + " reads in place");
      auto options = shared_options(reuse);
      auto kernel = CudaJitKernel::compile(std::move(generated), options);
      equal_bits(kernel.run(), expected, tag);
    }
  // One transposed view as both operands has one consumer, so it too is read
  // in place.
  const auto square = host_random(rng, {m, m});
  const auto stored = host_permute(square, {1, 0});
  auto view = transpose(std::make_shared<Tensor>(stored.shape, stored.values));
  GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
  auto generated = generate(matmul(view, view), go);
  check(generated.launches.size() == 1 && tiled_schedule(generated.launches[0].schedule) &&
        generated.launches[0].grid_x == 81, "automatic view tile of one view on both sides reads in place");
  auto kernel = CudaJitKernel::compile(std::move(generated), shared_options(reuse));
  equal_bits(kernel.run(), host_matmul(square, square).values, "automatic view tile of one view on both sides");
}
// Default tiles batched matmuls from 2^24 products, unforced. Attention's QK^T
// and PV read their head views in place; T = 260 leaves partial tiles. QK^T
// takes the 64x64 tile, while PV and a broadcast batch have under 32 of its
// blocks and take the 16x16 tile.
static void automatic_batched_tiles(bool reuse) {
  HostRandom rng(37);
  const int t = 260, h = 4, d = 64;
  const auto xq = host_random(rng, {t, h * d}), xk = host_random(rng, {t, h * d}),
             xv = host_random(rng, {t, h * d}), probs = host_random(rng, {h, t, t}),
             left = host_random(rng, {2, 1, 128, 256}), right = host_random(rng, {3, 256, 128});
  auto host_heads = [&](const HostTensor &x) { return host_permute({{t, h, d}, x.values}, {1, 0, 2}); };
  auto input = [](const HostTensor &x) { return std::make_shared<Tensor>(x.shape, x.values); };
  auto heads = [&](const HostTensor &x) { return permute(reshape(input(x), {t, h, d}), {1, 0, 2}); };
  struct Case { std::string name; std::shared_ptr<Tensor> root; HostTensor expected; int tile; };
  const Case cases[] = {
      {"QK^T", matmul(heads(xq), transpose(heads(xk))),
       host_matmul(host_heads(xq), host_permute(host_heads(xk), {0, 2, 1})), 64},
      {"PV", matmul(input(probs), heads(xv)), host_matmul(probs, host_heads(xv)), 16},
      {"broadcast", matmul(input(left), input(right)), host_matmul(left, right), 16}};
  for (const auto &c : cases) {
    const std::string tag = "automatic batched tile " + c.name;
    GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
    auto g = generate(c.root, go);
    // QK^T's 4 matrices of 260x260 pad to 5 by 5 tiles of 64 each; PV's
    // 260x64 to 17 by 4 of 16; the broadcast batch's 6 of 128x128 are 8 by 8.
    const uint32_t blocks = c.name == "QK^T" ? 100 : c.name == "PV" ? 272 : 384;
    check(g.launches.size() == 1 && cuda_tile_of(g.plan.stages.at(0)) == c.tile &&
              g.launches[0].grid_x == blocks && g.launches[0].block_x == 256,
          tag + " selects its tile without a copy");
    auto context = CudaContext::create();
    CudaJitOptions options; options.context = context; options.reuse_device_buffers = reuse;
    auto kernel = CudaJitKernel::compile(g, options);
    std::vector<CudaDeviceBuffer> buffers;
    std::vector<CudaDeviceInput> args;
    buffers.reserve(g.bindings.size());
    for (const auto &b : g.bindings) if (b.role == BufferRole::Input) {
      buffers.push_back(context.allocate(b.shape));
      buffers.back().upload(std::as_const(*b.input).values());
      args.push_back({b.argument_index, &buffers.back()});
    }
    auto out = context.allocate(g.bindings.back().shape);
    equal_bits(poisoned(g.bindings.back().numel, tag, [&](std::span<float> host) {
      out.upload(host); kernel.run_device(args, out); out.download(host);
    }), c.expected.values, tag);
  }
}
// Below the size threshold, Default still tiles a matmul of at least
// 32x32 outputs to read a transposed operand in place. The tile adds in Baseline's order, so the bits
// match, across partial 16x16 tiles and through NaN, infinities and -0.0.
static void small_view_tiles(bool reuse) {
  constexpr float inf = std::numeric_limits<float>::infinity();
  HostRandom rng(31);
  auto a = host_random(rng, {33, 40}), b = host_random(rng, {37, 40});
  a.values[3] = std::numeric_limits<float>::quiet_NaN();
  a.values[40 + 7] = inf;
  std::fill_n(a.values.begin() + 2 * 40, 40, -0.0f);
  b.values[4 * 40 + 9] = -inf;
  std::fill_n(b.values.begin() + 6 * 40, 40, -0.0f);
  const auto at = host_permute(a, {1, 0}), bt = host_permute(b, {1, 0});
  auto x = std::make_shared<Tensor>(a.shape, a.values), y = std::make_shared<Tensor>(b.shape, b.values);
  auto xt = std::make_shared<Tensor>(at.shape, at.values), yt = std::make_shared<Tensor>(bt.shape, bt.values);
  for (bool left : {false, true}) {
    std::vector<float> baseline;
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const bool tile = mode != ScheduleMode::Baseline;
      const std::string tag = std::string("small view tile ") + (left ? "lhs " : "rhs ") +
                              std::to_string(int(mode));
      GenerateOptions go{genType::CUDA}; go.schedule = mode;
      auto generated = generate(left ? matmul(transpose(xt), yt) : matmul(x, transpose(y)), go);
      check(generated.launches.size() == (tile ? 1u : 2u) &&
            tiled_schedule(generated.launches.back().schedule) == tile,
            tag + " copies the transposed operand only in Baseline");
      auto options = shared_options(reuse);
      auto values = CudaJitKernel::compile(std::move(generated), options).run();
      if (!tile) {
        baseline = std::move(values);
        check(std::isnan(baseline[0]) && std::any_of(baseline.begin(), baseline.end(),
                  [](float v) { return std::isinf(v); }) && std::isfinite(baseline[5 * 37 + 3]),
              tag + " exercises NaN, infinities and finite values");
      } else {
        equal_bits(values, baseline, tag + " matches Baseline");
      }
    }
  }
}
// Explicit in-place plans of the small view cases, tiled whether or not the
// automatic plan would tile them.
static void view_tiles(bool reuse, int tile) {
  size_t cases = 0;
  for (const auto &c : schedule_cases()) {
    const auto &name = c.numeric.name;
    if (!name.starts_with("schedule_view_")) continue;
    ++cases;
    auto inputs = host_inputs(c.numeric);
    ComputationGraph graph;
    auto plan = in_place_views(
        plan_stages(graph.lower(c.numeric.build(inputs)), genType::C, ScheduleMode::Baseline));
    size_t tiles = 0;
    for (auto &stage : plan.stages)
      if (test_tile_legal(stage)) {
        stage.schedule = shared_tile(stage, tile / 16);
        ++tiles;
      }
    check(tiles == c.tiled_stages, name + " view tile count");
    GenerateOptions go{genType::CUDA}; go.kernel_name = name;
    auto generated = kernel_detail::render_plan(std::move(plan), go);
    auto options = shared_options(reuse);
    auto kernel = CudaJitKernel::compile(std::move(generated), options);
    exercise_inputs(kernel, c.numeric, inputs, equal_bits, check);
  }
  check(cases == 10, "every view schedule case tiled");
}
static void tile_negative_controls() {
  struct Mutant {
    const char *name;
    std::function<bool(std::string &)> mutate;
  };
  // Every match of a regular expression, rewritten; false without a match.
  auto rewrite = [](std::string pattern, std::string format) {
    return [=](std::string &source) {
      const std::regex expression(pattern);
      if (!std::regex_search(source, expression)) return false;
      source = std::regex_replace(source, expression, format);
      return true;
    };
  };
  // Every occurrence of `before` after the last barrier, where a thread
  // finishes its outputs: the fused epilogue.
  auto in_epilogue = [](std::string before, std::string after) {
    return [=](std::string &source) {
      auto pos = source.rfind("__syncthreads();");
      if (pos == std::string::npos) return false;
      bool found = false;
      while ((pos = source.find(before, pos)) != std::string::npos) {
        source.replace(pos, before.size(), after);
        pos += after.size();
        found = true;
      }
      return found;
    };
  };
  // A step of a lane: its product, the accumulator's value and their sum.
  const std::string product = R"(float (v\d+) = __fmul_rn\((v\d+), (v\d+)\);(\s+float (v\d+) = v\d+;\s+float v\d+ = ))";
  // The loop over a chunk's steps.
  const std::string steps = R"(#pragma unroll 16(\s+)for \(int (i\d+) = 0; \2 < (\d+); \2\+\+\))";
  // The first four mutate the K loop; the rest mutate the fused epilogue,
  // which must run in the tile rather than in a separate stage.
  const Mutant mutants[] = {
    {"schedule_no_fma", rewrite(product + R"(__fadd_rn\(\5, \1\);)",
                                "float $1 = __fmul_rn($2, $3);$4__fmaf_rn($2, $3, $5);")},
    {"schedule_cancellation", rewrite(steps, "#pragma unroll 16$1for (int $2 = $3 - 1; $2 >= 0; $2--)")},
    {"schedule_tile_17", rewrite(steps, "#pragma unroll 16$1for (int $2 = 0; $2 < $3 - 1; $2++)")},
    {"schedule_subnormal", rewrite(product, "float $1 = test_ftz(__fmul_rn($2, $3));$4")},
    {"schedule_bias_1_right", in_epilogue("__fadd_rn(", "__fsub_rn(")},
    {"schedule_signed_zero", in_epilogue("__uint_as_float(0x80000000u)", "__uint_as_float(0x00000000u)")},
    {"schedule_relu_signed_zero", in_epilogue(" > __uint_as_float(0x00000000u) || ",
                                              " >= __uint_as_float(0x00000000u) || ")},
    {"schedule_epilogue_order", rewrite(R"(__fsub_rn\(([^(),]+), ([^(),]+)\))", "__fsub_rn($2, $1)")},
    {"schedule_leaky_relu", in_epilogue("? __uint_as_float(0x3f800000u) : __uint_as_float(0x3e000000u)",
                                        "? __uint_as_float(0x3e000000u) : __uint_as_float(0x3f800000u)")},
  };
  for (int tile : {16, 64}) for (const auto &mutation : mutants) {
    bool found = false;
    for (const auto &c : schedule_cases()) if (c.numeric.name == mutation.name) {
      found = true;
      Tensors inputs;
      for (const auto &h : c.numeric.inputs)
        inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Default;
      auto generated = force_test_tiles(generate(c.numeric.build(inputs), options), tile);
      check(generated.launches.size() == 1, c.numeric.name + " mutant runs one tiled launch");
      check(mutation.mutate(generated.source), c.numeric.name + " mutant anchor");
      if (c.numeric.name == "schedule_subnormal")
        generated.source = "__device__ float test_ftz(float x) { unsigned b = __float_as_uint(x); "
                           "return __uint_as_float((b & 0x7f800000u) ? b : b & 0x80000000u); }\n" + generated.source;
      auto wrong = CudaJitKernel::compile(std::move(generated), shared_options(true));
      auto expected = c.numeric.ref(c.numeric.inputs).values;
      fails_with([&] { equal_bits(wrong.run(), expected, c.numeric.name + " mutant"); },
                 c.numeric.name + " mutant element");
    }
    check(found, std::string(mutation.name) + " negative case found");
  }
}
// A kernel that stores nothing must fail where its expected output is zero, after
// a correct run of the same kernel left zeros in memory the shared context reuses.
// A CUDA scatter (#41) runs warps over table row chunks. Forced on every
// scatter case, including gather's table gradients, and on rows that span
// several chunks, it matches the per-element stage on the same device in raw
// bits, NaN payloads included, whether or not the planner would select it.
// Returns the kernels compared, so a case that stops being one changes the count.
static size_t scatter_oracle(const std::vector<NumericCase> &cases, bool reuse) {
  size_t compared = 0;
  auto compare = [&](const TensorPtr &output, const HostTensor &want, float tolerance,
                     const std::string &name, bool optimize) {
    GenerateOptions go{genType::CUDA};
    go.optimize = optimize;
    go.kernel_name = "scatter_oracle";
    auto rows = generate(output, go);
    auto per_element = rows;
    size_t forced = 0;
    for (size_t i = 0; i < rows.plan.stages.size(); ++i) {
      auto &stage = rows.plan.stages[i];
      if (!stage.compute || stage.compute != stage.value || !checked_numel(stage.value->shape) ||
          (stage.compute->op != Op::SCATTER && stage.compute->op != Op::SCATTER_ADD))
        continue;
      stage.schedule = {ScheduleKind::CudaScatter};
      per_element.plan.stages[i].schedule = {};
      ++forced;
    }
    if (!forced) return;
    render_test_plan(rows);
    render_test_plan(per_element);
    const auto got = CudaJitKernel::compile(std::move(rows), shared_options(reuse)).run();
    const auto expected = CudaJitKernel::compile(std::move(per_element), shared_options(reuse)).run();
    check(got.size() == expected.size(), name + " scatter size");
    for (size_t i = 0; i < got.size(); ++i)
      check(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(expected[i]),
            name + " CUDA scatter bits " + std::to_string(i));
    matches(got, want.values, tolerance, name + " CUDA scatter");
    ++compared;
  };
  for (const auto &c : cases)
    for (bool optimize : {false, true}) {
      Tensors inputs;
      for (const auto &h : c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
      compare(c.build(inputs), c.ref(c.inputs), c.tolerance(), c.name, optimize);
    }
  // Rows of 600 and 520 elements split into two chunks of 320 and 288
  // columns, the second partial.
  // Ids repeat heavily, and some name no row.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  HostRandom rng(43);
  struct Wide { std::vector<int> table, ids; int axis; };
  for (const Wide &w : {Wide{{3, 600}, {40}, 0}, Wide{{2, 3, 2, 260}, {5, 7}, 1}})
    for (bool accumulate : {false, true}) {
      HostTensor table = host_random(rng, w.table), ids{w.ids, {}};
      table.values[1] = -0.0f;
      table.values[2] = nan;
      for (size_t i = 0; i < host_count(w.ids); ++i)
        ids.values.push_back(i % 9 == 4 ? -1.0f : i % 11 == 6 ? 2.5f : static_cast<float>(i % 2));
      auto values_shape = w.table;
      values_shape.erase(values_shape.begin() + w.axis);
      values_shape.insert(values_shape.begin() + w.axis, w.ids.begin(), w.ids.end());
      HostTensor values = host_random(rng, values_shape);
      values.values[3] = nan;
      auto t = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
      auto output = accumulate ? scatter_add(t(table), t(ids), t(values), w.axis)
                               : scatter(t(table), t(ids), t(values), w.axis);
      compare(output, host_scatter(table, ids, values, w.axis, accumulate), 0.0f,
              std::string(accumulate ? "scatter_add" : "scatter") + " wide rows", true);
    }
  return compared;
}

static void unwritten_output_control() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4096}, std::vector<float>(4096, 1.0f));
  auto good = generate(x * tensor(0.0f), {genType::CUDA});
  auto silent = good;
  auto body = silent.source.find('{', silent.source.find("__global__ void"));
  check(body != std::string::npos, "unwritten output fixture");
  silent.source.insert(body + 1, " return; ");
  const std::vector<float> zeros(4096, 0.0f);
  for (bool reuse : {false, true}) {
    equal_bits(CudaJitKernel::compile(good, shared_options(reuse)).run(), zeros, "unwritten output reference");
    auto wrong = CudaJitKernel::compile(silent, shared_options(reuse));
    fails_with([&] { equal_bits(wrong.run(), zeros, "unwritten output"); }, "unwritten output element");
  }
}
// The host math library cannot reproduce CUDA's erff, tanhf or expf, so a
// math-library epilogue in a forced tile must match Baseline's separate scalar
// stage on the same device, bit for bit, through specials and partial tiles.
static void tiled_epilogue_oracle(bool reuse) {
  HostRandom rng(41);
  const float inf = std::numeric_limits<float>::infinity();
  const std::pair<const char *, std::function<TensorPtr(const TensorPtr &)>> activations[] = {
    {"gelu", [](const TensorPtr &x) { return nn::gelu(x); }},
    {"gelu_tanh", [](const TensorPtr &x) { return nn::gelu_tanh(x); }},
    {"tanh", [](const TensorPtr &x) { return tanh(x); }},
    {"silu", [](const TensorPtr &x) { return nn::silu(x); }},
  };
  size_t runs = 0;
  for (const auto &lhs : {std::vector<int>{33, 40}, std::vector<int>{2, 33, 40}}) {
    auto a = host_random(rng, lhs), b = host_random(rng, {40, 37}), bias = host_random(rng, {37});
    a.values[0] = std::numeric_limits<float>::quiet_NaN();
    a.values[40] = inf;
    a.values[80] = -inf;
    std::fill_n(a.values.begin() + 120, 40, -0.0f);
    const float specials[] = {-0.0f, 0.0f, std::bit_cast<float>(0x00000001u), inf, -inf, 30.0f, -30.0f};
    std::copy(std::begin(specials), std::end(specials), bias.values.begin());
    Tensors inputs;
    for (const auto *h : {&a, &b, &bias}) inputs.push_back(std::make_shared<Tensor>(h->shape, h->values));
    for (const auto &[name, activation] : activations) {
      auto output = activation(matmul(inputs[0], inputs[1]) + inputs[2]);
      GenerateOptions baseline_options{genType::CUDA}; baseline_options.schedule = ScheduleMode::Baseline;
      CudaJitOptions options; options.reuse_device_buffers = reuse;
      auto expected = CudaJitKernel::compile(generate(output, baseline_options), options).run();
      for (int tile : {16, 64}) {
        const std::string tag = std::string(name) + " tiled epilogue " + std::to_string(lhs.size()) + "D tile" +
                                std::to_string(tile);
        GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
        auto generated = force_test_tiles(generate(output, go), tile);
        check(generated.launches.size() == 1 &&
              tiled_schedule(generated.launches[0].schedule), tag + " one tiled launch");
        auto kernel = CudaJitKernel::compile(std::move(generated), options);
        equal_bits(run_poisoned(kernel, tag), expected, tag);
        ++runs;
      }
    }
  }
  check(runs == 16, "every activation, shape and tile ran");
}
static void tiled_metadata() {
  auto a = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{17, 17}, std::vector<float>(17 * 17, 2.0f));
  GenerateOptions options{genType::CUDA}; options.schedule = ScheduleMode::Default;
  auto generated = force_test_tiles(generate(matmul(a, b) + tensor(0.5f), options));
  check(generated.launches.size() == 1 && tiled_schedule(generated.launches[0].schedule),
        "tiled metadata fixture");
  using Mutation = std::function<void(GeneratedKernel &)>;
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"unknown launch schedule", [](auto &g) { g.launches[0].schedule.kind = static_cast<ScheduleKind>(99); }},
    {"launch plan mismatch", [](auto &g) { g.launches[0].schedule = {}; }},
    {"shared memory bytes", [](auto &g) { ++g.launches[0].shared_bytes; }},
    {"missing shared memory", [](auto &g) { g.launches[0].shared_bytes = 0; }},
    {"tiled grid", [](auto &g) { ++g.launches[0].grid_x; }},
    {"tiled block", [](auto &g) { g.launches[0].block_x = 128; }},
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
    rejects([&] { CudaJitKernel::compile(bad, shared_options(true)); }, name);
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
      else if(std::string(argv[i])=="--nvrtc-cache" && i+1<argc)
        nvrtc_cache=std::filesystem::path(argv[++i])/
            ("run-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
      else throw std::runtime_error("unknown argument: "+std::string(argv[i]));
    }
    struct Cleanup {
      ~Cleanup() { std::error_code ignored; if(!nvrtc_cache.empty()) std::filesystem::remove_all(nvrtc_cache,ignored); }
    } cleanup;
    auto available=CudaJitKernel::availability();
    if(!available.available) {std::cout<<available.reason<<'\n'; return required?1:77;}
    cuda_detail::test::poison_allocations(true);
    if (!schedule_only) for(bool reuse:{false,true}) contexts(reuse);
    if (!schedule_only) std::cout<<"CUDA context stacks: 2 reuse modes, "<<checks<<" checks passed\n";
    if(context_only) return 0;
    ConstantDivisionHardwareTests::run();
    size_t runs=0, reductions=0, trees=0; auto cases=numeric_cases(); auto schedules=schedule_cases();
    std::set<std::string> reordered;
    auto stricts=strict_schedule_cases();
    for(bool reuse:{false,true}) {
      if (!schedule_only) api(reuse);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for(bool optimize:{false,true}) if (!schedule_only) for(const auto &c:cases) {
        Tensors inputs;
        for(const auto &h:c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape,h.values));
        GenerateOptions go{genType::CUDA}; go.optimize=optimize; go.schedule=mode; go.kernel_name="test_"+c.name;
        auto options=shared_options(reuse);
        auto generated=generate(c.build(inputs),go);
        const bool reorders=std::any_of(generated.plan.stages.begin(),generated.plan.stages.end(),reassociates);
        auto k=CudaJitKernel::compile(generated,options);
        auto expected=c.ref(c.inputs);
        if(!reorders) {
          matches(k.run(),expected.values,c.tolerance(),c.name);
          matches(k.run(),expected.values,c.tolerance(),c.name+" repeat");
        } else {
          // A tree adds a sum in another order than the reference. With its
          // sums back on the scalar schedule the plan matches as Baseline
          // does, and the tree itself repeats bit for bit; tree_sum_order and
          // automatic_reductions check a tree's own result.
          reordered.insert(c.name);
          matches(CudaJitKernel::compile(strict_sums(generated),options).run(),expected.values,c.tolerance(),
                  c.name+" strict sums");
          equal_bits(k.run(),k.run(),c.name+" repeat");
        }
        ++runs;
      }
      if (!schedule_only) {
        // Every nonempty scatter case and gather table gradient, optimized or
        // not, and four wide-row scatters.
        const size_t scattered = scatter_oracle(cases, reuse);
        check(scattered == 48, "CUDA scatter kernels: " + std::to_string(scattered));
        runs += scattered;
      }
      automatic_tile(reuse);
      tiled_epilogue_oracle(reuse);
      for (int tile : {16, 64}) view_tiles(reuse, tile);
      automatic_view_tiles(reuse);
      automatic_batched_tiles(reuse);
      small_view_tiles(reuse);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (bool optimize : {false, true}) for (const auto &c : schedules)
          for (int tile : {16, 64}) {
            scheduled_case(c, optimize, mode, reuse, tile);
            ++runs;
          }
      for (bool optimize : {false, true}) for (const auto &c : stricts) {
        reductions += strict_case(c, optimize, reuse);
        ++runs;
      }
      if (!schedule_only) runs += corpus_reductions(cases, reuse);
      runs += automatic_reductions(reuse);
      thread_block_reductions(reuse);
      runs += reduction_tiles(reuse);
      // Default folds 32 or more terms as a tree, such as the special rows of
      // 37, unforced: 10 outputs take 32 lanes over any axes.
      size_t exact_trees = 0, sum_trees = 0, automatic_specials = 0;
      for (const auto &c : stricts) {
        if (c.numeric.name.starts_with("strict_sum_specials_") ||
            c.numeric.name.starts_with("strict_mean_specials_")) {
          // The case's own reference on the magnitudes is each output's sum
          // of 37 magnitudes, or their mean: 2 n u of it bounds either.
          auto magnitude = c.numeric.inputs;
          for (float &v : magnitude.at(0).values) v = std::fabs(v);
          std::vector<double> moved;
          for (float total : c.numeric.ref(magnitude).values) moved.push_back(2.0 * 37 * 0x1p-24 * total);
          automatic_reduction_case(c.numeric, reuse, {Planned::Tree, 32}, moved, true);
          ++automatic_specials;
          ++runs;
          continue;
        }
        auto inputs = host_inputs(c.numeric);
        GenerateOptions go{genType::CUDA}; go.schedule = ScheduleMode::Default;
        auto generated = generate(c.numeric.build(inputs), go);
        bool reorders = false;
        for (const auto &stage : generated.plan.stages) {
          if (!groups_steps(stage.schedule)) continue;
          auto kind = stage.compute->reduction.kind;
          const bool exact = kind == ReduceKind::Min || kind == ReduceKind::Max;
          check(reassociates(stage) == !exact, c.numeric.name + " only a sum's tree reorders");
          ++(exact ? exact_trees : sum_trees);
          reorders = reorders || !exact;
        }
        auto options = shared_options(reuse);
        const auto expected = c.numeric.ref(c.numeric.inputs).values;
        auto kernel = CudaJitKernel::compile(generated, options);
        const auto first = kernel.run();
        equal_bits(kernel.run(), first, c.numeric.name + " Default repeat");
        // A plan without a sum's tree has the host reference's bits, and so
        // has one with its sums back on the scalar schedule.
        if (reorders)
          equal_bits(CudaJitKernel::compile(strict_sums(generated), options).run(), expected,
                     c.numeric.name + " Default with strict sums");
        else
          equal_bits(first, expected, c.numeric.name + " Default automatic");
        ++runs;
      }
      check(exact_trees >= 6, "Default selects exact trees on the min/max special rows");
      check(sum_trees >= 6, "Default selects trees for other sums of 32 or more terms");
      check(automatic_specials == 6, "Default tree sum/mean special rows on three layouts");
      trees += tree_exact(reuse) + tree_sums(reuse);
      // Stages of the corpus with a matmul or reduction and an output axis
      // that 4 or 8 divides, counted per width.
      const size_t laned = lanes_exact(reuse);
      check(laned == expected_laned_stages, "lanes forced on " + std::to_string(laned) +
                                                " stages of the corpus, expected " +
                                                std::to_string(expected_laned_stages));
      automatic_output_blocks(reuse);
      tree_sum_order(reuse);
      shared_tiles(reuse);
      tree_epilogues(reuse);
      reduction_contexts(reuse);
    }
    // Independent inventory of the corpus cases with a sum of 32 or more
    // terms, which Default folds as a tree.
    if (!schedule_only)
      check(reordered == std::set<std::string>{"reduce_sum_long_rows", "reduce_mean_long_rows",
                                               "conv2d_lanes_grad_input", "uniform_sum_axis1"},
            "corpus cases whose Default plan reorders a sum: " + std::to_string(reordered.size()));
    tiled_metadata();
    tile_negative_controls();
    reduction_metadata();
    reduction_negative_controls();
    for (bool reuse : {false, true})
      fails_with([&] { thread_block_reductions(reuse, true); }, "32-thread blocks, 16-term rows sum host reference");
    for (bool reuse : {false, true})
      fails_with([&] { reduction_tiles(reuse, true); }, "reduction tile, 128 rows of 10 terms, sum host reference");
    tree_metadata();
    tree_negative_controls();
    unwritten_output_control();
    std::cout<<"CUDA hardware: "<<(schedule_only?0:cases.size())<<" corpus cases, "
             <<schedules.size()<<" schedule cases, "<<stricts.size()<<" strict cases, "<<runs
             <<" configurations, "<<reductions<<" forced reduction stages, "<<trees
             <<" forced tree reductions, 2 automatic tile runs, "
             <<checks<<" checks passed\n";
    return 0;
  } catch(const std::exception &e) {std::cerr<<"CUDA failure after "<<checks<<" checks: "<<e.what()<<'\n'; return 1;}
}
