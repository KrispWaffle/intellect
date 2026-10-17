#include "numeric_cases.hpp"
#include "cuda_jit.hpp"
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
      // Reject the launch synchronously without poisoning the context.
      limited.source.replace(pos,15,"__global__ __launch_bounds__(128) void");
      auto k=CudaJitKernel::compile(limited,options);
      caller.preserved("launch-limited compile");
      for(int i=0;i<2;++i) {
        fails_with([&]{k.run();},"cuLaunchKernel");
        caller.preserved("launch failure");
      }
    }
    caller.preserved("destruction after launch failure");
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
int main(int argc,char **argv) {
  static_assert(!std::is_copy_constructible_v<CudaJitKernel>);
  static_assert(std::is_nothrow_move_constructible_v<CudaJitKernel>);
  static_assert(std::is_nothrow_move_assignable_v<CudaJitKernel>);
  try {
    bool required=false, context_only=false;
    for(int i=1;i<argc;++i) {
      if(std::string(argv[i])=="--require") required=true;
      else if(std::string(argv[i])=="--context-only") context_only=true;
      else throw std::runtime_error("unknown argument: "+std::string(argv[i]));
    }
    auto available=CudaJitKernel::availability();
    if(!available.available) {std::cout<<available.reason<<'\n'; return required?1:77;}
    for(bool reuse:{false,true}) contexts(reuse);
    std::cout<<"CUDA context stacks: 2 reuse modes, "<<checks<<" checks passed\n";
    if(context_only) return 0;
    size_t runs=0; auto cases=numeric_cases();
    for(bool reuse:{false,true}) {
      api(reuse);
      for(bool optimize:{false,true}) for(const auto &c:cases) {
        Tensors inputs;
        for(const auto &h:c.inputs) inputs.push_back(std::make_shared<Tensor>(h.shape,h.values));
        GenerateOptions go{genType::CUDA}; go.optimize=optimize; go.kernel_name="test_"+c.name;
        CudaJitOptions options; options.reuse_device_buffers=reuse;
        auto k=CudaJitKernel::compile(c.build(inputs),go,options);
        auto expected=c.ref(c.inputs);
        equal_bits(k.run(),expected.values,c.name);
        equal_bits(k.run(),expected.values,c.name+" repeat");
        ++runs;
      }
    }
    std::cout<<"CUDA hardware: "<<cases.size()<<" cases, "<<runs<<" configurations, "<<checks<<" checks passed\n";
    return 0;
  } catch(const std::exception &e) {std::cerr<<"CUDA failure after "<<checks<<" checks: "<<e.what()<<'\n'; return 1;}
}
