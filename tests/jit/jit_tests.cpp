#include "runtime/jit.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fs = std::filesystem;
namespace {
void equal(const std::vector<float> &a, const std::vector<float> &b) {
  check(a.size() == b.size(), "result size");
  for (size_t i = 0; i < a.size(); ++i)
    check((std::isnan(a[i]) && std::isnan(b[i])) ||
          (a[i] == b[i] && (a[i] != 0 || std::signbit(a[i]) == std::signbit(b[i]))),
          "numeric mismatch at " + std::to_string(i));
}
size_t entries(const fs::path &p) {
  return fs::exists(p) ? static_cast<size_t>(std::distance(fs::directory_iterator(p), fs::directory_iterator{})) : 0;
}
size_t input_index(const GeneratedKernel &g, const std::shared_ptr<Tensor> &t) {
  for (const auto &b : g.bindings) if (b.input == t) return b.argument_index;
  throw std::runtime_error("missing input binding");
}
void backend(genType type, const JitOptions &opts) {
  GenerateOptions go; go.backend = type;
  auto a = tensor({2, 1}, {2, 5});
  auto b = tensor({1, 3}, {1, 3, 7});
  auto graph = a + b;
  auto kernel = JitKernel::compile(graph, go, opts);
  std::vector<std::pair<fs::path, fs::file_time_type>> artifacts;
  for (const auto &e : fs::recursive_directory_iterator(opts.work_root))
    if (e.is_regular_file()) artifacts.emplace_back(e.path(), e.last_write_time());
  check(!artifacts.empty(), "native compilation produced artifacts");
  equal(kernel.run(), {3,5,9,6,8,12});
  equal(kernel.run(), {3,5,9,6,8,12});
  for (const auto &[path, stamp] : artifacts)
    check(fs::exists(path) && fs::last_write_time(path)==stamp, "run reuses compiled module");
  auto x = tensor({2,3}, {1,2,3,4,5,6});
  auto y = tensor({3,2}, {2,1,3,2,4,3});
  auto composed = sum(matmul(x + tensor(1.0f), y), {1}) + tensor(2.0f);
  auto mixed = JitKernel::compile(composed, go, opts);
  check(std::any_of(mixed.generated().bindings.begin(), mixed.generated().bindings.end(),
        [](const auto &v) { return v.role == BufferRole::Scratch; }), "mixed graph requires scratch");
  auto ref = host_binary('+', host_reduce(host_matmul(
      host_binary('+', {{2,3},{1,2,3,4,5,6}}, host_scalar(1)),
      {{3,2},{2,1,3,2,4,3}}), ReduceKind::Sum, {1}, false), host_scalar(2));
  equal(mixed.run(), ref.values);
  for (const auto &binding : mixed.generated().bindings)
    if (binding.role==BufferRole::Scratch) {
      std::vector<float> replacement(binding.numel);
      rejects([&]{ mixed.bind_input(binding.argument_index, std::span<const float>(replacement)); },
              "scratch binding is not an input");
    }
  auto scalar = JitKernel::compile(sum(a), go, opts);
  equal(scalar.run(), {7});
  auto empty = JitKernel::compile(tensor({0,3}, {}) + b, go, opts);
  equal(empty.run(), {}); empty.run_into({});
  auto dot = JitKernel::compile(matmul(tensor({0}, {}), tensor({0}, {})), go, opts);
  equal(run_poisoned(dot, "empty dot"), {0});
  auto nan = JitKernel::compile(mean(tensor({0}, {})), go, opts);
  check(std::isnan(nan.run().at(0)), "empty mean NaN");
  std::shared_ptr<Tensor> many = tensor({2}, {1,2});
  std::vector<float> expected{1,2};
  for (int i=2; i<=9; ++i) {
    many = many + tensor({2}, {float(i),float(i+1)});
    expected[0] += float(i); expected[1] += float(i+1);
  }
  auto wide = JitKernel::compile(many, go, opts);
  check(wide.generated().bindings.size() > 7, "pointer-table arity");
  equal(wide.run(), expected);
}
}

int main(int argc, char **argv) {
  static_assert(!std::is_copy_constructible_v<JitKernel>);
  static_assert(std::is_nothrow_move_constructible_v<JitKernel>);
  try {
    fs::path root, cc, clang, sleeper;
    bool required=false, default_cc=false, default_clang=false;
    for (int i=1;i<argc;++i) {
      std::string a=argv[i];
      if (a=="--require-llvm") required=true;
      else if (a=="--default-cc") default_cc=true;
      else if (a=="--default-clang") default_clang=true;
      else if (i+1<argc && a=="--work-root") root=argv[++i];
      else if (i+1<argc && a=="--cc") cc=argv[++i];
      else if (i+1<argc && a=="--clang") clang=argv[++i];
      else if (i+1<argc && a=="--sleeper") sleeper=argv[++i];
      else throw std::runtime_error("unknown/incomplete argument: " + a);
    }
    check(!root.empty() && !cc.empty() && !sleeper.empty(), "required test arguments");
    root=fs::absolute(root); fs::create_directories(root);
    JitOptions opts; opts.compiler=cc; opts.work_root=root / "native tests & shell ; $()";
    fs::create_directories(opts.work_root);
    check(entries(opts.work_root)==0, "work root initially clean");
    backend(genType::C, opts);
    backend(genType::ASM, opts);
    if (!clang.empty()) { auto llvm=opts; llvm.compiler=clang; backend(genType::LLVM,llvm); }
    else check(!required, "required LLVM compiler absent");
    check(entries(opts.work_root)==0, "backend module unload cleanup");
    {
      // Negative control: run() reports the expected zero for a kernel that
      // writes nothing; run_poisoned must reject it.
      auto noop = generate(matmul(tensor({0}, {}), tensor({0}, {})));
      std::string params;
      for (size_t i = 0; i < noop.bindings.size(); ++i) params += "float *a" + std::to_string(i) + ", ";
      noop.source.clear();
      for (size_t s = 0; s < noop.cpu_stages.size(); ++s)
        noop.source += "void " + cpu_stage_name(noop.kernel_name, s) + "(" + params + "int b, int e) {}\n";
      auto k = JitKernel::compile(std::move(noop), opts);
      equal(k.run(), {0});
      rejects([&] { run_poisoned(k, "no-op kernel"); }, "no-op kernel output poison");
    }
    auto a=tensor({3}, {1,2,3});
    auto graph=a+tensor(2.0f);
    GenerateOptions go;
    {
      auto k=JitKernel::compile(graph,go,opts);
      auto idx=input_index(k.generated(),a);
      std::vector<float> values{7,8,9};
      k.bind_input(idx,std::span<const float>(values));
      equal(k.run(),{9,10,11}); values[1]=20; equal(k.run(),{9,22,11});
      rejects([&]{ k.run_into(std::span<float>(values)); },"borrowed overlap");
      rejects([&]{ k.run_into(std::span<float>(values.data()+1,2)); },"short output");
      rejects([&]{ k.bind_input(idx,std::span<const float>(values.data(),2)); },"short input");
      rejects([&]{ k.bind_input(k.generated().bindings.size(),std::span<const float>(values)); },"invalid index");
      rejects([&]{ k.bind_input(k.generated().bindings.back().argument_index,std::span<const float>(values)); },"output binding");
      rejects([&]{ k.bind_input(idx,tensor({1,3},{1,2,3})); },"wrong shape");
      rejects([&]{ k.bind_input(idx,std::shared_ptr<const Tensor>{}); },"null Tensor binding");
      auto noncontiguous=tensor({3},{1,2,3}); noncontiguous->strides={2};
      rejects([&]{ k.bind_input(idx,noncontiguous); },"noncontiguous Tensor binding");
      std::vector<float> overlapping{1,2,3,4};
      k.bind_input(idx,std::span<const float>(overlapping.data(),3));
      rejects([&]{ k.run_into(std::span<float>(overlapping.data()+1,3)); },"partial output overlap");
      k.reset_inputs();
      auto replacement=tensor({3},{4,5,6}); std::weak_ptr<Tensor> weak=replacement;
      k.bind_input(idx,replacement); replacement.reset(); check(!weak.expired(),"replacement retained");
      equal(k.run(),{6,7,8});
      { auto retained=weak.lock(); retained->shape={1,3};
        rejects([&]{ k.run(); },"replacement owner mutation"); retained->shape={3}; }
      k.reset_inputs(); check(weak.expired(),"replacement released");
      equal(k.run(),{3,4,5});
      rejects([&]{ k.run_into(std::span<float>(std::get<float*>(a->data),3)); },"original overlap");
      a->shape={1,3}; rejects([&]{ k.run(); },"owner shape mutation"); a->shape={3};
      a->numel=2; rejects([&]{ k.run(); },"owner numel mutation"); a->numel=3;
      auto saved=a->strides; a->strides={2}; rejects([&]{ k.run(); },"owner strides mutation"); a->strides=saved;
      auto moved=std::move(k); equal(moved.run(),{3,4,5});
      rejects([&]{ k.run(); },"moved run"); rejects([&]{ k.generated(); },"moved generated");
      rejects([&]{ k.reset_inputs(); },"moved reset");
      rejects([&]{ k.bind_input(idx,std::span<const float>(values)); },"moved bind");
      rejects([&]{ k.run_into(values); },"moved run_into");
      auto other=JitKernel::compile(graph,go,opts); other=std::move(moved); equal(other.run(),{3,4,5});
    }
    check(entries(opts.work_root)==0,"move unload cleanup");
    if (default_cc) { auto d=opts; d.compiler.clear(); auto k=JitKernel::compile(graph,go,d); equal(k.run(),{3,4,5}); }
    if (default_clang) { auto d=opts; d.compiler.clear(); auto lg=go; lg.backend=genType::LLVM; auto k=JitKernel::compile(graph,lg,d); equal(k.run(),{3,4,5}); }
    auto generated=generate(graph);
    // The numeric oracle must reject a natively compiled wrong implementation.
    auto mutant=generated;
    mutant.source="void " + cpu_stage_name(mutant.kernel_name,0) + "(float *a, float *out, int b, int e) { for(int i=b;i<e;++i) out[i]=a[i]-2.0f; }";
    { auto wrong=JitKernel::compile(mutant,opts);
      rejects([&]{ equal(wrong.run(),{3,4,5}); },"numeric negative control"); }
    auto bad=generated; bad.source="this is not valid C !!!";
    auto diagnostic=rejects([&]{ JitKernel::compile(bad,opts); },"bad source");
    check(diagnostic.size()>20,"compiler diagnostic detail");
    auto missing=opts; missing.compiler=root/"nonexistent compiler &.exe";
    rejects([&]{ JitKernel::compile(generated,missing); },"missing compiler");
    auto foreign=go; foreign.backend=genType::ASM;
    foreign.x86_abi=native_x86_abi==X86ABI::Windows ? X86ABI::SystemV : X86ABI::Windows;
    rejects([&]{ JitKernel::compile(graph,foreign,opts); },"foreign ASM ABI");
    for (int mutation=0;mutation<8;++mutation) {
      auto g=generated;
      if (mutation==0) g.bindings[0].numel++;
      if (mutation==1) g.bindings[0].byte_size++;
      if (mutation==2) g.bindings[0].argument_index++;
      if (mutation==3) g.bindings[0].shape={1,3};
      if (mutation==4) g.bindings.back().role=BufferRole::Input;
      if (mutation==5) g.cpu_stages[0].output_numel++;
      if (mutation==6) g.cpu_stages[0].work=std::numeric_limits<double>::quiet_NaN();
      if (mutation==7) g.backend=genType::LLVM;
      rejects([&]{ JitKernel::compile(g,opts); },"malformed metadata " + std::to_string(mutation));
    }
    auto sleeper_dir=root/"compiler path & ; $()";
    fs::create_directories(sleeper_dir);
    auto copied_sleeper=sleeper_dir/sleeper.filename();
    fs::copy_file(sleeper,copied_sleeper,fs::copy_options::overwrite_existing);
    auto timeout=opts; timeout.compiler=copied_sleeper; timeout.compile_timeout=std::chrono::milliseconds(200);
    auto start=std::chrono::steady_clock::now();
    auto timeout_message=rejects([&]{ JitKernel::compile(generated,timeout); },"compiler timeout");
    check(std::chrono::steady_clock::now()-start<std::chrono::seconds(15),"timeout bounded including descendants");
    check(timeout_message.find("time")!=std::string::npos,"timeout diagnostic");
    fs::remove_all(sleeper_dir);
    check(entries(opts.work_root)==0,"failure cleanup");
    { auto lifetime_input=tensor({2},{8,9});
      auto lifetime_graph=lifetime_input+tensor(1.0f);
      auto k=JitKernel::compile(lifetime_graph,go,opts);
      std::weak_ptr<Tensor> weak=lifetime_input;
      lifetime_graph.reset(); lifetime_input.reset();
      check(!weak.expired(),"original input retained after caller release");
      equal(k.run(),{9,10}); }
    auto keep=opts; keep.keep_artifacts=true;
    { auto k=JitKernel::compile(graph,go,keep); equal(k.run(),{3,4,5}); }
    check(entries(opts.work_root)==1,"keep successful artifacts");
    rejects([&]{ JitKernel::compile(bad,keep); },"keep failed compilation");
    check(entries(opts.work_root)==2,"keep failure artifacts");
    fs::remove_all(opts.work_root);
    std::cout << "JIT: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "JIT failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
