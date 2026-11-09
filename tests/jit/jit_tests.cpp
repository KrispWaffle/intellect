#include "runtime/jit.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include "support/reference.hpp"
#include "support/stage_log.hpp"
#include "frontend/nn.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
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

struct ParallelCase {
  std::string name;
  std::shared_ptr<Tensor> graph;
  std::optional<HostTensor> reference; // exact unless tolerance > 0
  float tolerance = 0;
  bool splits = true; // some stage is large enough to run as several ranges
};

std::vector<ParallelCase> parallel_cases() {
  std::vector<ParallelCase> cases;
  auto matmul_case = [&](std::string name, int m, int k, int n) {
    HostTensor a{{m, k}, pattern(size_t(m) * k, 3)}, b{{k, n}, pattern(size_t(k) * n, 5)};
    cases.push_back({name, matmul(tensor(a.shape, a.values), tensor(b.shape, b.values)),
                     host_matmul(a, b)});
  };
  matmul_case("matmul", 96, 80, 72);
  matmul_case("matmul below block thresholds", 100, 30, 90);
  matmul_case("matmul in 4-output blocks", 70, 64, 37);
  matmul_case("matmul in 8-output blocks", 41, 256, 520);
  {
    HostTensor x{{64, 96}, pattern(64 * 96, 11)}, w{{96, 80}, pattern(96 * 80, 13)},
        bias{{80}, pattern(80, 17)};
    auto ref = host_binary('+', host_matmul(x, w), bias);
    for (auto &v : ref.values) v = v > 0 ? v : 0.0f;
    cases.push_back({"bias and relu", relu(matmul(tensor(x.shape, x.values), tensor(w.shape, w.values)) +
                                           tensor(bias.shape, bias.values)),
                     ref});
  }
  {
    HostTensor x{{256, 512}, pattern(256 * 512, 19)};
    cases.push_back({"softmax", nn::softmax(tensor(x.shape, x.values), 1), host_softmax(x, 1, false),
                     1e-6f});
  }
  cases.push_back({"layer norm",
                   nn::layer_norm(tensor({256, 384}, pattern(256 * 384, 23)), {384},
                                  tensor({384}, pattern(384, 29)), tensor({384}, pattern(384, 31))),
                   std::nullopt});
  {
    HostTensor x{{200000}, pattern(200000, 37)};
    cases.push_back({"sum to one output", sum(tensor(x.shape, x.values)),
                     host_reduce_all(x, ReduceKind::Sum), 0, false});
  }
  {
    HostTensor table{{2000, 48}, pattern(2000 * 48, 41)}, ids{{700}, {}};
    for (int i = 0; i < 700; ++i)
      ids.values.push_back(i % 97 == 5 ? -1.0f : i % 89 == 3 ? 2000.5f : float((i * 53) % 2000));
    cases.push_back({"gather", gather(tensor(table.shape, table.values), tensor(ids.shape, ids.values)),
                     host_gather(table, ids, 0)});
  }
  {
    HostTensor table{{300, 32}, std::vector<float>(300 * 32, 0.0f)}, ids{{400}, {}},
        values{{400, 32}, pattern(400 * 32, 43)};
    for (int i = 0; i < 400; ++i) ids.values.push_back(float((i * 7) % 300));
    cases.push_back({"scatter_add",
                     scatter_add(tensor(table.shape, table.values), tensor(ids.shape, ids.values),
                                 tensor(values.shape, values.values)),
                     host_scatter(table, ids, values, 0, true)});
  }
  {
    HostTensor x{{300, 400}, pattern(300 * 400, 47)};
    cases.push_back({"random draws", tensor(x.shape, x.values) +
                                         stateless_uniform(tensor({1}, {0.625f}), x.shape, 3),
                     host_binary('+', x, host_uniform(0.625f, 3, x.shape))});
  }
  return cases;
}

// Splitting stages across threads leaves each output's arithmetic alone, so
// every schedule gives the bits of a single-threaded run. The stage log shows
// that the large stages really ran as several ranges.
void parallel_kernels(const JitOptions &opts, const fs::path &root) {
  const auto log = root / "stage-log.txt";
  const unsigned default_threads = cpu_threads();
  const auto cases = parallel_cases();
  // References for plans that split long sums, as Default and Fast do.
  const auto split_cases = [] {
    HostSplitSums split;
    return parallel_cases();
  }();
  for (size_t n = 0; n < cases.size(); ++n) {
    const auto &c = cases[n];
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast}) {
      GenerateOptions go;
      go.schedule = mode;
      const auto g = generate(c.graph, go);
      const std::string tag = c.name + "/" + std::to_string(static_cast<int>(mode));
      auto k = JitKernel::compile(g, opts);
      set_cpu_threads(1);
      const auto serial = run_poisoned(k, tag + " on one thread");
      set_cpu_threads(8);
      equal(run_poisoned(k, tag + " on eight threads"), serial);
      const bool split = std::any_of(g.plan.stages.begin(), g.plan.stages.end(), [](const auto &s) {
        return s.schedule.kind == ScheduleKind::CpuSplitSum;
      });
      if (const auto &reference = split ? split_cases[n].reference : c.reference) {
        check(reference->values.size() == serial.size(), tag + ": reference size");
        for (size_t i = 0; i < serial.size(); ++i)
          check(host_matches(serial[i], reference->values[i], c.tolerance),
                tag + ": host reference at " + std::to_string(i));
      }
      if (mode != ScheduleMode::Default) continue;
      auto logged = g;
      log_stages(logged, log);
      auto observed = JitKernel::compile(logged, opts);
      for (unsigned threads : {8u, 1u}) {
        set_cpu_threads(threads);
        fs::remove(log);
        equal(observed.run(), serial);
        auto split = check_stage_log(read_stage_log(log), stage_names(g), tag);
        if (threads == 1 || !c.splits)
          check(split.ranges == 1 && split.threads == 1, tag + ": runs whole on one thread");
        else
          check(split.ranges >= 2, tag + ": a large stage runs as several ranges");
      }
    }
  }
  set_cpu_threads(0);
  check(cpu_threads() == default_threads, "0 restores the default thread count");

  // With several threads allowed, more than one thread runs a large stage.
  // Its first range waits for a second thread, so the check does not depend
  // on how fast the workers wake.
  auto big = generate(matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                             tensor({192, 192}, pattern(192 * 192, 5))));
  log_stages(big, log, 60);
  auto k = JitKernel::compile(big, opts);
  set_cpu_threads(4);
  fs::remove(log);
  k.run();
  const auto calls = read_stage_log(log);
  check(check_stage_log(calls, stage_names(big), "large stage").threads >= 2,
        "a large stage runs on several threads");
  // Kernels called from several threads at once. One caller holds the workers
  // and the others run their stages alone, all with the single-threaded bits.
  {
    auto plain = generate(matmul(tensor({192, 192}, pattern(192 * 192, 3)),
                                 tensor({192, 192}, pattern(192 * 192, 5))));
    std::vector<JitKernel> kernels;
    for (int i = 0; i < 4; ++i) kernels.push_back(JitKernel::compile(plain, opts));
    set_cpu_threads(1);
    const auto expected = kernels[0].run();
    set_cpu_threads(8);
    std::vector<std::vector<float>> results(kernels.size());
    {
      std::vector<std::jthread> callers;
      for (size_t i = 0; i < kernels.size(); ++i)
        callers.emplace_back([&, i] {
          for (int run = 0; run < 10; ++run) results[i] = kernels[i].run();
        });
    }
    for (const auto &r : results) equal(r, expected);
  }
  // The log check rejects a missing range and a stage that overlaps the next.
  auto missing = calls;
  missing.pop_back();
  rejects([&] { check_stage_log(missing, stage_names(big), "missing range"); }, "missing range");
  auto two = stage_names(big);
  two.emplace_back("second", calls.size());
  auto overlapping = calls;
  for (int i = 0; i < static_cast<int>(calls.size()); ++i)
    overlapping.push_back({"second", i, i + 1, 1, 0, 1});
  rejects([&] { check_stage_log(overlapping, two, "overlap"); }, "stage overlapping the previous one");
  set_cpu_threads(0);
  fs::remove(log);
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
    parallel_kernels(opts, root);
    if (!clang.empty()) { auto llvm=opts; llvm.compiler=clang; backend(genType::LLVM,llvm); }
    else check(!required, "required LLVM compiler absent");
    {
      // The JIT's adapter takes args, begin and end; a kernel of the same name
      // must still be the function it calls.
      auto graph=tensor({3},{1,2,3})+tensor(2.0f);
      for (const char *name : {"args", "end"}) {
        GenerateOptions named; named.kernel_name=name;
        auto whole=generate(graph,named);
        whole.cpu_stages.clear();
        equal(run_poisoned(JitKernel::compile(std::move(whole),opts),
                           std::string("C kernel named ")+name),{3,4,5});
      }
      if (!clang.empty()) {
        auto llvm=opts; llvm.compiler=clang;
        GenerateOptions named; named.backend=genType::LLVM; named.kernel_name="begin";
        equal(run_poisoned(JitKernel::compile(graph,named,llvm),"LLVM kernel named begin"),{3,4,5});
      }
    }
    check(entries(opts.work_root)==0, "backend module unload cleanup");
    {
      // Negative control: run() reports the expected zero for a kernel that
      // writes nothing; run_poisoned must reject it.
      auto noop = generate(matmul(tensor({0}, {}), tensor({0}, {})));
      std::string params;
      for (size_t i = 0; i < noop.bindings.size(); ++i) params += (i ? ", float *a" : "float *a") + std::to_string(i);
      noop.source = "void " + noop.kernel_name + "(" + params + ") {}\n";
      noop.cpu_stages.clear();
      auto k = JitKernel::compile(std::move(noop), opts);
      equal(k.run(), {0});
      rejects([&] { run_poisoned(k, "no-op kernel"); }, "no-op kernel output poison");
    }
    {
      // C source supplied without cpu_stages must still run its entry.
      auto whole = generate(tensor({3}, {1, 2, 3}) + tensor(2.0f));
      check(whole.bindings.size() == 2, "whole-entry kernel has one input");
      whole.cpu_stages.clear();
      whole.source = "void " + whole.kernel_name +
                     "(float *a, float *out) { for (int i = 0; i < 3; ++i) out[i] = a[i] * 10.0f; }";
      auto k = JitKernel::compile(std::move(whole), opts);
      equal(run_poisoned(k, "C kernel without cpu_stages"), {10, 20, 30});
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
    mutant.source="void " + mutant.kernel_name + "(float *a, float *out) { for(int i=0;i<3;++i) out[i]=a[i]-2.0f; }";
    mutant.cpu_stages.clear();
    { auto wrong=JitKernel::compile(mutant,opts);
      rejects([&]{ equal(wrong.run(),{3,4,5}); },"numeric negative control"); }
    {
      // With cpu_stages listed the JIT calls the stage functions, so it
      // rejects a source whose entry differs from the generated one.
      auto edited=generated;
      edited.source.insert(edited.source.rfind('}'), "  output[0] = 99.0f;\n");
      auto message=rejects_exactly<std::invalid_argument>([&]{ JitKernel::compile(edited,opts); },
                                                          "an edited entry with cpu_stages", "jit:");
      check(message.find("clear cpu_stages") != std::string::npos, "edited entry diagnostic says how to run it");
      edited.cpu_stages.clear();
      equal(run_poisoned(JitKernel::compile(edited,opts),"edited entry without cpu_stages"),{99,4,5});
    }
    auto bad=generated; bad.source="this is not valid C !!!"; bad.cpu_stages.clear();
    auto diagnostic=rejects([&]{ JitKernel::compile(bad,opts); },"bad source");
    check(diagnostic.size()>20,"compiler diagnostic detail");
    auto missing=opts; missing.compiler=root/"nonexistent compiler &.exe";
    rejects([&]{ JitKernel::compile(generated,missing); },"missing compiler");
    auto foreign=go; foreign.backend=genType::ASM;
    foreign.x86_abi=native_x86_abi==X86ABI::Windows ? X86ABI::SystemV : X86ABI::Windows;
    rejects([&]{ JitKernel::compile(graph,foreign,opts); },"foreign ASM ABI");
    for (int mutation=0;mutation<10;++mutation) {
      auto g=generated;
      if (mutation==0) g.bindings[0].numel++;
      if (mutation==1) g.bindings[0].byte_size++;
      if (mutation==2) g.bindings[0].argument_index++;
      if (mutation==3) g.bindings[0].shape={1,3};
      if (mutation==4) g.bindings.back().role=BufferRole::Input;
      if (mutation==5) g.cpu_stages.push_back(g.cpu_stages[0]);
      if (mutation==6) g.cpu_stages[0].work=std::numeric_limits<double>::quiet_NaN();
      if (mutation==7) g.backend=genType::LLVM;
      if (mutation==8) g.cpu_stages[0].work=std::numeric_limits<double>::infinity();
      if (mutation==9) g.cpu_stages[0].work=-1;
      rejects_exactly<std::invalid_argument>([&]{ JitKernel::compile(g,opts); },
                                             "malformed metadata " + std::to_string(mutation), "jit:");
    }
    {
      auto staged=generate(nn::softmax(tensor({2,3},{1,2,3,4,5,6}),1));
      check(staged.cpu_stages.size()>=2,"softmax has several CPU stages");
      staged.cpu_stages.pop_back();
      rejects_exactly<std::invalid_argument>([&]{ JitKernel::compile(staged,opts); },
                                             "a kernel listing too few CPU stages", "jit:");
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
