// Matmul epilogue benchmark (#20): times the Default plan of relu, gelu and
// bias epilogues on C, LLVM and CUDA with whichever intellect build compiles
// it, and checks each Default output bit for bit against that build's
// Baseline plan. Every checked call alternates two input sets with different
// results, so a call that writes nothing fails. Compare two builds by running
// their installed CLIs alternately:
//   intellect epilogue_bench.cpp --set cpu|cuda|all [--samples N] > run.csv
// CPU rows are whole run_into milliseconds; CUDA rows are GPU-event milliseconds.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using T = std::shared_ptr<Tensor>;
struct Case { std::string device, act; int m, k, n; };

T activation(const std::string &act, const T &x) {
  if (act == "bias" || act == "none") return x;
  if (act == "relu") return relu(x);
  if (act == "gelu") return nn::gelu(x);
  throw std::runtime_error("unknown activation " + act);
}

std::string plan_text(const GeneratedKernel &g) {
  std::string text;
  for (const auto &s : g.plan.stages) {
    if (checked_numel(s.value->shape) == 0) continue;
    text += (text.empty() ? "" : ";") + schedule_name(s.schedule.kind);
    if (s.schedule.kind == ScheduleKind::CpuOutputBlock) text += std::to_string(s.schedule.output_block);
    if (s.schedule.kind == ScheduleKind::CudaMatmul) text += std::to_string(s.schedule.tile_m);
    if (s.compute && s.compute != s.value) text += "+fused";
  }
  return text;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  std::string set = "all";
  int samples = 9;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--set") set = argv[i + 1];
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else throw std::invalid_argument("unknown option " + o);
  }
  std::vector<Case> cases;
  if (set == "cpu" || set == "all")
    for (std::string device : {"c", "llvm"}) {
      for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
               {9, 65, 17}, {32, 128, 64}, {64, 256, 512}, {256, 256, 256}})
        cases.push_back({device, "relu", m, k, n});
      cases.push_back({device, "gelu", 64, 256, 512});
      cases.push_back({device, "bias", 64, 256, 512});
      cases.push_back({device, "none", 64, 256, 512});
      cases.push_back({device, "none", 256, 256, 256});
    }
  if (set == "cuda" || set == "all") {
    for (int s : {256, 512, 1024}) cases.push_back({"cuda", "relu", s, s, s});
    cases.push_back({"cuda", "relu", 1024, 1024, 4096});
    cases.push_back({"cuda", "gelu", 1024, 1024, 1024});
    cases.push_back({"cuda", "bias", 1024, 1024, 1024});
  }
  std::cout << "device,act,m,k,n,default_plan,baseline_plan,calls,default_ms\n";
  for (const auto &c : cases) {
    nn::manual_seed(7);
    // Two input sets with different results, alternated per checked call, so a
    // call that writes nothing (or leaves a stale device output) fails.
    T x[2], w[2], b[2];
    for (int s : {0, 1}) {
      x[s] = nn::uniform({c.m, c.k}, -1.0f, 1.0f);
      w[s] = nn::uniform({c.k, c.n}, -1.0f, 1.0f);
      b[s] = nn::uniform({c.n}, -1.0f, 1.0f);
    }
    const bool biased = c.act != "none";
    auto expr = activation(c.act, biased ? matmul(x[0], w[0]) + b[0] : matmul(x[0], w[0]));
    CompileOptions options;
    options.device = c.device == "cuda" ? Device::cuda() : Device::cpu();
    if (c.device != "cuda") options.backend = c.device == "c" ? genType::C : genType::LLVM;
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;
    auto fast = Kernel::compile(expr, options);
    options.graph->schedule = ScheduleMode::Baseline;
    auto base = Kernel::compile(expr, options);
    // Argument index of x, w and b, read before any rebinding.
    auto arguments = [&](const Kernel &k) {
      std::vector<size_t> index(3, size_t(-1));
      for (const auto &binding : k.generated().bindings) {
        if (binding.role != BufferRole::Input) continue;
        const int operand = binding.input == x[0] ? 0 : binding.input == w[0] ? 1 : binding.input == b[0] ? 2 : -1;
        if (operand < 0) throw std::runtime_error("unexpected input binding");
        index[operand] = binding.argument_index;
      }
      if (std::count(index.begin(), index.end() - !biased, size_t(-1))) throw std::runtime_error("missing input");
      return index;
    };
    const auto fast_args = arguments(fast), base_args = arguments(base);
    auto bind = [&](Kernel &k, int s) {
      const auto &index = &k == &fast ? fast_args : base_args;
      k.bind_input(index[0], x[s]);
      k.bind_input(index[1], w[s]);
      if (biased) k.bind_input(index[2], b[s]);
    };
    const size_t count = size_t(c.m) * c.n;
    std::vector<float> ref[2] = {std::vector<float>(count), std::vector<float>(count)}, out(count);
    for (int s : {0, 1}) { bind(base, s); base.run_into(ref[s]); }
    if (std::memcmp(ref[0].data(), ref[1].data(), count * sizeof(float)) == 0)
      throw std::runtime_error("input sets agree");
    auto checked = [&](int s, size_t reps) {
      bind(fast, s);
      std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
      double ms;
      if (c.device == "cuda") {
        fast.cuda().run_batched_into(out, reps);
        ms = fast.cuda().timings().execution_ms;
      } else {
        const auto start = Clock::now();
        for (size_t r = 0; r < reps; ++r) fast.run_into(out);
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      }
      if (std::memcmp(out.data(), ref[s].data(), count * sizeof(float)) != 0)
        throw std::runtime_error("Default differs from Baseline");
      return ms / double(reps);
    };
    const double first = checked(0, 1);
    const size_t reps = std::clamp<size_t>(size_t(20.0 / std::max(first, 1e-4)), 1, 5000);
    std::vector<double> times;
    for (int i = 0; i <= samples; ++i) {
      const double t = checked((i + 1) % 2, reps);
      if (i) times.push_back(t);
    }
    std::cout << c.device << ',' << c.act << ',' << c.m << ',' << c.k << ',' << c.n << ','
              << plan_text(fast.generated()) << ',' << plan_text(base.generated()) << ',' << reps
              << ',' << std::fixed << std::setprecision(5) << median(times) << std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "epilogue_bench: " << e.what() << '\n';
  return 1;
}
