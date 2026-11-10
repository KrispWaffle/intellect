// Batched CPU matmul block sweep (#63): scalar, block4 and block8 forced on
// the same Default plan for C and LLVM on one thread. Times are medians of
// whole run_into calls with the variant order rotating each sample. Every
// checked call alternates two input sets with different results into a
// NaN-poisoned output and is compared bit for bit with scalar, so a call that
// writes nothing fails.
//   intellect batched_sweep.cpp --set all --out run1.csv
//   python analyze.py run1.csv run2.csv
// --set is all, attention, square, irregular, broadcast or smoke.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
// a is [b, m, k] and w is [b, k, n]; broadcast "rhs2d" makes w [k, n] and
// "lhs2d" makes a [m, k].
struct Shape { int b, m, k, n; std::string family; };

std::vector<Shape> shapes(const std::string &set) {
  std::vector<Shape> r;
  if (set == "attention" || set == "all")
    for (int h : {4, 12})
      for (int d : {16, 32, 64, 128})
        for (int t : {16, 32, 64, 128, 256, 512}) {
          r.push_back({h, t, d, t, "qk"});
          r.push_back({h, t, t, d, "pv"});
        }
  if (set == "square" || set == "all")
    for (int b : {1, 2, 8, 32})
      for (int s : {4, 8, 12, 16, 24, 32, 64, 128, 256})
        r.push_back({b, s, s, s, "square"});
  if (set == "irregular" || set == "all")
    for (int b : {1, 4, 16})
      for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
               {1, 512, 512}, {512, 512, 1}, {2, 256, 256}, {256, 256, 2}, {256, 4, 256},
               {7, 13, 11}, {9, 21, 13}, {8, 8, 16}, {16, 8, 8}, {8, 64, 8}, {31, 47, 29},
               {127, 129, 65}, {63, 127, 95}, {300, 17, 300}, {64, 784, 256}, {32, 256, 512}})
        r.push_back({b, m, k, n, "irregular"});
  if (set == "broadcast" || set == "all")
    for (int b : {4, 16})
      for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
               {8, 8, 16}, {16, 64, 16}, {64, 64, 64}, {128, 256, 128}}) {
        r.push_back({b, m, k, n, "rhs2d"});
        r.push_back({b, m, k, n, "lhs2d"});
      }
  if (set == "smoke") {
    r.push_back({4, 127, 129, 65, "irregular"});
    r.push_back({12, 128, 64, 128, "qk"});
    r.push_back({4, 16, 64, 16, "rhs2d"});
  }
  return r;
}

GeneratedKernel forced(GeneratedKernel g, int width) {
  int changed = 0;
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::MATMUL) {
      s.schedule = width ? StageSchedule{ScheduleKind::CpuOutputBlock, 0, 0, 0, width} : StageSchedule{};
      ++changed;
    }
  if (changed != 1) throw std::runtime_error("expected exactly one matmul stage");
  if (g.backend == genType::C) {
    auto code = generate_c(g.plan, g.kernel_name);
    g.source = std::move(code.source);
    g.cpu_stages = std::move(code.stages);
  } else {
    g.source = generate_llvm(g.plan, g.kernel_name);
  }
  return g;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  std::string set = "all", out_path;
  int samples = 7;
  double target_ms = 5.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--set") set = argv[i + 1];
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  set_cpu_threads(1);
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "backend,family,b,m,k,n,reps,scalar_ms,block4_ms,block8_ms,b4_speedup,b8_speedup,default_plan\n";
  const char *names[] = {"scalar", "block4", "block8"};
  for (const auto &s : shapes(set))
    for (auto backend : {genType::C, genType::LLVM}) {
      nn::manual_seed(42);
      const std::vector<int> as = s.family == "lhs2d" ? std::vector<int>{s.m, s.k} : std::vector<int>{s.b, s.m, s.k};
      const std::vector<int> ws = s.family == "rhs2d" ? std::vector<int>{s.k, s.n} : std::vector<int>{s.b, s.k, s.n};
      const std::shared_ptr<Tensor> sets[2][2] = {
          {nn::uniform(as, -1.0f, 1.0f), nn::uniform(ws, -1.0f, 1.0f)},
          {nn::uniform(as, -1.0f, 1.0f), nn::uniform(ws, -1.0f, 1.0f)}};
      const auto &a = sets[0][0], &w = sets[0][1];
      GenerateOptions options{backend};
      options.schedule = ScheduleMode::Default;
      GeneratedKernel g = generate(matmul(a, w), options);
      std::string plan;
      for (const auto &st : g.plan.stages)
        if (st.compute && st.compute->op == Op::MATMUL)
          plan = schedule_name(st.schedule.kind) +
                 (st.schedule.output_block ? std::to_string(st.schedule.output_block) : "");
      std::vector<JitKernel> kernels;
      for (int width : {0, 4, 8}) kernels.push_back(JitKernel::compile(forced(g, width)));
      auto bind = [&](JitKernel &kernel, int set) {
        for (const auto &binding : g.bindings) {
          if (binding.role != BufferRole::Input) continue;
          const int operand = binding.input == a ? 0 : binding.input == w ? 1 : -1;
          if (operand < 0) throw std::runtime_error("unexpected input binding");
          kernel.bind_input(binding.argument_index, sets[set][operand]);
        }
      };
      const size_t count = size_t(s.b) * s.m * s.n;
      std::vector<float> reference[2] = {std::vector<float>(count), std::vector<float>(count)};
      std::vector<float> output(count);
      for (int set : {0, 1}) {
        bind(kernels[0], set);
        kernels[0].run_into(reference[set]);
      }
      if (std::memcmp(reference[0].data(), reference[1].data(), count * sizeof(float)) == 0)
        throw std::runtime_error("both input sets give the same result");
      // One checked batch: reps calls, then the last call's output compared.
      auto batch = [&](size_t v, int set, size_t reps) {
        bind(kernels[v], set);
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
        const auto start = Clock::now();
        for (size_t r = 0; r < reps; ++r) kernels[v].run_into(output);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0)
          throw std::runtime_error(std::string("MISMATCH ") + names[v] + " b" + std::to_string(s.b) +
                                   " " + std::to_string(s.m) + "x" + std::to_string(s.k) + "x" +
                                   std::to_string(s.n));
        return ms / double(reps);
      };
      double single = std::numeric_limits<double>::infinity();
      for (size_t v = 0; v < kernels.size(); ++v) single = std::min(single, batch(v, 0, 1));
      const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 20000);
      std::vector<std::vector<double>> times(kernels.size());
      for (int i = -1; i < samples; ++i)
        for (size_t p = 0; p < kernels.size(); ++p) {
          const size_t v = (size_t(i + 1) + p) % kernels.size();
          const double t = batch(v, (i + 2) % 2, reps);
          if (i >= 0) times[v].push_back(t);
        }
      const double t0 = median(times[0]), t4 = median(times[1]), t8 = median(times[2]);
      const char *label = backend == genType::C ? "c" : "llvm";
      csv << label << ',' << s.family << ',' << s.b << ',' << s.m << ',' << s.k << ',' << s.n << ','
          << reps << ',' << std::fixed << std::setprecision(5) << t0 << ',' << t4 << ',' << t8 << ','
          << std::setprecision(3) << t0 / t4 << ',' << t0 / t8 << ',' << plan << '\n';
      csv.flush();
      if (!out_path.empty())
        std::cout << label << ' ' << s.family << " b" << s.b << ' ' << s.m << 'x' << s.k << 'x' << s.n
                  << " scalar " << std::setprecision(4) << t0 << " b4 x" << std::setprecision(2)
                  << t0 / t4 << " b8 x" << t0 / t8 << std::endl;
    }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "batched_sweep: " << e.what() << '\n';
  return 1;
}
