// CPU matmul recipes against the handwritten output block kernels (#93 step
// 2): scalar, block4 and block8, and recipes of unrolls, forced on the same
// Default plan for C and LLVM. flatN unrolls N neighbors of the flat output
// (a tail takes the outputs left over); tRxC unrolls R rows by C columns.
// Times are medians of whole run_into calls with the variant order rotating
// each sample. Every checked call alternates two input sets with different
// results into a NaN-poisoned output and is compared bit for bit with scalar,
// so a call that writes nothing fails. A recipe that is not legal for a shape
// is left out of that row (nan). other_cpus is how many CPUs other processes
// kept busy while the row was timed.
//   intellect lanes_sweep.cpp --set all --out pass1.csv [--threads 16]
//   python analyze.py pass1.csv pass2.csv pass3.csv pass4.csv
// --set is all, table, attention, square, irregular, broadcast or smoke.
// Build it at f66ff11, the last commit with ScheduleKind::CpuOutputBlock: the
// change these numbers justify deletes that kernel.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <ctime>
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
  // Rank-2 matmuls at and around the block tables' thresholds and the shapes
  // their comments and docs/performance.md cite; family "2d" has no batch axis.
  if (set == "table" || set == "all")
    for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
             {8, 8, 16}, {8, 64, 8}, {32, 256, 512}, {8, 64, 16}, {16, 16, 16}, {24, 24, 24},
             {32, 32, 32}, {64, 64, 64}, {128, 128, 128}, {256, 256, 256}, {512, 512, 512},
             {1024, 1024, 1024}, {300, 17, 300}, {32, 128, 64}, {64, 256, 512}, {64, 784, 256},
             {9, 21, 13}, {127, 129, 65}, {63, 127, 95}, {256, 48, 256}, {512, 64, 512},
             {512, 512, 64}, {1, 512, 512}, {512, 512, 1}})
      r.push_back({1, m, k, n, "2d"});
  if (set == "smoke") {
    r.push_back({1, 64, 64, 64, "2d"});
    r.push_back({4, 127, 129, 65, "irregular"});
    r.push_back({12, 128, 64, 128, "qk"});
    r.push_back({4, 16, 64, 16, "rhs2d"});
  }
  return r;
}

// One schedule to force on the matmul stage: scalar, a handwritten block
// kernel, or a recipe: `flat` neighbors of the flat output (a tail takes the
// outputs left over), or rows x cols lanes along the last two output axes.
struct Variant {
  const char *name;
  int block = 0, flat = 0, rows = 0, cols = 0;
};
const Variant variants[] = {
    {"scalar"},           {"block4", 4},        {"block8", 8},         {"flat4", 0, 4},
    {"flat8", 0, 8},      {"flat16", 0, 16},    {"flat32", 0, 32},     {"t2x8", 0, 0, 2, 8},
    {"t4x8", 0, 0, 4, 8}, {"t8x8", 0, 0, 8, 8}, {"t4x16", 0, 0, 4, 16},
};

// Throws std::invalid_argument when the variant is not legal for the shape.
GeneratedKernel forced(GeneratedKernel g, const Variant &v) {
  int changed = 0;
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::MATMUL) {
      s.schedule = {};
      const int rank = static_cast<int>(s.value->shape.size());
      if (v.block)
        s.schedule = StageSchedule{ScheduleKind::CpuOutputBlock, 0, 0, 0, v.block};
      else if (v.flat)
        s.schedule.transforms = {{TransformKind::Unroll, 0, v.flat}};
      else if (v.rows) {
        s.schedule = unroll_axis(s, rank - 2, v.rows);
        s.schedule = unroll_axis(s, rank - 1, v.cols);
      }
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

// CPU seconds every process has used since boot, from /proc/stat; 0 where
// that file is missing.
double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  // user nice system idle iowait irq softirq steal: all but idle and iowait.
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
} // namespace

int main(int argc, char **argv) try {
  std::string set = "all", out_path;
  int samples = 7, threads = 1;
  double target_ms = 5.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--set") set = argv[i + 1];
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--threads") threads = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  set_cpu_threads(static_cast<unsigned>(threads));
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "backend,family,b,m,k,n,reps";
  for (const Variant &v : variants) csv << ',' << v.name << "_ms";
  csv << ",default_plan,other_cpus\n";
  for (const auto &s : shapes(set))
    for (auto backend : {genType::C, genType::LLVM}) {
      nn::manual_seed(42);
      const bool flat = s.family == "2d";
      const std::vector<int> as = s.family == "lhs2d" || flat ? std::vector<int>{s.m, s.k} : std::vector<int>{s.b, s.m, s.k};
      const std::vector<int> ws = s.family == "rhs2d" || flat ? std::vector<int>{s.k, s.n} : std::vector<int>{s.b, s.k, s.n};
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
      // which[i] is the variant kernels[i] runs.
      std::vector<JitKernel> kernels;
      std::vector<size_t> which;
      for (size_t v = 0; v < std::size(variants); ++v) {
        try {
          kernels.push_back(JitKernel::compile(forced(g, variants[v])));
          which.push_back(v);
        } catch (const std::invalid_argument &) {
          if (v == 0) throw;
        }
      }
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
          throw std::runtime_error(std::string("MISMATCH ") + variants[which[v]].name + " b" + std::to_string(s.b) +
                                   " " + std::to_string(s.m) + "x" + std::to_string(s.k) + "x" +
                                   std::to_string(s.n));
        return ms / double(reps);
      };
      double single = std::numeric_limits<double>::infinity();
      for (size_t v = 0; v < kernels.size(); ++v) single = std::min(single, batch(v, 0, 1));
      const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 20000);
      // other_cpus: CPUs other processes kept busy, on average, while this
      // row was timed. A row with more than a fraction of one was disturbed.
      const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
      const auto wall0 = Clock::now();
      std::vector<std::vector<double>> times(kernels.size());
      for (int i = -1; i < samples; ++i)
        for (size_t p = 0; p < kernels.size(); ++p) {
          const size_t v = (size_t(i + 1) + p) % kernels.size();
          const double t = batch(v, (i + 2) % 2, reps);
          if (i >= 0) times[v].push_back(t);
        }
      const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
      // clock() counts every thread of this process, so the rest is others'.
      const double other_cpus = wall > 0 ? std::max(0.0, ((machine_cpu_seconds() - machine0) -
                                                         (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall)
                                         : 0.0;
      double t[std::size(variants)];
      std::fill(std::begin(t), std::end(t), std::numeric_limits<double>::quiet_NaN());
      for (size_t i = 0; i < kernels.size(); ++i) t[which[i]] = median(times[i]);
      const char *label = backend == genType::C ? "c" : "llvm";
      csv << label << ',' << s.family << ',' << s.b << ',' << s.m << ',' << s.k << ',' << s.n << ','
          << reps << std::fixed << std::setprecision(5);
      for (double ms : t) csv << ',' << ms;
      csv << ',' << plan << ',' << std::setprecision(2) << other_cpus << '\n';
      csv.flush();
      if (!out_path.empty()) {
        std::cout << label << ' ' << s.family << " b" << s.b << ' ' << s.m << 'x' << s.k << 'x' << s.n
                  << std::setprecision(4);
        for (size_t v = 0; v < std::size(variants); ++v) std::cout << ' ' << variants[v].name << ' ' << t[v];
        std::cout << std::endl;
      }
    }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "batched_sweep: " << e.what() << '\n';
  return 1;
}
