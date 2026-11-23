// Times real C stages at cpu_threads() threads under several CPU split cuts,
// to check `ranges = min(iterations, 8 * T, work / 20000)` in
// src/runtime/cpu_pool.cpp now that clang compiles the stages (#169).
//
// The pool divides each stage's `work` by min_range_work, so scaling a stage's
// CpuStage::work by 20000 / cut before compiling gives exactly the split that
// min_range_work = cut would. The source does not change, so every cut runs
// the same compiled code. Cut `none` sets work to 0: the stage runs whole on
// the caller, the "1 thread" column of docs/performance.md.
//
// Per stage and cut, one round times `--b2b` calls back to back and `--idle`
// calls that each follow 2 ms of sleep, every call timed alone, and writes the
// median, 10th and 90th percentile. The cut order rotates each round. Before
// each block the output is NaN-poisoned, and after it the output must equal
// cut none's bit for bit; cut none's first output must match a host
// reference. The log line after each stage gives the CPUs other processes
// used meanwhile, from /proc/stat, whose 10 ms ticks are too coarse for one
// block.
//   intellect threads_cut.cpp --rounds 10 --out pass1.csv
//   intellect threads_cut.cpp --stage "exp 4096" --cuts none,20000 --rounds 1 --b2b 5 --idle 2
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using TensorPtr = std::shared_ptr<Tensor>;
constexpr double library_cut = 20000; // min_range_work in src/runtime/cpu_pool.cpp

struct Stage {
  std::string name;
  std::vector<TensorPtr> inputs;
  TensorPtr output;
  std::function<std::vector<double>()> reference;
  double tolerance; // absolute, against the host reference
};

Stage exp_stage(int n) {
  nn::manual_seed(11);
  auto x = nn::uniform({n}, -1.0f, 1.0f);
  return {"exp " + std::to_string(n), {x}, exp(x), [x] {
            std::vector<double> r;
            for (float v : std::as_const(*x).values()) r.push_back(std::exp(double(v)));
            return r;
          },
          1e-5};
}

Stage matmul_stage(int n) {
  nn::manual_seed(12);
  auto a = nn::uniform({n, n}, -1.0f, 1.0f), b = nn::uniform({n, n}, -1.0f, 1.0f);
  return {"matmul " + std::to_string(n), {a, b}, matmul(a, b), [a, b, n] {
            const auto av = std::as_const(*a).values(), bv = std::as_const(*b).values();
            std::vector<double> r(size_t(n) * n);
            for (int i = 0; i < n; ++i)
              for (int k = 0; k < n; ++k)
                for (int j = 0; j < n; ++j) r[size_t(i) * n + j] += double(av[size_t(i) * n + k]) * bv[size_t(k) * n + j];
            return r;
          },
          2e-7 * n * n};
}

std::vector<Stage> stages() {
  std::vector<Stage> s;
  for (int n : {4096, 8192, 16384, 32768, 65536, 262144}) s.push_back(exp_stage(n));
  for (int n : {16, 24, 32, 48, 64, 128}) s.push_back(matmul_stage(n));
  return s;
}

double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}

size_t task_count() {
  return size_t(std::distance(std::filesystem::directory_iterator("/proc/self/task"),
                              std::filesystem::directory_iterator{}));
}

double percentile(std::vector<double> v, double p) {
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * double(v.size())))];
}

// The ranges and threads the pool gives a stage of this work under `cut`,
// as cpu_detail::run computes them.
std::pair<std::uint64_t, unsigned> split(const CpuStage &s, double cut) {
  const double by_work = cut > 0 ? s.work / cut : 0;
  std::uint64_t ranges = std::min<std::uint64_t>(s.iterations, std::uint64_t{cpu_threads()} * 8);
  if (!(by_work >= double(ranges))) ranges = by_work >= 1 ? std::uint64_t(by_work) : 1;
  return {ranges, unsigned(std::min<std::uint64_t>(cpu_threads(), ranges))};
}

struct Compiled {
  std::string cut;
  double value; // 0 for none
  JitKernel kernel;
  std::string ranges, threads;
};
} // namespace

int main(int argc, char **argv) try {
  std::string out_path, only, cut_list = "none,5000,10000,20000,40000,100000";
  int rounds = 5, b2b = 200, idle = 40;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--rounds") rounds = std::stoi(argv[i + 1]);
    else if (o == "--b2b") b2b = std::stoi(argv[i + 1]);
    else if (o == "--idle") idle = std::stoi(argv[i + 1]);
    else if (o == "--stage") only = argv[i + 1];
    else if (o == "--cuts") cut_list = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  if (argc % 2 == 0) throw std::invalid_argument(std::string("option ") + argv[argc - 1] + " has no value");
  if (rounds < 1 || b2b < 1 || idle < 1) throw std::invalid_argument("--rounds, --b2b and --idle must be at least 1");
  std::vector<std::pair<std::string, double>> cuts;
  std::stringstream names(cut_list);
  for (std::string c; std::getline(names, c, ',');) cuts.emplace_back(c, c == "none" ? 0.0 : std::stod(c));
  if (cuts.empty() || cuts.front().first != "none") throw std::invalid_argument("--cuts must start with none");

  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "round,stage,work,stages,cut,ranges,threads,mode,calls,median_us,p10_us,p90_us\n";
  const size_t tasks_before = task_count();
  bool pool_checked = false;
  size_t rows = 0;

  for (const Stage &st : stages()) {
    if (!only.empty() && st.name != only) continue;
    const GeneratedKernel g = generate(st.output, GenerateOptions{});
    double work = 0;
    for (const CpuStage &s : g.cpu_stages) work += s.work;
    std::vector<Compiled> compiled;
    for (const auto &[name, value] : cuts) {
      GeneratedKernel scaled = g;
      std::string ranges, threads;
      for (CpuStage &s : scaled.cpu_stages) {
        const auto [r, t] = split(s, value);
        ranges += (ranges.empty() ? "" : "+") + std::to_string(r);
        threads += (threads.empty() ? "" : "+") + std::to_string(t);
        s.work = value > 0 ? s.work * (library_cut / value) : 0;
      }
      compiled.push_back({name, value, JitKernel::compile(std::move(scaled)), ranges, threads});
    }
    const size_t count = g.bindings.back().numel;
    std::vector<float> out(count), want;
    auto poison = [&] { std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN()); };
    auto check = [&](const Compiled &c) {
      if (want.empty()) {
        const std::vector<double> ref = st.reference();
        for (size_t i = 0; i < count; ++i)
          if (!(std::abs(double(out[i]) - ref[i]) <= st.tolerance))
            throw std::runtime_error(st.name + ": output " + std::to_string(i) + " is " + std::to_string(out[i]) +
                                     ", host reference " + std::to_string(ref[i]));
        want = out;
      } else if (std::memcmp(out.data(), want.data(), count * sizeof(float)) != 0) {
        throw std::runtime_error(st.name + ": cut " + c.cut + " changed the output's bits");
      }
    };
    for (const Compiled &c : compiled) {
      poison();
      c.kernel.run_into(out);
      check(c);
      if (!pool_checked && c.threads.find_first_not_of("1+") != std::string::npos) {
        if (task_count() <= tasks_before)
          throw std::runtime_error(st.name + ": cut " + c.cut + " should split but the process started no worker");
        pool_checked = true;
      }
    }
    const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
    const auto wall0 = Clock::now();
    for (int round = 0; round < rounds; ++round)
      for (size_t p = 0; p < compiled.size(); ++p) {
        const Compiled &c = compiled[(size_t(round) + p) % compiled.size()];
        for (const char *mode : {"b2b", "idle"}) {
          const bool rest = mode[0] == 'i';
          const int calls = rest ? idle : b2b;
          std::vector<double> us;
          poison();
          for (int k = 0; k < calls; ++k) {
            if (rest) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            const auto start = Clock::now();
            c.kernel.run_into(out);
            us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
          }
          check(c);
          csv << round << ",\"" << st.name << "\"," << work << ',' << g.cpu_stages.size() << ',' << c.cut << ','
              << c.ranges << ',' << c.threads << ',' << mode << ',' << calls << std::fixed << std::setprecision(2)
              << ',' << percentile(us, 0.5) << ',' << percentile(us, 0.1) << ',' << percentile(us, 0.9)
              << std::defaultfloat << std::setprecision(6) << std::endl;
          ++rows;
        }
      }
    const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
    const double other =
        std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall);
    std::cerr << "# " << st.name << ": work " << work << ", " << g.cpu_stages.size() << " stages, threads "
              << cpu_threads() << ", " << wall << " s timed, other processes used " << std::setprecision(2) << other
              << " CPUs" << std::setprecision(6) << std::endl;
  }
  if (!rows) throw std::invalid_argument("no stage named " + only);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "threads_cut: " << e.what() << '\n';
  return 1;
}
