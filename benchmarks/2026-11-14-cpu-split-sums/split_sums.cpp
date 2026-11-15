// CPU row sums on one thread, `sum(x, {1})` with x [R, T], with the sum's
// terms dealt across P partial sums, forced on the Default plan's reduction
// stage for C and LLVM. Default takes 8 partials from 32 terms; this asks
// whether the count should grow with T.
//   scalar        no transformations: one sequential sum, the bit reference
//   pP            group_sum(stage, P) for P = 4, 8, 16, 32, 64
// The rows: T = 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096, each at
// R*T = 2^18 (cache resident) and 2^22, R rounded down; `mean` at T = 64 and
// 1024 and `sum_mul`, sum(x * y, {1}) with the product fused into the
// reduction, at T = 1024, both at 2^22.
// Times are medians of batches of run_into calls (one warm-up, the variant
// order rotating each sample). Every checked call alternates two input sets
// with different results into a NaN-poisoned output. A grouped variant must
// repeat its own bits and stay within 2 n u sum|terms| (u = 2^-24, n = T
// terms; divided by T for a mean) of scalar per output. A variant that is not
// legal for a shape is nan. default_plan is the Default plan's reduction
// schedule. other_cpus is how many CPUs other processes kept busy while the
// row was timed. Each row compiles under /tmp/intellect-quiet.lock shared and
// is timed under it exclusive, pinned to CPU 2, a performance core of the
// i7-12700; once exclusive the lock stays so across rows for up to 240 s.
//   intellect split_sums.cpp --set all --out pass1.csv
// Options: --set all|smoke|none, --samples 7, --target-ms 5 (batch length),
// --out (default stdout).
#include "intellect.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sched.h>
#include <string>
#include <sys/file.h>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

// The machine's quiet lock, shared while compiling and exclusive while
// timing, and the pin to one core while timing. Compiles run unpinned:
// the compiler's children inherit the affinity mask. Once exclusive, the
// lock stays exclusive across rows for up to max_exclusive, so the sweep
// does not queue for it again behind every other job on each row.
class Machine {
  static constexpr auto max_exclusive = std::chrono::seconds(240);
  int fd = ::open("/tmp/intellect-quiet.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0666);
  cpu_set_t unpinned;
  bool exclusive = false;
  std::chrono::steady_clock::time_point exclusive_since;
  void lock(int mode) {
    if (::flock(fd, LOCK_UN) != 0) throw std::system_error(errno, std::generic_category(), "flock");
    while (mode != LOCK_UN && ::flock(fd, mode) != 0)
      if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "flock");
  }
  void pin(const cpu_set_t &mask) {
    if (::sched_setaffinity(0, sizeof mask, &mask) != 0)
      throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
  }

public:
  static constexpr int timing_cpu = 2;
  Machine() {
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "open quiet lock");
    if (::sched_getaffinity(0, sizeof unpinned, &unpinned) != 0)
      throw std::system_error(errno, std::generic_category(), "sched_getaffinity");
  }
  void compiling() {
    pin(unpinned);
    if (exclusive && std::chrono::steady_clock::now() - exclusive_since < max_exclusive)
      return;
    lock(LOCK_SH);
    exclusive = false;
  }
  void timing() {
    if (!exclusive) {
      lock(LOCK_EX);
      exclusive = true;
      exclusive_since = std::chrono::steady_clock::now();
    }
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(timing_cpu, &one);
    pin(one);
  }
  void done() { pin(unpinned); }
};

enum class Kind { Sum, Mean, SumMul };
const char *op_names[] = {"sum", "mean", "sum_mul"};
struct Case { Kind op; int r, t; };

std::vector<Case> cases(const std::string &set) {
  constexpr int small = 1 << 18, large = 1 << 22;
  std::vector<Case> c;
  if (set == "all") {
    for (int t : {32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096})
      for (int size : {small, large}) c.push_back({Kind::Sum, size / t, t});
    for (int t : {64, 1024}) c.push_back({Kind::Mean, large / t, t});
    c.push_back({Kind::SumMul, large / 1024, 1024});
  }
  if (set == "smoke")
    c = {{Kind::Sum, small / 32, 32}, {Kind::Sum, small / 48, 48}, {Kind::Mean, small / 64, 64},
         {Kind::SumMul, small / 1024, 1024}};
  return c;
}

const int partials[] = {0, 4, 8, 16, 32, 64};

// Throws std::invalid_argument when the partial count is not legal for the
// shape.
GeneratedKernel forced(GeneratedKernel g, int p) {
  int changed = 0;
  for (auto &s : g.plan.stages)
    if (s.compute && s.compute->op == Op::REDUCE) {
      s.schedule = {};
      if (p) s.schedule = group_sum(s, p);
      ++changed;
    }
  if (changed != 1) throw std::runtime_error("expected exactly one reduction stage");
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
  Machine machine;
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "backend,op,r,t,reps";
  for (int p : partials) csv << ',' << (p ? "p" + std::to_string(p) : std::string("scalar")) << "_ms";
  csv << ",default_plan,other_cpus\n";
  for (const auto &c : cases(set))
    for (auto backend : {genType::C, genType::LLVM}) {
      const auto row_start = Clock::now();
      const char *label = backend == genType::C ? "c" : "llvm";
      const std::string row_name = std::string(label) + " " + op_names[int(c.op)] + " " + std::to_string(c.r) +
                                   "x" + std::to_string(c.t);
      machine.compiling();
      nn::manual_seed(42);
      const std::shared_ptr<Tensor> sets[2][2] = {
          {nn::uniform({c.r, c.t}, -1.0f, 1.0f), nn::uniform({c.r, c.t}, -1.0f, 1.0f)},
          {nn::uniform({c.r, c.t}, -1.0f, 1.0f), nn::uniform({c.r, c.t}, -1.0f, 1.0f)}};
      const auto &x = sets[0][0], &y = sets[0][1];
      const auto graph = c.op == Kind::Sum ? sum(x, {1}) : c.op == Kind::Mean ? mean(x, {1}) : sum(x * y, {1});
      GenerateOptions options{backend};
      options.schedule = ScheduleMode::Default;
      GeneratedKernel g = generate(graph, options);
      std::string plan;
      for (const auto &st : g.plan.stages)
        if (st.compute && st.compute->op == Op::REDUCE) plan = schedule_text(st.schedule);
      // which[i] is the index in partials of the count kernels[i] uses.
      std::vector<JitKernel> kernels;
      std::vector<size_t> which;
      for (size_t v = 0; v < std::size(partials); ++v) {
        try {
          kernels.push_back(JitKernel::compile(forced(g, partials[v])));
          which.push_back(v);
        } catch (const std::invalid_argument &) {
          if (v == 0) throw;
        }
      }
      auto bind = [&](JitKernel &kernel, int set) {
        for (const auto &binding : g.bindings) {
          if (binding.role != BufferRole::Input) continue;
          const int operand = binding.input == x ? 0 : binding.input == y ? 1 : -1;
          if (operand < 0) throw std::runtime_error("unexpected input binding");
          kernel.bind_input(binding.argument_index, sets[set][operand]);
        }
      };
      // bound[set][i]: 2 n u sum|terms| of output i, the most two orders of
      // its sum may differ.
      const size_t count = size_t(c.r);
      std::vector<double> bound[2];
      for (int set : {0, 1}) {
        const auto xs = sets[set][0]->values(), ys = sets[set][1]->values();
        bound[set].resize(count);
        for (size_t i = 0; i < count; ++i) {
          double magnitude = 0;
          for (size_t j = i * c.t; j < (i + 1) * size_t(c.t); ++j)
            magnitude += std::abs(c.op == Kind::SumMul ? double(xs[j]) * ys[j] : double(xs[j]));
          bound[set][i] = 2.0 * c.t * std::ldexp(1.0, -24) * magnitude / (c.op == Kind::Mean ? c.t : 1);
        }
      }
      std::vector<float> output(count);
      auto run = [&](size_t v, int set, size_t reps) {
        bind(kernels[v], set);
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
        const auto start = Clock::now();
        for (size_t r = 0; r < reps; ++r) kernels[v].run_into(output);
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count() / double(reps);
      };
      auto fail = [&](size_t v, const std::string &what) {
        return std::runtime_error("MISMATCH " + std::string(v ? "p" + std::to_string(partials[which[v]]) : "scalar") +
                                  " " + row_name + ": " + what);
      };
      // expected[set][v]: what kernels[v] wrote on its first call, which
      // every later call must repeat bit for bit.
      std::vector<std::vector<float>> expected[2];
      expected[0].resize(kernels.size());
      expected[1].resize(kernels.size());
      double single = std::numeric_limits<double>::infinity();
      for (size_t v = 0; v < kernels.size(); ++v)
        for (int set : {0, 1}) {
          single = std::min(single, run(v, set, 1));
          for (size_t i = 0; i < count; ++i) {
            const double reference = v ? expected[set][0][i] : output[i];
            if (!(std::abs(double(output[i]) - reference) <= bound[set][i]))
              throw fail(v, "output " + std::to_string(i) + " is " + std::to_string(output[i]) + ", scalar " +
                                std::to_string(reference) + ", bound " + std::to_string(bound[set][i]));
          }
          expected[set][v] = output;
        }
      if (expected[0][0] == expected[1][0]) throw std::runtime_error("both input sets give the same result");
      auto batch = [&](size_t v, int set, size_t reps) {
        const double ms = run(v, set, reps);
        if (std::memcmp(output.data(), expected[set][v].data(), count * sizeof(float)) != 0)
          throw fail(v, "does not repeat its bits");
        return ms;
      };
      machine.timing();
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
      const double other_cpus = wall > 0 ? std::max(0.0, ((machine_cpu_seconds() - machine0) -
                                                         (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall)
                                         : 0.0;
      machine.done();
      double t[std::size(partials)];
      std::fill(std::begin(t), std::end(t), std::numeric_limits<double>::quiet_NaN());
      for (size_t i = 0; i < kernels.size(); ++i) t[which[i]] = median(times[i]);
      csv << label << ',' << op_names[int(c.op)] << ',' << c.r << ',' << c.t << ',' << reps << std::fixed
          << std::setprecision(5);
      for (double ms : t) csv << ',' << ms;
      // A schedule's text holds commas.
      csv << ",\"" << plan << "\"," << std::setprecision(2) << other_cpus << '\n';
      csv.flush();
      if (!out_path.empty()) {
        std::cout << row_name << std::setprecision(4);
        for (size_t v = 0; v < std::size(partials); ++v) std::cout << ' ' << partials[v] << ' ' << t[v];
        std::cout << " row_s " << std::chrono::duration<double>(Clock::now() - row_start).count()
                  << " timed_s " << wall << std::endl;
      }
    }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "split_sums: " << e.what() << '\n';
  return 1;
}
