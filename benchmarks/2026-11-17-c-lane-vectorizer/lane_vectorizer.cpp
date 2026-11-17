// Every Default C kernel of a corpus whose source carries the guarded
// attribute that turns off GCC's loop vectorizer (#108), compiled with and
// without those three lines by each compiler named. Both builds' outputs must
// match bit for bit on two input sets, written into an output poisoned with
// NaN before each checked batch, so a build that writes nothing fails. Times
// are medians of batches, the order rotating and the input set switching
// before every batch, so each batch starts on inputs the last one did not use.
// Compiles run under /tmp/intellect-quiet.lock shared; timing runs under it
// exclusive, pinned to CPU 2, a performance core of the i7-12700.
//   intellect lane_vectorizer.cpp --set matmul --compilers /usr/bin/gcc --out gcc13-matmul.csv
// --set matmul|sums|conv|smoke: the matmul set is the shapes of
// ../2026-11-14-cpu-matmul-lanes but 1024^3; sums holds row sums, means and
// product sums; conv holds nn::conv2d and sum(x * v, {0}).
// --compilers: comma-separated paths; none only lists and dumps.
// --dump DIR writes each kernel's two sources for asm_diff.sh.
// --control 1 compiles the source without the attribute on both sides, the
// harness's own noise. --only NAME keeps cases whose name contains NAME.
#include "intellect.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/file.h>
#include <system_error>
#include <tuple>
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
double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}
std::string compiler_label(const std::string &compiler) {
  std::string out;
  if (FILE *p = ::popen(("'" + compiler + "' -dumpfullversion 2>/dev/null").c_str(), "r")) {
    for (int c; (c = std::fgetc(p)) != EOF && c != '\n';) out += char(c);
    ::pclose(p);
  }
  const std::string name = std::filesystem::path(compiler).filename().string();
  return (name.find("clang") != std::string::npos ? "clang-" : "gcc-") + out;
}

double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Case {
  std::string name;
  std::vector<std::vector<int>> shapes;
  std::function<std::shared_ptr<Tensor>(const std::vector<std::shared_ptr<Tensor>> &)> build;
};

std::vector<Case> cases(const std::string &set) {
  std::vector<Case> r;
  auto mm = [&](int b, int m, int k, int n, const std::string &fam) {
    std::vector<int> as = fam == "lhs2d" || fam == "2d" ? std::vector<int>{m, k} : std::vector<int>{b, m, k};
    std::vector<int> ws = fam == "rhs2d" || fam == "2d" ? std::vector<int>{k, n} : std::vector<int>{b, k, n};
    std::ostringstream name;
    name << "matmul_" << fam << "_b" << b << "_" << m << "x" << k << "x" << n;
    r.push_back({name.str(), {as, ws}, [](const auto &t) { return matmul(t[0], t[1]); }});
  };
  if (set == "matmul" || set == "smoke") {
    if (set == "smoke") { mm(1, 32, 32, 32, "2d"); mm(1, 64, 64, 64, "2d"); }
    else {
      for (int h : {4, 12})
        for (int d : {16, 32, 64, 128})
          for (int t : {16, 32, 64, 128, 256, 512}) { mm(h, t, d, t, "qk"); mm(h, t, t, d, "pv"); }
      for (int b : {1, 2, 8, 32})
        for (int s : {4, 8, 12, 16, 24, 32, 64, 128, 256}) mm(b, s, s, s, "square");
      for (int b : {1, 4, 16})
        for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
                 {1, 512, 512}, {512, 512, 1}, {2, 256, 256}, {256, 256, 2}, {256, 4, 256},
                 {7, 13, 11}, {9, 21, 13}, {8, 8, 16}, {16, 8, 8}, {8, 64, 8}, {31, 47, 29},
                 {127, 129, 65}, {63, 127, 95}, {300, 17, 300}, {64, 784, 256}, {32, 256, 512}})
          mm(b, m, k, n, "irregular");
      for (int b : {4, 16})
        for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{{8, 8, 16}, {16, 64, 16}, {64, 64, 64}, {128, 256, 128}}) {
          mm(b, m, k, n, "rhs2d"); mm(b, m, k, n, "lhs2d");
        }
      for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{
               {8, 8, 16}, {8, 64, 8}, {32, 256, 512}, {8, 64, 16}, {16, 16, 16}, {24, 24, 24},
               {32, 32, 32}, {64, 64, 64}, {128, 128, 128}, {256, 256, 256}, {512, 512, 512},
               {300, 17, 300}, {32, 128, 64}, {64, 256, 512}, {64, 784, 256},
               {9, 21, 13}, {127, 129, 65}, {63, 127, 95}, {256, 48, 256}, {512, 64, 512},
               {512, 512, 64}, {1, 512, 512}, {512, 512, 1}})
        mm(1, m, k, n, "2d");
    }
  }
  if (set == "sums" || set == "smoke") {
    for (int rows : {1, 16, 256})
      for (int t : {32, 64, 128, 256, 1024, 4096}) {
        r.push_back({"sum_r" + std::to_string(rows) + "_t" + std::to_string(t), {{rows, t}},
                     [](const auto &x) { return sum(x[0], {1}); }});
        r.push_back({"mean_r" + std::to_string(rows) + "_t" + std::to_string(t), {{rows, t}},
                     [](const auto &x) { return mean(x[0], {1}); }});
        r.push_back({"summul_r" + std::to_string(rows) + "_t" + std::to_string(t), {{rows, t}, {rows, t}},
                     [](const auto &x) { return sum(x[0] * x[1], {1}); }});
      }
    for (auto [b, m, k, n] : std::vector<std::tuple<int, int, int, int>>{
             {1, 8, 8, 8}, {1, 16, 16, 16}, {1, 32, 32, 32}, {2, 64, 64, 64}, {1, 64, 4, 64},
             {4, 32, 128, 32}, {1, 128, 64, 8}, {1, 8, 256, 8}}) {
      std::ostringstream name;
      name << "prodsum_b" << b << "_" << m << "x" << k << "x" << n;
      r.push_back({name.str(), {{b, m, k, 1}, {b, 1, k, n}},
                   [](const auto &t) { return sum(t[0] * t[1], {2}); }});
    }
    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{64, 8}, {64, 32}, {256, 64}, {1024, 16}})
      r.push_back({"colsum_" + std::to_string(rows) + "x" + std::to_string(cols), {{rows, cols}},
                   [](const auto &x) { return sum(x[0], {0}); }});
  }
  if (set == "conv") {
    for (auto [n, c, hw, out, pad] : std::vector<std::tuple<int, int, int, int, int>>{
             {8, 32, 32, 6, 1}, {1, 64, 56, 6, 1}, {8, 32, 32, 32, 1}, {1, 64, 56, 64, 1},
             {8, 32, 34, 32, 0}, {1, 64, 58, 64, 0}, {1, 3, 32, 16, 1}, {4, 16, 16, 16, 0}}) {
      std::ostringstream name;
      name << "conv_n" << n << "_c" << c << "_hw" << hw << "_o" << out << "_p" << pad;
      r.push_back({name.str(), {{n, c, hw, hw}, {out, c, 3, 3}},
                   [pad](const auto &t) { return nn::conv2d(t[0], t[1], nullptr, 1, pad); }});
    }
    for (auto [rows, cols] : std::vector<std::pair<int, int>>{{1024, 4096}, {256, 64}, {64, 8}})
      r.push_back({"xv_" + std::to_string(rows) + "x" + std::to_string(cols), {{rows, cols}, {rows, 1}},
                   [](const auto &t) { return sum(t[0] * t[1], {0}); }});
  }
  return r;
}

std::string strip_attribute(std::string s) {
  const std::string guard = "#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 15\n"
                            "__attribute__((optimize(\"no-tree-loop-vectorize\")))\n#endif\n";
  for (size_t at; (at = s.find(guard)) != std::string::npos;) s.erase(at, guard.size());
  return s;
}
} // namespace

int main(int argc, char **argv) try {
  std::string set = "smoke", out_path, dump, compilers_arg = "gcc", only;
  bool control = false;
  int samples = 7;
  double target_ms = 2.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--set") set = argv[i + 1];
    else if (o == "--compilers") compilers_arg = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else if (o == "--dump") dump = argv[i + 1];
    else if (o == "--only") only = argv[i + 1];
    else if (o == "--control") control = std::string(argv[i + 1]) == "1";
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else throw std::invalid_argument("unknown option " + o);
  }
  std::vector<std::string> compilers;
  for (std::stringstream ss(compilers_arg); std::getline(ss, compilers.emplace_back(), ',');) {}
  while (!compilers.empty() && compilers.back().empty()) compilers.pop_back();
  set_cpu_threads(1);
  Machine machine;
  std::ofstream file(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "case,plan,attributed_stages,stages,compiler,without_ms,with_ms,with_over_without,other_cpus\n";
  size_t total = 0, attributed = 0;
  for (const auto &c : cases(set)) {
    if (!only.empty() && c.name.find(only) == std::string::npos) continue;
    ++total;
    machine.compiling();
    nn::manual_seed(42);
    std::vector<std::shared_ptr<Tensor>> sets[2];
    for (int s : {0, 1})
      for (const auto &shape : c.shapes) sets[s].push_back(nn::uniform(shape, -1.0f, 1.0f));
    GenerateOptions options{genType::C};
    options.schedule = ScheduleMode::Default;
    GeneratedKernel g = generate(c.build(sets[0]), options);
    const std::string with_source = g.source, without_source = strip_attribute(g.source);
    if (with_source == without_source) continue;
    ++attributed;
    size_t marks = 0;
    for (size_t at = 0; (at = with_source.find("no-tree-loop-vectorize", at)) != std::string::npos; ++at) ++marks;
    std::string plan;
    for (const auto &st : g.plan.stages)
      if (st.compute) plan += (plan.empty() ? "" : " | ") + op_to_str(st.compute->op) + ":" + schedule_text(st.schedule);
    if (!dump.empty()) {
      std::ofstream(dump + "/" + c.name + ".with.c") << with_source;
      std::ofstream(dump + "/" + c.name + ".without.c") << without_source;
    }
    size_t count = 0;
    for (const auto &b : g.bindings) if (b.role == BufferRole::Output) count = b.numel;
    std::vector<float> reference;
    for (const auto &compiler : compilers) {
      machine.compiling();
      JitOptions jo;
      jo.compiler = compiler;
      GeneratedKernel gw = g, go = g;
      gw.source = control ? without_source : with_source;
      go.source = without_source;
      JitKernel kernels[2] = {JitKernel::compile(go, jo), JitKernel::compile(gw, jo)};
      auto bind = [&](JitKernel &k, int s) {
        for (const auto &b : g.bindings) {
          if (b.role != BufferRole::Input) continue;
          size_t i = 0;
          while (i < sets[0].size() && b.input != sets[0][i]) ++i;
          if (i == sets[0].size()) throw std::runtime_error("unexpected input binding");
          k.bind_input(b.argument_index, sets[s][i]);
        }
      };
      std::vector<float> ref[2] = {std::vector<float>(count), std::vector<float>(count)}, output(count);
      for (int s : {0, 1}) { bind(kernels[0], s); kernels[0].run_into(ref[s]); }
      if (std::memcmp(ref[0].data(), ref[1].data(), count * sizeof(float)) == 0)
        throw std::runtime_error("both input sets give the same result: " + c.name);
      if (reference.empty()) reference = ref[0];
      else if (std::memcmp(reference.data(), ref[0].data(), count * sizeof(float)) != 0)
        std::cerr << "note: " << c.name << " " << compiler << " differs from " << compilers[0] << "\n";
      auto batch = [&](int v, int s, size_t reps) {
        bind(kernels[v], s);
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
        const auto start = Clock::now();
        for (size_t r = 0; r < reps; ++r) kernels[v].run_into(output);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (std::memcmp(output.data(), ref[s].data(), count * sizeof(float)) != 0)
          throw std::runtime_error("MISMATCH " + c.name + " " + compiler + (v ? " with" : " without"));
        return ms / double(reps);
      };
      const double single = std::min(batch(0, 0, 1), batch(1, 0, 1));
      machine.timing();
      const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 20000);
      const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
      const auto wall0 = Clock::now();
      std::vector<double> times[2];
      int set_in_use = 0;
      for (int i = -1; i < samples; ++i)
        for (int p = 0; p < 2; ++p) {
          const int v = (i + 1 + p) % 2;
          set_in_use ^= 1;
          const double t = batch(v, set_in_use, reps);
          if (i >= 0) times[v].push_back(t);
        }
      const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
      const double other = std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall);
      machine.done();
      const double without = median(times[0]), with = median(times[1]);
      csv << c.name << ",\"" << plan << "\"," << marks << ',' << g.cpu_stages.size() << ','
          << compiler_label(compiler) << std::fixed << std::setprecision(6) << ','
          << without << ',' << with << ',' << std::setprecision(3) << with / without << ',' << std::setprecision(2) << other << '\n';
      csv.flush();
    }
  }
  std::cerr << "cases " << total << ", with the attribute " << attributed << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "corpus: " << e.what() << '\n';
  return 1;
}
