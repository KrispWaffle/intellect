// Default C kernels that take a maximum or minimum, compiled as main wrote
// them (the base: the renderer's source without the GCC 13 attribute of #148)
// and as one variant, by each compiler named. --variant renderer is the
// renderer's source. nan-first spells each maximum and minimum
// `(a != a || a > b) ? a : b` instead of `(a > b || a != a) ? a : b`. Any
// other value is an optimize attribute, such as no-thread-jumps, put before
// each stage of the base that takes a maximum or minimum.
//   intellect gcc13_vrp.cpp --variant renderer --compilers /usr/bin/gcc --out gcc13.csv
// --compilers: comma-separated paths. --control 1 compiles the base on both
// sides, the harness's own noise. --only NAME keeps cases whose name contains
// NAME. --dump DIR writes each kernel's two sources.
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
#include <regex>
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

std::vector<Case> cases() {
  std::vector<Case> r;
  auto add = [&](std::string name, std::vector<std::vector<int>> shapes, auto build) {
    r.push_back({std::move(name), std::move(shapes), build});
  };
  for (int n : {1 << 10, 1 << 16, 1 << 20}) {
    const auto size = std::to_string(n);
    add("relu_" + size, {{n}}, [](const auto &t) { return relu(t[0]); });
    add("maximum_" + size, {{n}, {n}}, [](const auto &t) { return maximum(t[0], t[1]); });
    add("minimum_" + size, {{n}, {n}}, [](const auto &t) { return minimum(t[0], t[1]); });
    add("clamp_" + size, {{n}}, [](const auto &t) { return clamp(t[0], -0.5f, 0.5f); });
    add("relu_bias_" + size, {{n}, {n}}, [](const auto &t) { return relu(t[0] + t[1]); });
  }
  for (auto [rows, cols] : std::vector<std::pair<int, int>>{{1024, 1024}, {64, 4096}, {4096, 64}, {16, 16}}) {
    const auto size = std::to_string(rows) + "x" + std::to_string(cols);
    add("max_rows_" + size, {{rows, cols}}, [](const auto &t) { return (max)(t[0], {1}); });
    add("min_rows_" + size, {{rows, cols}}, [](const auto &t) { return (min)(t[0], {1}); });
    add("max_cols_" + size, {{rows, cols}}, [](const auto &t) { return (max)(t[0], {0}); });
    add("softmax_" + size, {{rows, cols}}, [](const auto &t) { return nn::softmax(t[0], 1); });
    add("log_softmax_" + size, {{rows, cols}}, [](const auto &t) { return nn::log_softmax(t[0], 1); });
    add("argmax_" + size, {{rows, cols}}, [](const auto &t) { return argmax(t[0], 1); });
  }
  for (auto [m, k, n] : std::vector<std::tuple<int, int, int>>{{16, 16, 16}, {32, 32, 32}, {256, 256, 256}, {64, 784, 256}, {128, 64, 512}})
    add("matmul_relu_" + std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n),
        {{m, k}, {k, n}, {n}}, [](const auto &t) { return relu(matmul(t[0], t[1]) + t[2]); });
  for (auto [n, c, hw, out] : std::vector<std::tuple<int, int, int, int>>{{8, 32, 32, 32}, {1, 64, 56, 64}})
    add("conv_relu_n" + std::to_string(n) + "_c" + std::to_string(c) + "_hw" + std::to_string(hw),
        {{n, c, hw, hw}, {out, c, 3, 3}}, [](const auto &t) { return relu(nn::conv2d(t[0], t[1], nullptr, 1, 1)); });
  return r;
}

const std::regex extremum(R"(\((tmp\d+) ([<>]) ([^)|]+) \|\| \1 != \1\) \?)");

std::string replace_all(std::string s, const std::string &from, const std::string &to) {
  for (size_t at = 0; (at = s.find(from, at)) != std::string::npos; at += to.size()) s.replace(at, from.size(), to);
  return s;
}

// The source main emitted: the renderer's without the GCC 13 attribute.
std::string main_source(const std::string &source) {
  const std::string gcc = "defined(__GNUC__) && !defined(__clang__) && __GNUC__";
  const std::string no_vectorize = "__attribute__((optimize(\"no-tree-loop-vectorize\")))\n";
  const std::string both = "#if " + gcc + " == 13\n__attribute__((optimize(\"no-tree-loop-vectorize\", \"no-tree-vrp\")))\n"
                           "#elif " + gcc + " < 15\n" + no_vectorize + "#endif\n";
  const std::string vrp = "#if " + gcc + " == 13\n__attribute__((optimize(\"no-tree-vrp\")))\n#endif\n";
  return replace_all(replace_all(source, both, "#if " + gcc + " < 15\n" + no_vectorize + "#endif\n"), vrp, "");
}

std::string variant_source(const std::string &renderer, const std::string &source, const std::string &variant) {
  if (variant == "renderer") return renderer;
  if (variant == "nan-first") return std::regex_replace(source, extremum, "($1 != $1 || $1 $2 $3) ?");
  std::string out;
  std::istringstream lines(source);
  std::vector<std::string> function;
  auto flush = [&] {
    std::string body;
    for (const auto &line : function) body += line + '\n';
    if (!function.empty() && std::regex_search(body, extremum))
      out += "__attribute__((optimize(\"" + variant + "\")))\n";
    out += body;
    function.clear();
  };
  for (std::string line; std::getline(lines, line);) {
    if (line.rfind("void ", 0) == 0 && line.find("_stage_") != std::string::npos) flush();
    if (function.empty() && !(line.rfind("void ", 0) == 0 && line.find("_stage_") != std::string::npos)) {
      out += line + '\n';
      continue;
    }
    function.push_back(line);
    if (line == "}") flush();
  }
  flush();
  return out;
}
} // namespace

int main(int argc, char **argv) try {
  std::string out_path, dump, compilers_arg = "gcc", only, variant;
  bool control = false;
  int samples = 7;
  double target_ms = 2.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--variant") variant = argv[i + 1];
    else if (o == "--compilers") compilers_arg = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else if (o == "--dump") dump = argv[i + 1];
    else if (o == "--only") only = argv[i + 1];
    else if (o == "--control") control = std::string(argv[i + 1]) == "1";
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else throw std::invalid_argument("unknown option " + o);
  }
  if (variant.empty()) throw std::invalid_argument("--variant is required");
  std::vector<std::string> compilers;
  for (std::stringstream ss(compilers_arg); std::getline(ss, compilers.emplace_back(), ',');) {}
  while (!compilers.empty() && compilers.back().empty()) compilers.pop_back();
  set_cpu_threads(1);
  Machine machine;
  std::ofstream file(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "case,plan,extrema,stages,compiler,base_ms,variant_ms,variant_over_base,other_cpus\n";
  size_t total = 0, changed = 0;
  for (const auto &c : cases()) {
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
    const std::string base_source = main_source(g.source),
                      changed_source = variant_source(g.source, base_source, variant);
    if (base_source == changed_source) {
      std::cerr << "note: " << c.name << " takes no maximum or minimum in C\n";
      continue;
    }
    ++changed;
    size_t extrema = 0;
    for (std::sregex_iterator it(base_source.begin(), base_source.end(), extremum), end; it != end; ++it) ++extrema;
    std::string plan;
    for (const auto &st : g.plan.stages)
      if (st.compute) plan += (plan.empty() ? "" : " | ") + op_to_str(st.compute->op) + ":" + schedule_text(st.schedule);
    if (!dump.empty()) {
      std::ofstream(dump + "/" + c.name + ".base.c") << base_source;
      std::ofstream(dump + "/" + c.name + ".variant.c") << changed_source;
    }
    size_t count = 0;
    for (const auto &b : g.bindings) if (b.role == BufferRole::Output) count = b.numel;
    for (const auto &compiler : compilers) {
      machine.compiling();
      JitOptions jo;
      jo.compiler = compiler;
      jo.compile_timeout = std::chrono::seconds(20);
      GeneratedKernel gbase = g, gvariant = g;
      gbase.source = base_source;
      gvariant.source = control ? base_source : changed_source;
      JitKernel kernels[2] = {JitKernel::compile(gbase, jo), JitKernel::compile(gvariant, jo)};
      auto bind = [&](JitKernel &k, int s) {
        for (const auto &b : g.bindings) {
          if (b.role != BufferRole::Input) continue;
          size_t i = 0;
          while (i < sets[0].size() && b.input != sets[0][i]) ++i;
          if (i == sets[0].size()) continue;
          k.bind_input(b.argument_index, sets[s][i]);
        }
      };
      std::vector<float> ref[2] = {std::vector<float>(count), std::vector<float>(count)}, output(count);
      for (int s : {0, 1}) { bind(kernels[0], s); kernels[0].run_into(ref[s]); }
      if (std::memcmp(ref[0].data(), ref[1].data(), count * sizeof(float)) == 0)
        throw std::runtime_error("both input sets give the same result: " + c.name);
      auto batch = [&](int v, int s, size_t reps) {
        bind(kernels[v], s);
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
        const auto start = Clock::now();
        for (size_t r = 0; r < reps; ++r) kernels[v].run_into(output);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (std::memcmp(output.data(), ref[s].data(), count * sizeof(float)) != 0)
          throw std::runtime_error("MISMATCH " + c.name + " " + compiler + (v ? " variant" : " base"));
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
      const double base_ms = median(times[0]), variant_ms = median(times[1]);
      csv << c.name << ",\"" << plan << "\"," << extrema << ',' << g.cpu_stages.size() << ','
          << compiler_label(compiler) << std::fixed << std::setprecision(6) << ','
          << base_ms << ',' << variant_ms << ',' << std::setprecision(3) << variant_ms / base_ms << ',' << std::setprecision(2) << other << '\n';
      csv.flush();
    }
  }
  std::cerr << "cases " << total << ", with a maximum or minimum " << changed << "\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "gcc13_vrp: " << e.what() << '\n';
  return 1;
}
