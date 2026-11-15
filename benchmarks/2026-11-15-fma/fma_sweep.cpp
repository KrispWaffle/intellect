// FMA against today's strict kernels on the same Default plans (#99).
//
// CPU: one generated source per case and backend, compiled three ways through
// compiler wrappers that append flags after the JIT's own, so the last
// -ffp-contract wins. today is the JIT's flags; native adds -march=native;
// fma adds -march=native -ffp-contract=fast. x86-64's base ISA has no FMA
// instruction, so contraction alone changes nothing, and fma over native is
// FMA's own share. GCC's znver4 tuning declines to fuse accumulator chains up
// to 256 bits wide (--param=avoid-fma-max-bits=256), so the C fma variant sets
// that parameter to 0. clang ignores -ffp-contract for LLVM IR input, so the
// LLVM fma variant also marks every fmul and fadd `contract`. CUDA: today's source,
// and the same source with every __fadd_rn of a __fmul_rn product written as
// __fmaf_rn.
//
// Times are medians of `samples` checked batches, the variant order rotating
// each sample: wall time of `reps` run_into calls on the CPU, one GPU-event pair
// around run_batched_into on CUDA. Every batch alternates two input sets into a
// NaN-poisoned output and is compared bit for bit with that variant's first
// output for the set, which must be finite, so a kernel that writes nothing
// fails. native must equal today bit for bit; a case marked
// `fusable` must change some bits under fma, or FMA never ran, except on the
// backends it lists as `unfused`, where it must change none. Errors are
// against a float64 host reference, for the cases that have one.
//   intellect fma_sweep.cpp --device cpu --threads 16 --out cpu-pass1.csv
//   intellect fma_sweep.cpp --device cuda --out cuda-pass1.csv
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
#include <map>
#include <regex>
#include <span>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using TensorPtr = std::shared_ptr<Tensor>;
using Inputs = std::vector<std::vector<float>>;

// out[b][m][n] = sum_k left[b][m][k] * right[b][k][n], or right[b][n][k] when
// `transposed`, in float64.
std::vector<double> matmul64(const Inputs &x, int b, int m, int k, int n, bool transposed) {
  std::vector<double> out(size_t(b) * m * n, 0.0);
  for (int p = 0; p < b; ++p)
    for (int i = 0; i < m; ++i)
      for (int q = 0; q < k; ++q) {
        const double a = x[0][(size_t(p) * m + i) * k + q];
        double *row = &out[(size_t(p) * m + i) * n];
        for (int j = 0; j < n; ++j)
          row[j] += a * (transposed ? x[1][(size_t(p) * n + j) * k + q] : x[1][(size_t(p) * k + q) * n + j]);
      }
  return out;
}

struct Case {
  std::string name;
  std::vector<std::vector<int>> inputs;
  std::function<TensorPtr(const std::vector<TensorPtr> &)> build;
  bool fusable;
  bool cpu, cuda;
  std::function<std::vector<double>(const Inputs &)> reference;
  // Backends whose compiler leaves this fusable case unfused at -O2.
  std::vector<genType> unfused = {};
};

std::vector<Case> cases() {
  auto plain = [](const std::vector<TensorPtr> &x) { return matmul(x[0], x[1]); };
  auto square = [&](int s, bool cpu) {
    return Case{"matmul " + std::to_string(s) + "^3", {{s, s}, {s, s}}, plain, true, cpu, true,
                [s](const Inputs &x) { return matmul64(x, 1, s, s, s, false); }};
  };
  return {
      square(256, true),
      square(512, true),
      square(1024, true),
      square(2048, false),
      {"attention QK^T 12x512x64x512", {{12, 512, 64}, {12, 512, 64}},
       [](const std::vector<TensorPtr> &x) { return matmul(x[0], permute(x[1], {0, 2, 1})); }, true, true, true,
       [](const Inputs &x) { return matmul64(x, 12, 512, 64, 512, true); }},
      {"attention PV 12x512x512x64", {{12, 512, 512}, {12, 512, 64}}, plain, true, true, true,
       [](const Inputs &x) { return matmul64(x, 12, 512, 512, 64, false); }},
      {"attention softmax(QK^T/8)V 12x512x64", {{12, 512, 64}, {12, 512, 64}, {12, 512, 64}},
       [](const std::vector<TensorPtr> &x) {
         return matmul(nn::softmax(matmul(x[0], permute(x[1], {0, 2, 1})) * std::make_shared<Tensor>(0.125f)), x[2]);
       },
       true, true, true, nullptr},
      {"relu(x @ w + b) 512x1024x1024", {{512, 1024}, {1024, 1024}, {1024}},
       [](const std::vector<TensorPtr> &x) { return relu(matmul(x[0], x[1]) + x[2]); }, true, true, true, nullptr},
      {"row dot sum(x * y, 1) 4096x4096", {{4096, 4096}, {4096, 4096}},
       [](const std::vector<TensorPtr> &x) { return sum(x[0] * x[1], {1}); }, true, true, true, nullptr,
       {genType::C}},
      {"row sum sum(x, 1) 4096x4096", {{4096, 4096}},
       [](const std::vector<TensorPtr> &x) { return sum(x[0], {1}); }, false, true, true, nullptr},
      {"x * y + z 16M", {{4096, 4096}, {4096, 4096}, {4096, 4096}},
       [](const std::vector<TensorPtr> &x) { return x[0] * x[1] + x[2]; }, true, true, true, nullptr},
  };
}

// Writes every __fadd_rn whose operand is a __fmul_rn product as __fmaf_rn;
// returns how many it rewrote.
size_t fuse(std::string &source) {
  static const std::regex product(R"(float (v\d+) = __fmul_rn\(([^(),]+), ([^(),]+)\);)");
  static const std::regex add(R"(__fadd_rn\(([^(),]+), ([^(),]+)\))");
  std::map<std::string, std::pair<std::string, std::string>> products;
  for (std::sregex_iterator it(source.begin(), source.end(), product), end; it != end; ++it)
    products[(*it)[1]] = {(*it)[2], (*it)[3]};
  std::string out;
  size_t fused = 0;
  auto last = source.cbegin();
  for (std::sregex_iterator it(source.begin(), source.end(), add), end; it != end; ++it) {
    const std::smatch &m = *it;
    out.append(last, m[0].first);
    last = m[0].second;
    auto p = products.find(m[2]);
    std::string other = m[1];
    if (p == products.end()) {
      p = products.find(m[1]);
      other = m[2];
    }
    if (p == products.end()) {
      out += m.str();
      continue;
    }
    out += "__fmaf_rn(" + p->second.first + ", " + p->second.second + ", " + other + ")";
    ++fused;
  }
  out.append(last, source.cend());
  source = std::move(out);
  return fused;
}

// CPU seconds every process has used since boot, from /proc/stat.
double machine_cpu_seconds() {
  std::ifstream stat("/proc/stat");
  std::string cpu;
  double busy = 0, field = 0;
  if (!(stat >> cpu)) return 0;
  for (int i = 0; i < 8 && stat >> field; ++i)
    if (i != 3 && i != 4) busy += field;
  return busy / 100.0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// A compiled variant: bind(set) binds input set `set`; time(output, reps) runs
// reps calls into output and returns milliseconds per call.
struct Runner {
  std::string name;
  std::function<void(int)> bind;
  std::function<double(std::span<float>, size_t)> time;
};

fs::path wrapper(const fs::path &dir, const std::string &name, const std::string &compiler,
                 const std::string &flags) {
  const fs::path file = dir / name;
  std::ofstream(file) << "#!/bin/sh\nexec " << compiler << " \"$@\" " << flags << "\n";
  fs::permissions(file, fs::perms::owner_all);
  return file;
}
} // namespace

int main(int argc, char **argv) try {
  std::string device = "cpu", out_path, only;
  int samples = 7, threads = 0;
  double target_ms = 20.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--device") device = argv[i + 1];
    else if (o == "--threads") threads = std::stoi(argv[i + 1]);
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else if (o == "--case") only = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  const bool cuda = device == "cuda";
  if (!cuda && device != "cpu") throw std::invalid_argument("--device is cpu or cuda");
  if (cuda && !CudaJitKernel::availability(0).available) {
    std::cerr << "no CUDA\n";
    return 77;
  }
  if (threads) set_cpu_threads(unsigned(threads));
  const fs::path tools = fs::temp_directory_path() / ("fma-sweep-" + std::to_string(::getpid()));
  fs::create_directories(tools);
  struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); } } cleanup{tools};

  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "backend,case,threads,reps,today_ms,native_ms,fma_ms,fma_over_today,fma_over_native,native_over_today,"
         "fused_adds,changed,outputs,max_abs_diff,today_max_err,fma_max_err,today_mean_err,fma_mean_err,plan,other_cpus\n";

  const std::vector<genType> backends = cuda ? std::vector<genType>{genType::CUDA}
                                             : std::vector<genType>{genType::C, genType::LLVM};
  for (const Case &c : cases()) {
    if ((cuda ? !c.cuda : !c.cpu) || (!only.empty() && c.name.find(only) == std::string::npos)) continue;
    nn::manual_seed(42);
    std::vector<TensorPtr> sets[2];
    Inputs host[2];
    for (int s : {0, 1})
      for (const auto &shape : c.inputs) {
        sets[s].push_back(nn::uniform(shape, -1.0f, 1.0f));
        { auto v = std::as_const(*sets[s].back()).values(); host[s].emplace_back(v.begin(), v.end()); }
      }
    for (genType backend : backends) {
      const GeneratedKernel g = generate(c.build(sets[0]), GenerateOptions{backend});
      std::string plan;
      for (const auto &stage : g.plan.stages)
        if (stage.compute)
          plan += (plan.empty() ? "" : "; ") + std::string(stage.compute->op == Op::MATMUL ? "matmul " : "") +
                  schedule_text(stage.schedule);
      size_t fused = 0;
      std::vector<Runner> runners;
      std::vector<JitKernel> cpu_kernels;
      std::vector<CudaJitKernel> cuda_kernels;
      auto binder = [&](auto &kernel) {
        return [&kernel, &g, &sets](int set) {
          for (const auto &binding : g.bindings) {
            if (binding.role != BufferRole::Input) continue;
            const auto at = std::find(sets[0].begin(), sets[0].end(), binding.input);
            if (at == sets[0].end()) throw std::runtime_error("unexpected input binding");
            kernel.bind_input(binding.argument_index, sets[set][size_t(at - sets[0].begin())]);
          }
        };
      };
      if (cuda) {
        GeneratedKernel fma = g;
        fused = fuse(fma.source);
        if (c.fusable && !fused) throw std::runtime_error(c.name + ": no __fadd_rn of a product to fuse");
        cuda_kernels.reserve(2);
        cuda_kernels.push_back(CudaJitKernel::compile(g));
        cuda_kernels.push_back(CudaJitKernel::compile(fma));
        for (size_t v = 0; v < 2; ++v) {
          CudaJitKernel &k = cuda_kernels[v];
          runners.push_back({v ? "fma" : "today", binder(k), [&k](std::span<float> out, size_t reps) {
                               k.run_batched_into(out, reps);
                               return k.timings().execution_ms / double(reps);
                             }});
        }
      } else {
        const std::string compiler = backend == genType::C ? "gcc" : "clang";
        const std::string force = backend == genType::C ? " --param=avoid-fma-max-bits=0" : "";
        const std::pair<const char *, std::string> flags[] = {
            {"today", ""}, {"native", "-march=native"}, {"fma", "-march=native -ffp-contract=fast" + force}};
        cpu_kernels.reserve(3);
        for (const auto &[name, extra] : flags) {
          JitOptions options;
          options.compiler = wrapper(tools, compiler + "-" + name, compiler, extra);
          options.compile_cache_directory.clear();
          options.work_root = tools;
          GeneratedKernel source = g;
          if (backend == genType::LLVM && std::string(name) == "fma") {
            static const std::regex op(R"(= (fmul|fadd) )");
            source.source = std::regex_replace(g.source, op, "= $1 contract ");
            static const std::regex add(R"(= fadd )");
            fused = size_t(std::distance(std::sregex_iterator(g.source.begin(), g.source.end(), add),
                                         std::sregex_iterator()));
          }
          cpu_kernels.push_back(JitKernel::compile(std::move(source), options));
          JitKernel &k = cpu_kernels.back();
          runners.push_back({name, binder(k), [&k](std::span<float> out, size_t reps) {
                               const auto start = Clock::now();
                               for (size_t r = 0; r < reps; ++r) k.run_into(out);
                               return std::chrono::duration<double, std::milli>(Clock::now() - start).count() /
                                      double(reps);
                             }});
        }
      }

      const size_t count = g.bindings.back().numel;
      std::vector<std::vector<float>> expected[2];
      std::vector<float> output(count);
      for (int set : {0, 1})
        for (Runner &r : runners) {
          r.bind(set);
          std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
          r.time(output, 1);
          if (!std::all_of(output.begin(), output.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error(c.name + ": " + r.name + " left an output unwritten or nonfinite");
          expected[set].push_back(output);
        }
      const std::vector<float> &today = expected[0].front(), &fma = expected[0].back();
      for (size_t v = 0; v < runners.size(); ++v)
        if (expected[0][v] == expected[1][v]) throw std::runtime_error(c.name + ": both input sets give one result");
      if (!cuda)
        for (int set : {0, 1})
          if (std::memcmp(expected[set][0].data(), expected[set][1].data(), count * sizeof(float)) != 0)
            throw std::runtime_error(c.name + ": native differs from today");
      size_t changed = 0;
      double max_diff = 0;
      for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&today[i], &fma[i], sizeof(float)) != 0) ++changed;
        max_diff = std::max(max_diff, double(std::fabs(today[i] - fma[i])));
      }
      const bool fuses = c.fusable && std::find(c.unfused.begin(), c.unfused.end(), backend) == c.unfused.end();
      if (fuses && !changed) throw std::runtime_error(c.name + ": fma changed no output, so it never ran");
      if (!fuses && changed) throw std::runtime_error(c.name + ": fma changed outputs of a case it should not fuse");
      double err[2][2] = {{NAN, NAN}, {NAN, NAN}};
      if (c.reference) {
        const std::vector<double> exact = c.reference(host[0]);
        for (int side : {0, 1}) {
          const std::vector<float> &got = side ? fma : today;
          double worst = 0, total = 0;
          for (size_t i = 0; i < count; ++i) {
            const double e = std::fabs(double(got[i]) - exact[i]);
            worst = std::max(worst, e);
            total += e;
          }
          err[side][0] = worst;
          err[side][1] = total / double(count);
        }
      }

      auto batch = [&](size_t v, int set, size_t reps) {
        runners[v].bind(set);
        std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
        const double ms = runners[v].time(output, reps);
        if (std::memcmp(output.data(), expected[set][v].data(), count * sizeof(float)) != 0)
          throw std::runtime_error("MISMATCH " + runners[v].name + " " + c.name);
        return ms;
      };
      double single = std::numeric_limits<double>::infinity();
      for (size_t v = 0; v < runners.size(); ++v) single = std::min(single, batch(v, 0, 1));
      const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 2000);
      const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
      const auto wall0 = Clock::now();
      std::vector<std::vector<double>> times(runners.size());
      for (int i = -1; i < samples; ++i)
        for (size_t p = 0; p < runners.size(); ++p) {
          const size_t v = (size_t(i + 1) + p) % runners.size();
          const double t = batch(v, (i + 2) % 2, reps);
          if (i >= 0) times[v].push_back(t);
        }
      const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
      const double other_cpus =
          std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall);

      const double t_today = median(times.front()), t_fma = median(times.back());
      const double t_native = cuda ? NAN : median(times[1]);
      const char *label = backend == genType::C ? "c" : backend == genType::LLVM ? "llvm" : "cuda";
      csv << label << ",\"" << c.name << "\"," << (cuda ? 0 : cpu_threads()) << ',' << reps << std::setprecision(6)
          << ',' << t_today << ',' << t_native << ',' << t_fma << std::setprecision(4) << ',' << t_fma / t_today
          << ',' << t_fma / t_native << ',' << t_native / t_today << ',' << fused << ',' << changed << ','
          << count << std::setprecision(3) << ',' << max_diff << ',' << err[0][0] << ',' << err[1][0] << ','
          << err[0][1] << ',' << err[1][1] << ",\"" << plan << "\"," << std::setprecision(2) << other_cpus
          << std::endl;
      if (!out_path.empty())
        std::cout << label << ' ' << c.name << " today " << t_today << " native " << t_native << " fma " << t_fma
                  << std::endl;
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "fma_sweep: " << e.what() << '\n';
  return 1;
}
