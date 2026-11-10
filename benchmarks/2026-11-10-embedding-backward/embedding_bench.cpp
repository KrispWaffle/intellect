// Embedding backward benchmark (#41): times the table gradient of
// sum(gather(table, ids) * scale) on C and LLVM, against a direct loop that
// zeroes the gradient and adds each id's row of scale. Every timed call is
// checked bit for bit against that loop. Checked calls alternate two input sets
// with different results, and the output is poisoned first, so a call that
// skips the scatter or writes nothing fails. Ids include repeats and ids that
// name no row (-1, 2.5, V). Compare two builds by running their CLIs in turn:
//   intellect embedding_bench.cpp [--set cpu|cuda] [--samples N] > run.csv
// CPU rows are whole run_into milliseconds; CUDA rows are GPU-event
// milliseconds per call of run_batched_into, both medians of N batched samples.
// The CUDA set adds the GPT-2 shape, 50257x768 with 1024 ids.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using T = std::shared_ptr<Tensor>;
struct Shape { int v, d, n; };

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

std::string plan_text(const GeneratedKernel &g) {
  std::string text;
  for (const auto &s : g.plan.stages)
    if (s.compute && (s.compute->op == Op::SCATTER || s.compute->op == Op::SCATTER_ADD))
      text += (text.empty() ? "" : ";") + schedule_name(s.schedule.kind);
  return text;
}

// The direct loop, also the reference: +0, then each valid id's row in
// ascending position order.
void direct(const std::vector<float> &ids, const std::vector<float> &scale, int v, int d,
            std::vector<float> &out) {
  std::fill(out.begin(), out.end(), 0.0f);
  for (size_t p = 0; p < ids.size(); p++) {
    const float id = ids[p];
    if (!(id >= 0.0f && id < float(v)) || float(int(id)) != id) continue;
    float *row = out.data() + size_t(int(id)) * d;
    const float *g = scale.data() + p * d;
    for (int j = 0; j < d; j++) row[j] = row[j] + g[j];
  }
}

// Times reps calls of run, checking the output of the last one.
template <class Run>
double timed(Run run, std::vector<float> &out, const std::vector<float> &ref, size_t reps) {
  std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
  const auto start = Clock::now();
  for (size_t r = 0; r < reps; ++r) run();
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  if (std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) != 0)
    throw std::runtime_error("output differs from the direct loop");
  return ms / double(reps);
}
} // namespace

int main(int argc, char **argv) try {
  int samples = 7;
  std::string set = "cpu";
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string o = argv[i];
    if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--set") set = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  if (set != "cpu" && set != "cuda") throw std::invalid_argument("--set is cpu or cuda");
  std::vector<Shape> shapes = {{2000, 64, 256}, {8000, 64, 256}, {8000, 64, 1024}};
  if (set == "cuda") shapes.push_back({50257, 768, 1024});
  std::cout << "variant,threads,v,d,n,plan,calls,ms\n";
  for (const auto &s : shapes) {
    std::mt19937 rng(41);
    std::uniform_int_distribution<int> row(0, s.v - 1);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> ids[2], scale[2], ref[2];
    for (int k : {0, 1}) {
      ids[k].resize(size_t(s.n));
      for (auto &id : ids[k]) id = float(row(rng));
      // Repeats and ids that name no row.
      ids[k][1] = ids[k][0];
      ids[k][2] = -1.0f;
      ids[k][3] = 2.5f;
      ids[k][4] = float(s.v);
      scale[k].resize(size_t(s.n) * s.d);
      for (auto &x : scale[k]) x = uniform(rng);
      ref[k].resize(size_t(s.v) * s.d);
      direct(ids[k], scale[k], s.v, s.d, ref[k]);
    }
    if (ref[0] == ref[1]) throw std::runtime_error("input sets agree");
    T table = tensor(std::vector<int>{s.v, s.d}, std::vector<float>(size_t(s.v) * s.d, 0.5f));
    T id_tensor[2], scale_tensor[2];
    for (int k : {0, 1}) {
      id_tensor[k] = tensor(std::vector<int>{s.n}, ids[k]);
      scale_tensor[k] = tensor(std::vector<int>{s.n, s.d}, scale[k]);
    }
    const T grad = gradients(sum(gather(table, id_tensor[0]) * scale_tensor[0]), {table})[0];
    std::vector<float> out(size_t(s.v) * s.d);
    auto run_case = [&](const std::string &variant, unsigned threads, const std::string &plan,
                        auto bind, auto run) {
      set_cpu_threads(threads);
      bind(0);
      const double first = timed(run, out, ref[0], 1);
      const size_t reps = std::clamp<size_t>(size_t(20.0 / std::max(first, 1e-4)), 1, 5000);
      std::vector<double> times;
      for (int i = 0; i < samples; ++i) {
        const int k = (i + 1) % 2;
        bind(k);
        times.push_back(timed(run, out, ref[k], reps));
      }
      std::cout << variant << ',' << (threads ? std::to_string(threads) : "all") << ',' << s.v
                << ',' << s.d << ',' << s.n << ',' << plan << ',' << reps << ',' << std::fixed
                << std::setprecision(4) << median(times) << std::endl;
    };
    auto bindings = [&](const Kernel &kernel, size_t &id_arg, size_t &scale_arg) {
      id_arg = scale_arg = size_t(-1);
      for (const auto &b : kernel.generated().bindings) {
        if (b.role != BufferRole::Input) continue;
        if (b.input == id_tensor[0]) id_arg = b.argument_index;
        else if (b.input == scale_tensor[0]) scale_arg = b.argument_index;
        else throw std::runtime_error("unexpected input binding");
      }
      if (id_arg == size_t(-1) || scale_arg == size_t(-1))
        throw std::runtime_error("missing input binding");
    };
    if (set == "cuda") {
      for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        CompileOptions options(Device::cuda());
        options.graph = GraphCompileOptions{};
        options.graph->schedule = mode;
        Kernel kernel = Kernel::compile(grad, options);
        size_t id_arg, scale_arg;
        bindings(kernel, id_arg, scale_arg);
        // One batch of reps calls; the output of the last is checked.
        auto batch = [&](int k, size_t reps) {
          kernel.bind_input(id_arg, id_tensor[k]);
          kernel.bind_input(scale_arg, scale_tensor[k]);
          std::fill(out.begin(), out.end(), std::numeric_limits<float>::quiet_NaN());
          kernel.cuda().run_batched_into(out, reps);
          if (std::memcmp(out.data(), ref[k].data(), out.size() * sizeof(float)) != 0)
            throw std::runtime_error("CUDA output differs from the direct loop");
          return kernel.cuda().timings().execution_ms / double(reps);
        };
        const double first = batch(0, 1);
        const size_t reps = std::clamp<size_t>(size_t(20.0 / std::max(first, 1e-4)), 1, 5000);
        std::vector<double> times;
        for (int i = 0; i < samples; ++i) times.push_back(batch((i + 1) % 2, reps));
        std::cout << "cuda-" << (mode == ScheduleMode::Baseline ? "baseline" : "default") << ",gpu,"
                  << s.v << ',' << s.d << ',' << s.n << ',' << plan_text(kernel.generated()) << ','
                  << reps << ',' << std::fixed << std::setprecision(4) << median(times) << std::endl;
      }
    }
    if (set == "cpu")
    for (genType backend : {genType::C, genType::LLVM})
      for (ScheduleMode mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        CompileOptions options(Device::cpu());
        options.backend = backend;
        options.graph = GraphCompileOptions{};
        options.graph->schedule = mode;
        Kernel kernel = Kernel::compile(grad, options);
        size_t id_arg, scale_arg;
        bindings(kernel, id_arg, scale_arg);
        const std::string variant = std::string(backend == genType::C ? "c" : "llvm") + "-" +
                                    (mode == ScheduleMode::Baseline ? "baseline" : "default");
        for (unsigned threads : {1u, 0u})
          run_case(variant, threads, plan_text(kernel.generated()),
                   [&](int k) {
                     kernel.bind_input(id_arg, id_tensor[k]);
                     kernel.bind_input(scale_arg, scale_tensor[k]);
                   },
                   [&] { kernel.run_into(out); });
      }
    int current = 0;
    run_case("direct", 1, "-", [&](int k) { current = k; },
             [&] { direct(ids[current], scale[current], s.v, s.d, out); });
  }
  set_cpu_threads(0);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "embedding_bench: " << e.what() << '\n';
  return 1;
}
