// Run time of the CPU JIT as users get it, for the large 2-D matmuls and a
// transformer's training step (#169, #106). The same file builds against main
// and against #304: each uses its commit's default JIT compiler, flags and
// Default plans, and nothing here overrides them. main compiles C with the gcc
// CMake found; #304 with clang, -march=native -fno-unroll-loops.
//
// A sample is the time of `reps` calls sized to about 20 ms; a row gives the
// median, min and max of 7 samples after one warm-up. Kernel samples alternate
// two input sets. Each call writes a NaN-poisoned output, only the call is
// timed, and it must equal that set's first output bit for bit; every first
// output must be finite. A step sample times `reps` training steps; every loss
// must be finite, and the parameters must change across each sample. `hash` is FNV-1a 64 over the first output for input set 0, or
// over the parameters after the step's first 3 steps, so the two commits'
// bits can be compared: inputs and the model come from fixed seeds.
//   intellect vs_main.cpp --threads 1 --out main-cpu1.csv
#include "intellect.hpp"
#include "../../examples/training/transformer.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string fnv1a(const std::vector<float> &values) {
  std::uint64_t h = 0xcbf29ce484222325u;
  for (float v : values) {
    const auto bits = std::bit_cast<std::uint32_t>(v);
    for (int byte = 0; byte < 4; ++byte) h = (h ^ ((bits >> (8 * byte)) & 0xffu)) * 0x100000001b3u;
  }
  std::ostringstream out;
  out << std::hex << std::setw(16) << std::setfill('0') << h;
  return out.str();
}

JitOptions jit() {
  JitOptions options;
  options.compile_cache_directory.clear();
  return options;
}

// batch(set, reps) makes reps checked calls and returns milliseconds per call.
struct Case {
  std::string name, plan;
  std::function<double(int, size_t)> batch;
  std::function<std::vector<float>()> hashed;
};

Case kernel(std::string name, std::vector<std::vector<int>> shapes,
            std::function<TensorPtr(const std::vector<TensorPtr> &)> build) {
  nn::manual_seed(42);
  std::vector<TensorPtr> sets[2];
  for (int s : {0, 1})
    for (const auto &shape : shapes) sets[s].push_back(nn::uniform(shape, -1.0f, 1.0f));
  const GeneratedKernel g = generate(build(sets[0]), GenerateOptions{genType::C});
  std::string plan;
  for (const auto &stage : g.plan.stages)
    if (stage.compute) plan += (plan.empty() ? "" : "; ") + schedule_text(stage.schedule);
  struct State {
    explicit State(JitKernel k) : kernel(std::move(k)) {}
    JitKernel kernel;
    std::vector<std::pair<size_t, TensorPtr>> inputs[2];
    std::vector<float> output, expected[2];
  };
  auto state = std::make_shared<State>(JitKernel::compile(g, jit()));
  for (const auto &binding : g.bindings) {
    if (binding.role != BufferRole::Input) continue;
    const auto at = std::find(sets[0].begin(), sets[0].end(), binding.input);
    if (at == sets[0].end()) continue;
    for (int s : {0, 1}) state->inputs[s].emplace_back(binding.argument_index, sets[s][size_t(at - sets[0].begin())]);
  }
  state->output.resize(g.bindings.back().numel);
  auto batch = [state, name](int set, size_t reps) {
    State &k = *state;
    for (const auto &[index, tensor] : k.inputs[set]) k.kernel.bind_input(index, tensor);
    std::vector<float> &want = k.expected[set];
    double ms = 0;
    for (size_t r = 0; r < reps; ++r) {
      std::fill(k.output.begin(), k.output.end(), std::numeric_limits<float>::quiet_NaN());
      const auto start = Clock::now();
      k.kernel.run_into(k.output);
      ms += ms_since(start);
      if (want.empty()) {
        if (!std::all_of(k.output.begin(), k.output.end(), [](float x) { return std::isfinite(x); }))
          throw std::runtime_error(name + ": an output is unwritten or nonfinite");
        want = k.output;
        if (set == 1 && want == k.expected[0]) throw std::runtime_error(name + ": both input sets give one result");
      } else if (std::memcmp(k.output.data(), want.data(), want.size() * sizeof(float)) != 0) {
        throw std::runtime_error(name + ": a call differs from its first output");
      }
    }
    return ms / double(reps);
  };
  return {std::move(name), plan, batch, [state] { return state->expected[0]; }};
}

// A two-layer transformer over a 30-token vocabulary, initialized from seed 7,
// as in ../2026-11-22-march-native/march_sweep.cpp.
struct Model {
  static constexpr int vocab = 30;
  transformer::Config config{64, 128, 4, 2};
  TensorPtr tokens = zeros({64}), labels = zeros({64});
  transformer::Transformer model;
  TensorPtr loss;
  Model() : model((nn::manual_seed(7), vocab), config) {
    for (int t = 0; t < 64; ++t) {
      tokens->values()[t] = float((t * 7) % vocab);
      labels->values()[t] = float((t * 7 + 3) % vocab);
    }
    loss = nn::sparse_categorical_crossentropy(model.forward(tokens), labels);
  }
};

std::vector<float> parameters(const Model &m) {
  std::vector<float> out;
  for (const auto &p : m.model.parameters()) {
    const auto v = std::as_const(*p).values();
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

Case transformer_step() {
  struct State {
    State() : optimizer(m.model.parameters(), 0.002f), step(optimizer.compile(m.loss, options())), initial(parameters(m)) {}
    static CompileOptions options() {
      CompileOptions o{Device::cpu()};
      o.backend = Backend::C;
      o.native = jit();
      return o;
    }
    Model m;
    nn::Adam optimizer;
    nn::TrainStep step;
    std::vector<float> initial, hashed;
  };
  auto state = std::make_shared<State>();
  for (int s = 0; s < 3; ++s)
    if (!std::isfinite(state->step())) throw std::runtime_error("transformer step: a loss is not finite");
  state->hashed = parameters(state->m);
  if (state->hashed == state->initial) throw std::runtime_error("transformer step: no parameter changed");
  auto batch = [state](int, size_t reps) {
    const auto before = parameters(state->m);
    std::vector<float> losses(reps);
    const auto start = Clock::now();
    for (size_t r = 0; r < reps; ++r) losses[r] = state->step();
    const double ms = ms_since(start) / double(reps);
    if (!std::all_of(losses.begin(), losses.end(), [](float x) { return std::isfinite(x); }))
      throw std::runtime_error("transformer step: a loss is not finite");
    if (parameters(state->m) == before) throw std::runtime_error("transformer step: a batch changed no parameter");
    return ms;
  };
  return {"transformer step", "", batch, [state] { return state->hashed; }};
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
} // namespace

int main(int argc, char **argv) try {
  std::string out_path;
  int samples = 7, threads = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--threads") threads = std::stoi(argv[i + 1]);
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  if (samples == 0) return 0; // compiles the program only
  if (threads) set_cpu_threads(unsigned(threads));
  auto plain = [](const std::vector<TensorPtr> &x) { return matmul(x[0], x[1]); };
  std::vector<std::function<Case()>> cases = {
      [&] { return kernel("matmul 256^3", {{256, 256}, {256, 256}}, plain); },
      [&] { return kernel("matmul 512^3", {{512, 512}, {512, 512}}, plain); },
      [&] { return kernel("matmul 1024^3", {{1024, 1024}, {1024, 1024}}, plain); },
      [&] {
        return kernel("relu(x @ w + b) 512x1024x1024", {{512, 1024}, {1024, 1024}, {1024}},
                      [](const std::vector<TensorPtr> &x) { return relu(matmul(x[0], x[1]) + x[2]); });
      },
      [] { return transformer_step(); },
  };
  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "case,threads,samples,median_ms,min_ms,max_ms,reps,hash,plan,other_cpus\n";
  for (const auto &make : cases) {
    Case c = make();
    c.batch(0, 1);
    c.batch(1, 1);
    const size_t reps = std::clamp<size_t>(size_t(20.0 / std::max(c.batch(0, 1), 1e-4)), 1, 2000);
    const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
    const auto wall0 = Clock::now();
    std::vector<double> times;
    for (int i = -1; i < samples; ++i) {
      const double t = c.batch((i + 2) % 2, reps);
      if (i >= 0) times.push_back(t);
    }
    const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
    const double other =
        std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall);
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    csv << '"' << c.name << "\"," << cpu_threads() << ',' << samples << std::setprecision(6) << ','
        << sorted[sorted.size() / 2] << ',' << sorted.front() << ',' << sorted.back() << ',' << reps << ','
        << fnv1a(c.hashed()) << ",\"" << c.plan << "\"," << std::setprecision(2) << other << std::endl;
    std::cout << c.name << ' ' << std::setprecision(6) << sorted[sorted.size() / 2] << " ms" << std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "vs_main: " << e.what() << '\n';
  return 1;
}
