// Run time of clang-compiled CPU kernels per target flag (#106), on the plans
// Default picks.
//
// One generated source per case and backend, compiled once per variant through
// a wrapper that drops the JIT's own target flags (-march=native,
// -fno-unroll-loops, and without AVX-512 -mtune=generic, which the JIT passes
// for C) and appends the variant's flags after the rest:
//   baseline   the JIT's flags, so x86-64's base ISA (SSE2)
//   native     -march=native
//   native256  -march=native -mprefer-vector-width=256
//   v3         -march=x86-64-v3
//   v4         -march=x86-64-v4
//   nounroll   -fno-unroll-loops, on the base ISA
// Not in the default set, the JIT's flags and the instruction set and tuning
// crossed, all without unrolling (-march alone also sets the tuning):
//   native-nounroll  -march=native -fno-unroll-loops, what the JIT ships
//   native-generic   -march=native -mtune=generic -fno-unroll-loops
//   v3-nounroll      -march=x86-64-v3 -fno-unroll-loops
//   v3-nativetune    -march=x86-64-v3 -mtune=native -fno-unroll-loops
// The transformer step compiles through nn::Adam::compile with the wrapper as
// CompileOptions.native.compiler, so every kernel of the step gets the flags.
//
// Times are medians of `samples` checked batches after one warm-up, the variant
// order rotating each sample. A batch is the wall time of `reps` calls, sized
// to about 20 ms. Kernel batches alternate two input sets into a NaN-poisoned
// output and must equal the variant's first output for the set bit for bit;
// every first output must be finite. A step batch runs `reps` training steps,
// the same number in every variant, each loss finite. Every variant's result
// (both first outputs, or every loss and the parameters after the last step)
// must equal baseline's bit for bit: the `bits` column says `same` or how many
// values differ, and the program exits 1 after the last row if any differ.
// `hash` is FNV-1a 64 over the bits of the first output for input set 0, or of
// the parameters after the step's first 3 steps, so machines can compare bits:
// inputs and the model come from fixed seeds, token ids from a formula.
//   intellect march_sweep.cpp --threads 16 --out cpu16.csv
//   intellect march_sweep.cpp --case "matmul 256^3" --variants native,v3 --samples 1
// --case keeps the cases whose name contains NAME, so `--case none` only
// compiles the program. baseline always runs, first. A variant whose flags
// define an instruction set macro (__AVX512F__ and the like) that
// -march=native does not is skipped, with a `# skipped` line naming them, since
// its code could stop the run with SIGILL on this CPU.
#include "intellect.hpp"
#include "../../examples/training/transformer.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstdio>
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
#include <span>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using TensorPtr = std::shared_ptr<Tensor>;

const char *const clang = "/usr/bin/clang";

struct Variant {
  std::string name, flags;
};
const std::vector<Variant> variants = {
    {"baseline", ""},
    {"native", "-march=native"},
    {"native256", "-march=native -mprefer-vector-width=256"},
    {"v3", "-march=x86-64-v3"},
    {"v4", "-march=x86-64-v4"},
    {"nounroll", "-fno-unroll-loops"},
    {"native-nounroll", "-march=native -fno-unroll-loops"},
    {"native-generic", "-march=native -mtune=generic -fno-unroll-loops"},
    {"v3-nounroll", "-march=x86-64-v3 -fno-unroll-loops"},
    {"v3-nativetune", "-march=x86-64-v3 -mtune=native -fno-unroll-loops"},
};

// The JIT options that compile one variant.
struct Compiler {
  std::string variant;
  JitOptions options;
};

// A compiled variant. batch(set, reps) makes reps calls on input set `set`,
// checks them, and returns milliseconds per call. result() is what must equal
// baseline's bit for bit once every batch has run; hashed() is what the hash
// column covers.
struct Runner {
  std::string name;
  std::function<double(int, size_t)> batch;
  std::function<std::vector<float>()> result, hashed;
};

struct Setup {
  std::string plan;
  std::vector<Runner> runners;
};

struct Case {
  std::string name;
  std::vector<genType> backends;
  std::function<Setup(genType, const std::vector<Compiler> &)> setup;
};

// FNV-1a 64 over each value's bits, least significant byte first.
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

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// An output and two sets of the tensors it reads; batches on set 1 bind each
// tensor of sets[1] where the kernel reads the one at the same place in sets[0].
struct Graph {
  TensorPtr output;
  std::vector<TensorPtr> sets[2];
};

struct KernelState {
  explicit KernelState(JitKernel k) : kernel(std::move(k)) {}
  JitKernel kernel;
  std::vector<std::pair<size_t, TensorPtr>> inputs[2];
  std::vector<float> output, expected[2];
};

Case kernel_case(std::string name, std::vector<genType> backends, std::function<Graph()> graph) {
  auto setup = [name, graph](genType backend, const std::vector<Compiler> &compilers) {
    const Graph gr = graph();
    const GeneratedKernel g = generate(gr.output, GenerateOptions{backend});
    Setup s;
    for (const auto &stage : g.plan.stages)
      if (stage.compute)
        s.plan += (s.plan.empty() ? "" : "; ") + std::string(stage.compute->op == Op::MATMUL ? "matmul " : "") +
                  schedule_text(stage.schedule);
    std::vector<std::pair<size_t, TensorPtr>> inputs[2];
    for (const auto &binding : g.bindings) {
      if (binding.role != BufferRole::Input) continue;
      const auto at = std::find(gr.sets[0].begin(), gr.sets[0].end(), binding.input);
      if (at == gr.sets[0].end()) continue;
      for (int set : {0, 1}) inputs[set].emplace_back(binding.argument_index, gr.sets[set][size_t(at - gr.sets[0].begin())]);
    }
    const size_t count = g.bindings.back().numel;
    for (const Compiler &c : compilers) {
      auto state = std::make_shared<KernelState>(JitKernel::compile(g, c.options));
      state->inputs[0] = inputs[0];
      state->inputs[1] = inputs[1];
      state->output.resize(count);
      s.runners.push_back(
          {c.variant,
           [state, name, variant = c.variant](int set, size_t reps) {
             KernelState &k = *state;
             for (const auto &[index, tensor] : k.inputs[set]) k.kernel.bind_input(index, tensor);
             std::fill(k.output.begin(), k.output.end(), std::numeric_limits<float>::quiet_NaN());
             const auto start = Clock::now();
             for (size_t r = 0; r < reps; ++r) k.kernel.run_into(k.output);
             const double ms = ms_since(start) / double(reps);
             std::vector<float> &want = k.expected[set];
             if (want.empty()) {
               if (!std::all_of(k.output.begin(), k.output.end(), [](float x) { return std::isfinite(x); }))
                 throw std::runtime_error(name + ": " + variant + " left an output unwritten or nonfinite");
               want = k.output;
               if (set == 1 && want == k.expected[0])
                 throw std::runtime_error(name + ": both input sets give one result");
             } else if (std::memcmp(k.output.data(), want.data(), want.size() * sizeof(float)) != 0) {
               throw std::runtime_error("MISMATCH " + variant + " " + name);
             }
             return ms;
           },
           [state] {
             std::vector<float> out = state->expected[0];
             out.insert(out.end(), state->expected[1].begin(), state->expected[1].end());
             return out;
           },
           [state] { return state->expected[0]; }});
    }
    return s;
  };
  return {std::move(name), std::move(backends), setup};
}

Case tensors(std::string name, std::vector<std::vector<int>> shapes,
             std::function<TensorPtr(const std::vector<TensorPtr> &)> build) {
  return kernel_case(std::move(name), {genType::C, genType::LLVM}, [shapes, build] {
    nn::manual_seed(42);
    Graph g;
    for (int s : {0, 1})
      for (const auto &shape : shapes) g.sets[s].push_back(nn::uniform(shape, -1.0f, 1.0f));
    g.output = build(g.sets[0]);
    return g;
  });
}

// A two-layer transformer over a 30-token vocabulary, initialized from seed 7.
struct Model {
  static constexpr int vocab = 30;
  transformer::Config config{64, 128, 4, 2};
  TensorPtr tokens = zeros({64}), labels = zeros({64});
  transformer::Transformer model;
  TensorPtr logits, loss;
  Model() : model((nn::manual_seed(7), vocab), config) {
    for (int t = 0; t < 64; ++t) {
      tokens->values()[t] = float((t * 7) % vocab);
      labels->values()[t] = float((t * 7 + 3) % vocab);
    }
    logits = model.forward(tokens);
    loss = nn::sparse_categorical_crossentropy(logits, labels);
  }
};

Case transformer_forward() {
  return kernel_case("transformer forward", {genType::C}, [] {
    const Model m;
    TensorPtr other = zeros({64});
    for (int t = 0; t < 64; ++t) other->values()[t] = float((t * 5 + 1) % Model::vocab);
    Graph g{m.logits, {{m.tokens}, {other}}};
    return g;
  });
}

std::vector<float> parameters(const Model &m) {
  std::vector<float> out;
  for (const auto &p : m.model.parameters()) {
    const auto v = std::as_const(*p).values();
    out.insert(out.end(), v.begin(), v.end());
  }
  return out;
}

struct StepState {
  explicit StepState(const CompileOptions &options)
      : optimizer(m.model.parameters(), 0.002f), step(optimizer.compile(m.loss, options)), initial(parameters(m)) {}
  Model m;
  nn::Adam optimizer;
  nn::TrainStep step;
  std::vector<float> initial, losses, hashed;
};

Case transformer_step() {
  auto setup = [](genType, const std::vector<Compiler> &compilers) {
    Setup s;
    for (const Compiler &c : compilers) {
      CompileOptions options{Device::cpu()};
      options.backend = Backend::C;
      options.native = c.options;
      auto state = std::make_shared<StepState>(options);
      for (int step = 0; step < 3; ++step) state->losses.push_back(state->step());
      state->hashed = parameters(state->m);
      s.runners.push_back({c.variant,
                           [state, variant = c.variant](int, size_t reps) {
                             const size_t first = state->losses.size();
                             const auto start = Clock::now();
                             for (size_t r = 0; r < reps; ++r) state->losses.push_back(state->step());
                             const double ms = ms_since(start) / double(reps);
                             for (size_t i = first; i < state->losses.size(); ++i)
                               if (!std::isfinite(state->losses[i]))
                                 throw std::runtime_error("transformer step: " + variant + " loss is not finite");
                             return ms;
                           },
                           [state, variant = c.variant] {
                             std::vector<float> out = parameters(state->m);
                             if (out == state->initial)
                               throw std::runtime_error("transformer step: " + variant + " changed no parameter");
                             out.insert(out.end(), state->losses.begin(), state->losses.end());
                             return out;
                           },
                           [state] { return state->hashed; }});
    }
    return s;
  };
  return {"transformer step", {genType::C}, setup};
}

std::vector<Case> cases() {
  auto plain = [](const std::vector<TensorPtr> &x) { return matmul(x[0], x[1]); };
  auto square = [&](int s) { return tensors("matmul " + std::to_string(s) + "^3", {{s, s}, {s, s}}, plain); };
  return {
      square(256),
      square(512),
      square(1024),
      tensors("matmul 64x256x512", {{64, 256}, {256, 512}}, plain),
      tensors("attention QK^T 12x512x64x512", {{12, 512, 64}, {12, 512, 64}},
              [](const std::vector<TensorPtr> &x) { return matmul(x[0], permute(x[1], {0, 2, 1})); }),
      tensors("attention PV 12x512x512x64", {{12, 512, 512}, {12, 512, 64}}, plain),
      tensors("attention softmax(QK^T/8)V 12x512x64", {{12, 512, 64}, {12, 512, 64}, {12, 512, 64}},
              [](const std::vector<TensorPtr> &x) {
                return matmul(nn::softmax(matmul(x[0], permute(x[1], {0, 2, 1})) * std::make_shared<Tensor>(0.125f)),
                              x[2]);
              }),
      tensors("relu(x @ w + b) 512x1024x1024", {{512, 1024}, {1024, 1024}, {1024}},
              [](const std::vector<TensorPtr> &x) { return relu(matmul(x[0], x[1]) + x[2]); }),
      tensors("row dot sum(x * y, 1) 4096x4096", {{4096, 4096}, {4096, 4096}},
              [](const std::vector<TensorPtr> &x) { return sum(x[0] * x[1], {1}); }),
      tensors("row sum sum(x, 1) 4096x4096", {{4096, 4096}},
              [](const std::vector<TensorPtr> &x) { return sum(x[0], {1}); }),
      tensors("x * y + z 16M", {{4096, 4096}, {4096, 4096}, {4096, 4096}},
              [](const std::vector<TensorPtr> &x) { return x[0] * x[1] + x[2]; }),
      transformer_forward(),
      transformer_step(),
  };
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

fs::path wrapper(const fs::path &dir, const Variant &v) {
  const fs::path file = dir / ("clang-" + v.name);
  std::ofstream(file) << "#!/bin/sh\n"
                      << "for a do shift; case $a in -march=native|-mtune=generic|-fno-unroll-loops) ;; *) set -- \"$@\" \"$a\";; esac; done\n"
                      << "exec " << clang << " \"$@\" " << v.flags << "\n";
  fs::permissions(file, fs::perms::owner_all);
  return file;
}

// The all-capital macros set to 1 that clang predefines for these flags, such
// as __AVX2__ and __AVX512F__.
std::vector<std::string> isa_macros(const std::string &flags) {
  const std::string command = std::string(clang) + " " + flags + " -dM -E -x c /dev/null";
  std::unique_ptr<FILE, int (*)(FILE *)> pipe(popen(command.c_str(), "r"), pclose);
  if (!pipe) throw std::runtime_error("cannot run " + command);
  std::vector<std::string> macros;
  char line[512];
  while (std::fgets(line, sizeof line, pipe.get())) {
    std::istringstream in(line);
    std::string define, name, value;
    in >> define >> name >> value;
    if (define == "#define" && value == "1" && name.size() > 4 && name.starts_with("__") && name.ends_with("__") &&
        std::all_of(name.begin(), name.end(), [](char c) { return std::isupper(static_cast<unsigned char>(c)) ||
                                                                std::isdigit(static_cast<unsigned char>(c)) || c == '_'; }))
      macros.push_back(name);
  }
  std::sort(macros.begin(), macros.end());
  return macros;
}
} // namespace

int main(int argc, char **argv) try {
  std::string out_path, only, chosen = "native,native256,v3,v4,nounroll";
  int samples = 7, threads = 0;
  double target_ms = 20.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--threads") threads = std::stoi(argv[i + 1]);
    else if (o == "--samples") samples = std::stoi(argv[i + 1]);
    else if (o == "--target-ms") target_ms = std::stod(argv[i + 1]);
    else if (o == "--case") only = argv[i + 1];
    else if (o == "--variants") chosen = argv[i + 1];
    else if (o == "--out") out_path = argv[i + 1];
    else throw std::invalid_argument("unknown option " + o);
  }
  if (argc % 2 == 0) throw std::invalid_argument(std::string("option ") + argv[argc - 1] + " has no value");
  if (samples < 1) throw std::invalid_argument("--samples must be at least 1");
  if (threads) set_cpu_threads(unsigned(threads));

  const fs::path tools = fs::temp_directory_path() / ("march-sweep-" + std::to_string(::getpid()));
  fs::create_directories(tools);
  struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); } } cleanup{tools};
  std::vector<Compiler> compilers;
  const auto host = isa_macros("-march=native");
  std::stringstream names("baseline," + chosen);
  for (std::string name; std::getline(names, name, ',');) {
    if (std::any_of(compilers.begin(), compilers.end(), [&](const Compiler &c) { return c.variant == name; }))
      continue;
    const auto v = std::find_if(variants.begin(), variants.end(), [&](const Variant &x) { return x.name == name; });
    if (v == variants.end()) throw std::invalid_argument("unknown variant " + name);
    std::string lacks;
    for (const auto &macro : isa_macros(v->flags))
      if (!std::binary_search(host.begin(), host.end(), macro)) lacks += " " + macro;
    if (!lacks.empty()) {
      std::cout << "# skipped " << name << " (" << v->flags << "): this CPU lacks" << lacks << std::endl;
      continue;
    }
    JitOptions options;
    options.compiler = wrapper(tools, *v);
    options.compile_cache_directory.clear();
    options.work_root = tools;
    compilers.push_back({name, options});
  }

  std::ofstream file;
  if (!out_path.empty()) file.open(out_path);
  std::ostream &csv = out_path.empty() ? std::cout : file;
  csv << "case,backend,variant,threads,samples,median_ms,min_ms,max_ms,reps,bits,hash,plan,other_cpus\n";

  std::vector<std::string> differ;
  for (const Case &c : cases()) {
    if (!only.empty() && c.name.find(only) == std::string::npos) continue;
    for (genType backend : c.backends) {
      const auto started = Clock::now();
      Setup s = c.setup(backend, compilers);
      std::vector<Runner> &runners = s.runners;
      for (int set : {0, 1})
        for (Runner &r : runners) r.batch(set, 1);
      double single = std::numeric_limits<double>::infinity();
      for (Runner &r : runners) single = std::min(single, r.batch(0, 1));
      const size_t reps = std::clamp<size_t>(size_t(target_ms / std::max(single, 1e-4)), 1, 2000);
      const double machine0 = machine_cpu_seconds(), own0 = double(std::clock()) / CLOCKS_PER_SEC;
      const auto wall0 = Clock::now();
      std::vector<std::vector<double>> times(runners.size());
      for (int i = -1; i < samples; ++i)
        for (size_t p = 0; p < runners.size(); ++p) {
          const size_t v = (size_t(i + 1) + p) % runners.size();
          const double t = runners[v].batch((i + 2) % 2, reps);
          if (i >= 0) times[v].push_back(t);
        }
      const double wall = std::chrono::duration<double>(Clock::now() - wall0).count();
      const double other_cpus =
          std::max(0.0, ((machine_cpu_seconds() - machine0) - (double(std::clock()) / CLOCKS_PER_SEC - own0)) / wall);

      const std::vector<float> base = runners.front().result();
      const char *label = backend == genType::C ? "c" : "llvm";
      for (size_t v = 0; v < runners.size(); ++v) {
        const std::vector<float> got = runners[v].result();
        std::string bits = "same";
        if (got.size() != base.size()) {
          bits = "size " + std::to_string(got.size());
        } else {
          size_t changed = 0;
          for (size_t i = 0; i < got.size(); ++i) changed += std::memcmp(&got[i], &base[i], sizeof(float)) != 0;
          if (changed) bits = std::to_string(changed) + "/" + std::to_string(got.size()) + " differ";
        }
        if (bits != "same") differ.push_back(c.name + " " + label + " " + runners[v].name + ": " + bits);
        const auto [lo, hi] = std::minmax_element(times[v].begin(), times[v].end());
        csv << '"' << c.name << "\"," << label << ',' << runners[v].name << ',' << cpu_threads() << ',' << samples
            << std::setprecision(6) << ',' << median(times[v]) << ',' << *lo << ',' << *hi << ',' << reps << ','
            << bits << ',' << fnv1a(runners[v].hashed()) << ",\"" << s.plan << "\"," << std::setprecision(2) << other_cpus << std::endl;
        if (!out_path.empty())
          std::cout << label << ' ' << c.name << ' ' << runners[v].name << ' ' << std::setprecision(6)
                    << median(times[v]) << " ms " << bits << std::endl;
      }
      std::cerr << "# " << label << ' ' << c.name << ": " << std::setprecision(3) << ms_since(started) / 1000.0
                << " s" << std::endl;
    }
  }
  for (const std::string &d : differ) std::cerr << "march_sweep: bits differ from baseline: " << d << '\n';
  return differ.empty() ? 0 : 1;
} catch (const std::exception &e) {
  std::cerr << "march_sweep: " << e.what() << '\n';
  return 1;
}
