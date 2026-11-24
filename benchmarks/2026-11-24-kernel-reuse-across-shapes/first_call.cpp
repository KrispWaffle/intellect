// What the first CPU call at a new size costs, and how much of it a module
// cache hit removes:
//   intellect first_call.cpp WORKLOAD ROUNDS CACHE_ROOT
// Each round takes a fresh cache directory, makes the first call at the
// workload's first size (untimed, so clang and the CPU scan are warm), then
// times the first call at its second size twice: a miss, then a hit on the
// record the miss stored. A miss must run the compiler and add a record under
// a new key. A hit must run no child process and leave every record's inode as
// it was, since a store renames a new file into place. The second call at that
// size, which reuses everything, gives the run time. Prints one CSV row per timed call:
//   workload,round,cache,total_ms,graph_ms,module_ms,render_ms,run_ms
// total is the first call; graph is the user's graph construction (the
// function's trace for jit()); module the build or load of the native module,
// which on a miss includes the JIT rendering each kernel again to check that it
// may split the source; render a separate, later rendering of every kernel the
// call compiled; run the second call.
#include "intellect.hpp"
#include "render/cstyle.hpp"
#include "runtime/capture_hooks.hpp"
#include "../../examples/training/mnist.hpp"
#include "../../examples/training/transformer.hpp"
#include "../../examples/webgpu/smollm.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <span>
#include <sys/resource.h>
#include <sys/stat.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using T = std::shared_ptr<Tensor>;

namespace {
double since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Phases {
  double total = 0, graph = 0, module = 0, render = 0, run = 0;
  std::vector<float> result;
};

std::vector<GeneratedKernel> captured;
Clock::time_point module_start;
bool module_open = false;
double module_ms = 0;

void module_begins(const char *what) {
  if (std::string_view(what) != "Program execution") return;
  module_start = Clock::now();
  module_open = true;
}

std::uint64_t kernel_loaded(const GeneratedKernel &kernel) {
  if (module_open) module_ms += since(module_start);
  module_open = false;
  captured.push_back(kernel);
  return captured.size();
}

double render_again() {
  const auto start = Clock::now();
  for (const auto &k : captured)
    if (generate_c(k.plan, k.kernel_name).source != k.source)
      throw std::runtime_error("rendering " + k.kernel_name + " again gave other source");
  return since(start);
}

std::map<std::string, ino_t> records(const fs::path &dir) {
  std::map<std::string, ino_t> out;
  if (fs::exists(dir))
    for (const auto &entry : fs::directory_iterator(dir)) {
      struct stat st;
      if (entry.is_regular_file() && ::stat(entry.path().c_str(), &st) == 0)
        out[entry.path().filename().string()] = st.st_ino;
    }
  return out;
}

double child_cpu_seconds() {
  rusage usage{};
  getrusage(RUSAGE_CHILDREN, &usage);
  return double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
         1e-6 * double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec);
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](float x, float y) {
    return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
  });
}

T rows(int count, int classes) {
  std::vector<float> values(count);
  for (int i = 0; i < count; ++i) values[i] = float(i * 7 % classes);
  return tensor({count}, values);
}

T pixels(int batch) {
  std::vector<float> values(size_t(batch) * 784);
  for (size_t i = 0; i < values.size(); ++i) values[i] = float(i * 37 % 256) / 255.0f;
  return tensor({batch, 1, 28, 28}, values);
}

std::vector<float> checked(std::vector<float> values, const char *what) {
  if (values.empty() || !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }) ||
      std::all_of(values.begin(), values.end(), [](float v) { return v == 0; }))
    throw std::runtime_error(std::string(what) + " is empty, not finite or all zero");
  return values;
}

nn::StateDict smollm_weights(const smollm::Config &c, int intermediate, int vocab) {
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = nn::normal(std::move(shape), mean, std);
  };
  normal("model.embed_tokens.weight", {vocab, c.width});
  for (int layer = 0; layer < c.layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    normal(p + "input_layernorm.weight", {c.width}, 1, 0.1f);
    normal(p + "self_attn.q_proj.weight", {c.heads * c.head_dim, c.width});
    normal(p + "self_attn.k_proj.weight", {c.kv_heads * c.head_dim, c.width});
    normal(p + "self_attn.v_proj.weight", {c.kv_heads * c.head_dim, c.width});
    normal(p + "self_attn.o_proj.weight", {c.width, c.heads * c.head_dim});
    normal(p + "post_attention_layernorm.weight", {c.width}, 1, 0.1f);
    normal(p + "mlp.gate_proj.weight", {intermediate, c.width});
    normal(p + "mlp.up_proj.weight", {intermediate, c.width});
    normal(p + "mlp.down_proj.weight", {c.width, intermediate});
  }
  normal("model.norm.weight", {c.width}, 1, 0.1f);
  return w;
}

template <class Build>
Phases jit_call(Build build, T input, const CompileOptions &options) {
  Phases p;
  auto f = jit([&](const TensorList &in) {
    const auto start = Clock::now();
    auto out = build(in[0]);
    p.graph += since(start);
    return TensorList{out};
  }, options);
  auto start = Clock::now();
  const auto first = f({input});
  p.total = since(start);
  p.module = module_ms;
  p.render = render_again();
  start = Clock::now();
  const auto second = f({input});
  p.run = since(start);
  const auto a = first[0]->values(), b = second[0]->values();
  p.result = checked({a.begin(), a.end()}, "the first call's output");
  if (!same_bits(a, b)) throw std::runtime_error("the second call gave other bits");
  return p;
}

Phases step(std::function<T()> loss_graph, std::function<std::vector<T>()> parameters,
            const CompileOptions &options) {
  Phases p;
  auto start = Clock::now();
  const auto loss = loss_graph();
  p.graph = since(start);
  const auto params = parameters();
  auto snapshot = [&] {
    std::vector<float> values;
    for (const auto &w : params) values.push_back(w->values()[0]);
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("a parameter is not finite");
    return values;
  };
  auto require_update = [&](const std::vector<float> &before, const char *which) {
    if (snapshot() == before) throw std::runtime_error(std::string(which) + " changed no parameter");
  };
  const auto before = snapshot();
  nn::Adam optim{params, 0.001f};
  auto compiled = optim.compile(loss, options);
  const float first = compiled();
  p.total = since(start);
  require_update(before, "the first step");
  p.module = module_ms;
  p.render = render_again();
  const auto between = snapshot();
  start = Clock::now();
  compiled();
  p.run = since(start);
  require_update(between, "the second step");
  p.result = checked({first}, "the first step's loss");
  return p;
}

Phases one_kernel(std::function<T()> graph, const CompileOptions &options) {
  Phases p;
  auto start = Clock::now();
  const auto output = graph();
  p.graph = since(start);
  GenerateOptions generate_options;
  const auto generated = generate(output, generate_options);
  const auto module = Clock::now();
  auto kernel = Kernel::compile(generated, options);
  p.module = since(module);
  auto first = kernel.run();
  p.total = since(start);
  captured = {generated};
  p.render = render_again();
  start = Clock::now();
  const auto second = kernel.run();
  p.run = since(start);
  p.result = checked(first, "the kernel's output");
  if (!same_bits(first, second)) throw std::runtime_error("the second run gave other bits");
  return p;
}
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "usage: first_call.cpp WORKLOAD ROUNDS CACHE_ROOT\n";
    return 2;
  }
  const std::string workload = argv[1];
  const int rounds = std::stoi(argv[2]);
  const fs::path cache_root = argv[3];
  nn::manual_seed(7);
  nn::Sequential mlp = mnist::mlp();
  const smollm::Config smollm2_135m{576, 30, 9, 3, 64, 1e-5f, 100000.0f};
  nn::StateDict smollm_w;
  if (workload == "smollm2-forward") smollm_w = smollm_weights(smollm2_135m, 1536, 49152);

  std::function<Phases(int, const CompileOptions &)> call;
  int sizes[2];
  if (workload == "mlp-forward") {
    sizes[0] = 32, sizes[1] = 64;
    call = [&](int batch, const CompileOptions &o) {
      return jit_call([&](const T &x) { return mlp.forward(flatten(x, 1)); }, pixels(batch), o);
    };
  } else if (workload == "mlp-step") {
    sizes[0] = 32, sizes[1] = 64;
    call = [&](int batch, const CompileOptions &o) {
      return step([&] {
        return nn::sparse_categorical_crossentropy(mlp.forward(flatten(pixels(batch), 1)),
                                                   rows(batch, 10));
      }, [&] { return mlp.parameters(); }, o);
    };
  } else if (workload == "transformer-forward" || workload == "transformer-step") {
    sizes[0] = 16, sizes[1] = 32;
    call = [&](int context, const CompileOptions &o) {
      transformer::Config c;
      c.context = context;
      nn::manual_seed(11);
      auto model = std::make_shared<transformer::Transformer>(30, c);
      if (workload == "transformer-forward")
        return jit_call([&](const T &x) { return model->forward(x); }, rows(context, 30), o);
      return step([&] { return nn::sparse_categorical_crossentropy(model->forward(rows(context, 30)),
                                                                   rows(context, 30)); },
                  [&] { return model->parameters(); }, o);
    };
  } else if (workload == "attention-forward") {
    sizes[0] = 4, sizes[1] = 8;
    call = [&](int batch, const CompileOptions &o) {
      nn::manual_seed(11);
      nn::MultiheadAttention attention(32, 2, 0.0f, true, true);
      nn::LayerNorm norm(32);
      nn::Linear up(32, 128), down(128, 32);
      std::vector<float> values(size_t(batch) * 16 * 32);
      for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(0.37f * float(i));
      return jit_call([&](const T &in) {
        auto n = norm.forward(in);
        auto x = in + attention.forward(n, n, n, nullptr, true);
        return x + down.forward(relu(up.forward(x)));
      }, tensor({batch, 16, 32}, values), o);
    };
  } else if (workload == "smollm2-forward") {
    sizes[0] = 16, sizes[1] = 32;
    call = [&](int prompt, const CompileOptions &o) {
      auto model = std::make_shared<smollm::Model>(smollm_w, smollm2_135m, prompt);
      return one_kernel([&, model] { return model->logits(rows(prompt, 49152), tensor({1}, {float(prompt - 1)})); },
                        o);
    };
  } else {
    std::cerr << "unknown workload " << workload << "\n";
    return 2;
  }

  source_capture::on_unsupported = module_begins;
  source_capture::on_compile = kernel_loaded;
  for (int round = 0; round < rounds; ++round) {
    CompileOptions options{Device::cpu()};
    options.native.compile_cache_directory = cache_root / (workload + "-" + std::to_string(round));
    fs::remove_all(options.native.compile_cache_directory);
    const auto &dir = options.native.compile_cache_directory;
    auto timed = [&](int size, const char *expected) {
      captured.clear();
      module_ms = 0;
      const auto before = records(dir);
      const double children = child_cpu_seconds();
      auto p = call(size, options);
      const auto after = records(dir);
      const bool compiled = child_cpu_seconds() > children;
      const bool new_key = std::any_of(after.begin(), after.end(),
                                       [&](const auto &r) { return !before.contains(r.first); });
      const bool rewritten = std::any_of(after.begin(), after.end(), [&](const auto &r) {
        const auto old = before.find(r.first);
        return old != before.end() && old->second != r.second;
      });
      const bool miss = std::string_view(expected) == "miss";
      if (miss ? !(compiled && new_key) : (compiled || new_key || rewritten))
        throw std::runtime_error(workload + " at size " + std::to_string(size) + " was not a cache " + expected);
      return p;
    };
    timed(sizes[0], "miss");
    const auto miss = timed(sizes[1], "miss");
    const auto hit = timed(sizes[1], "hit");
    if (!workload.ends_with("-step") && !same_bits(miss.result, hit.result)) throw std::runtime_error("the hit gave another result than the miss");
    for (const auto &[name, p] : {std::pair{"miss", miss}, std::pair{"hit", hit}})
      std::cout << workload << "," << round << "," << name << "," << p.total << "," << p.graph << "," << p.module
                << "," << p.render << "," << p.run << std::endl;
  }
}
