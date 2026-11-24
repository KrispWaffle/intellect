// What the first CPU call at a new size costs, and how much of it a module
// cache hit removes:
//   intellect first_call.cpp WORKLOAD ROUNDS CACHE_ROOT
// Each round takes a fresh cache directory, makes the first call at the
// workload's first size (untimed, so clang and the CPU scan are warm), then
// times the first call at its second size twice: a miss, then a hit on the
// record the miss stored. The second call at that size, which reuses
// everything, gives the run time. Prints one CSV row per timed call:
//   workload,round,cache,total_ms,graph_ms,module_ms,render_ms,run_ms
// graph is the user's graph construction (the function's trace for jit()),
// module the build or load of the native module, render a second rendering of
// every kernel the call compiled; the rest of total is autograd and planning.
#include "intellect.hpp"
#include "render/cstyle.hpp"
#include "runtime/capture_hooks.hpp"
#include "../../examples/training/mnist.hpp"
#include "../../examples/training/transformer.hpp"
#include "../../examples/webgpu/smollm.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>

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

// A jit() function's first call at `rows`, then its second call.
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
  if (!std::equal(a.begin(), a.end(), b.begin(), b.end(), [](float x, float y) {
        return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
      }))
    throw std::runtime_error("the second call gave other bits");
  return p;
}

// Adam::compile of a loss built at `rows`, its first step, then a second.
Phases step(std::function<T()> loss_graph, std::function<std::vector<T>()> parameters,
            const CompileOptions &options) {
  Phases p;
  auto start = Clock::now();
  const auto loss = loss_graph();
  p.graph = since(start);
  const auto params = parameters();
  std::vector<float> before;
  for (const auto &w : params) before.push_back(w->values()[0]);
  nn::Adam optim{params, 0.001f};
  auto compiled = optim.compile(loss, options);
  const float first = compiled();
  p.total = since(start);
  p.module = module_ms;
  p.render = render_again();
  start = Clock::now();
  compiled();
  p.run = since(start);
  bool changed = false;
  for (size_t i = 0; i < params.size(); ++i) changed |= params[i]->values()[0] != before[i];
  if (!changed) throw std::runtime_error("the training step changed no parameter");
  p.result = checked({first}, "the first step's loss");
  return p;
}

// Kernel::compile of a whole forward pass as one kernel, its first run, then
// a second.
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
  kernel.run();
  p.run = since(start);
  p.result = checked(first, "the kernel's output");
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
    auto timed = [&](int size) {
      captured.clear();
      module_ms = 0;
      return call(size, options);
    };
    timed(sizes[0]);
    const auto miss = timed(sizes[1]);
    const auto hit = timed(sizes[1]);
    if (!workload.ends_with("-step") && miss.result != hit.result) throw std::runtime_error("the hit gave another result than the miss");
    for (const auto &[name, p] : {std::pair{"miss", miss}, std::pair{"hit", hit}})
      std::cout << workload << "," << round << "," << name << "," << p.total << "," << p.graph << "," << p.module
                << "," << p.render << "," << p.run << std::endl;
  }
}
