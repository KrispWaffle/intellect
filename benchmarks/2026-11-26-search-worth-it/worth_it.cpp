// Is the compile search worth its cost on a real model (#109)? One row per
// process: one workload of benchmarks/suite at the suite's shapes, on C, LLVM
// or CUDA, with the search off or on (beam 2, the documented width).
//   intellect worth_it.cpp transformer|mnist|gpt2|smollm c|llvm|cuda off|on
// The caller picks the caches: XDG_CACHE_HOME holds the JIT's module cache and
// the schedule cache, CUDA_CACHE_PATH the CUDA driver's. The row prints
//   workload,backend,switch,compile_s,step_ms,check,searched,cache_hits,measured
// compile_s runs from building the step or kernel to its first result, which
// includes the search. step_ms is the median of 15 samples after 3 warm-ups;
// a sample is 10 training steps, or one decoded token. check is the first
// result (a loss, or a weighted checksum of a token's output), which the
// README compares across rows, offline. A timed call whose output stays poisoned, or a
// training run whose parameters do not change, fails the row.
#include "../suite/training.hpp"
#include "../../examples/training/mnist.hpp"
#include "../../examples/webgpu/gpt2.hpp"
#include "../../examples/webgpu/smollm.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include <optional>
#include <chrono>
#include <iostream>

namespace {
using T = std::shared_ptr<Tensor>;
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t poison = 0x7fc0deadu;

double since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

template <class Sample, class Measuring> double median_ms(Sample &&sample, Measuring &&measuring) {
  std::vector<double> times;
  for (int i = 0; i < 18; ++i) {
    if (i == 3) measuring();
    const auto start = Clock::now();
    sample();
    if (i >= 3) times.push_back(1e3 * since(start));
  }
  std::nth_element(times.begin(), times.begin() + 7, times.end());
  return times[7];
}

void require_written(std::span<const float> out, const char *what) {
  for (float v : out)
    if (std::bit_cast<std::uint32_t>(v) == poison || !std::isfinite(v))
      throw std::runtime_error(std::string(what) + ": a timed call left an output unwritten or not finite");
}

T bf16(const T &t) {
  const auto values = t->values();
  std::vector<std::uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const auto u = std::bit_cast<std::uint32_t>(values[i]);
    bits[i] = std::uint16_t((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
  }
  return tensor(t->shape, StorageType::BF16, std::move(bits));
}

nn::StateDict gpt2_weights() {
  const int vocab = 50257, positions = 1024, width = 768, layers = 12;
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = nn::normal(std::move(shape), mean, std);
  };
  normal("wte.weight", {vocab, width});
  normal("wpe.weight", {positions, width});
  auto norm = [&](const std::string &name) {
    normal(name + ".weight", {width}, 1, 0.1f);
    normal(name + ".bias", {width});
  };
  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "h." + std::to_string(layer) + ".";
    norm(p + "ln_1");
    normal(p + "attn.c_attn.weight", {width, 3 * width});
    normal(p + "attn.c_attn.bias", {3 * width});
    normal(p + "attn.c_proj.weight", {width, width});
    normal(p + "attn.c_proj.bias", {width});
    norm(p + "ln_2");
    normal(p + "mlp.c_fc.weight", {width, 4 * width});
    normal(p + "mlp.c_fc.bias", {4 * width});
    normal(p + "mlp.c_proj.weight", {4 * width, width});
    normal(p + "mlp.c_proj.bias", {width});
  }
  norm("ln_f");
  return w;
}

nn::StateDict smollm_weights(const smollm::Config &c, int intermediate, int vocab) {
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = bf16(nn::normal(std::move(shape), mean, std));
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

struct Row {
  double compile_s = 0, step_ms = 0, check = 0;
};

template <class Step> Row train(const bench::Parameters &parameters, Step &&compile) {
  Row row;
  const auto start = Clock::now();
  auto step = compile();
  row.check = step();
  row.compile_s = since(start);
  std::vector<std::vector<float>> before;
  float loss = 0;
  row.step_ms = median_ms([&] {
                  for (int i = 0; i < 10; ++i) loss = step();
                }, [&] { before = bench::snapshot(parameters); }) /
                10;
  require_written({&loss, 1}, "training step");
  bench::require_updated(before, parameters, "the timed steps");
  return row;
}

Row transformer_step(const CompileOptions &options) {
  host::Transformer model;
  return train(model.model.parameters(), [&] { return model.optim.compile(model.loss, options); });
}

Row mnist_step(const CompileOptions &options) {
  constexpr int batch = 128;
  nn::Sequential model = mnist::mlp();
  auto x = nn::rand({batch, 1, 28, 28});
  std::vector<float> labels(batch);
  for (int i = 0; i < batch; ++i) labels[i] = float(i % 10);
  nn::Adam optim(model.parameters(), 0.001f);
  auto loss = nn::sparse_categorical_crossentropy(model.forward(flatten(x, 1)), tensor({batch}, labels));
  return train(model.parameters(), [&] { return optim.compile(loss, options); });
}

Row gpt2_decode(const CompileOptions &options) {
  constexpr int context = 64;
  const auto w = gpt2_weights();
  auto tokens = zeros({context}), last = zeros({1});
  std::vector<float> out(50257);
  int length = 0;
  auto advance = [&] {
    tokens->values()[length % context] = float(length * 7919 % 50257);
    last->values()[0] = float(length++ % context);
  };
  Row row;
  advance();
  const auto start = Clock::now();
  const auto kernel = Kernel::compile(nn::softmax(gpt2::logits(w, tokens, last, context)), options);
  kernel.run_into(out);
  row.compile_s = since(start);
  row.check = std::accumulate(out.begin(), out.end(), 0.0) + out[0] * 1e6;
  row.step_ms = median_ms([&] {
    std::fill(out.begin(), out.end(), std::bit_cast<float>(poison));
    advance();
    kernel.run_into(out);
    require_written(out, "gpt2 token");
  }, [] {});
  {
    std::fill(out.begin(), out.end(), std::bit_cast<float>(poison));
    std::optional<cuda_detail::OutputFill> device;
    if (kernel.device().kind() == Device::Kind::CUDA) device.emplace(poison);
    advance();
    kernel.run_into(out);
    require_written(out, "gpt2 token with its device output poisoned");
  }
  return row;
}

Row smollm_decode(const CompileOptions &options) {
  constexpr int context = 512, vocab = 49152;
  const smollm::Config smollm2_360m{960, 32, 15, 5, 64, 1e-5f, 100000.0f};
  const auto w = smollm_weights(smollm2_360m, 2560, vocab);
  const smollm::Model model(w, smollm2_360m, context);
  std::vector<int> ids{0};
  Row row;
  const auto start = Clock::now();
  smollm::Cached cached(model, context, options);
  auto logits = cached.next(ids);
  row.compile_s = since(start);
  row.check = std::accumulate(logits.begin(), logits.end(), 0.0) + logits[0] * 1e3;
  std::vector<float> previous = logits;
  row.step_ms = median_ms([&] {
    ids.push_back(int(ids.size() * 7919 % vocab));
    logits = cached.next(ids);
    if (logits == previous) throw std::runtime_error("smollm token: logits repeat the previous token's");
    require_written(logits, "smollm token");
    previous = logits;
  }, [] {});
  if (options.device && options.device->kind() == Device::Kind::CUDA) {
    cuda_detail::test::PoisonedDeviceMemory poisoned;
    ids.push_back(int(ids.size() * 7919 % vocab));
    logits = cached.next(ids);
    for (float v : logits)
      if (std::bit_cast<std::uint32_t>(v) == 0xdedededeu)
        throw std::runtime_error("smollm token with its device output poisoned: a logit was not written");
    require_written(logits, "smollm token with its device output poisoned");
  }
  return row;
}
} // namespace

int main(int argc, char **argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  auto one_of = [](const std::string &v, std::initializer_list<const char *> set) {
    return std::any_of(set.begin(), set.end(), [&](const char *s) { return v == s; });
  };
  if (args.size() != 3 || !one_of(args[0], {"transformer", "mnist", "gpt2", "smollm"}) ||
      !one_of(args[1], {"c", "llvm", "cuda"}) || !one_of(args[2], {"off", "on"})) {
    std::cerr << "usage: worth_it transformer|mnist|gpt2|smollm c|llvm|cuda off|on\n";
    return 2;
  }
  if (args[2] == "on")
    set_compile_search(ScheduleSearchOptions{});
  else
    set_compile_search(std::nullopt);
  CompileOptions options{args[1] == "cuda" ? Device::cuda(0) : Device::cpu()};
  if (args[1] == "llvm") options.backend = Backend::LLVM;
  nn::manual_seed(0);
  Row row;
  if (args[0] == "transformer") row = transformer_step(options);
  if (args[0] == "mnist") row = mnist_step(options);
  if (args[0] == "gpt2") row = gpt2_decode(options);
  if (args[0] == "smollm") row = smollm_decode(options);
  const auto tally = compile_search_tally();
  std::cout.precision(9);
  std::cout << args[0] << ',' << args[1] << ',' << args[2] << ',' << row.compile_s << ',' << row.step_ms << ','
            << row.check << ',' << tally.searched << ',' << tally.cache_hits << ',' << tally.measured << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "worth_it: " << e.what() << '\n';
  return 1;
}
