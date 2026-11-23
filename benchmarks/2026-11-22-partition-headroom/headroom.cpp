// The step time of benchmarks/2026-11-15-compile-search's transformer (context
// 64, width 128, 4 heads, 2 layers) under one partition: an Adam training step
// (Optimizer::compile) or an inference program (jit() of the logits), on the
// CPU with C or on CUDA, without the compile search. The partition is Default's
// unless the knobs of knobs.patch, read from the environment, force another.
//   intellect headroom.cpp cpu|cuda train|infer <module-cache-dir> [<mode>]
// Prints device,program,step_ms,check: step_ms is the median of 7 rounds of 50
// steps after 3 warm-up steps; check is the three warm-up steps' losses, or the
// sum and the sum of squares of the first call's logits, which sweep.py
// compares with Default's. The mode graphs turns on CUDA graph replay,
// one-thread runs every C stage on the calling thread, and plan-only compiles
// a training step and exits without running it. HEADROOM_CC, when set, names the C compiler the JIT runs.
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {
using T = std::shared_ptr<Tensor>;
using Clock = std::chrono::steady_clock;

struct Block : nn::Module {
  std::shared_ptr<nn::MultiheadAttention> self_attn;
  std::shared_ptr<nn::Linear> linear1, linear2;
  std::shared_ptr<nn::LayerNorm> norm1, norm2;
  Block(int width, int heads)
      : self_attn(register_module("self_attn", std::make_shared<nn::MultiheadAttention>(width, heads))),
        linear1(register_module("linear1", std::make_shared<nn::Linear>(width, 4 * width))),
        linear2(register_module("linear2", std::make_shared<nn::Linear>(4 * width, width))),
        norm1(register_module("norm1", std::make_shared<nn::LayerNorm>(width))),
        norm2(register_module("norm2", std::make_shared<nn::LayerNorm>(width))) {}
  T forward(const T &x) const {
    auto n = norm1->forward(x);
    auto attended = x + self_attn->forward(n, n, n, nullptr, true);
    return attended + linear2->forward(relu(linear1->forward(norm2->forward(attended))));
  }
};

struct Transformer : nn::Module {
  std::shared_ptr<nn::Embedding> token, position;
  std::vector<std::shared_ptr<Block>> blocks;
  std::shared_ptr<nn::LayerNorm> norm;
  std::shared_ptr<nn::Linear> output;
  T positions;
  Transformer(int vocab, int context, int width, int heads, int layers)
      : token(register_module("token", std::make_shared<nn::Embedding>(vocab, width))),
        position(register_module("position", std::make_shared<nn::Embedding>(context, width))) {
    for (int l = 0; l < layers; ++l)
      blocks.push_back(register_module("block" + std::to_string(l), std::make_shared<Block>(width, heads)));
    norm = register_module("norm", std::make_shared<nn::LayerNorm>(width));
    output = register_module("output", std::make_shared<nn::Linear>(width, vocab));
    std::vector<float> ids(context);
    std::iota(ids.begin(), ids.end(), 0.0f);
    positions = tensor({context}, ids);
  }
  T forward(const T &tokens) const {
    auto x = token->forward(tokens) + position->forward(positions);
    for (const auto &block : blocks)
      x = block->forward(x);
    return output->forward(norm->forward(x));
  }
};

template <class Step> double step_ms(Step &&step) {
  std::vector<double> rounds;
  for (int r = 0; r < 7; ++r) {
    const auto start = Clock::now();
    for (int i = 0; i < 50; ++i)
      step();
    rounds.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() / 50);
  }
  std::sort(rounds.begin(), rounds.end());
  return rounds[3];
}
}

int main(int argc, char **argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const std::string mode = args.size() == 4 ? args[3] : "";
  if ((args.size() != 3 && args.size() != 4) || (args[0] != "cpu" && args[0] != "cuda") ||
      (args[1] != "train" && args[1] != "infer") ||
      (args.size() == 4 && mode != "graphs" && mode != "one-thread" && mode != "plan-only")) {
    std::cerr << "usage: headroom cpu|cuda train|infer <module-cache-dir> [graphs|one-thread|plan-only]\n";
    return 2;
  }
  const bool cuda = args[0] == "cuda", train = args[1] == "train";
  set_compile_search(std::nullopt);
  if (mode == "one-thread")
    set_cpu_threads(1);
  CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
  if (cuda) {
    options.cuda.context = CudaContext::create(0);
    options.cuda.graphs = mode == "graphs";
  } else {
    options.native.compile_cache_directory = args[2];
    if (const char *cc = std::getenv("HEADROOM_CC"))
      options.native.compiler = cc;
  }

  constexpr int vocab = 64, context = 64;
  nn::manual_seed(7);
  Transformer model(vocab, context, 128, 4, 2);
  std::vector<float> ids(context), next(context);
  for (int t = 0; t < context; ++t) {
    ids[t] = float((t * 7) % vocab);
    next[t] = float((t * 7 + 7) % vocab);
  }
  auto x = tensor({context}, ids), y = tensor({context}, next);
  double ms = 0;
  std::ostringstream check;
  check << std::setprecision(9);
  if (train) {
    auto loss = nn::sparse_categorical_crossentropy(model.forward(x), y);
    nn::Adam optimizer(model.parameters(), 0.001f);
    auto step = optimizer.compile(loss, options);
    if (mode == "plan-only") {
      std::cout << args[0] << ",train,0," << std::endl;
      return 0;
    }
    for (int i = 0; i < 3; ++i)
      check << (i ? " " : "") << step();
    ms = step_ms([&] { step(); });
  } else {
    auto logits = jit([&](const TensorList &in) { return TensorList{model.forward(in[0])}; }, options);
    double sum = 0, squares = 0;
    const auto first = logits({x});
    for (float v : first[0]->values()) {
      sum += v;
      squares += double(v) * v;
    }
    check << sum << ' ' << squares;
    for (int i = 0; i < 2; ++i)
      logits({x});
    ms = step_ms([&] { logits({x}); });
  }
  std::cout << args[0] << ',' << args[1] << ',' << ms << ',' << check.str() << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "headroom: " << e.what() << '\n';
  return 1;
}
