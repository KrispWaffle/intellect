// What the compile search (#97) costs and gains on a transformer: one row per
// process, for an Adam training step (Optimizer::compile) or an inference
// program (jit() of the logits), on the CPU with C or LLVM or on CUDA, with
// the switch off or on. With C and CUDA each is one program; with LLVM each
// output is a kernel of many stages. The model is examples/training/transformer.cpp's at context 64, width
// 128, 4 heads and 2 layers.
//   intellect compile_search.cpp cpu|llvm|cuda train|infer off|on <cache-dir>
// <cache-dir> holds the JIT's module cache and, with the switch on, the
// schedule cache, so a second process given the same directory is a later
// run. compile_s is the time from building the step to its first result,
// which includes the search; step_ms is the median of 5 rounds of 20 steps,
// after 3 warm-up steps. searched, cache_hits and measured are the compile
// search's tally (compile_search_tally()).
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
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
  for (int i = 0; i < 3; ++i)
    step();
  std::vector<double> rounds;
  for (int r = 0; r < 5; ++r) {
    const auto start = Clock::now();
    for (int i = 0; i < 20; ++i)
      step();
    rounds.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count() / 20);
  }
  std::sort(rounds.begin(), rounds.end());
  return rounds[2];
}
} // namespace

int main(int argc, char **argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  if (args.size() != 4 || (args[0] != "cpu" && args[0] != "llvm" && args[0] != "cuda") ||
      (args[1] != "train" && args[1] != "infer") || (args[2] != "off" && args[2] != "on")) {
    std::cerr << "usage: compile_search cpu|llvm|cuda train|infer off|on <cache-dir>\n";
    return 2;
  }
  const bool cuda = args[0] == "cuda", train = args[1] == "train";
  const std::filesystem::path cache = args[3];
  if (args[2] == "on") {
    ScheduleSearchOptions search;
    search.cache_directory = cache / "schedules";
    set_compile_search(search);
  } else {
    set_compile_search(std::nullopt);
  }
  CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
  if (cuda)
    options.cuda.context = CudaContext::create(0);
  else
    options.native.compile_cache_directory = cache / "modules";
  if (args[0] == "llvm")
    options.backend = Backend::LLVM;

  constexpr int vocab = 64, context = 64;
  nn::manual_seed(7);
  Transformer model(vocab, context, 128, 4, 2);
  std::vector<float> ids(context), next(context);
  for (int t = 0; t < context; ++t) {
    ids[t] = float((t * 7) % vocab);
    next[t] = float((t * 7 + 7) % vocab);
  }
  auto x = tensor({context}, ids), y = tensor({context}, next);
  double compile_s = 0, ms = 0;
  if (train) {
    auto loss = nn::sparse_categorical_crossentropy(model.forward(x), y);
    nn::Adam optimizer(model.parameters(), 0.001f);
    const auto start = Clock::now();
    auto step = optimizer.compile(loss, options);
    step();
    compile_s = std::chrono::duration<double>(Clock::now() - start).count();
    ms = step_ms([&] { step(); });
  } else {
    auto logits = jit([&](const TensorList &in) { return TensorList{model.forward(in[0])}; }, options);
    const auto start = Clock::now();
    logits({x});
    compile_s = std::chrono::duration<double>(Clock::now() - start).count();
    ms = step_ms([&] { logits({x}); });
  }
  const auto tally = compile_search_tally();
  std::cout << args[0] << ',' << args[1] << ',' << args[2] << ',' << compile_s << ',' << ms << ','
            << tally.searched << ',' << tally.cache_hits << ',' << tally.measured << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "compile_search: " << e.what() << '\n';
  return 1;
}
