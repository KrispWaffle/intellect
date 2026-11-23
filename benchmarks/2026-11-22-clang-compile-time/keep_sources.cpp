// Keeps the C sources of the three compile-miss workloads of
// benchmarks/2026-11-19-jit-in-memory, one directory each under WORK_ROOT:
//   intellect keep_sources.cpp WORK_ROOT
// layer: jit() of layer norm then log-softmax over [4, 16]; kernel: the
// two-layer transformer's forward logits; train: its Adam training step.
#include "intellect.hpp"
#include "../../examples/training/transformer.hpp"
#include <filesystem>
#include <iostream>

namespace fs = std::filesystem;

static JitOptions keep(const fs::path &root, const char *name) {
  JitOptions o;
  o.keep_artifacts = true;
  o.work_root = root / name;
  o.compile_cache_directory.clear();
  fs::create_directories(o.work_root);
  return o;
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: keep_sources.cpp WORK_ROOT\n";
    return 2;
  }
  const fs::path root = argv[1];
  {
    auto gain = tensor({16}, std::vector<float>(16, 0.5f));
    CompileOptions c{Device::cpu()};
    c.native = keep(root, "layer");
    auto f = jit([&](const TensorList &in) {
      auto x = in.at(0);
      auto centered = x - mean(x, {-1}, true);
      auto norm = centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f));
      return TensorList{nn::log_softmax(norm * gain)};
    }, c);
    f({zeros({4, 16})});
  }
  transformer::Config config;
  nn::manual_seed(7);
  transformer::Transformer model(30, config);
  auto x = zeros({1, 16}), y = zeros({1, 16});
  auto logits = model.forward(reshape(x, {16}));
  auto loss = nn::sparse_categorical_crossentropy(logits, reshape(y, {16}));
  JitKernel::compile(generate(logits), keep(root, "kernel")).run();
  CompileOptions c{Device::cpu()};
  c.native = keep(root, "train");
  nn::Adam opt(model.parameters(), 0.002f);
  opt.compile(loss, c)();
}
