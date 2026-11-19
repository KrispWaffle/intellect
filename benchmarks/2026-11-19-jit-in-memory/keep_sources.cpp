// Keeps the sources of jit_latency.cpp's kernel and train workloads:
//   intellect keep_sources.cpp WORK_ROOT
#include "intellect.hpp"
#include "../../examples/training/transformer.hpp"
int main(int argc, char **argv) {
  transformer::Config config;
  nn::manual_seed(7);
  transformer::Transformer model(30, config);
  auto x = zeros({1, 16}), y = zeros({1, 16});
  auto logits = model.forward(reshape(x, {16}));
  auto loss = nn::sparse_categorical_crossentropy(logits, reshape(y, {16}));
  JitOptions o; o.keep_artifacts = true; o.shared_library = true; o.work_root = argv[1]; o.compile_cache_directory.clear();
  JitKernel::compile(generate(logits), o).run();
  CompileOptions c{Device::cpu()}; c.native = o;
  nn::Adam opt(model.parameters(), 0.002f);
  opt.compile(loss, c)();
}
