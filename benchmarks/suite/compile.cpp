#include "training.hpp"
#include <optional>

namespace {
double transformer_step(bench::Run &run) {
  CompileOptions options = run.device();
  if (run.device() == Device::cpu()) options.native.compile_cache_directory.clear();
  host::check_transformer_step(run, options);
  host::Transformer model;
  std::optional<nn::TrainStep> step;
  float loss[1];
  return run.seconds(
      loss, [&] { step.emplace(model.optim.compile(model.loss, options)); },
      [&](std::span<float> out) {
        out[0] = (*step)();
        step.reset();
      },
      {1, 5});
}

constexpr bench::Workload workloads[]{
    {"transformer-step", "s", bench::Better::lower, transformer_step},
};
}

int main(int argc, char **argv) { return bench::main("compile", workloads, argc, argv); }
