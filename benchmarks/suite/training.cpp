#include "training.hpp"
#include "../../examples/training/mnist.hpp"

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using namespace host;

struct Mnist {
  nn::Sequential model = mnist::mlp();
  TensorPtr x, labels;
  nn::Adam optim{model.parameters(), 0.001f};
  nn::TrainStep step;
  Mnist(int batch, Device device)
      : x(nn::rand({batch, 1, 28, 28})), labels(cycling(batch)),
        step(optim.compile(nn::sparse_categorical_crossentropy(model.forward(flatten(x, 1)), labels), device)) {}
  static TensorPtr cycling(int batch) {
    std::vector<float> labels(batch);
    for (int i = 0; i < batch; ++i) labels[i] = float(i % 10);
    return tensor({batch}, labels);
  }
};

double mnist_step(bench::Run &run) {
  {
    Mnist small(4, run.device());
    const auto parameters = small.model.parameters();
    const auto before = bench::snapshot(parameters);
    const auto x = small.x->values();
    Matrix pixels(4, std::vector<double>(784));
    for (size_t i = 0; i < x.size(); ++i) pixels[i / 784][i % 784] = x[i];
    const auto labels = small.labels->values();
    const float want = float(cross_entropy(linear(relu(linear(pixels, before[0], before[1])), before[2], before[3]),
                                           {labels.begin(), labels.end()}));
    float loss = 0;
    {
      bench::PoisonedOutputs poison;
      loss = small.step();
    }
    run.compare("mnist-step-4 loss", {&loss, 1}, {&want, 1}, 1e-4f);
    bench::require_updated(before, parameters, "the checked step");
  }
  Mnist large(128, run.device());
  return 1e3 * run.step_seconds(large.model.parameters(), [&] { return large.step(); });
}

double transformer_step(bench::Run &run) {
  check_transformer_step(run, run.device());
  Transformer large;
  auto step = large.optim.compile(large.loss, run.device());
  return 1e3 * run.step_seconds(large.model.parameters(), [&] { return step(); });
}

constexpr bench::Workload workloads[]{
    {"mnist-step", "ms", bench::Better::lower, mnist_step},
    {"transformer-step", "ms", bench::Better::lower, transformer_step},
};
}

int main(int argc, char **argv) { return bench::main("training", workloads, argc, argv); }
