// Train a linear regression model with full-batch gradient descent.
#include "intellect.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int features = 4;
constexpr int train_rows = 256;
constexpr int test_rows = 64;
constexpr float learning_rate = 0.1f;
constexpr int steps = 300;
const std::vector<float> true_weights{2.0f, -3.0f, 0.5f, 1.5f};
constexpr float true_bias = 0.7f;

struct Dataset {
  std::vector<float> x;
  std::vector<float> y;
};

Dataset make_dataset(int rows, std::mt19937 &rng) {
  std::uniform_real_distribution<float> feature(-1.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.05f);
  Dataset data{std::vector<float>(rows * features), std::vector<float>(rows)};
  for (int i = 0; i < rows; ++i) {
    float target = true_bias + noise(rng);
    for (int j = 0; j < features; ++j) {
      float value = feature(rng);
      data.x[i * features + j] = value;
      target += value * true_weights[j];
    }
    data.y[i] = target;
  }
  return data;
}

std::shared_ptr<Tensor> mse(const std::shared_ptr<Tensor> &prediction,
                            const std::shared_ptr<Tensor> &target) {
  auto error = prediction - target;
  return mean(error * error);
}
} // namespace

int main() {
  try {
    std::mt19937 rng(7);
    Dataset train = make_dataset(train_rows, rng);
    Dataset test = make_dataset(test_rows, rng);

    // Use the GPU when CUDA is available, otherwise the CPU.
    auto device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();

    auto w = zeros({features, 1});
    auto b = zeros({1});
    auto x = tensor({train_rows, features}, train.x);
    auto y = tensor({train_rows, 1}, train.y);
    auto test_x = tensor({test_rows, features}, test.x);
    auto test_y = tensor({test_rows, 1}, test.y);

    // Each step computes the gradients of the training loss and updates w and
    // b in place. The test loss reads their current values on every run.
    nn::SGD sgd({w, b}, learning_rate);
    auto step = sgd.compile(mse(matmul(x, w) + b, y), device);
    auto test_loss = Kernel::compile(mse(matmul(test_x, w) + b, test_y), device);

    std::cout << "Training on " << train_rows << " rows, " << features << " features ("
              << (device == Device::cpu() ? "CPU" : "CUDA") << ")\n";
    for (int i = 0; i < steps; ++i) {
      float loss = step(); // The loss before this step's update.
      if (i % 30 == 0 || i == steps - 1)
        std::printf("step %4d  train mse %.6f\n", i, loss);
    }

    const float held_out = test_loss.run().at(0);
    std::printf("test mse %.6f\n", held_out);

    const auto weights = w->values();
    const float bias = b->values()[0];
    bool close = std::fabs(bias - true_bias) < 0.05f;
    std::printf("%-8s %8s %8s\n", "param", "learned", "true");
    for (int j = 0; j < features; ++j) {
      std::printf("w[%d]     %8.4f %8.4f\n", j, weights[j], true_weights[j]);
      close = close && std::fabs(weights[j] - true_weights[j]) < 0.05f;
    }
    std::printf("b        %8.4f %8.4f\n", bias, true_bias);
    if (!close || !(held_out < 0.01f)) {
      std::cout << "Model did not converge\n";
      return 1;
    }
    std::cout << "Recovered the true weights\n";
  } catch (const std::exception &e) {
    std::cerr << "linear_regression: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
