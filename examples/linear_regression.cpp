// Train a linear regression model with full-batch gradient descent.
//
// Each training step is two compiled kernels, one per parameter:
//   r      = X @ W + b - y
//   W_next = W - lr * (2/N) * X^T @ r
//   b_next = b - lr * 2 * mean(r)
// They are compiled once; every step rebinds the current W and b and writes
// the next values into a second buffer. The library has no transpose, so X^T
// is passed in as its own input (the data is fixed, so it is built once).
#include "intellect.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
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
  std::vector<float> x;  // [rows, features]
  std::vector<float> xt; // [features, rows]
  std::vector<float> y;  // [rows, 1]
};

// y = x . true_weights + true_bias + noise, with x uniform in [-1, 1].
Dataset make_dataset(int rows, std::mt19937 &rng) {
  std::uniform_real_distribution<float> feature(-1.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.05f);
  Dataset data{std::vector<float>(rows * features),
               std::vector<float>(features * rows), std::vector<float>(rows)};
  for (int i = 0; i < rows; ++i) {
    float target = true_bias + noise(rng);
    for (int j = 0; j < features; ++j) {
      float value = feature(rng);
      data.x[i * features + j] = value;
      data.xt[j * rows + i] = value;
      target += value * true_weights[j];
    }
    data.y[i] = target;
  }
  return data;
}

std::shared_ptr<Tensor> input(std::vector<int> shape, std::vector<float> values) {
  return std::make_shared<Tensor>(std::move(shape), std::move(values));
}

// Binds values to every argument generated for parameter.
void bind_parameter(Kernel &kernel, const std::shared_ptr<Tensor> &parameter,
                    std::span<const float> values) {
  bool found = false;
  for (const auto &binding : kernel.generated().bindings)
    if (binding.role == BufferRole::Input && binding.input == parameter) {
      kernel.bind_input(binding.argument_index, values);
      found = true;
    }
  if (!found)
    throw std::runtime_error("kernel has no binding for a parameter");
}

float scalar(const Kernel &kernel) { return kernel.run().at(0); }
} // namespace

int main() {
  try {
    std::mt19937 rng(7);
    Dataset train = make_dataset(train_rows, rng);
    Dataset test = make_dataset(test_rows, rng);

    // The tensors' own values are placeholders: every run binds the current
    // parameters. Shapes are what the kernels are compiled for.
    auto w = input({features, 1}, std::vector<float>(features, 0.0f));
    auto b = input({1}, {0.0f});

    auto x = input({train_rows, features}, train.x);
    auto xt = input({features, train_rows}, train.xt);
    auto y = input({train_rows, 1}, train.y);
    auto residual = matmul(x, w) + b - y;

    auto next_w = w - matmul(xt, residual) * tensor(learning_rate * 2.0f / train_rows);
    auto next_b = b - mean(residual) * tensor(learning_rate * 2.0f);
    auto train_mse = mean(residual * residual);

    auto test_x = input({test_rows, features}, test.x);
    auto test_y = input({test_rows, 1}, test.y);
    auto test_error = matmul(test_x, w) + b - test_y;
    auto test_mse = mean(test_error * test_error);

    Kernel step_w = Kernel::compile(next_w, Device::cpu());
    Kernel step_b = Kernel::compile(next_b, Device::cpu());
    Kernel train_loss = Kernel::compile(train_mse, Device::cpu());
    Kernel test_loss = Kernel::compile(test_mse, Device::cpu());

    // Double-buffer the parameters: a kernel's output must not overlap the
    // inputs it reads, so each step reads one buffer and writes the other.
    std::vector<float> weights[2] = {std::vector<float>(features, 0.0f),
                                     std::vector<float>(features)};
    std::vector<float> bias[2] = {{0.0f}, {0.0f}};
    int current = 0;
    auto bind_parameters = [&](Kernel &kernel) {
      bind_parameter(kernel, w, weights[current]);
      bind_parameter(kernel, b, bias[current]);
    };

    std::cout << "Training on " << train_rows << " rows, " << features
              << " features\n";
    for (int step = 0; step <= steps; ++step) {
      if (step % 30 == 0 || step == steps) {
        bind_parameters(train_loss);
        std::printf("step %4d  train mse %.6f\n", step, scalar(train_loss));
      }
      if (step == steps)
        break;
      bind_parameters(step_w);
      bind_parameters(step_b);
      step_w.run_into(weights[1 - current]);
      step_b.run_into(bias[1 - current]);
      current = 1 - current;
    }

    bind_parameters(test_loss);
    const float held_out = scalar(test_loss);
    std::printf("test mse %.6f\n", held_out);

    bool close = std::fabs(bias[current][0] - true_bias) < 0.05f;
    std::printf("%-8s %8s %8s\n", "param", "learned", "true");
    for (int j = 0; j < features; ++j) {
      std::printf("w[%d]     %8.4f %8.4f\n", j, weights[current][j], true_weights[j]);
      close = close && std::fabs(weights[current][j] - true_weights[j]) < 0.05f;
    }
    std::printf("b        %8.4f %8.4f\n", bias[current][0], true_bias);
    if (!close || !(held_out < 0.01f)) {
      std::cout << "Model did not converge\n";
      return 1;
    }
    std::cout << "Recovered the true weights\n";
  } catch (const std::exception &e) {
    std::cerr << "linear_regression: " << e.what() << '\n';
    return 1;
  }
}
