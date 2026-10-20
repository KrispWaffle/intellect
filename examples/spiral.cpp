// Classify a three-armed spiral with gradients() and the nn module.
//
// No straight line separates the arms, so softmax regression trained with
// SGD stalls near 50% accuracy, while a small MLP trained with Adam fits them.
// Both models are plain lazy expressions. optim.compile differentiates the
// loss and compiles every kernel once; each step() is one full-batch update.
// At the end both models classify a grid of points and their decision
// regions are drawn side by side.
#include "intellect.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
constexpr int classes = 3, per_class = 100, points = classes * per_class;
constexpr int hidden = 32, steps = 1000;
constexpr int width = 40, height = 20; // terminal cells are about twice as tall as wide

struct Spiral {
  std::vector<float> x; // [points, 2]
  std::vector<float> y; // [points], class indices
};

// Arm c sweeps the angle 4c..4c+4 while the radius grows from 0 to 1.
Spiral make_spiral(std::mt19937 &rng) {
  std::normal_distribution<float> noise(0.0f, 0.2f);
  Spiral s{std::vector<float>(points * 2), std::vector<float>(points)};
  for (int c = 0; c < classes; c++)
    for (int i = 0; i < per_class; i++) {
      int row = c * per_class + i;
      float r = static_cast<float>(i) / (per_class - 1);
      float angle = 4.0f * (c + r) + noise(rng);
      s.x[row * 2] = r * std::sin(angle);
      s.x[row * 2 + 1] = r * std::cos(angle);
      s.y[row] = static_cast<float>(c);
    }
  return s;
}

struct SoftmaxRegression {
  TensorPtr w = nn::kaiming_uniform({2, classes});
  TensorPtr b = zeros({classes});

  TensorPtr operator()(const TensorPtr &x) const { return matmul(x, w) + b; }
  std::vector<TensorPtr> parameters() const { return {w, b}; }
};

struct MLP {
  TensorPtr l1 = nn::kaiming_uniform({2, hidden});
  TensorPtr b1 = zeros({hidden});
  TensorPtr l2 = nn::kaiming_uniform({hidden, classes});
  TensorPtr b2 = zeros({classes});

  TensorPtr operator()(const TensorPtr &x) const {
    return matmul(relu(matmul(x, l1) + b1), l2) + b2;
  }
  std::vector<TensorPtr> parameters() const { return {l1, b1, l2, b2}; }
};

// Fraction of rows whose label has the largest logit.
TensorPtr accuracy(const TensorPtr &logits, const TensorPtr &labels) {
  int rows = logits->shape[0];
  std::vector<float> ids(classes);
  std::iota(ids.begin(), ids.end(), 0.0f);
  auto one_hot = equal(reshape(labels, {rows, 1}), tensor({classes}, ids));
  auto hits = one_hot * equal(logits, max(logits, {1}, true));
  return sum(hits) / tensor(static_cast<float>(rows));
}

template <class Model>
float train(const std::string &name, const Model &model, nn::Optimizer &optim,
            const TensorPtr &x, const TensorPtr &y) {
  auto step = optim.compile(nn::sparse_categorical_crossentropy(model(x), y));
  for (int i = 0; i < steps; i++) {
    float loss = step();
    if (i % 200 == 0 || i == steps - 1)
      std::printf("%-20s step %4d  loss %.4f\n", name.c_str(), i, loss);
  }
  return Kernel::compile(accuracy(model(x), y), Device::cpu()).run().at(0);
}

// The predicted class of every grid cell, row by row, as a character.
template <class Model>
std::vector<std::string> decision_map(const Model &model) {
  std::vector<float> coords;
  for (int row = 0; row < height; row++)
    for (int col = 0; col < width; col++) {
      coords.push_back(-1.0f + 2.0f * (col + 0.5f) / width);
      coords.push_back(1.0f - 2.0f * (row + 0.5f) / height);
    }
  auto grid = tensor({width * height, 2}, coords);
  auto logits = Kernel::compile(model(grid), Device::cpu()).run();

  const char marks[classes] = {'.', '+', 'o'};
  std::vector<std::string> lines(height);
  for (int cell = 0; cell < width * height; cell++) {
    const float *row = &logits[cell * classes];
    int best = 0;
    for (int c = 1; c < classes; c++)
      if (row[c] > row[best])
        best = c;
    lines[cell / width] += marks[best];
  }
  return lines;
}
} // namespace

int main() {
  try {
    nn::manual_seed(0);
    std::mt19937 rng(0);
    Spiral data = make_spiral(rng);
    auto x = tensor({points, 2}, data.x);
    auto y = tensor({points}, data.y);

    SoftmaxRegression linear;
    nn::SGD sgd(linear.parameters(), 0.5f);
    float linear_accuracy = train("softmax regression", linear, sgd, x, y);

    MLP mlp;
    nn::Adam adam(mlp.parameters(), 0.01f);
    float mlp_accuracy = train("MLP", mlp, adam, x, y);

    auto left = decision_map(linear), right = decision_map(mlp);
    char left_title[64];
    std::snprintf(left_title, sizeof left_title, "softmax regression: %.1f%%",
                  100 * linear_accuracy);
    std::printf("\n%-*s   MLP: %.1f%%\n", width, left_title, 100 * mlp_accuracy);
    for (int row = 0; row < height; row++)
      std::printf("%s   %s\n", left[row].c_str(), right[row].c_str());

    if (!(mlp_accuracy >= 0.95f) || !(mlp_accuracy > linear_accuracy + 0.2f)) {
      std::cout << "The MLP did not separate the spiral\n";
      return 1;
    }
    std::cout << "The MLP separated the spiral\n";
  } catch (const std::exception &e) {
    std::cerr << "spiral: " << e.what() << '\n';
    return 1;
  }
}
