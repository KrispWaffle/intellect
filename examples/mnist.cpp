// Train a two-layer MLP on MNIST with Adam.
//
//   examples/mnist DIR   trains one epoch on the IDX files in DIR
//                        (train-images-idx3-ubyte, train-labels-idx1-ubyte,
//                        t10k-images-idx3-ubyte, t10k-labels-idx1-ubyte,
//                        uncompressed) and reports test accuracy.
//   examples/mnist       runs 10 steps on one random batch, no data needed.
//
// The model, loss and optimizer are lazy expressions. optim.compile turns
// them into kernels once; every step then reads whatever the input tensors
// hold, so feeding a batch is a copy into x->values() and y->values().
#include "intellect.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;

struct LinearNet {
  TensorPtr l1 = nn::kaiming_uniform({784, 128});
  TensorPtr l2 = nn::kaiming_uniform({128, 10});

  TensorPtr operator()(const TensorPtr &x) const {
    return matmul(relu(matmul(flatten(x, 1), l1)), l2);
  }
};

// The tinygrad loop: one fixed random batch, the loss should fall.
int random_batch() {
  LinearNet model;
  nn::Adam optim({model.l1, model.l2}, 0.001f);
  auto x = nn::rand({4, 1, 28, 28});
  auto y = tensor({4}, {2, 4, 3, 7});
  auto step = optim.compile(nn::sparse_categorical_crossentropy(model(x), y));

  float first = 0, last = 0;
  for (int i = 0; i < 10; i++) {
    last = step();
    if (i == 0)
      first = last;
    std::printf("%d %.6f\n", i, last);
  }
  if (!(last < first)) {
    std::cout << "Loss did not decrease\n";
    return 1;
  }
  std::cout << "Loss decreased\n";
  return 0;
}

std::uint32_t big_endian(std::istream &in) {
  unsigned char b[4];
  if (!in.read(reinterpret_cast<char *>(b), 4))
    throw std::runtime_error("truncated IDX header");
  return std::uint32_t(b[0]) << 24 | std::uint32_t(b[1]) << 16 |
         std::uint32_t(b[2]) << 8 | b[3];
}

// IDX bytes after checking the magic number and dimensions.
std::vector<unsigned char> read_idx(const std::string &path,
                                    std::uint32_t magic,
                                    std::vector<std::uint32_t> dims) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + path +
                             " (decompress the .gz files first)");
  if (big_endian(in) != magic)
    throw std::runtime_error(path + " is not an uncompressed IDX file");
  std::size_t count = big_endian(in);
  for (std::uint32_t expected : dims)
    if (big_endian(in) != expected)
      throw std::runtime_error(path + " has unexpected dimensions");
  for (std::uint32_t d : dims)
    count *= d;
  std::vector<unsigned char> bytes(count);
  if (!in.read(reinterpret_cast<char *>(bytes.data()), count))
    throw std::runtime_error(path + " is truncated");
  return bytes;
}

struct Split {
  std::vector<unsigned char> images; // [n, 784]
  std::vector<unsigned char> labels; // [n]
  int size() const { return static_cast<int>(labels.size()); }
};

Split load(const std::string &dir, const std::string &prefix) {
  Split s{read_idx(dir + "/" + prefix + "-images-idx3-ubyte", 2051, {28, 28}),
          read_idx(dir + "/" + prefix + "-labels-idx1-ubyte", 2049, {})};
  if (s.images.size() != s.labels.size() * 784)
    throw std::runtime_error(prefix + " images and labels disagree in count");
  return s;
}

// Copies examples order[first..first+rows) into x (pixels scaled to [0, 1])
// and y.
void fill(const Split &data, const std::vector<int> &order, int first,
          const TensorPtr &x, const TensorPtr &y) {
  auto pixels = x->values();
  auto labels = y->values();
  for (int r = 0; r < static_cast<int>(labels.size()); r++) {
    int i = order[first + r];
    for (int p = 0; p < 784; p++)
      pixels[r * 784 + p] = data.images[i * 784 + p] / 255.0f;
    labels[r] = data.labels[i];
  }
}

int train(const std::string &dir) {
  constexpr int batch = 128, eval_batch = 1000;
  Split train_set = load(dir, "train"), test_set = load(dir, "t10k");

  LinearNet model;
  nn::Adam optim({model.l1, model.l2}, 0.001f);
  auto x = zeros({batch, 1, 28, 28});
  auto y = zeros({batch});
  auto step = optim.compile(nn::sparse_categorical_crossentropy(model(x), y));

  std::vector<int> order(train_set.size());
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937(1));
  int steps = train_set.size() / batch;
  for (int i = 0; i < steps; i++) {
    fill(train_set, order, i * batch, x, y);
    float loss = step();
    if (i % 50 == 0 || i == steps - 1)
      std::printf("step %3d/%d  loss %.4f\n", i, steps, loss);
  }

  // A row counts as correct when its label's logit is the largest.
  auto test_x = zeros({eval_batch, 1, 28, 28});
  auto test_y = zeros({eval_batch});
  auto logits = model(test_x);
  std::vector<float> classes(10);
  std::iota(classes.begin(), classes.end(), 0.0f);
  auto one_hot = equal(reshape(test_y, {eval_batch, 1}), tensor({10}, classes));
  auto correct = sum(one_hot * equal(logits, max(logits, {1}, true)));
  Kernel count = Kernel::compile(correct, Device::cpu());

  std::vector<int> test_order(test_set.size());
  std::iota(test_order.begin(), test_order.end(), 0);
  float right = 0;
  int seen = 0;
  for (; seen + eval_batch <= test_set.size(); seen += eval_batch) {
    fill(test_set, test_order, seen, test_x, test_y);
    right += count.run().at(0);
  }
  std::printf("test accuracy %.2f%% (%d images)\n", 100.0f * right / seen, seen);
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    nn::manual_seed(0);
    if (argc > 2) {
      std::cerr << "usage: mnist [MNIST_DIR]\n";
      return 2;
    }
    return argc == 2 ? train(argv[1]) : random_batch();
  } catch (const std::exception &e) {
    std::cerr << "mnist: " << e.what() << '\n';
    return 1;
  }
}
