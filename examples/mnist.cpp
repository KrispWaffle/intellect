// Train a two-layer MLP on MNIST with Adam.
//   examples/mnist DIR   one epoch on the uncompressed MNIST IDX files in DIR
//   examples/mnist       10 steps on one random batch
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

// 784 pixels -> 128 hidden units -> 10 classes.
nn::Sequential mlp() {
  return {std::make_shared<nn::Linear>(784, 128), relu, std::make_shared<nn::Linear>(128, 10)};
}

int random_batch(Device device) {
  auto model = mlp();
  nn::Adam optim(model.parameters(), 0.001f);
  auto x = nn::rand({4, 1, 28, 28});
  auto y = tensor({4}, {2, 4, 3, 7});
  auto logits = model.forward(flatten(x, 1));
  auto step = optim.compile(nn::sparse_categorical_crossentropy(logits, y), device);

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
  std::vector<unsigned char> images;
  std::vector<unsigned char> labels;
  int size() const { return static_cast<int>(labels.size()); }
};

Split load(const std::string &dir, const std::string &prefix) {
  Split s{read_idx(dir + "/" + prefix + "-images-idx3-ubyte", 2051, {28, 28}),
          read_idx(dir + "/" + prefix + "-labels-idx1-ubyte", 2049, {})};
  if (s.images.size() != s.labels.size() * 784)
    throw std::runtime_error(prefix + " images and labels disagree in count");
  return s;
}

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

int train(const std::string &dir, Device device) {
  constexpr int batch = 128, eval_batch = 1000;
  Split train_set = load(dir, "train"), test_set = load(dir, "t10k");

  auto model = mlp();
  nn::Adam optim(model.parameters(), 0.001f);
  auto x = zeros({batch, 1, 28, 28});
  auto y = zeros({batch});
  auto step = optim.compile(nn::sparse_categorical_crossentropy(model.forward(flatten(x, 1)), y), device);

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

  auto test_x = zeros({eval_batch, 1, 28, 28});
  auto test_y = zeros({eval_batch});
  auto logits = model.forward(flatten(test_x, 1));
  std::vector<float> classes(10);
  std::iota(classes.begin(), classes.end(), 0.0f);
  auto one_hot = equal(reshape(test_y, {eval_batch, 1}), tensor({10}, classes));
  auto correct = sum(one_hot * equal(logits, max(logits, {1}, true)));
  Kernel count = Kernel::compile(correct, device);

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
    // Use the GPU when CUDA is available, otherwise the CPU.
    auto device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();
    return argc == 2 ? train(argv[1], device) : random_batch(device);
  } catch (const std::exception &e) {
    std::cerr << "mnist: " << e.what() << '\n';
    return 1;
  }
}
