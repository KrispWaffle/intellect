#ifndef NN_HPP
#define NN_HPP

#include "execution.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <memory>
#include <vector>

// Building blocks for training small models: initializers, losses and
// optimizers. Everything here builds ordinary lazy expressions; training
// steps compile them with Kernel::compile.
namespace nn {
using TensorPtr = std::shared_ptr<Tensor>;

// Seeds the generator behind rand, uniform and kaiming_uniform. The sequence
// for a seed is the same on every platform.
void manual_seed(std::uint64_t seed);
// ARRAY tensors with elements uniform in [low, high).
TensorPtr uniform(std::vector<int> shape, float low = 0.0f, float high = 1.0f);
TensorPtr rand(std::vector<int> shape);
// Weights for x @ W: uniform in [-bound, bound] with
// bound = sqrt(6 / ((1 + a^2) * fan_in)), where fan_in is the product of every
// dimension but the last (the input size of an [in, out] matrix).
TensorPtr kaiming_uniform(std::vector<int> shape, float a = 0.01f);

// log(softmax(x)) along axis, computed as x - max - log(sum(exp(x - max))).
TensorPtr log_softmax(const TensorPtr &x, int axis = -1);
// Mean negative log-likelihood of logits [N, C] against labels [N], which hold
// class indices stored as floats. A label outside [0, C) contributes 0.
TensorPtr sparse_categorical_crossentropy(const TensorPtr &logits,
                                          const TensorPtr &labels);

class Optimizer;

// A compiled training step: one kernel for the loss, one per gradient and one
// per updated buffer. Each call reads the current inputs and parameters,
// updates the parameters (and optimizer state) in place and returns the loss
// from before the update. The optimizer must outlive the step.
class TrainStep {
public:
  float operator()();

private:
  friend class Optimizer;
  struct Update {
    TensorPtr target; // ARRAY overwritten after every update kernel ran
    Kernel kernel;
    std::vector<float> next;
  };
  Optimizer *optimizer = nullptr;
  Kernel loss;
  std::vector<Kernel> gradient_kernels;
  std::vector<TensorPtr> gradient_buffers;
  std::vector<Update> updates;
  TrainStep(Optimizer *optimizer, Kernel loss) noexcept;
};

class Optimizer {
public:
  // Parameters must be distinct ARRAY tensors.
  explicit Optimizer(std::vector<TensorPtr> parameters);
  virtual ~Optimizer() = default;
  Optimizer(const Optimizer &) = delete;
  Optimizer &operator=(const Optimizer &) = delete;

  // Differentiates loss (one element) with respect to every parameter and
  // compiles the step. Inputs such as a batch are read on every call, so
  // write new data into their values() between steps.
  TrainStep compile(const TensorPtr &loss,
                    const CompileOptions &options = Device::cpu());
  const std::vector<TensorPtr> &parameters() const { return params; }

protected:
  struct Assignment {
    TensorPtr target; // ARRAY to overwrite
    TensorPtr value;  // its next value, read from the current state
  };
  // The assignments for one parameter. gradient is an ARRAY holding the
  // current gradient when the step runs.
  virtual std::vector<Assignment> assignments(const TensorPtr &parameter,
                                              const TensorPtr &gradient) = 0;
  // Runs after the gradients, before the update kernels, on every step.
  virtual void before_update() {}

private:
  friend class TrainStep;
  std::vector<TensorPtr> params;
};

// p -= lr * g
class SGD : public Optimizer {
public:
  explicit SGD(std::vector<TensorPtr> parameters, float lr = 0.001f);

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;

private:
  float lr;
};

// Adam with bias correction (Kingma and Ba). Step t updates
//   m = b1 m + (1 - b1) g,  v = b2 v + (1 - b2) g^2,
//   p -= lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps).
class Adam : public Optimizer {
public:
  explicit Adam(std::vector<TensorPtr> parameters, float lr = 0.001f,
                float b1 = 0.9f, float b2 = 0.999f, float eps = 1e-8f);
  // Steps taken so far, shared by every step compiled from this optimizer.
  int steps() const { return t; }

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;
  void before_update() override;

private:
  float lr, b1, b2, eps;
  int t = 0;
  // 1 / (1 - b^t), rewritten before every update so kernels never recompile.
  TensorPtr correction1, correction2;
  std::vector<TensorPtr> m, v;
};
} // namespace nn

#endif
