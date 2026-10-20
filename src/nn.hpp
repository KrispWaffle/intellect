#ifndef NN_HPP
#define NN_HPP

#include "execution.hpp"
#include "tensor.hpp"
#include <cstdint>
#include <memory>
#include <vector>

namespace nn {
using TensorPtr = std::shared_ptr<Tensor>;

void manual_seed(std::uint64_t seed);
TensorPtr uniform(std::vector<int> shape, float low = 0.0f, float high = 1.0f);
TensorPtr rand(std::vector<int> shape);
// fan_in is the product of every dimension but the last, as for x @ W.
TensorPtr kaiming_uniform(std::vector<int> shape, float a = 0.01f);

TensorPtr log_softmax(const TensorPtr &x, int axis = -1);
// labels [N] hold class indices as floats.
TensorPtr sparse_categorical_crossentropy(const TensorPtr &logits,
                                          const TensorPtr &labels);

class Optimizer;

// Returns the loss from before the update. The optimizer must outlive it.
class TrainStep {
public:
  float operator()();

private:
  friend class Optimizer;
  struct Update {
    TensorPtr target;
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
  explicit Optimizer(std::vector<TensorPtr> parameters);
  virtual ~Optimizer() = default;
  Optimizer(const Optimizer &) = delete;
  Optimizer &operator=(const Optimizer &) = delete;

  TrainStep compile(const TensorPtr &loss,
                    const CompileOptions &options = Device::cpu());
  const std::vector<TensorPtr> &parameters() const { return params; }

protected:
  struct Assignment {
    TensorPtr target;
    TensorPtr value;
  };
  virtual std::vector<Assignment> assignments(const TensorPtr &parameter,
                                              const TensorPtr &gradient) = 0;
  virtual void before_update() {}

private:
  friend class TrainStep;
  std::vector<TensorPtr> params;
};

class SGD : public Optimizer {
public:
  explicit SGD(std::vector<TensorPtr> parameters, float lr = 0.001f);

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;

private:
  float lr;
};

class Adam : public Optimizer {
public:
  explicit Adam(std::vector<TensorPtr> parameters, float lr = 0.001f,
                float b1 = 0.9f, float b2 = 0.999f, float eps = 1e-8f);
  int steps() const { return t; }

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;
  void before_update() override;

private:
  float lr, b1, b2, eps;
  int t = 0;
  // 1 / (1 - b^t), inputs so steps never recompile.
  TensorPtr correction1, correction2;
  std::vector<TensorPtr> m, v;
};
} // namespace nn

#endif
