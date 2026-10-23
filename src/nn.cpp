#include "nn.hpp"
#include "autograd.hpp"
#include "graph.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace nn {
namespace {
std::mt19937_64 &generator() {
  static std::mt19937_64 engine(0);
  return engine;
}

// Not std::uniform_real_distribution, so seeds give the same values everywhere.
float unit() {
  return static_cast<float>(generator()() >> 40) * 0x1p-24f;
}

TensorPtr scalar_array(float value) {
  return tensor(std::vector<int>{}, std::vector<float>{value});
}
} // namespace

void manual_seed(std::uint64_t seed) { generator().seed(seed); }

TensorPtr uniform(std::vector<int> shape, float low, float high) {
  std::vector<float> values(checked_numel(shape));
  for (float &value : values)
    value = low + (high - low) * unit();
  return tensor(std::move(shape), std::move(values));
}

TensorPtr rand(std::vector<int> shape) { return uniform(std::move(shape)); }

TensorPtr kaiming_uniform(std::vector<int> shape, float a) {
  if (shape.size() < 2)
    throw std::invalid_argument("kaiming_uniform: shape needs at least two "
                                "dimensions, not " + shape_to_str(shape));
  long long fan_in = 1;
  for (size_t d = 0; d + 1 < shape.size(); d++)
    fan_in *= shape[d];
  if (fan_in <= 0)
    throw std::invalid_argument("kaiming_uniform: fan_in must be positive");
  float bound = std::sqrt(6.0f / ((1.0f + a * a) * static_cast<float>(fan_in)));
  return uniform(std::move(shape), -bound, bound);
}

TensorPtr log_softmax(const TensorPtr &x, int axis) {
  if (!x)
    throw std::invalid_argument("log_softmax: input is null");
  auto shifted = x - max(x, {axis}, true);
  return shifted - log(sum(exp(shifted), {axis}, true));
}

TensorPtr sparse_categorical_crossentropy(const TensorPtr &logits,
                                          const TensorPtr &labels) {
  if (!logits || !labels)
    throw std::invalid_argument("sparse_categorical_crossentropy: null input");
  if (logits->shape.size() != 2 || labels->shape.size() != 1 ||
      labels->shape[0] != logits->shape[0] || logits->shape[0] == 0)
    throw std::invalid_argument(
        "sparse_categorical_crossentropy: expected logits [N, C] and labels "
        "[N] with N > 0, got " + shape_to_str(logits->shape) + " and " +
        shape_to_str(labels->shape));
  int rows = logits->shape[0], classes = logits->shape[1];
  std::vector<float> indices(classes);
  for (int c = 0; c < classes; c++)
    indices[c] = static_cast<float>(c);
  auto one_hot = equal(reshape(labels, {rows, 1}), tensor({classes}, indices));
  return sum(one_hot * log_softmax(logits, 1)) /
         tensor(-static_cast<float>(rows));
}

TrainStep::TrainStep(Optimizer *optimizer, Kernel loss) noexcept
    : optimizer(optimizer), loss(std::move(loss)) {}

float TrainStep::operator()() {
  viz::Scope scope("train step");
  float value = loss.run().at(0);
  for (size_t i = 0; i < gradient_kernels.size(); i++)
    gradient_kernels[i].run_into(gradient_buffers[i]->values());
  optimizer->before_update();
  // Outputs may not alias inputs, and every update reads the old state.
  for (auto &update : updates)
    update.kernel.run_into(update.next);
  for (auto &update : updates)
    std::copy(update.next.begin(), update.next.end(),
              update.target->values().begin());
  return value;
}

Optimizer::Optimizer(std::vector<TensorPtr> parameters)
    : params(std::move(parameters)) {
  std::unordered_set<const Tensor *> seen;
  for (const auto &p : params) {
    if (!p || p->op != Op::ARRAY)
      throw std::invalid_argument("Optimizer: parameters must be ARRAY tensors");
    if (!seen.insert(p.get()).second)
      throw std::invalid_argument("Optimizer: parameter listed twice");
  }
}

TrainStep Optimizer::compile(const TensorPtr &loss,
                             const CompileOptions &options) {
  viz::Scope compiling("optimizer compile");
  auto compile = [&](const TensorPtr &output, const std::string &label) {
    viz::Scope scope(label);
    return Kernel::compile(output, options);
  };
  TrainStep step(this, compile(loss, "loss"));
  auto grads = gradients(loss, params);
  for (size_t i = 0; i < params.size(); i++) {
    std::string param = "param " + std::to_string(i);
    step.gradient_kernels.push_back(compile(grads[i], param + " grad"));
    step.gradient_buffers.push_back(zeros(params[i]->shape));
    int update = 0;
    for (auto &[target, value] :
         assignments(params[i], step.gradient_buffers.back())) {
      if (!target || target->op != Op::ARRAY || !value ||
          value->shape != target->shape)
        throw std::logic_error("Optimizer: assignment does not match its target");
      step.updates.push_back(
          {target, compile(value, param + " update " + std::to_string(update++)),
           std::vector<float>(target->numel)});
    }
  }
  return step;
}

SGD::SGD(std::vector<TensorPtr> parameters, float lr)
    : Optimizer(std::move(parameters)), lr(lr) {}

std::vector<Optimizer::Assignment> SGD::assignments(const TensorPtr &parameter,
                                                    const TensorPtr &gradient) {
  return {{parameter, parameter - gradient * tensor(lr)}};
}

Adam::Adam(std::vector<TensorPtr> parameters, float lr, float b1, float b2,
           float eps)
    : Optimizer(std::move(parameters)), lr(lr), b1(b1), b2(b2), eps(eps),
      correction1(scalar_array(1.0f)), correction2(scalar_array(1.0f)) {
  for (const auto &p : this->parameters()) {
    m.push_back(zeros(p->shape));
    v.push_back(zeros(p->shape));
  }
}

std::vector<Optimizer::Assignment>
Adam::assignments(const TensorPtr &parameter, const TensorPtr &gradient) {
  const auto &ps = parameters();
  size_t i = std::find(ps.begin(), ps.end(), parameter) - ps.begin();
  auto next_m = m[i] * tensor(b1) + gradient * tensor(1.0f - b1);
  auto next_v = v[i] * tensor(b2) + gradient * gradient * tensor(1.0f - b2);
  auto next_p = parameter - tensor(lr) * (next_m * correction1) /
                                (sqrt(next_v * correction2) + tensor(eps));
  return {{m[i], next_m}, {v[i], next_v}, {parameter, next_p}};
}

void Adam::before_update() {
  t++;
  correction1->values()[0] =
      static_cast<float>(1.0 / (1.0 - std::pow(double(b1), t)));
  correction2->values()[0] =
      static_cast<float>(1.0 / (1.0 - std::pow(double(b2), t)));
}
} // namespace nn
