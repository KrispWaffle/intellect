#ifndef NN_HPP
#define NN_HPP

#include "runtime/execution.hpp"
#include "runtime/function.hpp"
#include "runtime/c_export.hpp"
#include "frontend/tensor.hpp"
#include "frontend/state_dict.hpp"
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <source_location>
#include <span>
#include <string>
#include <vector>

namespace nn {
using ::TensorPtr;

namespace detail {
class Draws;
}

// A seeded mt19937_64 stream. Each call that draws from a generator holds its
// lock for all of its draws, so threads may share one; give each thread its
// own generator when the order of their draws must repeat.
class Generator {
public:
  explicit Generator(std::uint64_t seed = 0) : seed(seed), engine(seed) {}
  Generator(const Generator &) = delete;
  Generator &operator=(const Generator &) = delete;
  void manual_seed(std::uint64_t seed);
  // The seed and the number of draws since it, each as four 16-bit limbs,
  // least significant first: {"seed": [4], "offset": [4]}. Loading reseeds
  // and skips offset draws, so the generator continues as the saved one
  // would. A dict with other keys, shapes or limbs throws
  // std::invalid_argument and leaves the generator unchanged.
  StateDict state_dict() const;
  void load_state_dict(const StateDict &);

private:
  friend class detail::Draws;
  mutable std::mutex mutex;
  std::uint64_t seed, offset = 0;
  std::mt19937_64 engine;
};

// The generator every random function uses unless it is given another one.
Generator &default_generator();
// default_generator().manual_seed(seed).
void manual_seed(std::uint64_t seed);
TensorPtr uniform(std::vector<int> shape, float low = 0.0f, float high = 1.0f,
                  Generator &generator = default_generator());
TensorPtr rand(std::vector<int> shape, Generator &generator = default_generator());
// Box-Muller in double from uniform's generator. std must be nonnegative.
TensorPtr normal(std::vector<int> shape, float mean = 0.0f, float std = 1.0f,
                 Generator &generator = default_generator());
TensorPtr randn(std::vector<int> shape, Generator &generator = default_generator());
// torch.nn.init's initializers. The shape is a weight [out, in] as in
// nn::Linear, or a convolution weight [out, in / groups, kernel...] whose fans
// are those channels times the kernel's element count. Other ranks throw.
// kaiming_* take a leaky_relu negative slope a and need fan_in > 0.
TensorPtr kaiming_uniform(std::vector<int> shape, float a = 0.01f,
                          Generator &generator = default_generator());
TensorPtr kaiming_normal(std::vector<int> shape, float a = 0.01f,
                         Generator &generator = default_generator());
TensorPtr xavier_uniform(std::vector<int> shape, float gain = 1.0f,
                         Generator &generator = default_generator());
TensorPtr xavier_normal(std::vector<int> shape, float gain = 1.0f,
                        Generator &generator = default_generator());

// The element count of the distinct tensors in parameters.
std::int64_t parameter_count(const std::vector<TensorPtr> &parameters);

// Copies rows of whole datasets into fixed-shape batch inputs, as a DataLoader
// with drop_last. data[i] holds one example per row of its first axis, and
// batch[i] is an ARRAY [B, ...] with the same trailing shape. An epoch is
// size() batches, visiting rows in a new order drawn from generator when
// shuffle is true and in row order otherwise. generator must outlive this.
class Batches {
public:
  Batches(std::vector<TensorPtr> data, std::vector<TensorPtr> batch, bool shuffle = true,
          Generator &generator = default_generator());
  // Fills batch with the next B rows, starting a new epoch after size() calls.
  void next();
  int size() const { return batches; }
  // The current epoch's row order and how many of its batches next() has
  // filled: {"order": [rows], "position": []}. Each epoch shuffles the last
  // one's order, so save this with the generator's state_dict. state_dict
  // throws std::length_error past 2^24 rows, which float32 cannot count.
  // Loading an order that is not a permutation of the rows, or a position
  // outside [0, size()], throws std::invalid_argument and changes nothing.
  StateDict state_dict() const;
  void load_state_dict(const StateDict &);

private:
  std::vector<TensorPtr> data, batch;
  bool shuffle;
  Generator *generator;
  std::vector<int> order;
  int batches, position = 0;
};

// Checks gradients(loss, inputs) against central differences (f(x + step) -
// f(x - step)) / (2 step) of the one-element loss, element by element, and
// throws std::runtime_error naming the first element where they differ by more
// than tolerance * max(1, |numeric|). inputs are ARRAY tensors; their values
// are restored afterwards. The default step balances the differences'
// truncation error against float32 rounding, which grows as the step shrinks.
void gradcheck(const TensorPtr &loss, const std::vector<TensorPtr> &inputs,
               const CompileOptions &options = {}, float step = 3e-3f,
               float tolerance = 2e-3f);

// Shift by the detached max along axis, so large inputs cannot overflow exp. As
// in PyTorch, a row whose max is infinite or NaN gives NaN, and an empty axis
// gives an empty result.
TensorPtr log_softmax(const TensorPtr &x, int axis = -1);
TensorPtr softmax(const TensorPtr &x, int axis = -1);
// log(sum(exp(x), axis)), shifted by the max along axis when it is finite. As in
// PyTorch, a row holding NaN gives NaN, otherwise an all -inf row gives -inf and
// a row holding +inf gives +inf. An empty axis gives -inf.
TensorPtr logsumexp(const TensorPtr &x, int axis = -1, bool keepdims = false);
// 1 / (1 + exp(-x)), evaluated through exp(-|x|) so that no forward or
// backward step overflows for finite x.
TensorPtr sigmoid(const TensorPtr &x);
// x * sigmoid(x). Its gradient is not finite once x times the upstream
// gradient overflows float32.
TensorPtr silu(const TensorPtr &x);
// 0.5 x (1 + erf(x / sqrt(2))), PyTorch's default gelu. Its gradient is NaN
// once x / 2 times the upstream gradient overflows float32.
TensorPtr gelu(const TensorPtr &x);
// 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), PyTorch's
// gelu(approximate="tanh"). Its gradient is NaN once x * x overflows float32.
TensorPtr gelu_tanh(const TensorPtr &x);
// x where x > 0, else negative_slope * x, as torch.nn.functional.leaky_relu, so
// NaN stays NaN and -0 gives negative_slope * -0. The gradient is 1 where x > 0
// and negative_slope elsewhere, including at 0 and at NaN.
TensorPtr leaky_relu(const TensorPtr &x, float negative_slope = 0.01f);
// torch.nn.functional.layer_norm: normalizes over the trailing axes that
// normalized_shape names, with the biased variance, then multiplies by weight
// and adds bias when they are not null. Both must have shape normalized_shape.
TensorPtr layer_norm(const TensorPtr &x, const std::vector<int> &normalized_shape,
                     const TensorPtr &weight = nullptr, const TensorPtr &bias = nullptr,
                     float eps = 1e-5f);
// torch.nn.functional.rms_norm: x / sqrt(mean(x^2) + eps) * weight over the
// trailing axes that normalized_shape names. eps nullopt is float32's epsilon.
TensorPtr rms_norm(const TensorPtr &x, const std::vector<int> &normalized_shape,
                   const TensorPtr &weight = nullptr, std::optional<float> eps = std::nullopt);
// MLX's affine dequantization: element j of q [..., n] times scales[..., j /
// group] plus biases[..., j / group], in float32, where q holds codes such as a
// U4 ARRAY and scales and biases [..., n / group] one value per group of group
// consecutive elements. Null biases add nothing, which makes it NVFP4's and
// MXFP8's block scaling: E2M1 codes with E4M3 scales in groups of 16, and E4M3
// values with E8M0 scales in groups of 32. A gather table or matmul
// operand that is an expression takes a stage of its own that stores float32,
// so gather q, scales and biases and dequantize the gathered rows, which keeps
// the table packed; a reduction such as sum(dequantize(...) * x, {1}) reads
// the codes as it goes.
TensorPtr dequantize(const TensorPtr &q, const TensorPtr &scales, const TensorPtr &biases, int group);
// torch.nn.functional.dropout. In training with 0 < p < 1 it is x * mask,
// where mask is 0 where stateless_uniform(seed, x's shape) < p and 1 / (1 - p)
// elsewhere. The kernel computes it. seed is a new one-element ARRAY that
// takes a draw from default_generator(), and its resample takes another, so
// optimizer steps mask each call anew and the generator's state_dict holds
// the masks to come. p = 1 gives x * 0, and p = 0 or !training returns x. p
// outside [0, 1] throws std::invalid_argument.
TensorPtr dropout(const TensorPtr &x, float p = 0.5f, bool training = true);

// A spatial argument of conv2d and the 2D pools, as PyTorch's int or pair: one
// value for both axes, or {height, width}.
struct Size2 {
  Size2(int both) : height(both), width(both) {}
  Size2(int height, int width) : height(height), width(width) {}
  int height, width;
};
// torch.nn.functional.conv2d with zero padding: x [N, C, H, W] and weight
// [out, C / groups, kH, kW] give [N, out, OH, OW], with bias [out] added when
// it is not null. Each output is one sum from +0 of input times weight over
// the group's input channels, then kernel rows, then kernel columns. The
// gradients come from the convolution's own rule (see docs/operations.md),
// so no schedule stores the products.
TensorPtr conv2d(const TensorPtr &x, const TensorPtr &weight, const TensorPtr &bias = nullptr,
                 Size2 stride = 1, Size2 padding = 0, Size2 dilation = 1, int groups = 1);
// torch.nn.functional.max_pool2d and avg_pool2d over x [N, C, H, W]; without
// stride, the stride is kernel_size. Padding is at most half the kernel.
// max_pool2d keeps a window's first maximum and gives it the gradient, as
// PyTorch does, and a NaN in the window gives NaN.
TensorPtr max_pool2d(const TensorPtr &x, Size2 kernel_size);
TensorPtr max_pool2d(const TensorPtr &x, Size2 kernel_size, Size2 stride, Size2 padding = 0,
                     Size2 dilation = 1, bool ceil_mode = false);
TensorPtr avg_pool2d(const TensorPtr &x, Size2 kernel_size);
TensorPtr avg_pool2d(const TensorPtr &x, Size2 kernel_size, Size2 stride, Size2 padding = 0,
                     bool ceil_mode = false, bool count_include_pad = true);
// How a loss combines its per-element (or per-row) values, as PyTorch's
// reduction="mean", "sum" and "none".
enum class Reduction { Mean, Sum, None };
// torch.nn.functional's losses. mse_loss, l1_loss, huber_loss and
// binary_cross_entropy_with_logits take an input and a target of the same
// shape; None returns that shape. huber_loss's delta must be positive.
TensorPtr mse_loss(const TensorPtr &input, const TensorPtr &target,
                   Reduction reduction = Reduction::Mean);
TensorPtr l1_loss(const TensorPtr &input, const TensorPtr &target,
                  Reduction reduction = Reduction::Mean);
TensorPtr huber_loss(const TensorPtr &input, const TensorPtr &target,
                     Reduction reduction = Reduction::Mean, float delta = 1.0f);
TensorPtr binary_cross_entropy_with_logits(const TensorPtr &logits, const TensorPtr &target,
                                           Reduction reduction = Reduction::Mean);
// The class losses take N > 0 rows; None returns one value per row [N].
// cross_entropy takes target probabilities [N, C], smoothed toward 1 / C by
// label_smoothing in [0, 1].
TensorPtr cross_entropy(const TensorPtr &logits, const TensorPtr &probabilities,
                        Reduction reduction = Reduction::Mean, float label_smoothing = 0.0f);
// labels [N] hold class indices as floats. A label that is not an integer in
// [0, C) gives NaN, unless it equals ignore_index: such rows give 0, and Mean
// divides by the rows that are not ignored.
TensorPtr nll_loss(const TensorPtr &log_probs, const TensorPtr &labels,
                   Reduction reduction = Reduction::Mean,
                   std::optional<int> ignore_index = std::nullopt);
// nll_loss(log_softmax(logits, 1), labels, ...), as torch.nn.functional.cross_entropy
// with class indices.
TensorPtr sparse_categorical_crossentropy(const TensorPtr &logits, const TensorPtr &labels,
                                          Reduction reduction = Reduction::Mean,
                                          std::optional<int> ignore_index = std::nullopt);

// Closed forms of PyTorch's LinearLR, CosineAnnealingLR and StepLR. `step`
// counts the updates already taken, like a scheduler's last_epoch; assign the
// result to an optimizer's lr before the next update. All compute in double.
float linear_lr(float base_lr, int step, int total_steps,
                float start_factor = 1.0f / 3.0f, float end_factor = 1.0f);
float cosine_annealing_lr(float base_lr, int step, int t_max, float eta_min = 0.0f);
// base_lr * gamma^(step / step_size), with integer division.
float step_lr(float base_lr, int step, int step_size, float gamma = 0.1f);

class Optimizer;

namespace detail {
struct Assignment {
  TensorPtr target;
  TensorPtr value;
};

class StepState {
public:
  explicit StepState(bool resident_capable = true);
  virtual ~StepState() = default;
  StepState(const StepState &) = delete;
  StepState &operator=(const StepState &) = delete;
  void check() const;
  void prepare();
  void prepare_resident();
  void commit() noexcept;
  void rollback() noexcept;
  void acquire_resident();
  void check_resident() const;
  void mark_host_current() noexcept;
  void restore_host_checkpoint();
  void release_resident() noexcept;
  bool host_current() const noexcept { return host_current_; }
  virtual std::vector<TensorPtr> step_inputs() const { return {}; }
  virtual void refresh_inputs() {}

protected:
  bool resident() const noexcept { return resident_; }
  void check_host_writable() const;
  void check_host_readable() const;
  virtual void check_owner() const {}
  virtual void on_prepare() {}
  virtual void on_commit() noexcept {}
  virtual void on_rollback() noexcept {}
  virtual void on_checkpoint() noexcept {}
  virtual void on_restore_checkpoint() noexcept {}

private:
  bool resident_capable_, resident_ = false, host_current_ = true;
  bool pending_ = false, pending_resident_ = false;
  void prepare(bool resident);
};

class BuiltinState;

struct TrainingRecipe {
  TensorPtr loss;
  std::vector<TensorPtr> parameters, gradients, step_inputs;
  std::vector<TensorPtr> resampled;
  std::vector<Assignment> materialized;
  std::vector<Assignment> updates;
  std::vector<std::string> update_labels;
  std::vector<size_t> update_parameter_indices;
  std::shared_ptr<StepState> state;
  bool owns_optimizer_state = false;
  int accumulation_steps = 1;
};

TrainingRecipe prepare_recipe(Optimizer &, const TensorPtr &loss,
                              bool materialize_gradients);
void recipe_compiled(const TrainingRecipe &) noexcept;
CompiledFunction step_function(const TrainingRecipe &, const CompileOptions &, bool resident);
bool overlaps(std::span<const float> a, std::span<const float> b);
}

// Returns the loss from before the update. Steps compiled from exact SGD, Adam,
// AdamW or RMSprop instances retain the optimizer state. Custom subclass hooks require a live
// optimizer and reject expired owners before execution; before_update() runs
// before the step reads any array, and every array's shape and storage is
// checked before the hook and again after it. Calls are not concurrent.
class TrainStep {
public:
  ~TrainStep();
  TrainStep(TrainStep &&) noexcept;
  TrainStep &operator=(TrainStep &&) noexcept;
  float operator()();

private:
  friend class Optimizer;
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit TrainStep(std::unique_ptr<Impl>) noexcept;
};

class Optimizer {
public:
  explicit Optimizer(std::vector<TensorPtr> parameters);
  virtual ~Optimizer() = default;
  Optimizer(const Optimizer &) = delete;
  Optimizer &operator=(const Optimizer &) = delete;

  TrainStep compile(const TensorPtr &loss,
                    const CompileOptions &options = Device::cpu(),
                    std::source_location where = std::source_location::current());
  const std::vector<TensorPtr> &parameters() const { return params; }
  // Global-norm clipping before each update, as torch.nn.utils.clip_grad_norm_:
  // every gradient is scaled by min(1, max_grad_norm / (norm + 1e-6)). Read when
  // a step is compiled; infinity compiles no clipping.
  float max_grad_norm = std::numeric_limits<float>::infinity();
  // Sum gradients over this many calls and update on every last one, as
  // backward() without zero_grad() before each optimizer.step(). Read when a
  // step is compiled; built-in optimizers only, and every step compiled from
  // one optimizer must use the same value.
  int accumulation_steps = 1;
  // Gradients summed since the last update, in parameter order, and the number
  // of calls they cover. Empty and 0 without accumulation. Host arrays, which a
  // resident session updates on download_state().
  const std::vector<TensorPtr> &accumulated_gradients() const;
  int microsteps() const;
  // torch.optim's state_dict() for one parameter group, flattened with dots:
  // state.<i>.<name> for parameter i and param_groups.0.<name>, including
  // params, the indices 0 to n - 1. SGD, Adam, AdamW and RMSprop with one
  // parameter group only; others throw std::logic_error. Both throw
  // std::logic_error mid-accumulation, state_dict() while a resident
  // session's state differs from the host's, and load_state_dict() while a
  // resident session owns the state. state_dict() returns copies,
  // with step count 0 and zero buffers before the first update.
  // load_state_dict() checks every key, shape and value before it copies
  // anything into the existing state arrays. It restores lr; the other
  // hyperparameters are compiled into the kernels, so a different value
  // throws std::invalid_argument. A dict without state.* keys loads as fresh
  // state, as PyTorch saves before the first step.
  virtual StateDict state_dict() const;
  virtual void load_state_dict(const StateDict &);

protected:
  using Assignment = detail::Assignment;
  virtual std::vector<Assignment> assignments(const TensorPtr &parameter,
                                              const TensorPtr &gradient) = 0;
  virtual void before_update() {}

private:
  friend class TrainStep;
  friend class SGD;
  friend class Adam;
  friend class RMSprop;
  friend detail::TrainingRecipe detail::prepare_recipe(Optimizer &, const TensorPtr &, bool);
  std::vector<TensorPtr> params;
  std::shared_ptr<void> lifetime;
  std::shared_ptr<detail::StepState> execution_state;
};

// One step of a built-in optimizer on loss, as compile() runs it, for
// export_c(). Its result is "loss", from before the update. Its state is each
// parameter i as param_<i> and the optimizer's own arrays for it, such as
// Adam's moments or the gradient sum of accumulation_steps > 1, as
// param_<i>_state_<k> in the order the step updates them. Its inputs are the
// scalars a TrainStep sets before each call:
//   lr, or lr_<g> for group g: the learning rate
//   correction1, correction2 (Adam, AdamW): float(1 / (1 - pow(beta, t))) in
//     double, for update t = 1, 2, ... and beta b1 or b2
//   apply (accumulation_steps > 1): 1 on each call that updates the
//     parameters, 0 on the calls that only add their gradients
//   seed_<k>: each dropout's one-element key, a positive normal float; a new
//     key gives a new mask
// The caller adds its own inputs, such as the batch. Fixes accumulation_steps
// as compile() does. A custom optimizer throws std::invalid_argument.
CProgram step_program(Optimizer &optimizer, const TensorPtr &loss);

// torch.optim.SGD without dampening: d = g + weight_decay * p, then with
// momentum b = momentum * b + d and d = b, or d + momentum * b for Nesterov.
// Momentum adds one buffer per parameter; momentum 0 and weight_decay 0 keep
// plain SGD.
//
// Each built-in optimizer also takes torch.optim's param groups: groups[g]
// trains at lr[g], and parameters() is the groups joined in order.
class SGD : public Optimizer {
  std::shared_ptr<detail::BuiltinState> state;

public:
  explicit SGD(std::vector<TensorPtr> parameters, float lr = 0.001f, float momentum = 0.0f,
               float weight_decay = 0.0f, bool nesterov = false);
  SGD(std::vector<std::vector<TensorPtr>> groups, std::vector<float> lr, float momentum = 0.0f,
      float weight_decay = 0.0f, bool nesterov = false);
  // Group 0's rate, lrs()[0]. Rates are read on every host or resident step;
  // changing them does not recompile. The group count is fixed.
  float &lr;
  std::span<float> lrs();
  std::span<const float> lrs() const;
  // Momentum buffers in parameter order, empty without momentum. A resident
  // session updates them on download_state().
  const std::vector<TensorPtr> &momentum_buffer() const { return buffers; }
  // state.<i>.momentum_buffer when momentum is nonzero; param_groups.0.lr,
  // momentum, dampening (always 0), weight_decay and nesterov (0 or 1).
  StateDict state_dict() const override;
  void load_state_dict(const StateDict &) override;

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;

private:
  float momentum, weight_decay;
  bool nesterov;
  std::vector<TensorPtr> buffers;
};

class Adam : public Optimizer {
  struct State;
  std::shared_ptr<State> state;

public:
  // betas is {b1, b2}, one argument as in torch.optim, so that a weight decay
  // written in PyTorch's position does not compile as b1.
  explicit Adam(std::vector<TensorPtr> parameters, float lr = 0.001f,
                std::pair<float, float> betas = {0.9f, 0.999f}, float eps = 1e-8f);
  Adam(std::vector<std::vector<TensorPtr>> groups, std::vector<float> lr,
       std::pair<float, float> betas = {0.9f, 0.999f}, float eps = 1e-8f);
  // As SGD's.
  float &lr;
  std::span<float> lrs();
  std::span<const float> lrs() const;
  std::int64_t steps() const;
  // First and second moments in parameter order, as host arrays. A resident
  // session updates them on download_state().
  const std::vector<TensorPtr> &exp_avg() const;
  const std::vector<TensorPtr> &exp_avg_sq() const;
  // state.<i>.step (rank 0, the same for every parameter), state.<i>.exp_avg,
  // state.<i>.exp_avg_sq; param_groups.0.lr, betas ([2]), eps and
  // weight_decay (AdamW's, 0 for Adam).
  StateDict state_dict() const override;
  void load_state_dict(const StateDict &) override;

protected:
  Adam(std::vector<std::vector<TensorPtr>> groups, std::vector<float> lr,
       std::pair<float, float> betas, float eps, float weight_decay);
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;
  void before_update() override;

private:
  float b1, b2, eps;
  float weight_decay;
};

// torch.optim.AdamW: before Adam's update, every parameter is multiplied by
// 1 - lr * weight_decay, with its group's lr read on every step. Like PyTorch,
// weight_decay 0 skips the factor, so the step is Adam's.
class AdamW : public Adam {
public:
  explicit AdamW(std::vector<TensorPtr> parameters, float lr = 0.001f,
                 std::pair<float, float> betas = {0.9f, 0.999f}, float eps = 1e-8f,
                 float weight_decay = 0.01f);
  AdamW(std::vector<std::vector<TensorPtr>> groups, std::vector<float> lr,
        std::pair<float, float> betas = {0.9f, 0.999f}, float eps = 1e-8f,
        float weight_decay = 0.01f);
};

// torch.optim.RMSprop: d = g + weight_decay * p, v = alpha * v + (1 - alpha) * d^2,
// s = sqrt(v) + eps, or sqrt(v - a^2) + eps with centered's a = alpha * a +
// (1 - alpha) * d. Then b = momentum * b + d / s and p -= lr * b, or without
// momentum p -= lr * d / s. Buffers start at zero, as in PyTorch.
class RMSprop : public Optimizer {
  std::shared_ptr<detail::BuiltinState> state;

public:
  explicit RMSprop(std::vector<TensorPtr> parameters, float lr = 0.01f, float alpha = 0.99f,
                   float eps = 1e-8f, float weight_decay = 0.0f, float momentum = 0.0f,
                   bool centered = false);
  RMSprop(std::vector<std::vector<TensorPtr>> groups, std::vector<float> lr, float alpha = 0.99f,
          float eps = 1e-8f, float weight_decay = 0.0f, float momentum = 0.0f,
          bool centered = false);
  // As SGD's.
  float &lr;
  std::span<float> lrs();
  std::span<const float> lrs() const;
  // State in parameter order, as host arrays. momentum_buffer() is empty without
  // momentum and grad_avg() unless centered. A resident session updates them on
  // download_state().
  const std::vector<TensorPtr> &square_avg() const { return square_avgs; }
  const std::vector<TensorPtr> &momentum_buffer() const { return buffers; }
  const std::vector<TensorPtr> &grad_avg() const { return grad_avgs; }
  // state.<i>.step (rank 0, the same for every parameter), state.<i>.square_avg,
  // momentum_buffer when momentum is nonzero and grad_avg when centered;
  // param_groups.0.lr, alpha, eps, weight_decay, momentum and centered (0 or 1).
  StateDict state_dict() const override;
  void load_state_dict(const StateDict &) override;

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override;
  void before_update() override;

private:
  float alpha, eps, weight_decay, momentum;
  bool centered;
  std::vector<TensorPtr> square_avgs, buffers, grad_avgs;
};
}

#endif
