#include "frontend/nn.hpp"
#include "frontend/autograd.hpp"
#include "compiler/graph.hpp"
#include "cli/source_capture.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <typeinfo>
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

bool empty_axis(const TensorPtr &x, int axis) {
  return x->shape[normalize_axes(x->shape, std::vector<int>{axis})[0]] == 0;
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
  if (empty_axis(x, axis))
    return x;
  auto shifted = x - detach(max(x, {axis}, true));
  return shifted - log(sum(exp(shifted), {axis}, true));
}

TensorPtr softmax(const TensorPtr &x, int axis) {
  if (!x)
    throw std::invalid_argument("softmax: input is null");
  if (empty_axis(x, axis))
    return x;
  auto e = exp(x - detach(max(x, {axis}, true)));
  return e / sum(e, {axis}, true);
}

TensorPtr logsumexp(const TensorPtr &x, int axis, bool keepdims) {
  if (!x)
    throw std::invalid_argument("logsumexp: input is null");
  const float inf = std::numeric_limits<float>::infinity();
  auto axes = normalize_axes(x->shape, std::vector<int>{axis});
  if (x->shape[axes[0]] == 0)
    return expand(tensor(-inf), reduction_shape(x->shape, axes, keepdims));
  auto m = detach(max(x, {axis}, true));
  // Cap +inf so finite neighbors cannot overflow exp during backward.
  auto finite_max = minimum(m, tensor(std::numeric_limits<float>::max()));
  auto shift = where(equal(m, tensor(-inf)), tensor(0.0f), finite_max);
  auto total = sum(exp(x - shift), {axis}, keepdims);
  return log(total) + (keepdims ? shift : reshape(shift, total->shape));
}

TensorPtr sigmoid(const TensorPtr &x) {
  if (!x)
    throw std::invalid_argument("sigmoid: input is null");
  auto negative = less(x, tensor(0.0f));
  // -|x|. -abs(x) would have gradient 0 at x = 0, where sigmoid's is 0.25.
  auto e = exp(where(negative, x, -x));
  auto denominator = tensor(1.0f) + e;
  return where(negative, e / denominator, tensor(1.0f) / denominator);
}

TensorPtr silu(const TensorPtr &x) {
  if (!x)
    throw std::invalid_argument("silu: input is null");
  return x * sigmoid(x);
}

TensorPtr gelu_tanh(const TensorPtr &x) {
  if (!x)
    throw std::invalid_argument("gelu_tanh: input is null");
  const float sqrt_2_over_pi = 0.7978845608f;
  auto inner = tensor(sqrt_2_over_pi) * (x + tensor(0.044715f) * (x * x * x));
  return tensor(0.5f) * x * (tensor(1.0f) + tanh(inner));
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
  // Select instead of multiplying: a masked-out -inf must not become 0 * -inf.
  return sum(where(one_hot, log_softmax(logits, 1), tensor(0.0f))) /
         tensor(-static_cast<float>(rows));
}

float linear_lr(float base_lr, int step, int total_steps, float start_factor,
                float end_factor) {
  if (step < 0 || total_steps <= 0)
    throw std::invalid_argument("linear_lr: need step >= 0 and total_steps > 0");
  if (!(start_factor > 0.0f && start_factor <= 1.0f) ||
      !(end_factor >= 0.0f && end_factor <= 1.0f))
    throw std::invalid_argument(
        "linear_lr: need 0 < start_factor <= 1 and 0 <= end_factor <= 1");
  const double progress = static_cast<double>(std::min(step, total_steps)) / total_steps;
  return static_cast<float>(
      base_lr * (start_factor + (double(end_factor) - start_factor) * progress));
}

float cosine_annealing_lr(float base_lr, int step, int t_max, float eta_min) {
  if (step < 0 || t_max <= 0)
    throw std::invalid_argument("cosine_annealing_lr: need step >= 0 and t_max > 0");
  const double pi = 3.14159265358979323846;
  return static_cast<float>(eta_min + (double(base_lr) - eta_min) *
                                          (1.0 + std::cos(pi * step / t_max)) / 2.0);
}

float step_lr(float base_lr, int step, int step_size, float gamma) {
  if (step < 0 || step_size <= 0)
    throw std::invalid_argument("step_lr: need step >= 0 and step_size > 0");
  return static_cast<float>(base_lr * std::pow(double(gamma), step / step_size));
}

namespace detail {
StepState::StepState(bool resident_capable) : resident_capable_(resident_capable) {}

void StepState::check() const {
  check_owner();
  if (resident_)
    throw std::logic_error("Optimizer: state belongs to an active resident session");
  if (pending_)
    throw std::logic_error("Optimizer: an update is already pending");
}

void StepState::check_resident() const {
  check_owner();
  if (!resident_)
    throw std::logic_error("Optimizer: no resident session owns this state");
}

void StepState::prepare(bool resident) {
  if (resident) check_resident();
  else check();
  if (pending_)
    throw std::logic_error("Optimizer: an update is already pending");
  pending_ = true;
  pending_resident_ = resident;
  try {
    refresh_inputs();
    on_prepare();
  } catch (...) {
    rollback();
    throw;
  }
}

void StepState::prepare() { prepare(false); }
void StepState::prepare_resident() { prepare(true); }

void StepState::commit() noexcept {
  if (!pending_) return;
  on_commit();
  if (pending_resident_) host_current_ = false;
  pending_ = false;
}

void StepState::rollback() noexcept {
  if (!pending_) return;
  on_rollback();
  pending_ = false;
}

void StepState::acquire_resident() {
  check();
  if (!resident_capable_)
    throw std::logic_error(
        "Optimizer: resident execution requires a built-in SGD, Adam, AdamW or RMSprop");
  on_checkpoint();
  resident_ = true;
  host_current_ = true;
}

void StepState::mark_host_current() noexcept {
  if (!resident_ || pending_) return;
  on_checkpoint();
  host_current_ = true;
}

void StepState::restore_host_checkpoint() {
  check_resident();
  if (pending_)
    throw std::logic_error("Optimizer: cannot restore a checkpoint during an update");
  on_restore_checkpoint();
  host_current_ = true;
}

void StepState::release_resident() noexcept {
  if (!resident_) return;
  rollback();
  on_restore_checkpoint();
  resident_ = false;
  host_current_ = true;
}

// Learning rates and gradient accumulation shared by the built-in optimizers.
// Compiled steps share this state, so they keep the last rates after their
// optimizer is destroyed.
class BuiltinState : public StepState {
public:
  BuiltinState(const std::vector<std::vector<TensorPtr>> &groups, std::vector<float> lr)
      : rates(std::move(lr)) {
    if (groups.empty() || groups.size() != rates.size())
      throw std::invalid_argument("Optimizer: need one learning rate per parameter group, "
                                  "and at least one group");
    for (size_t g = 0; g < groups.size(); ++g) {
      learning_rates.push_back(scalar_array(rates[g]));
      group_of.insert(group_of.end(), groups[g].size(), g);
    }
  }
  std::vector<TensorPtr> step_inputs() const override { return learning_rates; }
  void fix_accumulation(int steps) noexcept { accumulation = steps; }
  void refresh_inputs() override {
    for (size_t g = 0; g < rates.size(); ++g)
      learning_rates[g]->values()[0] = rates[g];
  }
  const TensorPtr &learning_rate(size_t parameter) const {
    return learning_rates[group_of[parameter]];
  }
  // The first successfully compiled step fixes the count, because all steps
  // share one microstep counter and one set of accumulated gradients.
  void check_accumulation(int steps) const {
    if (steps < 1)
      throw std::invalid_argument("Optimizer: accumulation_steps must be positive");
    if (accumulation && steps != accumulation)
      throw std::logic_error("Optimizer: accumulation_steps changed after the first compile");
  }
  const std::vector<TensorPtr> &sums(const std::vector<TensorPtr> &parameters) {
    if (accumulated.empty())
      for (const auto &p : parameters)
        accumulated.push_back(zeros(p->shape));
    return accumulated;
  }
  // Whether the pending call applies the update rather than only accumulating.
  bool updating() const noexcept { return next_microsteps == 0; }
  std::vector<float> rates;
  // 1 on the call that updates, 0 on calls that only accumulate.
  TensorPtr apply = scalar_array(1.0f);
  std::vector<TensorPtr> accumulated;
  int accumulation = 0, microsteps = 0;

protected:
  void on_prepare() override {
    next_microsteps = microsteps + 1 < accumulation ? microsteps + 1 : 0;
    *apply_value = updating() ? 1.0f : 0.0f;
  }
  void on_commit() noexcept override { microsteps = next_microsteps; }
  void on_checkpoint() noexcept override { checkpoint_microsteps = microsteps; }
  void on_restore_checkpoint() noexcept override { microsteps = checkpoint_microsteps; }

private:
  std::vector<TensorPtr> learning_rates;
  // Group index of each parameter, in parameters() order.
  std::vector<size_t> group_of;
  float *apply_value = apply->values().data();
  int next_microsteps = 0, checkpoint_microsteps = 0;
};
} // namespace detail

namespace {
class LegacyStepState : public detail::StepState {
public:
  LegacyStepState(std::weak_ptr<void> lifetime, std::function<void()> before)
      : StepState(false), lifetime(std::move(lifetime)), before(std::move(before)) {}
private:
  std::weak_ptr<void> lifetime;
  std::function<void()> before;
  void check_owner() const override {
    if (lifetime.expired())
      throw std::logic_error("Optimizer: custom optimizer no longer exists");
  }
  void on_prepare() override { check_owner(); before(); }
};

using Groups = std::vector<std::vector<TensorPtr>>;

std::vector<TensorPtr> join(const Groups &groups) {
  std::vector<TensorPtr> parameters;
  for (const auto &group : groups)
    parameters.insert(parameters.end(), group.begin(), group.end());
  return parameters;
}

size_t index_of(const std::vector<TensorPtr> &parameters, const TensorPtr &parameter) {
  return std::find(parameters.begin(), parameters.end(), parameter) - parameters.begin();
}

struct PendingUpdate {
  detail::StepState &state;
  ~PendingUpdate() { state.rollback(); }
};

std::span<float> update_storage(const TensorPtr &target, const Kernel &kernel) {
  const auto &output = kernel.generated().bindings.back();
  if (target->op != Op::ARRAY || target->shape != output.shape ||
      target->numel < 0 || static_cast<size_t>(target->numel) != output.numel ||
      target->strides != contiguous_strides(target->shape) ||
      !std::holds_alternative<float *>(target->data))
    throw std::invalid_argument("Optimizer: update target storage changed after compile");
  float *data = std::get<float *>(target->data);
  if (!data && output.numel)
    throw std::invalid_argument("Optimizer: update target has no storage");
  return {data, output.numel};
}
} // namespace

TrainStep::TrainStep(std::shared_ptr<detail::StepState> state, Kernel loss) noexcept
    : state(std::move(state)), loss(std::move(loss)) {}

float TrainStep::operator()() {
  viz::Scope scope("train step");
  if (!state)
    throw std::logic_error("Optimizer: TrainStep was moved from");
  state->check();
  std::vector<std::span<float>> destinations;
  destinations.reserve(updates.size());
  for (const auto &update : updates)
    destinations.push_back(update_storage(update.target, update.kernel));
  float value = loss.run().at(0);
  for (auto &[buffer, kernel] : materialized)
    kernel.run_into(buffer->values());
  PendingUpdate pending{*state};
  state->prepare();
  // A legacy subclass hook may have changed target metadata. Validate every
  // destination before executing updates or committing any target.
  for (size_t i = 0; i < updates.size(); ++i)
    destinations[i] = update_storage(updates[i].target, updates[i].kernel);
  // Outputs may not alias inputs, and every update reads the old state.
  for (auto &update : updates)
    update.kernel.run_into(update.next);
  for (size_t i = 0; i < updates.size(); ++i)
    std::copy(updates[i].next.begin(), updates[i].next.end(), destinations[i].begin());
  state->commit();
  return value;
}

Optimizer::Optimizer(std::vector<TensorPtr> parameters)
    : params(std::move(parameters)), lifetime(std::make_shared<int>(0)),
      execution_state(std::make_shared<detail::StepState>()) {
  std::unordered_set<const Tensor *> seen;
  for (const auto &p : params) {
    if (!p || p->op != Op::ARRAY)
      throw std::invalid_argument("Optimizer: parameters must be ARRAY tensors");
    if (!seen.insert(p.get()).second)
      throw std::invalid_argument("Optimizer: parameter listed twice");
  }
}

detail::TrainingRecipe detail::prepare_recipe(Optimizer &optimizer,
                                              const TensorPtr &loss,
                                              bool materialize_gradients) {
  TrainingRecipe recipe;
  recipe.loss = loss;
  recipe.parameters = optimizer.params;
  recipe.owns_optimizer_state = typeid(optimizer) == typeid(SGD) ||
                                typeid(optimizer) == typeid(Adam) ||
                                typeid(optimizer) == typeid(AdamW) ||
                                typeid(optimizer) == typeid(RMSprop);
  BuiltinState *builtin = nullptr;
  if (recipe.owns_optimizer_state) {
    builtin = static_cast<BuiltinState *>(optimizer.execution_state.get());
    builtin->check_accumulation(optimizer.accumulation_steps);
    recipe.accumulation_steps = optimizer.accumulation_steps;
    recipe.state = optimizer.execution_state;
  } else {
    if (optimizer.accumulation_steps != 1)
      throw std::invalid_argument(
          "Optimizer: gradient accumulation requires a built-in SGD, Adam, AdamW or RMSprop");
    // Built-in subclasses may override before_update(), so only exact built-in
    // types bypass the legacy virtual hook. No callback owns a dangling owner.
    recipe.state = std::make_shared<LegacyStepState>(optimizer.lifetime,
        [&optimizer] {
          optimizer.before_update();
          optimizer.execution_state->refresh_inputs();
        });
  }
  recipe.gradients = gradients(loss, recipe.parameters);
  std::vector<TensorPtr> used = recipe.gradients;
  if (materialize_gradients)
    for (size_t i = 0; i < used.size(); ++i) {
      used[i] = zeros(recipe.parameters[i]->shape);
      recipe.materialized.push_back({used[i], recipe.gradients[i]});
    }
  // Updates see the sum of earlier microsteps' gradients and this call's.
  const bool accumulating = builtin && optimizer.accumulation_steps > 1;
  if (accumulating)
    for (size_t i = 0; i < used.size(); ++i)
      used[i] = builtin->sums(recipe.parameters)[i] + used[i];
  const std::vector<TensorPtr> sums = used;
  const float max_norm = optimizer.max_grad_norm;
  if (std::isnan(max_norm) || max_norm < 0)
    throw std::invalid_argument("Optimizer: max_grad_norm must be nonnegative");
  if (max_norm != std::numeric_limits<float>::infinity() && !used.empty()) {
    // torch.nn.utils.clip_grad_norm_ with its epsilon; minimum keeps a NaN
    // coefficient, as clamp does. The norm is computed once for all updates.
    TensorPtr squares;
    for (const auto &gradient : used)
      squares = squares ? squares + sum(gradient * gradient) : sum(gradient * gradient);
    TensorPtr scale = minimum(tensor(max_norm) / (sqrt(squares) + tensor(1e-6f)), tensor(1.0f));
    if (materialize_gradients) {
      auto buffer = zeros({});
      recipe.materialized.push_back({buffer, scale});
      scale = buffer;
    }
    for (auto &gradient : used)
      gradient = gradient * scale;
  }
  for (size_t i = 0; i < recipe.parameters.size(); ++i) {
    size_t index = 0;
    for (auto assignment : optimizer.assignments(recipe.parameters[i], used[i])) {
      if (!assignment.target || assignment.target->op != Op::ARRAY ||
          !assignment.value || assignment.value->shape != assignment.target->shape)
        throw std::logic_error("Optimizer: assignment does not match its target");
      // Calls that only accumulate keep every optimizer target unchanged.
      if (accumulating)
        assignment.value = where(builtin->apply, assignment.value, assignment.target);
      recipe.updates.push_back(std::move(assignment));
      recipe.update_labels.push_back("param " + std::to_string(i) + " update " +
                                     std::to_string(index++));
    }
    if (accumulating) {
      recipe.updates.push_back({builtin->accumulated[i],
                                where(builtin->apply, tensor(0.0f), sums[i])});
      recipe.update_labels.push_back("param " + std::to_string(i) + " accumulated gradient");
    }
  }
  if (builtin) {
    recipe.step_inputs = builtin->step_inputs();
    if (accumulating) recipe.step_inputs.push_back(builtin->apply);
  }
  return recipe;
}

void detail::recipe_compiled(const TrainingRecipe &recipe) noexcept {
  if (recipe.owns_optimizer_state)
    static_cast<BuiltinState &>(*recipe.state).fix_accumulation(recipe.accumulation_steps);
}

TrainStep Optimizer::compile(const TensorPtr &loss,
                             const CompileOptions &options, std::source_location where) {
  source_capture::Site site(where);
  viz::Scope compiling("optimizer compile");
  auto compile = [&](const TensorPtr &output, const std::string &label) {
    viz::Scope scope(label);
    return Kernel::compile(output, options);
  };
  auto loss_kernel = compile(loss, "loss");
  auto recipe = detail::prepare_recipe(*this, loss, true);
  TrainStep step(recipe.state, std::move(loss_kernel));
  for (size_t i = 0; i < recipe.materialized.size(); i++) {
    const auto &[buffer, value] = recipe.materialized[i];
    const std::string label = i < recipe.gradients.size()
                                  ? "param " + std::to_string(i) + " grad" : "gradient clip scale";
    step.materialized.push_back({buffer, compile(value, label)});
  }
  for (size_t i = 0; i < recipe.updates.size(); ++i) {
    auto &[target, value] = recipe.updates[i];
    step.updates.push_back({target, compile(value, recipe.update_labels[i]),
                            std::vector<float>(target->numel)});
  }
  detail::recipe_compiled(recipe);
  return step;
}

SGD::SGD(std::vector<TensorPtr> parameters, float lr, float momentum, float weight_decay,
         bool nesterov)
    : SGD(Groups{std::move(parameters)}, std::vector<float>{lr}, momentum, weight_decay,
          nesterov) {}

SGD::SGD(Groups groups, std::vector<float> lr, float momentum, float weight_decay, bool nesterov)
    : Optimizer(join(groups)),
      state(std::make_shared<detail::BuiltinState>(groups, std::move(lr))),
      lr(state->rates[0]), momentum(momentum), weight_decay(weight_decay), nesterov(nesterov) {
  if (!(std::isfinite(momentum) && momentum >= 0.0f) ||
      !(std::isfinite(weight_decay) && weight_decay >= 0.0f))
    throw std::invalid_argument("SGD: momentum and weight_decay must be finite and nonnegative");
  if (nesterov && momentum == 0.0f)
    throw std::invalid_argument("SGD: Nesterov momentum requires momentum > 0");
  if (momentum != 0.0f)
    for (const auto &p : params)
      buffers.push_back(zeros(p->shape));
  execution_state = state;
}

std::span<float> SGD::lrs() { return state->rates; }
std::span<const float> SGD::lrs() const { return state->rates; }

std::vector<Optimizer::Assignment> SGD::assignments(const TensorPtr &parameter,
                                                    const TensorPtr &gradient) {
  const size_t i = index_of(parameters(), parameter);
  const auto &rate = state->learning_rate(i);
  auto direction = weight_decay != 0.0f ? gradient + parameter * tensor(weight_decay) : gradient;
  if (momentum == 0.0f)
    return {{parameter, parameter - direction * rate}};
  const auto &buffer = buffers[i];
  // A zero buffer makes the first step b = 0 * momentum + d, PyTorch's initial
  // clone of d except that a -0 becomes +0.
  auto next = buffer * tensor(momentum) + direction;
  direction = nesterov ? direction + next * tensor(momentum) : next;
  return {{buffer, next}, {parameter, parameter - direction * rate}};
}

RMSprop::RMSprop(std::vector<TensorPtr> parameters, float lr, float alpha, float eps,
                 float weight_decay, float momentum, bool centered)
    : RMSprop(Groups{std::move(parameters)}, std::vector<float>{lr}, alpha, eps, weight_decay,
              momentum, centered) {}

RMSprop::RMSprop(Groups groups, std::vector<float> lr, float alpha, float eps,
                 float weight_decay, float momentum, bool centered)
    : Optimizer(join(groups)),
      state(std::make_shared<detail::BuiltinState>(groups, std::move(lr))),
      lr(state->rates[0]), alpha(alpha), eps(eps), weight_decay(weight_decay),
      momentum(momentum), centered(centered) {
  for (float value : {alpha, eps, weight_decay, momentum})
    if (!(std::isfinite(value) && value >= 0.0f))
      throw std::invalid_argument(
          "RMSprop: alpha, eps, weight_decay and momentum must be finite and nonnegative");
  for (const auto &p : params) {
    square_avgs.push_back(zeros(p->shape));
    if (momentum != 0.0f) buffers.push_back(zeros(p->shape));
    if (centered) grad_avgs.push_back(zeros(p->shape));
  }
  execution_state = state;
}

std::span<float> RMSprop::lrs() { return state->rates; }
std::span<const float> RMSprop::lrs() const { return state->rates; }

std::vector<Optimizer::Assignment> RMSprop::assignments(const TensorPtr &parameter,
                                                        const TensorPtr &gradient) {
  const size_t i = index_of(parameters(), parameter);
  const auto &rate = state->learning_rate(i);
  const auto d = weight_decay != 0.0f ? gradient + parameter * tensor(weight_decay) : gradient;
  // PyTorch's addcmul and addcdiv orders: ((1 - alpha) * d) * d and
  // (lr * d) / s. Its weight decay, centered lerp and momentum step use FMA,
  // which strict paths avoid, so those follow SGD's and Adam's orders.
  auto v = square_avgs[i] * tensor(alpha) + tensor(1.0f - alpha) * d * d;
  std::vector<Assignment> result{{square_avgs[i], v}};
  if (centered) {
    auto a = grad_avgs[i] * tensor(alpha) + d * tensor(1.0f - alpha);
    result.push_back({grad_avgs[i], a});
    v = v - a * a;
  }
  const auto denominator = sqrt(v) + tensor(eps);
  if (momentum == 0.0f) {
    result.push_back({parameter, parameter - rate * d / denominator});
    return result;
  }
  auto b = buffers[i] * tensor(momentum) + d / denominator;
  result.push_back({buffers[i], b});
  result.push_back({parameter, parameter - rate * b});
  return result;
}

struct Adam::State : detail::BuiltinState {
  float b1, b2;
  int t = 0, candidate = 0, checkpoint_t = 0;
  // 1 / (1 - b^t), scalar inputs so steps never recompile.
  TensorPtr correction1 = scalar_array(1.0f), correction2 = scalar_array(1.0f);
  std::vector<TensorPtr> m, v;
  float previous1 = 1, previous2 = 1, checkpoint1 = 1, checkpoint2 = 1;
  float *c1 = correction1->values().data(), *c2 = correction2->values().data();
  bool saved = false;

  State(const Groups &groups, std::vector<float> lr, const std::vector<TensorPtr> &parameters,
        float b1, float b2)
      : BuiltinState(groups, std::move(lr)), b1(b1), b2(b2) {
    for (const auto &p : parameters) {
      m.push_back(zeros(p->shape));
      v.push_back(zeros(p->shape));
    }
  }
  std::vector<TensorPtr> step_inputs() const override {
    auto inputs = BuiltinState::step_inputs();
    inputs.insert(inputs.begin(), {correction1, correction2});
    return inputs;
  }
  void on_prepare() override {
    BuiltinState::on_prepare();
    // The step count and corrections advance only on calls that update.
    if (!updating()) {
      candidate = t;
      return;
    }
    if (t == std::numeric_limits<int>::max())
      throw std::overflow_error("Adam: step count overflow");
    candidate = t + 1;
    const float next1 = static_cast<float>(1.0 / (1.0 - std::pow(double(b1), candidate)));
    const float next2 = static_cast<float>(1.0 / (1.0 - std::pow(double(b2), candidate)));
    previous1 = *c1; previous2 = *c2; saved = true;
    *c1 = next1; *c2 = next2;
  }
  void on_commit() noexcept override {
    BuiltinState::on_commit();
    t = candidate;
    saved = false;
  }
  void on_rollback() noexcept override {
    if (saved) { *c1 = previous1; *c2 = previous2; saved = false; }
  }
  void on_checkpoint() noexcept override {
    BuiltinState::on_checkpoint();
    checkpoint_t = t; checkpoint1 = *c1; checkpoint2 = *c2;
  }
  void on_restore_checkpoint() noexcept override {
    BuiltinState::on_restore_checkpoint();
    t = checkpoint_t; *c1 = checkpoint1; *c2 = checkpoint2;
  }
};

Adam::Adam(std::vector<TensorPtr> parameters, float lr, float b1, float b2,
           float eps)
    : Adam(Groups{std::move(parameters)}, std::vector<float>{lr}, b1, b2, eps, 0.0f) {}

Adam::Adam(Groups groups, std::vector<float> lr, float b1, float b2, float eps)
    : Adam(std::move(groups), std::move(lr), b1, b2, eps, 0.0f) {}

Adam::Adam(Groups groups, std::vector<float> lr, float b1, float b2, float eps,
           float weight_decay)
    : Optimizer(join(groups)),
      state(std::make_shared<State>(groups, std::move(lr), parameters(), b1, b2)),
      lr(state->rates[0]), b1(b1), b2(b2), eps(eps), weight_decay(weight_decay) {
  execution_state = state;
}

AdamW::AdamW(std::vector<TensorPtr> parameters, float lr, float b1, float b2, float eps,
             float weight_decay)
    : AdamW(Groups{std::move(parameters)}, std::vector<float>{lr}, b1, b2, eps, weight_decay) {}

AdamW::AdamW(Groups groups, std::vector<float> lr, float b1, float b2, float eps,
             float weight_decay)
    : Adam(std::move(groups), std::move(lr), b1, b2, eps, weight_decay) {
  if (!(weight_decay >= 0.0f))
    throw std::invalid_argument("AdamW: weight_decay must be nonnegative");
}

const std::vector<TensorPtr> &Optimizer::accumulated_gradients() const {
  static const std::vector<TensorPtr> none;
  const auto *builtin = dynamic_cast<const detail::BuiltinState *>(execution_state.get());
  return builtin && builtin->accumulation > 1 ? builtin->accumulated : none;
}

int Optimizer::microsteps() const {
  const auto *builtin = dynamic_cast<const detail::BuiltinState *>(execution_state.get());
  return builtin ? builtin->microsteps : 0;
}

std::span<float> Adam::lrs() { return state->rates; }
std::span<const float> Adam::lrs() const { return state->rates; }
int Adam::steps() const { return state->t; }
const std::vector<TensorPtr> &Adam::exp_avg() const { return state->m; }
const std::vector<TensorPtr> &Adam::exp_avg_sq() const { return state->v; }

std::vector<Optimizer::Assignment>
Adam::assignments(const TensorPtr &parameter, const TensorPtr &gradient) {
  const size_t i = index_of(parameters(), parameter);
  const auto &rate = state->learning_rate(i);
  auto next_m = state->m[i] * tensor(b1) + gradient * tensor(1.0f - b1);
  auto next_v = state->v[i] * tensor(b2) + gradient * gradient * tensor(1.0f - b2);
  // PyTorch decays the parameter first, then applies Adam's step to the result.
  const auto decayed = weight_decay != 0.0f
      ? parameter * (tensor(1.0f) - rate * tensor(weight_decay))
      : parameter;
  auto next_p = decayed - rate * (next_m * state->correction1) /
                              (sqrt(next_v * state->correction2) + tensor(eps));
  return {{state->m[i], next_m}, {state->v[i], next_v}, {parameter, next_p}};
}

void Adam::before_update() {
  // Legacy subclasses retain the immediate virtual-hook behavior. Exact Adam
  // steps use this same shared state transactionally through their recipe.
  state->prepare();
  state->commit();
}
} // namespace nn
