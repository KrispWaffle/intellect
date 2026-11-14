#include "frontend/nn.hpp"
#include "frontend/autograd.hpp"
#include "compiler/graph.hpp"
#include "runtime/program.hpp"
#include "cli/source_capture.hpp"
#include "viz/trace.hpp"
#include "viz/viz.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <numbers>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <typeinfo>
#include <unordered_set>
#include <utility>
#include <variant>

namespace nn {
namespace detail {
// One call's draws, under the generator's lock. Not the std distributions, so
// a seed gives the same values everywhere.
class Draws {
public:
  explicit Draws(Generator &generator) : lock(generator.mutex), generator(generator) {}
  std::uint64_t next() {
    generator.offset++;
    return generator.engine();
  }
  float unit() { return static_cast<float>(next() >> 40) * 0x1p-24f; }
  double unit_above_zero() { return static_cast<double>((next() >> 11) + 1) * 0x1p-53; }
  // A dropout seed: the index of the draw this takes, shifted by a hash of the
  // generator's seed, as the bits of a positive normal float, which no backend
  // flushes or canonicalizes. A seed repeats only after 2^31 - 2^24 draws.
  float key() {
    constexpr std::uint64_t keys = 0x7f800000u - 0x00800000u;
    std::uint64_t shift = generator.seed + 0x9e3779b97f4a7c15u; // splitmix64 of the seed
    shift = (shift ^ shift >> 30) * 0xbf58476d1ce4e5b9u;
    shift = (shift ^ shift >> 27) * 0x94d049bb133111ebu;
    shift ^= shift >> 31;
    const std::uint64_t index = (shift % keys + generator.offset % keys) % keys;
    next();
    return std::bit_cast<float>(static_cast<std::uint32_t>(0x00800000u + index));
  }

private:
  std::lock_guard<std::mutex> lock;
  Generator &generator;
};
} // namespace detail

namespace {
using detail::Draws;

TensorPtr scalar_array(float value) {
  return tensor(std::vector<int>{}, std::vector<float>{value});
}

// The values of exactly the keys in shapes, each with its shape.
std::map<std::string, std::span<const float>> exact_entries(const std::string &who, const StateDict &dict,
                                                            const std::map<std::string, std::vector<int>> &shapes) {
  for (const auto &entry : dict)
    if (!shapes.contains(entry.first))
      throw std::invalid_argument(who + ": unexpected key " + entry.first);
  std::map<std::string, std::span<const float>> values;
  for (const auto &[key, shape] : shapes) {
    const auto found = dict.find(key);
    if (found == dict.end())
      throw std::invalid_argument(who + ": missing key " + key);
    values[key] = detail::checked_entry_values(who, key, found->second, shape);
  }
  return values;
}

TensorPtr limbs(std::uint64_t value) {
  std::vector<float> values(4);
  for (float &limb : values) {
    limb = static_cast<float>(value & 0xffff);
    value >>= 16;
  }
  return tensor(std::vector<int>{4}, values);
}

std::uint64_t from_limbs(const std::string &who, const std::string &key, std::span<const float> values) {
  std::uint64_t value = 0;
  for (size_t i = values.size(); i-- > 0;) {
    if (!(values[i] >= 0 && values[i] <= 0xffff && values[i] == std::floor(values[i])))
      throw std::invalid_argument(who + ": " + key + "[" + std::to_string(i) + "] is " +
                                  std::to_string(values[i]) + ", not a 16-bit limb from 0 to 65535");
    value = value << 16 | static_cast<std::uint64_t>(values[i]);
  }
  return value;
}

bool empty_axis(const TensorPtr &x, int axis) {
  return x->shape[normalize_axes(x->shape, std::vector<int>{axis})[0]] == 0;
}

std::vector<int> checked_normalized_axes(const char *op, const TensorPtr &x,
                                 const std::vector<int> &normalized_shape,
                                 std::initializer_list<TensorPtr> parameters) {
  if (!x)
    throw std::invalid_argument(std::string(op) + ": input is null");
  const size_t rank = normalized_shape.size();
  if (rank == 0 || x->shape.size() < rank ||
      !std::equal(normalized_shape.begin(), normalized_shape.end(), x->shape.end() - rank))
    throw std::invalid_argument(std::string(op) + ": input " + shape_to_str(x->shape) +
                                " does not end in normalized_shape " +
                                shape_to_str(normalized_shape));
  for (const auto &parameter : parameters)
    if (parameter && parameter->shape != normalized_shape)
      throw std::invalid_argument(std::string(op) + ": weight and bias must have shape " +
                                  shape_to_str(normalized_shape) + ", not " +
                                  shape_to_str(parameter->shape));
  std::vector<int> axes;
  for (int axis = -static_cast<int>(rank); axis < 0; axis++)
    axes.push_back(axis);
  return axes;
}

float bias_correction(float b, std::int64_t t) {
  return t == 0 ? 1.0f : static_cast<float>(1.0 / (1.0 - std::pow(double(b), t)));
}
} // namespace

void Generator::manual_seed(std::uint64_t seed) {
  std::lock_guard lock(mutex);
  engine.seed(seed);
  this->seed = seed;
  offset = 0;
}

StateDict Generator::state_dict() const {
  std::lock_guard lock(mutex);
  return {{"seed", limbs(seed)}, {"offset", limbs(offset)}};
}

void Generator::load_state_dict(const StateDict &dict) {
  const std::string who = "Generator::load_state_dict";
  const auto values = exact_entries(who, dict, {{"seed", {4}}, {"offset", {4}}});
  const std::uint64_t seed = from_limbs(who, "seed", values.at("seed")),
                      offset = from_limbs(who, "offset", values.at("offset"));
  std::lock_guard lock(mutex);
  engine.seed(seed);
  engine.discard(offset);
  this->seed = seed;
  this->offset = offset;
}

Generator &default_generator() {
  static Generator generator;
  return generator;
}

void manual_seed(std::uint64_t seed) { default_generator().manual_seed(seed); }

TensorPtr uniform(std::vector<int> shape, float low, float high, Generator &generator) {
  std::vector<float> values(checked_numel(shape));
  Draws draws(generator);
  for (float &value : values)
    value = low + (high - low) * draws.unit();
  return tensor(std::move(shape), std::move(values));
}

TensorPtr rand(std::vector<int> shape, Generator &generator) {
  return uniform(std::move(shape), 0.0f, 1.0f, generator);
}

TensorPtr normal(std::vector<int> shape, float mean, float std, Generator &generator) {
  if (!(std >= 0.0f))
    throw std::invalid_argument("normal: std must be nonnegative");
  std::vector<float> values(checked_numel(shape));
  const double two_pi = 6.283185307179586;
  Draws draws(generator);
  for (float &value : values) {
    const double radius = std::sqrt(-2.0 * std::log(draws.unit_above_zero()));
    value = static_cast<float>(mean + std * radius * std::cos(two_pi * draws.unit_above_zero()));
  }
  return tensor(std::move(shape), std::move(values));
}

TensorPtr randn(std::vector<int> shape, Generator &generator) {
  return normal(std::move(shape), 0.0f, 1.0f, generator);
}

namespace {
struct Fans {
  double in, out;
};

// torch.nn.init's fans, except that a rank-2 weight is [in, out].
Fans fans(const char *op, const std::vector<int> &shape) {
  if (shape.size() < 2)
    throw std::invalid_argument(std::string(op) + ": shape needs at least two dimensions, not " +
                                shape_to_str(shape));
  checked_numel(shape);
  if (shape.size() == 2)
    return {double(shape[0]), double(shape[1])};
  double kernel = 1;
  for (size_t d = 2; d < shape.size(); d++)
    kernel *= shape[d];
  return {shape[1] * kernel, shape[0] * kernel};
}

// fan_in * (1 + a^2) / 2, the variance divisor of torch.nn.init's leaky_relu gain.
double kaiming_fan(const char *op, const std::vector<int> &shape, float a) {
  const double fan_in = fans(op, shape).in;
  if (!(fan_in > 0))
    throw std::invalid_argument(std::string(op) + ": fan_in must be positive");
  return fan_in * (1.0 + double(a) * a) / 2.0;
}

double xavier_fan(const char *op, const std::vector<int> &shape) {
  const Fans f = fans(op, shape);
  if (!(f.in + f.out > 0))
    throw std::invalid_argument(std::string(op) + ": fan_in + fan_out must be positive");
  return (f.in + f.out) / 2.0;
}
} // namespace

TensorPtr kaiming_uniform(std::vector<int> shape, float a, Generator &generator) {
  const auto bound = static_cast<float>(std::sqrt(3.0 / kaiming_fan("kaiming_uniform", shape, a)));
  return uniform(std::move(shape), -bound, bound, generator);
}

TensorPtr kaiming_normal(std::vector<int> shape, float a, Generator &generator) {
  const auto std = static_cast<float>(std::sqrt(1.0 / kaiming_fan("kaiming_normal", shape, a)));
  return normal(std::move(shape), 0.0f, std, generator);
}

TensorPtr xavier_uniform(std::vector<int> shape, float gain, Generator &generator) {
  const auto bound = static_cast<float>(gain * std::sqrt(3.0 / xavier_fan("xavier_uniform", shape)));
  return uniform(std::move(shape), -bound, bound, generator);
}

TensorPtr xavier_normal(std::vector<int> shape, float gain, Generator &generator) {
  const auto std = static_cast<float>(gain * std::sqrt(1.0 / xavier_fan("xavier_normal", shape)));
  return normal(std::move(shape), 0.0f, std, generator);
}

std::int64_t parameter_count(const std::vector<TensorPtr> &parameters) {
  std::unordered_set<const Tensor *> seen;
  std::int64_t count = 0;
  for (const auto &parameter : parameters) {
    if (!parameter)
      throw std::invalid_argument("parameter_count: parameter is null");
    if (seen.insert(parameter.get()).second)
      count += parameter->numel();
  }
  return count;
}

Batches::Batches(std::vector<TensorPtr> data, std::vector<TensorPtr> batch, bool shuffle,
                 Generator &generator)
    : data(std::move(data)), batch(std::move(batch)), shuffle(shuffle), generator(&generator) {
  if (this->data.empty() || this->data.size() != this->batch.size())
    throw std::invalid_argument("Batches: needs one batch tensor per dataset, and at least one");
  for (size_t i = 0; i < this->data.size(); i++) {
    const auto &d = this->data[i], &b = this->batch[i];
    if (!d || !b || d->op != Op::ARRAY || b->op != Op::ARRAY || d->shape.empty() ||
        b->shape.empty())
      throw std::invalid_argument("Batches: data and batch tensors must be ARRAYs of rank 1 or more");
    if (d->shape[0] != this->data[0]->shape[0] || b->shape[0] != this->batch[0]->shape[0] ||
        !std::equal(d->shape.begin() + 1, d->shape.end(), b->shape.begin() + 1, b->shape.end()))
      throw std::invalid_argument("Batches: dataset " + shape_to_str(d->shape) + " and batch " +
                                  shape_to_str(b->shape) +
                                  " must share their trailing shape, every dataset its rows and "
                                  "every batch its size");
  }
  const int rows = this->data[0]->shape[0], size = this->batch[0]->shape[0];
  if (size <= 0 || rows < size)
    throw std::invalid_argument("Batches: batch size " + std::to_string(size) +
                                " must be positive and at most the " + std::to_string(rows) +
                                " rows");
  batches = rows / size;
  order.resize(rows);
  std::iota(order.begin(), order.end(), 0);
}

void Batches::next() {
  if (position == batches)
    position = 0;
  if (position == 0 && shuffle) {
    // Fisher-Yates; the modulo's bias is below rows / 2^64.
    Draws draws(*generator);
    for (size_t i = order.size() - 1; i > 0; i--)
      std::swap(order[i], order[draws.next() % (i + 1)]);
  }
  const int size = batch[0]->shape[0];
  for (size_t i = 0; i < data.size(); i++) {
    const auto source = data[i]->values();
    const auto target = batch[i]->values();
    const size_t row = target.size() / size;
    for (int r = 0; r < size; r++) {
      const auto from = source.begin() + order[position * size + r] * row;
      std::copy(from, from + row, target.begin() + r * row);
    }
  }
  position++;
}

StateDict Batches::state_dict() const {
  if (order.size() > (1u << 24))
    throw std::length_error("Batches::state_dict: float32 cannot count " + std::to_string(order.size()) +
                            " rows exactly");
  return {{"order", tensor(std::vector<int>{static_cast<int>(order.size())},
                           std::vector<float>(order.begin(), order.end()))},
          {"position", scalar_array(static_cast<float>(position))}};
}

void Batches::load_state_dict(const StateDict &dict) {
  const std::string who = "Batches::load_state_dict";
  const int rows = static_cast<int>(order.size());
  const auto values = exact_entries(who, dict, {{"order", {rows}}, {"position", {}}});
  std::vector<int> loaded(rows);
  std::vector<bool> seen(rows);
  const auto saved = values.at("order");
  for (int i = 0; i < rows; i++) {
    const float row = saved[i];
    if (!(row >= 0 && row < static_cast<float>(rows) && row == std::floor(row)) || seen[static_cast<int>(row)])
      throw std::invalid_argument(who + ": order is not a permutation of the " + std::to_string(rows) + " rows");
    seen[static_cast<int>(row)] = true;
    loaded[i] = static_cast<int>(row);
  }
  const float at = values.at("position")[0];
  if (!(at >= 0 && at <= static_cast<float>(batches) && at == std::floor(at)))
    throw std::invalid_argument(who + ": position " + std::to_string(at) + " is not a batch count from 0 to " +
                                std::to_string(batches));
  order = std::move(loaded);
  position = static_cast<int>(at);
}

void gradcheck(const TensorPtr &loss, const std::vector<TensorPtr> &inputs,
               const CompileOptions &options, float step, float tolerance) {
  if (!loss || loss->numel() != 1)
    throw std::invalid_argument("gradcheck: loss must have one element");
  for (const auto &input : inputs)
    if (!input || input->op != Op::ARRAY)
      throw std::invalid_argument("gradcheck: inputs must be ARRAY tensors");
  const auto grads = gradients(loss, inputs);
  const Kernel kernel = Kernel::compile(loss, options);
  for (size_t p = 0; p < inputs.size(); p++) {
    const auto analytic = Kernel::compile(grads[p], options).run();
    for (size_t i = 0; i < analytic.size(); i++) {
      const float keep = inputs[p]->values()[i];
      float up, down;
      try {
        inputs[p]->values()[i] = keep + step;
        up = kernel.run()[0];
        inputs[p]->values()[i] = keep - step;
        down = kernel.run()[0];
      } catch (...) {
        inputs[p]->values()[i] = keep;
        throw;
      }
      inputs[p]->values()[i] = keep;
      const float numeric = (up - down) / (2 * step);
      if (!(std::fabs(numeric - analytic[i]) <= tolerance * std::max(1.0f, std::fabs(numeric))))
        throw std::runtime_error("gradcheck: input " + std::to_string(p) + " element " +
                                 std::to_string(i) + ": analytic " +
                                 std::to_string(analytic[i]) + ", numeric " +
                                 std::to_string(numeric));
    }
  }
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

TensorPtr gelu(const TensorPtr &x) {
  if (!x)
    throw std::invalid_argument("gelu: input is null");
  // PyTorch multiplies by 1/sqrt(2) instead of dividing by sqrt(2).
  auto scaled = x * tensor(std::numbers::sqrt2_v<float> / 2);
  return x * tensor(0.5f) * (tensor(1.0f) + erf(scaled));
}

TensorPtr gelu_tanh(const TensorPtr &x) {
  if (!x)
    throw std::invalid_argument("gelu_tanh: input is null");
  const float sqrt_2_over_pi = 0.7978845608f;
  auto inner = tensor(sqrt_2_over_pi) * (x + tensor(0.044715f) * (x * x * x));
  return tensor(0.5f) * x * (tensor(1.0f) + tanh(inner));
}

TensorPtr leaky_relu(const TensorPtr &x, float negative_slope) {
  if (!x)
    throw std::invalid_argument("leaky_relu: input is null");
  // Scaling by the selected factor makes the gradient upstream * negative_slope,
  // as in PyTorch. where(x > 0, x, negative_slope * x) would add the +0 that the
  // unselected branch receives, which loses a -0 gradient.
  return x * where(less(tensor(0.0f), x), tensor(1.0f), tensor(negative_slope));
}

TensorPtr layer_norm(const TensorPtr &x, const std::vector<int> &normalized_shape,
                     const TensorPtr &weight, const TensorPtr &bias, float eps) {
  const auto axes = checked_normalized_axes("layer_norm", x, normalized_shape, {weight, bias});
  // Shifting by an element of the row first makes a constant row center to
  // exactly 0, as PyTorch's kernel does, where x - mean(x) would leave its
  // rounding times 1/sqrt(eps). The result does not depend on the shift. A row
  // whose range overflows is not shifted, since x - max would overflow too. max
  // rejects an empty row, and an empty x needs no shift.
  TensorPtr shifted = x;
  if (x->numel() != 0) {
    const auto top = detach(max(x, axes, true));
    const auto finite_range =
        less(top - detach(min(x, axes, true)), tensor(std::numeric_limits<float>::infinity()));
    shifted = x - where(finite_range, top, tensor(0.0f));
  }
  auto centered = shifted - mean(shifted, axes, true);
  auto y = centered / sqrt(mean(centered * centered, axes, true) + tensor(eps));
  if (weight)
    y = y * weight;
  return bias ? y + bias : y;
}

TensorPtr rms_norm(const TensorPtr &x, const std::vector<int> &normalized_shape,
                   const TensorPtr &weight, std::optional<float> eps) {
  const auto axes = checked_normalized_axes("rms_norm", x, normalized_shape, {weight});
  const float e = eps.value_or(std::numeric_limits<float>::epsilon());
  auto y = x / sqrt(mean(x * x, axes, true) + tensor(e));
  return weight ? y * weight : y;
}

TensorPtr dropout(const TensorPtr &x, float p, bool training) {
  if (!x)
    throw std::invalid_argument("dropout: input is null");
  if (!(p >= 0.0f && p <= 1.0f))
    throw std::invalid_argument("dropout: p must be in [0, 1], not " + std::to_string(p));
  if (!training || p == 0.0f)
    return x;
  if (p == 1.0f)
    return x * tensor(0.0f);
  // PyTorch divides its float32 Bernoulli noise by 1 - p, which rounds to
  // float32 first.
  const float scale = 1.0f / static_cast<float>(1.0 - p);
  // Every seed is a new draw's key, so no two calls or steps share a mask, and
  // the generator's state is all a checkpoint needs to continue them.
  auto seed = scalar_array(Draws(default_generator()).key());
  seed->resample = [](std::span<float> values) { values[0] = Draws(default_generator()).key(); };
  const auto dropped = less(stateless_uniform(seed, x->shape), tensor(p));
  return x * where(dropped, tensor(0.0f), tensor(scale));
}

namespace {
// One spatial axis of a 2D window op. Output o reads the padded axis at
// o * stride + j * dilation for j < kernel; the input sits at
// [padding, padding + size).
struct WindowAxis {
  int size, kernel, stride, padding, dilation, out;
  // One past the last padded position any window reads.
  int reach() const { return (out - 1) * stride + (kernel - 1) * dilation + 1; }
};

// PyTorch's output size: the windows that fit in the padded axis, and with
// ceil_mode one more partial window if it starts inside the input or its
// leading padding.
WindowAxis window_axis(const std::string &op, const std::string &axis, int size, int kernel,
                       int stride, int padding, int dilation, bool ceil_mode) {
  if (kernel <= 0 || stride <= 0 || dilation <= 0 || padding < 0)
    throw std::invalid_argument(op + ": the " + axis + " kernel size, stride and dilation must be "
                                "positive and the padding nonnegative, not " +
                                std::to_string(kernel) + ", " + std::to_string(stride) + ", " +
                                std::to_string(dilation) + " and " + std::to_string(padding));
  const long long padded = static_cast<long long>(size) + 2LL * padding;
  const long long dilated = static_cast<long long>(dilation) * (kernel - 1) + 1;
  const long long span = padded - dilated + (ceil_mode ? stride - 1 : 0);
  long long out = span < 0 ? 0 : span / stride + 1;
  if (ceil_mode && out > 0 && (out - 1) * stride >= static_cast<long long>(size) + padding)
    --out;
  if (out < 1)
    throw std::invalid_argument(op + ": the dilated " + axis + " kernel, " + std::to_string(dilated) +
                                ", is larger than the padded " + axis + ", " +
                                std::to_string(padded));
  if (out > std::numeric_limits<int>::max())
    throw std::invalid_argument(op + ": the output " + axis + " overflows int");
  return {size, kernel, stride, padding, dilation, static_cast<int>(out)};
}

// x [N, C, H, W] surrounded by value, wide enough for every window.
TensorPtr pad_windows(const TensorPtr &x, const WindowAxis &h, const WindowAxis &w, float value) {
  auto after = [](const WindowAxis &a) { return std::max(0, a.reach() - a.padding - a.size); };
  return pad(x, {{0, 0}, {0, 0}, {h.padding, after(h)}, {w.padding, after(w)}}, value);
}

// Kernel position (i, j) of every window: [N, C, OH, OW].
TensorPtr window(const TensorPtr &padded, const WindowAxis &h, const WindowAxis &w, int i, int j) {
  auto rows = slice(padded, 2, i * h.dilation, i * h.dilation + (h.out - 1) * h.stride + 1, h.stride);
  return slice(rows, 3, j * w.dilation, j * w.dilation + (w.out - 1) * w.stride + 1, w.stride);
}

// PyTorch's checks for the 2D pools: an empty batch is fine, but not an empty
// channel or spatial axis, and padding is at most half the kernel.
std::pair<WindowAxis, WindowAxis> pool_axes(const std::string &op, const TensorPtr &x, Size2 kernel,
                                            Size2 stride, Size2 padding, Size2 dilation,
                                            bool ceil_mode) {
  if (!x)
    throw std::invalid_argument(op + ": input is null");
  if (x->shape.size() != 4 || x->shape[1] == 0 || x->shape[2] == 0 || x->shape[3] == 0)
    throw std::invalid_argument(op + ": need input [N, C, H, W] with C, H and W nonzero, not " +
                                shape_to_str(x->shape));
  if (padding.height > kernel.height / 2 || padding.width > kernel.width / 2)
    throw std::invalid_argument(op + ": padding must be at most half the kernel size");
  return {window_axis(op, "height", x->shape[2], kernel.height, stride.height, padding.height,
                      dilation.height, ceil_mode),
          window_axis(op, "width", x->shape[3], kernel.width, stride.width, padding.width,
                      dilation.width, ceil_mode)};
}

// How many positions of each window avg_pool2d divides by along one axis:
// those in the input, or in the padded input with count_include_pad, but
// never a ceil_mode window's overhang. Null when every window counts all
// kernel positions.
TensorPtr window_counts(const WindowAxis &a, bool count_include_pad) {
  const int lo = count_include_pad ? 0 : a.padding;
  const int hi = count_include_pad ? a.size + 2 * a.padding : a.padding + a.size;
  if (lo == 0 && a.reach() <= hi)
    return nullptr;
  auto counted = pad(expand(tensor(1.0f), {hi - lo}), {{lo, std::max(0, a.reach() - hi)}});
  TensorPtr count;
  for (int j = 0; j < a.kernel; j++) {
    auto position = slice(counted, 0, j, j + (a.out - 1) * a.stride + 1, a.stride);
    count = count ? count + position : position;
  }
  return count;
}

// The length of an axis a convolution's views need, which must fit in int.
int view_length(long long length) {
  if (length > std::numeric_limits<int>::max())
    throw std::overflow_error("conv2d: a window view needs an axis of " + std::to_string(length) +
                              ", past INT_MAX");
  return static_cast<int>(length);
}

std::vector<int> inserted(std::vector<int> shape, int axis, int length) {
  shape.insert(shape.begin() + axis, length);
  return shape;
}

std::vector<int> resized(std::vector<int> shape, int axis, int length) {
  shape[axis] = length;
  return shape;
}

// t's axis, at least a.reach() long, as [a.kernel, a.out]: element (j, o) is t
// at o * stride + j * dilation. Copies of the axis read as rows one dilation
// longer than it, so row j starts j * dilation further on. No read passes the
// end of the axis, so its index folds to loop indices with no division.
TensorPtr unfold(const TensorPtr &t, int axis, const WindowAxis &a) {
  const auto shape = t->shape;
  if (a.out == 0) // the input gradient of an empty input axis
    return reshape(slice(t, axis, 0, 0), inserted(resized(shape, axis, 0), axis, a.kernel));
  const int length = shape[axis];
  const long long row = static_cast<long long>(length) + a.dilation;
  const int copies = view_length((a.kernel * row + length - 1) / length);
  auto rows = expand(reshape(t, inserted(shape, axis, 1)), inserted(shape, axis, copies));
  rows = slice(reshape(rows, resized(shape, axis, view_length(static_cast<long long>(copies) * length))),
               axis, 0, view_length(a.kernel * row));
  rows = reshape(rows, inserted(resized(shape, axis, static_cast<int>(row)), axis, a.kernel));
  return slice(rows, axis + 1, 0, (a.out - 1) * a.stride + 1, a.stride);
}

// padded [N, C, Ph, Pw] as [N, C, kH, OH, kW, OW].
TensorPtr window_view(const TensorPtr &padded, const WindowAxis &h, const WindowAxis &w) {
  return unfold(unfold(padded, 2, h), 4, w);
}

// step - 1 zeros between neighbors along axis.
TensorPtr dilate(const TensorPtr &t, int axis, int step) {
  const int n = t->shape[axis];
  if (step == 1 || n <= 1)
    return t;
  std::vector<std::pair<int, int>> widths(t->shape.size() + 1, {0, 0});
  widths[axis + 1] = {0, step - 1};
  auto spaced = pad(reshape(t, inserted(t->shape, axis + 1, 1)), widths);
  return slice(reshape(spaced, resized(t->shape, axis, view_length(static_cast<long long>(n) * step))),
               axis, 0, (n - 1) * step + 1);
}

// t's axis moved offset positions along a zero axis of this length; what falls
// outside that axis is cut off.
TensorPtr place(const TensorPtr &t, int axis, int offset, int length) {
  const int n = t->shape[axis];
  const int first = std::clamp(-offset, 0, n), last = std::clamp(length - offset, first, n);
  const int before = last > first ? offset + first : 0;
  std::vector<std::pair<int, int>> widths(t->shape.size(), {0, 0});
  widths[axis] = {before, length - before - (last - first)};
  return pad(slice(t, axis, first, last), widths);
}

// t reversed along axis, as a view: k copies of the axis read as one axis of
// k * k, whose element (q + 1)(k - 1) is t[k - 1 - q]. Each read takes one
// remainder by k.
TensorPtr flip(const TensorPtr &t, int axis) {
  const int k = t->shape[axis];
  if (k <= 1)
    return t;
  auto copies = expand(reshape(t, inserted(t->shape, axis, 1)), inserted(t->shape, axis, k));
  return slice(reshape(copies, resized(t->shape, axis, view_length(static_cast<long long>(k) * k))),
               axis, k - 1, k * (k - 1) + 1, k - 1);
}

// The axis of a window sum's input gradient: a window at stride 1, without
// padding, for each input position, over the upstream gradient spread to
// size + (kernel - 1) * dilation positions.
WindowAxis adjoint(const WindowAxis &a) {
  return {view_length(a.size + static_cast<long long>(a.kernel - 1) * a.dilation), a.kernel, 1, 0,
          a.dilation, a.size};
}

// A window sum's shapes hold the group axis at 1. One group drops it, so a
// convolution's sum is already [N, out, OH, OW], and returning it takes no
// stage of its own to reshape it.
std::vector<int> grouped(std::vector<int> shape, int groups) {
  if (groups == 1)
    shape.erase(shape.begin() + 1);
  return shape;
}

// One sum from +0, over the summed channel, then the kernel row, then the
// kernel column, of window(x) * taps, which is never stored. Forward, x
// [N, G*B, H, W] and taps [G*A, B, kH, kW] give [N, G*A, OH, OW], summed over
// the group's B input channels. Transposed, x [N, G*A, H, W] gives
// [N, G*B, OH, OW], summed over the group's A channels: the forward's input
// gradient. The result carries the sum's gradient rule, whose input gradient
// is the other form.
TensorPtr window_sum(const TensorPtr &x, const TensorPtr &taps, const WindowAxis &h,
                     const WindowAxis &w, int groups, bool transposed) {
  const int n = x->shape[0], a = taps->shape[0] / groups, b = taps->shape[1];
  const int g = groups > 1; // how far the group axis moves the axes after it
  const auto window_shape =
      grouped(transposed ? std::vector<int>{n, groups, a, 1, h.kernel, h.out, w.kernel, w.out}
                         : std::vector<int>{n, groups, 1, b, h.kernel, h.out, w.kernel, w.out},
              groups);
  const auto upstream_shape =
      grouped(transposed ? std::vector<int>{n, groups, 1, b, 1, h.out, 1, w.out}
                         : std::vector<int>{n, groups, a, 1, 1, h.out, 1, w.out},
              groups);
  const auto padded = pad_windows(x, h, w, 0.0f);
  auto products = reshape(window_view(padded, h, w), window_shape) *
                  reshape(taps, grouped({1, groups, a, b, h.kernel, 1, w.kernel, 1}, groups));
  auto y = reshape(sum(products, {(transposed ? 1 : 2) + g, 3 + g, 5 + g}),
                   {n, groups * (transposed ? b : a), h.out, w.out});
  // y reaches x, padded and taps through src, so they are alive whenever the
  // rule runs. Owning them would make ~Tensor recurse once per convolution of
  // a chain.
  std::weak_ptr<Tensor> weak_x = x, weak_padded = padded, weak_taps = taps;
  y->gradient = [weak_x, weak_padded, weak_taps, h, w, groups, transposed, g, window_shape,
                 upstream_shape](const TensorPtr &dy) {
    const auto input = weak_x.lock(), padded_input = weak_padded.lock(), weight = weak_taps.lock();
    if (!input || !padded_input || !weight)
      throw std::logic_error("conv2d: gradient rule of a convolution whose operands are gone");
    // The taps': one sum from +0 over (n, oh, ow) of window(x) * dy. Its view
    // unfolds columns first, so it shares only the forward's padded x, which
    // a training graph then stores once. The same view would be one node after
    // lowering, which the plan would store: kH * kW times the input.
    auto view = unfold(unfold(padded_input, 3, w), 2, h);
    auto d_taps = reshape(sum(reshape(view, window_shape) * reshape(dy, upstream_shape),
                              {0, 4 + g, 6 + g}),
                          weight->shape);
    // The input's: dy spread to input positions, stride - 1 zeros between
    // neighbors and shifted by (kernel - 1) * dilation - padding, then summed
    // in gather form with the taps flipped.
    const auto ah = adjoint(h), aw = adjoint(w);
    auto spread = place(dilate(dy, 2, h.stride), 2, ah.size - h.size - h.padding, ah.size);
    spread = place(dilate(spread, 3, w.stride), 3, aw.size - w.size - w.padding, aw.size);
    auto d_x = window_sum(spread, flip(flip(weight, 2), 3), ah, aw, groups, !transposed);
    return std::vector<std::pair<TensorPtr, TensorPtr>>{{input, d_x}, {weight, d_taps}};
  };
  return y;
}
} // namespace

TensorPtr conv2d(const TensorPtr &x, const TensorPtr &weight, const TensorPtr &bias, Size2 stride,
                 Size2 padding, Size2 dilation, int groups) {
  if (!x || !weight)
    throw std::invalid_argument("conv2d: input and weight must not be null");
  if (x->shape.size() != 4 || weight->shape.size() != 4)
    throw std::invalid_argument("conv2d: need input [N, C, H, W] and weight [out, C / groups, kH, kW], "
                                "not " + shape_to_str(x->shape) + " and " + shape_to_str(weight->shape));
  const int out_channels = weight->shape[0], group_channels = weight->shape[1];
  if (groups <= 0 || out_channels < groups || out_channels % groups != 0)
    throw std::invalid_argument("conv2d: groups " + std::to_string(groups) + " must be positive and "
                                "divide the weight's " + std::to_string(out_channels) + " outputs");
  if (static_cast<long long>(group_channels) * groups != x->shape[1])
    throw std::invalid_argument("conv2d: weight " + shape_to_str(weight->shape) + " with groups " +
                                std::to_string(groups) + " needs " +
                                std::to_string(static_cast<long long>(group_channels) * groups) +
                                " input channels, not " + std::to_string(x->shape[1]));
  if (bias && bias->shape != std::vector<int>{out_channels})
    throw std::invalid_argument("conv2d: bias must be [" + std::to_string(out_channels) + "], not " +
                                shape_to_str(bias->shape));
  const auto h = window_axis("conv2d", "height", x->shape[2], weight->shape[2], stride.height,
                             padding.height, dilation.height, false);
  const auto w = window_axis("conv2d", "width", x->shape[3], weight->shape[3], stride.width,
                             padding.width, dilation.width, false);
  auto y = window_sum(x, weight, h, w, groups, false);
  return bias ? y + reshape(bias, {out_channels, 1, 1}) : y;
}

TensorPtr max_pool2d(const TensorPtr &x, Size2 kernel_size) {
  return max_pool2d(x, kernel_size, kernel_size);
}

TensorPtr max_pool2d(const TensorPtr &x, Size2 kernel_size, Size2 stride, Size2 padding,
                     Size2 dilation, bool ceil_mode) {
  const auto [h, w] = pool_axes("max_pool2d", x, kernel_size, stride, padding, dilation, ceil_mode);
  const auto padded = pad_windows(x, h, w, -std::numeric_limits<float>::infinity());
  std::vector<TensorPtr> windows;
  for (int i = 0; i < h.kernel; i++)
    for (int j = 0; j < w.kernel; j++)
      windows.push_back(window(padded, h, w, i, j));
  // The kernel position each window keeps, by PyTorch's rule: a greater value
  // or a NaN takes over, so the first of tied maxima and the last NaN win.
  TensorPtr top = windows[0], chosen = tensor(0.0f);
  for (size_t k = 1; k < windows.size(); k++) {
    const auto &v = windows[k];
    auto takes = where(equal(v, v), less(top, v), tensor(1.0f));
    top = where(takes, v, top);
    chosen = where(takes, tensor(static_cast<float>(k)), chosen);
  }
  // Selecting by position sends the gradient to the chosen element alone.
  // The other positions add -0, which keeps its bits.
  TensorPtr y;
  for (size_t k = 0; k < windows.size(); k++) {
    auto pick = where(equal(chosen, tensor(static_cast<float>(k))), windows[k], tensor(-0.0f));
    y = y ? y + pick : pick;
  }
  return y;
}

TensorPtr avg_pool2d(const TensorPtr &x, Size2 kernel_size) {
  return avg_pool2d(x, kernel_size, kernel_size);
}

TensorPtr avg_pool2d(const TensorPtr &x, Size2 kernel_size, Size2 stride, Size2 padding,
                     bool ceil_mode, bool count_include_pad) {
  const auto [h, w] = pool_axes("avg_pool2d", x, kernel_size, stride, padding, 1, ceil_mode);
  const auto padded = pad_windows(x, h, w, 0.0f);
  // From +0, as PyTorch's kernel sums, so a window of -0 averages to +0.
  TensorPtr total = tensor(0.0f);
  for (int i = 0; i < h.kernel; i++)
    for (int j = 0; j < w.kernel; j++)
      total = total + window(padded, h, w, i, j);
  auto rows = window_counts(h, count_include_pad), columns = window_counts(w, count_include_pad);
  if (!rows && !columns)
    return total / tensor(static_cast<float>(static_cast<long long>(h.kernel) * w.kernel));
  rows = rows ? reshape(rows, {h.out, 1}) : tensor(static_cast<float>(h.kernel));
  columns = columns ? columns : tensor(static_cast<float>(w.kernel));
  return total / (rows * columns);
}

namespace {
TensorPtr reduce_loss(const TensorPtr &loss, Reduction reduction) {
  switch (reduction) {
  case Reduction::Mean:
    return mean(loss);
  case Reduction::Sum:
    return sum(loss);
  case Reduction::None:
    return loss;
  }
  throw std::invalid_argument("loss: unknown reduction");
}

void check_same_shape(const char *name, const TensorPtr &input, const TensorPtr &target) {
  if (!input || !target)
    throw std::invalid_argument(std::string(name) + ": null input");
  if (input->shape != target->shape)
    throw std::invalid_argument(std::string(name) + ": input " + shape_to_str(input->shape) +
                                " and target " + shape_to_str(target->shape) +
                                " must have the same shape");
}

void check_class_labels(const char *name, const TensorPtr &scores, const TensorPtr &labels) {
  if (!scores || !labels)
    throw std::invalid_argument(std::string(name) + ": null input");
  if (scores->shape.size() != 2 || labels->shape.size() != 1 ||
      labels->shape[0] != scores->shape[0] || scores->shape[0] == 0)
    throw std::invalid_argument(std::string(name) + ": expected scores [N, C] and labels [N] "
                                "with N > 0, got " + shape_to_str(scores->shape) + " and " +
                                shape_to_str(labels->shape));
}

// nll_loss after check_class_labels.
TensorPtr negative_log_likelihood(const TensorPtr &log_probs, const TensorPtr &labels,
                                  Reduction reduction, std::optional<int> ignore_index) {
  int rows = log_probs->shape[0], classes = log_probs->shape[1];
  std::vector<float> indices(classes);
  for (int c = 0; c < classes; c++)
    indices[c] = static_cast<float>(c);
  auto column = reshape(labels, {rows, 1});
  auto one_hot = equal(column, tensor({classes}, indices));
  // Select instead of multiplying: a masked-out -inf must not become 0 * -inf.
  auto picked = where(one_hot, log_probs, tensor(0.0f));
  // +0 for a row whose label names a class, NaN for one whose label does not,
  // such as -1, 2.5 or C. gather reads one value per row, where a match count
  // adds a pass over [N, C], but its table holds at most 2^24 rows.
  auto check = classes <= max_gather_rows
                   ? reshape(gather(zeros({classes}), labels), {rows, 1})
                   : where((max)(one_hot, {1}, true), tensor(0.0f),
                           tensor(std::numeric_limits<float>::quiet_NaN()));
  TensorPtr ignored;
  if (ignore_index) {
    ignored = equal(column, tensor(static_cast<float>(*ignore_index)));
    check = where(ignored, tensor(0.0f), check);
  }
  // Floats hold every integer up to 2^24, so up to 2^24 + 1 classes the IDs
  // are distinct and each row has at most one nonzero term. Summing rows first
  // then equals one full sum bit for bit, and a strict schedule adds N terms on
  // one thread instead of N * C. Past that, IDs repeat, one label can select
  // several terms in a row, and only the full sum keeps their rounding.
  TensorPtr total;
  if (classes <= (1 << 24) + 1 || reduction == Reduction::None) {
    auto row = sum(picked, {1}, true) + check;
    if (ignored)
      row = where(ignored, tensor(0.0f), row);
    if (reduction == Reduction::None)
      return -reshape(row, {rows});
    total = sum(row);
  } else {
    total = sum(ignored ? where(ignored, tensor(0.0f), picked) : picked) + sum(check);
  }
  if (reduction == Reduction::Sum)
    return -total;
  if (!ignored)
    return total / tensor(-static_cast<float>(rows));
  // As in PyTorch, the mean is over the rows that are not ignored, so it is
  // NaN when every row is.
  return total / -sum(where(ignored, tensor(0.0f), tensor(1.0f)));
}
} // namespace

TensorPtr mse_loss(const TensorPtr &input, const TensorPtr &target, Reduction reduction) {
  check_same_shape("mse_loss", input, target);
  auto difference = input - target;
  return reduce_loss(difference * difference, reduction);
}

TensorPtr l1_loss(const TensorPtr &input, const TensorPtr &target, Reduction reduction) {
  check_same_shape("l1_loss", input, target);
  return reduce_loss(abs(input - target), reduction);
}

TensorPtr huber_loss(const TensorPtr &input, const TensorPtr &target, Reduction reduction,
                     float delta) {
  check_same_shape("huber_loss", input, target);
  if (!(delta > 0.0f))
    throw std::invalid_argument("huber_loss: delta must be positive");
  auto difference = input - target;
  auto size = abs(difference);
  return reduce_loss(where(less(size, tensor(delta)), tensor(0.5f) * difference * difference,
                           tensor(delta) * (size - tensor(0.5f * delta))),
                     reduction);
}

TensorPtr binary_cross_entropy_with_logits(const TensorPtr &logits, const TensorPtr &target,
                                           Reduction reduction) {
  check_same_shape("binary_cross_entropy_with_logits", logits, target);
  // max(x, 0) - x y + log(1 + exp(-|x|)). As in sigmoid, -|x| and max(x, 0)
  // are wheres, so the gradient at x = 0 is sigmoid(0) - y, not -y.
  auto negative = less(logits, tensor(0.0f));
  auto loss = where(negative, tensor(0.0f), logits) - logits * target +
              log(tensor(1.0f) + exp(where(negative, logits, -logits)));
  return reduce_loss(loss, reduction);
}

TensorPtr cross_entropy(const TensorPtr &logits, const TensorPtr &probabilities,
                        Reduction reduction, float label_smoothing) {
  check_same_shape("cross_entropy", logits, probabilities);
  if (logits->shape.size() != 2 || logits->shape[0] == 0)
    throw std::invalid_argument("cross_entropy: expected logits and probabilities [N, C] with "
                                "N > 0, got " + shape_to_str(logits->shape) +
                                "; class indices take sparse_categorical_crossentropy");
  if (!(label_smoothing >= 0.0f && label_smoothing <= 1.0f))
    throw std::invalid_argument("cross_entropy: label_smoothing must be in [0, 1]");
  auto target = probabilities;
  if (label_smoothing > 0.0f)
    target = target * tensor(1.0f - label_smoothing) +
             tensor(label_smoothing / static_cast<float>(logits->shape[1]));
  return reduce_loss(-sum(log_softmax(logits, 1) * target, {1}), reduction);
}

TensorPtr nll_loss(const TensorPtr &log_probs, const TensorPtr &labels, Reduction reduction,
                   std::optional<int> ignore_index) {
  check_class_labels("nll_loss", log_probs, labels);
  return negative_log_likelihood(log_probs, labels, reduction, ignore_index);
}

TensorPtr sparse_categorical_crossentropy(const TensorPtr &logits, const TensorPtr &labels,
                                          Reduction reduction,
                                          std::optional<int> ignore_index) {
  check_class_labels("sparse_categorical_crossentropy", logits, labels);
  return negative_log_likelihood(log_softmax(logits, 1), labels, reduction, ignore_index);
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

void StepState::check_host_writable() const {
  check_owner();
  if (pending_)
    throw std::logic_error("Optimizer: an update is pending");
}

void StepState::check_host_readable() const {
  check_host_writable();
  if (resident_ && !host_current_)
    throw std::logic_error("Optimizer: the host state is not the resident session's; call "
                           "download_state() to export the session");
}

void StepState::release_resident() noexcept {
  if (!resident_) return;
  rollback();
  on_restore_checkpoint();
  resident_ = false;
  host_current_ = true;
}

// Learning rates, gradient accumulation and the update count shared by the
// built-in optimizers. Compiled steps share this state, so they keep the last
// rates after their optimizer is destroyed.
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
  // State dicts hold the state between updates. Accumulated gradients are not
  // part of it, as PyTorch keeps them in .grad.
  void check_saveable() const {
    check_host_readable();
    check_one_group();
    check_between_updates();
  }
  void check_loadable() const {
    if (resident())
      throw std::logic_error("Optimizer: a resident session owns this state; destroy the session, "
                             "load, then compile a new one");
    check_host_writable();
    check_one_group();
    check_between_updates();
  }
  // The dict format has one param_groups entry, so it cannot hold per-group rates.
  void check_one_group() const {
    if (rates.size() != 1)
      throw std::logic_error("Optimizer: state dicts support one parameter group, not " +
                             std::to_string(rates.size()));
  }
  void check_between_updates() const {
    if (microsteps != 0)
      throw std::logic_error("Optimizer: state dicts are saved and loaded between updates, not after " +
                             std::to_string(microsteps) + " of " + std::to_string(accumulation) +
                             " accumulation steps");
  }
  std::vector<float> rates;
  // 1 on the call that updates, 0 on calls that only accumulate.
  TensorPtr apply = scalar_array(1.0f);
  std::vector<TensorPtr> accumulated;
  int accumulation = 0, microsteps = 0;
  // Applied updates, torch.optim's state.<i>.step. 64 bits, so no realistic
  // run overflows it.
  std::int64_t updates = 0;

protected:
  void on_prepare() override {
    next_microsteps = microsteps + 1 < accumulation ? microsteps + 1 : 0;
    next_updates = updating() ? updates + 1 : updates;
    *apply_value = updating() ? 1.0f : 0.0f;
  }
  void on_commit() noexcept override {
    microsteps = next_microsteps;
    updates = next_updates;
  }
  void on_checkpoint() noexcept override {
    checkpoint_microsteps = microsteps;
    checkpoint_updates = updates;
  }
  void on_restore_checkpoint() noexcept override {
    microsteps = checkpoint_microsteps;
    updates = checkpoint_updates;
  }

private:
  std::vector<TensorPtr> learning_rates;
  // Group index of each parameter, in parameters() order.
  std::vector<size_t> group_of;
  float *apply_value = apply->values().data();
  int next_microsteps = 0, checkpoint_microsteps = 0;
  std::int64_t next_updates = 0, checkpoint_updates = 0;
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

struct OptimizerLayout {
  std::vector<std::pair<std::string, const std::vector<TensorPtr> *>> arrays;
  bool has_step_count = false;
  StateDict compiled_hyperparameters;
};

const std::string group_key = "param_groups.0.";

std::string state_key(size_t parameter, const std::string &name) {
  return "state." + std::to_string(parameter) + "." + name;
}

std::string format(std::span<const float> values) {
  std::ostringstream out;
  out.precision(9);
  for (size_t i = 0; i < values.size(); ++i)
    out << (i ? ", " : "") << values[i];
  return values.size() == 1 ? out.str() : "[" + out.str() + "]";
}

// PyTorch's param_groups[0]["params"], which records how many parameters a
// dict covers even before any state exists.
TensorPtr parameter_indices(size_t count) {
  std::vector<float> indices(count);
  for (size_t i = 0; i < count; ++i)
    indices[i] = static_cast<float>(i);
  return tensor({static_cast<int>(count)}, std::move(indices));
}

StateDict save_optimizer(const OptimizerLayout &layout, const std::vector<TensorPtr> &parameters,
                         float lr, std::int64_t steps) {
  StateDict dict = layout.compiled_hyperparameters;
  dict[group_key + "lr"] = scalar_array(lr);
  dict[group_key + "params"] = parameter_indices(parameters.size());
  for (size_t i = 0; i < parameters.size(); ++i) {
    if (layout.has_step_count)
      dict[state_key(i, "step")] = scalar_array(static_cast<float>(steps));
    for (const auto &[name, arrays] : layout.arrays) {
      const auto values = (*arrays)[i]->values();
      dict[state_key(i, name)] = tensor((*arrays)[i]->shape, std::vector<float>(values.begin(), values.end()));
    }
  }
  return dict;
}

struct LoadedOptimizer {
  float lr;
  std::int64_t steps;
};

LoadedOptimizer load_optimizer(const OptimizerLayout &layout, const std::vector<TensorPtr> &parameters,
                               const StateDict &dict) {
  const std::string who = "Optimizer::load_state_dict";
  const bool has_state = std::any_of(dict.begin(), dict.end(),
                                     [](const auto &entry) { return entry.first.starts_with("state."); });
  std::map<std::string, std::span<const float>> values;
  auto read = [&](const std::map<std::string, std::vector<int>> &shapes) {
    for (const auto &[key, shape] : shapes) {
      const auto found = dict.find(key);
      if (found == dict.end())
        throw std::invalid_argument(who + ": missing key " + key +
                                    (key.starts_with("state.") ? "; state must be complete, or absent for fresh state" : ""));
      values[key] = detail::checked_entry_values(who, key, found->second, shape);
    }
  };
  // The hyperparameters decide which state keys exist, so a dict saved with
  // other settings is reported by the setting, not by a state key.
  std::map<std::string, std::vector<int>> shapes{{group_key + "lr", {}},
                                                 {group_key + "params", {static_cast<int>(parameters.size())}}};
  for (const auto &[key, value] : layout.compiled_hyperparameters)
    shapes[key] = value->shape;
  read(shapes);
  for (const auto &[key, value] : layout.compiled_hyperparameters) {
    const std::span<const float> ours = value->values(), theirs = values[key];
    for (size_t i = 0; i < ours.size(); ++i)
      if (!(ours[i] == theirs[i] || (std::isnan(ours[i]) && std::isnan(theirs[i]))))
        throw std::invalid_argument(who + ": " + key + " is " + format(theirs) + ", but this optimizer "
                                    "compiled " + format(ours) + " into its kernels");
  }
  const auto indices = values[group_key + "params"];
  for (size_t i = 0; i < indices.size(); ++i)
    if (indices[i] != static_cast<float>(i))
      throw std::invalid_argument(who + ": " + group_key + "params is " + format(indices) +
                                  ", not the parameter indices 0 to " + std::to_string(indices.size() - 1));
  std::map<std::string, std::vector<int>> state_shapes;
  for (size_t i = 0; has_state && i < parameters.size(); ++i) {
    if (layout.has_step_count) state_shapes[state_key(i, "step")] = {};
    for (const auto &entry : layout.arrays)
      state_shapes[state_key(i, entry.first)] = parameters[i]->shape;
  }
  for (const auto &entry : dict)
    if (!shapes.contains(entry.first) && !state_shapes.contains(entry.first))
      throw std::invalid_argument(who + ": unexpected key " + entry.first);
  read(state_shapes);
  std::int64_t steps = 0;
  if (has_state && layout.has_step_count && !parameters.empty()) {
    const float first = values[state_key(0, "step")][0];
    for (size_t i = 1; i < parameters.size(); ++i)
      if (values[state_key(i, "step")][0] != first)
        throw std::invalid_argument(who + ": the parameters' step counts differ");
    if (!(first >= 0 && first < 0x1p63f && first == std::floor(first)))
      throw std::invalid_argument(who + ": step " + format({&first, 1}) + " is not a nonnegative integer");
    steps = static_cast<std::int64_t>(first);
  }
  // A dict may hold this optimizer's own arrays from its accessors, under any
  // keys, so lr and every source that overlaps a state array are read before
  // the first write.
  const float lr = values[group_key + "lr"][0];
  std::vector<std::span<float>> targets;
  for (const auto &[name, arrays] : layout.arrays)
    for (const auto &array : *arrays)
      targets.push_back(array->values());
  std::vector<std::span<const float>> sources;
  std::deque<std::vector<float>> copies;
  for (const auto &[name, arrays] : layout.arrays)
    for (size_t i = 0; has_state && i < parameters.size(); ++i) {
      auto source = values[state_key(i, name)];
      if (std::any_of(targets.begin(), targets.end(),
                      [&](std::span<const float> target) { return detail::overlaps(source, target); }))
        source = copies.emplace_back(source.begin(), source.end());
      sources.push_back(source);
    }
  for (size_t t = 0; t < targets.size(); ++t)
    if (has_state)
      std::copy(sources[t].begin(), sources[t].end(), targets[t].begin());
    else
      std::fill(targets[t].begin(), targets[t].end(), 0.0f);
  return {lr, steps};
}

OptimizerLayout sgd_layout(float momentum, float weight_decay, bool nesterov,
                           const std::vector<TensorPtr> &buffers) {
  OptimizerLayout layout;
  if (momentum != 0.0f) layout.arrays = {{"momentum_buffer", &buffers}};
  layout.compiled_hyperparameters = {{group_key + "momentum", scalar_array(momentum)},
                  {group_key + "dampening", scalar_array(0.0f)},
                  {group_key + "weight_decay", scalar_array(weight_decay)},
                  {group_key + "nesterov", scalar_array(nesterov ? 1.0f : 0.0f)}};
  return layout;
}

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
} // namespace

// The distinct ARRAY tensors the roots read.
static std::vector<TensorPtr> arrays(std::vector<TensorPtr> pending) {
  std::vector<TensorPtr> found;
  std::unordered_set<const Tensor *> seen;
  while (!pending.empty()) {
    const auto node = std::move(pending.back());
    pending.pop_back();
    if (!node || !seen.insert(node.get()).second)
      continue;
    if (node->op == Op::ARRAY)
      found.push_back(node);
    pending.insert(pending.end(), node->src.begin(), node->src.end());
  }
  return found;
}

void detail::check_storage(const Tensor &array, const std::vector<int> &shape) {
  if (array.op != Op::ARRAY || array.shape != shape)
    throw std::invalid_argument("Optimizer: array storage changed after compile");
  if (!array.has_storage())
    throw std::invalid_argument("Optimizer: array has no storage");
}

bool detail::overlaps(std::span<const float> a, std::span<const float> b) {
  if (a.empty() || b.empty())
    return false;
  const auto x = reinterpret_cast<std::uintptr_t>(a.data());
  const auto y = reinterpret_cast<std::uintptr_t>(b.data());
  // Subtraction avoids overflowing an address when validating public metadata.
  return x <= y ? y - x < a.size_bytes() : x - y < b.size_bytes();
}

struct TrainStep::Impl {
  template <class T> struct Array {
    std::shared_ptr<T> tensor;
    std::vector<int> shape;
  };
  using Spans = std::span<const std::span<float>>;
  // CPU/C and CUDA: jit() of the loss and updates, which writes each update
  // back to its target. They are one program, so they share one forward pass.
  struct Function {
    CompiledFunction function;
    TensorPtr loss = zeros({});
    float run(Spans) {
      function.call_into({}, {loss});
      return loss->values()[0];
    }
  };
  // LLVM and assembly: a kernel per output. Each gradient kernel recomputes
  // the forward pass it needs.
  struct Kernels {
    Kernel loss;
    std::vector<std::pair<TensorPtr, Kernel>> materialized;
    std::vector<Kernel> updates;
    // Each new value, held until every update kernel has read the old state.
    std::vector<std::vector<float>> next;
    float run(Spans destinations) {
      const float value = loss.run().at(0);
      for (auto &[buffer, kernel] : materialized)
        kernel.run_into(buffer->values());
      for (size_t i = 0; i < updates.size(); ++i)
        updates[i].run_into(next[i]);
      for (size_t i = 0; i < updates.size(); ++i)
        std::copy(next[i].begin(), next[i].end(), destinations[i].begin());
      return value;
    }
  };
  std::shared_ptr<detail::StepState> state;
  // Every ARRAY the step reads: the function's, or every kernel's.
  std::vector<Array<const Tensor>> reads;
  // Every ARRAY it writes, in recipe order.
  std::vector<Array<Tensor>> targets;
  std::variant<Function, Kernels> executor;
  std::vector<TensorPtr> resampled;
  // The captured IDs of the step's kernels or stages, for its profile row.
  std::uint64_t first_id = 0, last_id = 0;
  // The viz metric its loss is recorded under, named at the first traced call.
  std::string loss_series = {};
};

TrainStep::TrainStep(std::unique_ptr<Impl> impl) noexcept : impl(std::move(impl)) {}
TrainStep::~TrainStep() = default;
TrainStep::TrainStep(TrainStep &&) noexcept = default;
TrainStep &TrainStep::operator=(TrainStep &&) noexcept = default;

float TrainStep::operator()() {
  viz::Scope scope("train step");
  if (!impl)
    throw std::logic_error("Optimizer: TrainStep was moved from");
  auto &[state, reads, targets, executor, resampled, first_id, last_id, loss_series] = *impl;
  // Before PendingUpdate exists: a nested call from a hook must not roll back
  // the outer call's pending update.
  state->check();
  auto check = [&] {
    for (const auto &array : reads)
      detail::check_storage(*array.tensor, array.shape);
    for (const auto &array : targets)
      detail::check_storage(*array.tensor, array.shape);
  };
  // Checked before prepare(), so a step rejected for a changed array has not
  // run before_update(), and again after it, because a hook may change any.
  check();
  PendingUpdate pending{*state};
  state->prepare();
  // After before_update() and before anything runs, so the whole call reads
  // one fresh draw, which the arrays keep afterwards.
  for (const auto &array : resampled)
    array->resample(array->values());
  check();
  // Optimizer state writes step inputs, such as Adam's bias corrections,
  // through pointers kept from values(), so every read counts as changed.
  for (const auto &array : reads)
    ++array.tensor->version;
  std::vector<std::span<float>> destinations;
  for (const auto &array : targets)
    destinations.push_back(array.tensor->values());
  const float loss = [&] {
    source_capture::Profile profile(source_capture::Kind::Step, first_id, last_id);
    return std::visit([&](auto &compiled) { return compiled.run(destinations); }, executor);
  }();
  state->commit();
  viz::loss(loss_series, loss);
  return loss;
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
  for (const auto &array : arrays({loss}))
    if (array->resample)
      recipe.resampled.push_back(array);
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

CompiledFunction detail::step_function(const TrainingRecipe &recipe,
                                       const CompileOptions &options, bool resident) {
  FunctionOptions function(options);
  function.resident = resident;
  TensorList results{recipe.loss};
  for (const auto &update : recipe.updates) {
    results.push_back(update.value);
    function.write_back.push_back(update.target);
  }
  return CompiledFunction([results](const TensorList &) { return results; },
                          std::move(function));
}

TrainStep Optimizer::compile(const TensorPtr &loss,
                             const CompileOptions &options, std::source_location where) {
  source_capture::Site site(where);
  viz::Scope compiling("optimizer compile");
  const auto first_id = source_capture::last_id + 1;
  const Device device = options.device.value_or(Device::cpu());
  const bool cpu = device.kind() == Device::Kind::CPU;
  const Backend backend = options.backend.value_or(default_backend(device));
  // Programs run only C stages on the CPU and CUDA stages on a GPU.
  const bool program = cpu ? backend == Backend::C : backend == Backend::CUDA;
  using Impl = TrainStep::Impl;
  std::vector<Impl::Array<const Tensor>> reads;
  std::vector<Impl::Array<Tensor>> targets;
  std::unordered_set<const Tensor *> seen;
  auto compile = [&](const TensorPtr &output, const std::string &label) {
    viz::Scope scope(label);
    auto kernel = Kernel::compile(output, options);
    for (const auto &binding : kernel.generated().bindings)
      if (binding.role == BufferRole::Input && seen.insert(binding.input.get()).second)
        reads.push_back({binding.input, binding.shape});
    return kernel;
  };
  // Reject unusable options before building the gradient graph.
  std::optional<Kernel> loss_kernel;
  if (program) program_detail::generate_options(options);
  else loss_kernel.emplace(compile(loss, "loss"));
  auto recipe = detail::prepare_recipe(*this, loss, !program);
  for (const auto &update : recipe.updates)
    targets.push_back({update.target, update.target->shape});
  auto executor = [&]() -> std::variant<Impl::Function, Impl::Kernels> {
    if (program) {
      auto function = detail::step_function(recipe, options, false);
      function.compile({});
      std::vector<TensorPtr> roots{recipe.loss};
      for (const auto &update : recipe.updates)
        roots.push_back(update.value);
      for (const auto &array : arrays(std::move(roots)))
        reads.push_back({array, array->shape});
      return Impl::Function{std::move(function)};
    }
    Impl::Kernels kernels{std::move(*loss_kernel), {}, {}, {}};
    for (size_t i = 0; i < recipe.materialized.size(); i++) {
      const auto &[buffer, value] = recipe.materialized[i];
      const std::string label = i < recipe.gradients.size()
                                    ? "param " + std::to_string(i) + " grad" : "gradient clip scale";
      kernels.materialized.emplace_back(buffer, compile(value, label));
    }
    for (size_t i = 0; i < recipe.updates.size(); ++i) {
      kernels.updates.push_back(compile(recipe.updates[i].value, recipe.update_labels[i]));
      kernels.next.emplace_back(recipe.updates[i].target->numel());
    }
    return kernels;
  }();
  detail::recipe_compiled(recipe);
  return TrainStep(std::make_unique<Impl>(Impl{recipe.state, std::move(reads), std::move(targets),
                                               std::move(executor), recipe.resampled, first_id,
                                               source_capture::last_id}));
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

StateDict Optimizer::state_dict() const {
  throw std::logic_error("Optimizer: state_dict() requires a built-in SGD, Adam, AdamW or RMSprop");
}

void Optimizer::load_state_dict(const StateDict &) {
  throw std::logic_error("Optimizer: load_state_dict() requires a built-in SGD, Adam, AdamW or RMSprop");
}

StateDict SGD::state_dict() const {
  state->check_saveable();
  return save_optimizer(sgd_layout(momentum, weight_decay, nesterov, buffers), params, lr, 0);
}

void SGD::load_state_dict(const StateDict &dict) {
  state->check_loadable();
  lr = load_optimizer(sgd_layout(momentum, weight_decay, nesterov, buffers), params, dict).lr;
}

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

namespace {
OptimizerLayout rmsprop_layout(float alpha, float eps, float weight_decay, float momentum, bool centered,
                               const std::vector<TensorPtr> &square_avgs, const std::vector<TensorPtr> &buffers,
                               const std::vector<TensorPtr> &grad_avgs) {
  OptimizerLayout layout;
  layout.arrays = {{"square_avg", &square_avgs}};
  if (momentum != 0.0f) layout.arrays.push_back({"momentum_buffer", &buffers});
  if (centered) layout.arrays.push_back({"grad_avg", &grad_avgs});
  layout.has_step_count = true;
  layout.compiled_hyperparameters = {{group_key + "alpha", scalar_array(alpha)},
                  {group_key + "eps", scalar_array(eps)},
                  {group_key + "weight_decay", scalar_array(weight_decay)},
                  {group_key + "momentum", scalar_array(momentum)},
                  {group_key + "centered", scalar_array(centered ? 1.0f : 0.0f)}};
  return layout;
}
} // namespace

StateDict RMSprop::state_dict() const {
  state->check_saveable();
  return save_optimizer(rmsprop_layout(alpha, eps, weight_decay, momentum, centered, square_avgs, buffers, grad_avgs),
                        params, lr, state->updates);
}

void RMSprop::load_state_dict(const StateDict &dict) {
  state->check_loadable();
  const auto loaded = load_optimizer(
      rmsprop_layout(alpha, eps, weight_decay, momentum, centered, square_avgs, buffers, grad_avgs), params, dict);
  lr = loaded.lr;
  state->updates = loaded.steps;
}

void RMSprop::before_update() {
  // As Adam's: subclasses step through the legacy hook, which counts updates here.
  state->prepare();
  state->commit();
}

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
  // 1 / (1 - b^t) for t updates, scalar inputs so steps never recompile. They
  // follow updates, and the pending update's count while one is prepared.
  TensorPtr correction1 = scalar_array(1.0f), correction2 = scalar_array(1.0f);
  std::vector<TensorPtr> m, v;
  float *c1 = correction1->values().data(), *c2 = correction2->values().data();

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
  void correct(std::int64_t t) noexcept {
    *c1 = bias_correction(b1, t);
    *c2 = bias_correction(b2, t);
  }
  void on_prepare() override {
    BuiltinState::on_prepare();
    if (updating()) correct(updates + 1);
  }
  void on_rollback() noexcept override { correct(updates); }
  void on_restore_checkpoint() noexcept override {
    BuiltinState::on_restore_checkpoint();
    correct(updates);
  }
};

Adam::Adam(std::vector<TensorPtr> parameters, float lr, std::pair<float, float> betas, float eps)
    : Adam(Groups{std::move(parameters)}, std::vector<float>{lr}, betas, eps, 0.0f) {}

Adam::Adam(Groups groups, std::vector<float> lr, std::pair<float, float> betas, float eps)
    : Adam(std::move(groups), std::move(lr), betas, eps, 0.0f) {}

Adam::Adam(Groups groups, std::vector<float> lr, std::pair<float, float> betas, float eps,
           float weight_decay)
    : Optimizer(join(groups)),
      state(std::make_shared<State>(groups, std::move(lr), parameters(), betas.first, betas.second)),
      lr(state->rates[0]), b1(betas.first), b2(betas.second), eps(eps), weight_decay(weight_decay) {
  if (!(b1 >= 0.0f && b1 < 1.0f) || !(b2 >= 0.0f && b2 < 1.0f))
    throw std::invalid_argument("Adam: b1 and b2 must be in [0, 1)");
  if (!(std::isfinite(eps) && eps >= 0.0f))
    throw std::invalid_argument("Adam: eps must be finite and nonnegative");
  execution_state = state;
}

AdamW::AdamW(std::vector<TensorPtr> parameters, float lr, std::pair<float, float> betas, float eps,
             float weight_decay)
    : AdamW(Groups{std::move(parameters)}, std::vector<float>{lr}, betas, eps, weight_decay) {}

AdamW::AdamW(Groups groups, std::vector<float> lr, std::pair<float, float> betas, float eps,
             float weight_decay)
    : Adam(std::move(groups), std::move(lr), betas, eps, weight_decay) {
  if (!(std::isfinite(weight_decay) && weight_decay >= 0.0f))
    throw std::invalid_argument("AdamW: weight_decay must be finite and nonnegative");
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

namespace {
OptimizerLayout adam_layout(float b1, float b2, float eps, float weight_decay,
                            const std::vector<TensorPtr> &m, const std::vector<TensorPtr> &v) {
  OptimizerLayout layout;
  layout.arrays = {{"exp_avg", &m}, {"exp_avg_sq", &v}};
  layout.has_step_count = true;
  layout.compiled_hyperparameters = {{group_key + "betas", tensor({2}, {b1, b2})},
                  {group_key + "eps", scalar_array(eps)},
                  {group_key + "weight_decay", scalar_array(weight_decay)}};
  return layout;
}
} // namespace

StateDict Adam::state_dict() const {
  state->check_saveable();
  return save_optimizer(adam_layout(b1, b2, eps, weight_decay, state->m, state->v), parameters(), lr,
                        state->updates);
}

void Adam::load_state_dict(const StateDict &dict) {
  state->check_loadable();
  const auto loaded =
      load_optimizer(adam_layout(b1, b2, eps, weight_decay, state->m, state->v), parameters(), dict);
  lr = loaded.lr;
  state->updates = loaded.steps;
  state->correct(loaded.steps);
}

std::span<float> Adam::lrs() { return state->rates; }
std::span<const float> Adam::lrs() const { return state->rates; }
std::int64_t Adam::steps() const { return state->updates; }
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
