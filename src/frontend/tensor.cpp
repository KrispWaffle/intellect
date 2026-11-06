#include "frontend/tensor.hpp"
#include "compiler/graph.hpp"
#include "compiler/kernel.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
int ids = 0;

int checked_numel(const std::vector<int> &shape) {
  // Bounding the product of max(dim, 1) keeps every stride in range too,
  // even when a zero dimension makes the element count 0.
  long long bound = 1;
  int numel = 1;
  for (int d : shape) {
    if (d < 0)
      throw std::invalid_argument("negative dimension in shape " +
                                  shape_to_str(shape));
    bound *= std::max(d, 1);
    if (bound > INT_MAX)
      throw std::overflow_error("element count of shape " +
                                shape_to_str(shape) + " exceeds INT_MAX");
    numel *= d;
  }
  return numel;
}

std::vector<int> contiguous_strides(const std::vector<int> &shape) {
  checked_numel(shape);
  std::vector<int> strides(shape.size());
  int stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= std::max(shape[i], 1);
  }
  return strides;
}

std::vector<int> broadcast_shape(const std::vector<int> &lhs,
                                 const std::vector<int> &rhs) {
  checked_numel(lhs);
  checked_numel(rhs);
  size_t rank = std::max(lhs.size(), rhs.size());
  std::vector<int> out(rank);
  for (size_t i = 0; i < rank; i++) {
    int l = i < lhs.size() ? lhs[lhs.size() - 1 - i] : 1;
    int r = i < rhs.size() ? rhs[rhs.size() - 1 - i] : 1;
    if (l != r && l != 1 && r != 1)
      throw std::invalid_argument("cannot broadcast shapes " +
                                  shape_to_str(lhs) + " and " +
                                  shape_to_str(rhs));
    out[rank - 1 - i] = l == 1 ? r : l;
  }
  checked_numel(out);
  return out;
}

std::vector<int> elementwise_shape(const std::vector<int> &lhs, bool,
                                   const std::vector<int> &rhs, bool) {
  return broadcast_shape(lhs, rhs);
}

std::vector<int> normalize_axes(const std::vector<int> &shape,
                                const std::optional<std::vector<int>> &axes) {
  int rank = static_cast<int>(shape.size());
  std::vector<int> out(shape.size());
  if (!axes) {
    std::iota(out.begin(), out.end(), 0);
    return out;
  }
  out.clear();
  std::vector<bool> seen(shape.size());
  for (int axis : *axes) {
    int n = axis < 0 ? axis + rank : axis;
    if (n < 0 || n >= rank)
      throw std::invalid_argument("axis " + std::to_string(axis) +
                                  " is out of range for shape " +
                                  shape_to_str(shape));
    if (seen[n])
      throw std::invalid_argument("duplicate axis " + std::to_string(axis) +
                                  " for shape " + shape_to_str(shape));
    seen[n] = true;
    out.push_back(n);
  }
  std::sort(out.begin(), out.end());
  return out;
}

static void check_normalized_axes(const std::vector<int> &shape,
                                  const std::vector<int> &axes) {
  checked_numel(shape);
  for (size_t i = 0; i < axes.size(); i++)
    if (axes[i] < 0 || axes[i] >= static_cast<int>(shape.size()) ||
        (i > 0 && axes[i] <= axes[i - 1]))
      throw std::invalid_argument(
          "reduction axes " + shape_to_str(axes) +
          " must be sorted, unique and in range for shape " +
          shape_to_str(shape));
}

std::vector<int> reduction_shape(const std::vector<int> &shape,
                                 const std::vector<int> &axes, bool keepdims) {
  check_normalized_axes(shape, axes);
  std::vector<int> out;
  size_t next = 0;
  for (size_t i = 0; i < shape.size(); i++) {
    if (next < axes.size() && axes[next] == static_cast<int>(i)) {
      next++;
      if (keepdims)
        out.push_back(1);
    } else {
      out.push_back(shape[i]);
    }
  }
  return out;
}

int reduction_size(const std::vector<int> &shape,
                   const std::vector<int> &axes) {
  check_normalized_axes(shape, axes);
  // checked_numel bounds the product of the dimensions, so this cannot wrap.
  int size = 1;
  for (int axis : axes)
    size *= shape[axis];
  return size;
}

ReduceSpec checked_reduce_spec(const std::vector<int> &shape,
                               const ReduceSpec &spec) {
  if (spec.kind != ReduceKind::Sum && spec.kind != ReduceKind::Mean &&
      spec.kind != ReduceKind::Min && spec.kind != ReduceKind::Max)
    throw std::invalid_argument(
        "unsupported reduction kind ReduceKind(" +
        std::to_string(static_cast<int>(spec.kind)) + ")");
  ReduceSpec out{spec.kind, normalize_axes(shape, spec.axes), spec.keepdims};
  if ((out.kind == ReduceKind::Min || out.kind == ReduceKind::Max) &&
      reduction_size(shape, out.axes) == 0)
    throw std::invalid_argument(reduce_kind_to_str(out.kind) +
                                " over zero elements of shape " +
                                shape_to_str(shape) + " has no identity");
  return out;
}

std::vector<int> matmul_shape(const std::vector<int> &lhs,
                              const std::vector<int> &rhs) {
  if (lhs.empty() || rhs.empty())
    throw std::invalid_argument("matmul operands need rank >= 1, got " +
                                shape_to_str(lhs) + " and " +
                                shape_to_str(rhs));
  checked_numel(lhs);
  checked_numel(rhs);
  std::vector<int> a = lhs.size() == 1 ? std::vector<int>{1, lhs[0]} : lhs;
  std::vector<int> b = rhs.size() == 1 ? std::vector<int>{rhs[0], 1} : rhs;
  if (a.back() != b[b.size() - 2])
    throw std::invalid_argument("matmul inner dimensions differ for shapes " +
                                shape_to_str(lhs) + " and " +
                                shape_to_str(rhs));
  std::vector<int> out;
  try {
    out = broadcast_shape({a.begin(), a.end() - 2}, {b.begin(), b.end() - 2});
  } catch (const std::invalid_argument &) {
    throw std::invalid_argument("matmul batch dimensions of shapes " +
                                shape_to_str(lhs) + " and " +
                                shape_to_str(rhs) + " do not broadcast");
  }
  if (lhs.size() > 1)
    out.push_back(a[a.size() - 2]);
  if (rhs.size() > 1)
    out.push_back(b.back());
  checked_numel(out);
  return out;
}

std::vector<int> gather_shape(const std::vector<int> &table,
                              const std::vector<int> &ids, int axis) {
  checked_numel(table);
  checked_numel(ids);
  if (axis < 0 || axis >= static_cast<int>(table.size()))
    throw std::invalid_argument("gather axis " + std::to_string(axis) +
                                " is out of range for table " + shape_to_str(table));
  if (table[axis] > max_gather_rows)
    throw std::invalid_argument("gather table " + shape_to_str(table) + " has " +
                                std::to_string(table[axis]) +
                                " rows on axis " + std::to_string(axis) +
                                "; float ids address at most 2^24");
  std::vector<int> out(table.begin(), table.begin() + axis);
  out.insert(out.end(), ids.begin(), ids.end());
  out.insert(out.end(), table.begin() + axis + 1, table.end());
  checked_numel(out);
  return out;
}

std::vector<int> scatter_add_shape(const std::vector<int> &ids,
                                   const std::vector<int> &values, int axis,
                                   int rows) {
  checked_numel(ids);
  checked_numel(values);
  size_t rank = ids.size();
  if (axis < 0 || static_cast<size_t>(axis) + rank > values.size() ||
      !std::equal(ids.begin(), ids.end(), values.begin() + axis))
    throw std::invalid_argument("scatter-add values " + shape_to_str(values) +
                                " do not hold ids " + shape_to_str(ids) +
                                " at axis " + std::to_string(axis));
  if (rows < 0 || rows > max_gather_rows)
    throw std::invalid_argument("scatter-add row count " + std::to_string(rows) +
                                " is outside [0, 2^24]");
  std::vector<int> out(values.begin(), values.begin() + axis);
  out.push_back(rows);
  out.insert(out.end(), values.begin() + axis + rank, values.end());
  checked_numel(out);
  return out;
}

void check_slice(const std::vector<int> &source, const std::vector<int> &starts,
                 const std::vector<int> &steps, const std::vector<int> &shape) {
  checked_numel(source);
  checked_numel(shape);
  bool valid = starts.size() == source.size() && steps.size() == source.size() &&
               shape.size() == source.size();
  for (size_t d = 0; valid && d < source.size(); d++)
    valid = steps[d] >= 1 && starts[d] >= 0 && starts[d] <= source[d] &&
            (shape[d] == 0 ||
             starts[d] + static_cast<long long>(steps[d]) * (shape[d] - 1) < source[d]);
  if (!valid)
    throw std::invalid_argument("slice of " + shape_to_str(source) + " with starts " +
                                shape_to_str(starts) + " and steps " + shape_to_str(steps) +
                                " cannot produce shape " + shape_to_str(shape));
}

void check_pad(const std::vector<int> &source, const std::vector<int> &starts,
               const std::vector<int> &shape) {
  checked_numel(source);
  checked_numel(shape);
  bool valid = starts.size() == source.size() && shape.size() == source.size();
  for (size_t d = 0; valid && d < source.size(); d++)
    valid = starts[d] >= 0 && shape[d] >= source[d] && shape[d] - source[d] >= starts[d];
  if (!valid)
    throw std::invalid_argument("pad of " + shape_to_str(source) + " at starts " +
                                shape_to_str(starts) + " cannot produce shape " +
                                shape_to_str(shape));
  for (size_t d = 0; d < source.size(); d++)
    if (shape[d] != source[d] && shape[d] > max_gather_rows)
      throw std::invalid_argument("pad to " + shape_to_str(shape) + " makes axis " +
                                  std::to_string(d) + " " + std::to_string(shape[d]) +
                                  " long; a padded axis holds at most 2^24 elements");
}

std::vector<int> permuted_shape(const std::vector<int> &shape,
                                const std::vector<int> &order) {
  checked_numel(shape);
  if (order.size() != shape.size())
    throw std::invalid_argument("permutation " + shape_to_str(order) +
                                " does not match the rank of shape " +
                                shape_to_str(shape));
  std::vector<bool> seen(shape.size());
  std::vector<int> out;
  for (int axis : order) {
    if (axis < 0 || axis >= static_cast<int>(shape.size()) || seen[axis])
      throw std::invalid_argument("permutation " + shape_to_str(order) +
                                  " is not a permutation of the axes of " +
                                  shape_to_str(shape));
    seen[axis] = true;
    out.push_back(shape[axis]);
  }
  return out;
}

std::shared_ptr<Tensor> tensor(float value) {
  return std::make_shared<Tensor>(value);
}
std::shared_ptr<Tensor> tensor(std::vector<int> shape,
                               std::vector<float> values) {
  return std::make_shared<Tensor>(std::move(shape), std::move(values));
}
std::shared_ptr<Tensor> full(std::vector<int> shape, float value) {
  int numel = checked_numel(shape);
  return std::make_shared<Tensor>(std::move(shape),
                                  std::vector<float>(numel, value));
}
std::shared_ptr<Tensor> zeros(std::vector<int> shape) {
  return full(std::move(shape), 0.0f);
}
std::shared_ptr<Tensor> ones(std::vector<int> shape) {
  return full(std::move(shape), 1.0f);
}
std::shared_ptr<Tensor> arange(double stop) { return arange(0, stop, 1); }
std::shared_ptr<Tensor> arange(double start, double stop, double step) {
  std::ostringstream call;
  call << "arange(" << start << ", " << stop << ", " << step << "): ";
  if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step))
    throw std::invalid_argument(call.str() + "arguments must be finite");
  if (step == 0)
    throw std::invalid_argument(call.str() + "step must be nonzero");
  if (step > 0 ? stop < start : stop > start)
    throw std::invalid_argument(call.str() + "step points away from stop");
  const double count = std::ceil((stop - start) / step);
  if (!(count <= INT_MAX))
    throw std::overflow_error(call.str() + "element count exceeds INT_MAX");
  std::vector<float> values(static_cast<size_t>(count));
  for (size_t i = 0; i < values.size(); i++)
    values[i] = static_cast<float>(start + step * static_cast<double>(i));
  return tensor({static_cast<int>(count)}, std::move(values));
}
std::shared_ptr<Tensor> eye(int n) { return eye(n, n); }
std::shared_ptr<Tensor> eye(int n, int m) {
  std::vector<float> values(checked_numel({n, m}), 0.0f);
  for (int i = 0; i < std::min(n, m); i++)
    values[static_cast<size_t>(i) * m + i] = 1.0f;
  return tensor({n, m}, std::move(values));
}
std::shared_ptr<Tensor> tensor(std::vector<int> shape,
                               std::initializer_list<float> values) {
  return std::make_shared<Tensor>(shape, std::vector<float>(values));
}

Tensor::Tensor(float data_) : src({}), op(Op::CONST), numel(1) {
  data = data_;
  id = ids++;
}

Tensor::Tensor(std::vector<int> shape_, std::vector<float> data_)
    : shape(std::move(shape_)), op(Op::ARRAY) {
  numel = checked_numel(shape);
  strides = contiguous_strides(shape);
  if (data_.size() != static_cast<size_t>(numel)) {

    throw std::runtime_error("Tensor data size does not match shape");
  }

  data = new float[numel];
  std::copy(data_.begin(), data_.end(), std::get<float *>(data));
  id = ids++;
}
static std::shared_ptr<Tensor>
make_node(Op opcode, std::vector<std::shared_ptr<Tensor>> src,
          std::vector<int> shape) {
  auto res = std::make_shared<Tensor>(0.0f);
  res->numel = checked_numel(shape);
  res->strides = contiguous_strides(shape);
  res->shape = std::move(shape);
  res->op = opcode;
  res->src = std::move(src);
  return res;
}

static std::shared_ptr<Tensor> make_unary_op(Op opcode,
                                             std::shared_ptr<Tensor> operand,
                                             std::vector<int> shape) {
  if (!operand)
    throw std::invalid_argument(op_to_str(opcode) + " operand is null");
  return make_node(opcode, {std::move(operand)}, std::move(shape));
}

std::shared_ptr<Tensor> make_binary_op(Op opcode, std::shared_ptr<Tensor> lhs,
                                       std::shared_ptr<Tensor> rhs) {
  if (!lhs || !rhs)
    throw std::invalid_argument(op_to_str(opcode) + " operand is null");
  std::vector<int> out_shape = opcode == Op::MATMUL
                                   ? matmul_shape(lhs->shape, rhs->shape)
                                   : broadcast_shape(lhs->shape, rhs->shape);
  return make_node(opcode, {lhs, rhs}, std::move(out_shape));
}

std::shared_ptr<Tensor> Tensor::add(const std::shared_ptr<Tensor> &other) {
  return make_binary_op(Op::ADD, shared_from_this(), other);
}

std::shared_ptr<Tensor> Tensor::sub(const std::shared_ptr<Tensor> &other) {
  return make_binary_op(Op::SUB, shared_from_this(), other);
}
std::shared_ptr<Tensor> Tensor::div(const std::shared_ptr<Tensor> &other) {
  return make_binary_op(Op::DIV, shared_from_this(), other);
}

std::shared_ptr<Tensor> Tensor::mul(const std::shared_ptr<Tensor> &other) {
  return make_binary_op(Op::MUL, shared_from_this(), other);
}
std::shared_ptr<Tensor> Tensor::matmul(const std::shared_ptr<Tensor> &other) {
  return make_binary_op(Op::MATMUL, shared_from_this(), other);
}

std::shared_ptr<Tensor> Tensor::reduce(ReduceKind kind,
                                       std::optional<std::vector<int>> axes,
                                       bool keepdims) {
  ReduceSpec spec{kind, {}, keepdims};
  if (axes)
    spec.axes = std::move(*axes);
  else
    spec.axes = normalize_axes(shape, std::nullopt);
  spec = checked_reduce_spec(shape, spec);
  auto res = make_node(Op::REDUCE, {shared_from_this()},
                       reduction_shape(shape, spec.axes, spec.keepdims));
  res->reduction = std::move(spec);
  return res;
}

std::shared_ptr<Tensor> Tensor::sum() { return reduce(ReduceKind::Sum); }
std::shared_ptr<Tensor> Tensor::sum(const std::vector<int> &axes,
                                    bool keepdims) {
  return reduce(ReduceKind::Sum, axes, keepdims);
}
std::shared_ptr<Tensor> Tensor::mean() { return reduce(ReduceKind::Mean); }
std::shared_ptr<Tensor> Tensor::mean(const std::vector<int> &axes,
                                     bool keepdims) {
  return reduce(ReduceKind::Mean, axes, keepdims);
}
std::shared_ptr<Tensor>(Tensor::min)() { return reduce(ReduceKind::Min); }
std::shared_ptr<Tensor>(Tensor::min)(const std::vector<int> &axes,
                                     bool keepdims) {
  return reduce(ReduceKind::Min, axes, keepdims);
}
std::shared_ptr<Tensor>(Tensor::max)() { return reduce(ReduceKind::Max); }
std::shared_ptr<Tensor>(Tensor::max)(const std::vector<int> &axes,
                                     bool keepdims) {
  return reduce(ReduceKind::Max, axes, keepdims);
}

std::shared_ptr<Tensor> Tensor::exp() {
  return make_unary_op(Op::EXP, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::log() {
  return make_unary_op(Op::LOG, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::sqrt() {
  return make_unary_op(Op::SQRT, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::abs() {
  return make_unary_op(Op::ABS, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::tanh() {
  return make_unary_op(Op::TANH, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::erf() {
  return make_unary_op(Op::ERF, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::sin() {
  return make_unary_op(Op::SIN, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::cos() {
  return make_unary_op(Op::COS, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::detach() {
  return make_unary_op(Op::DETACH, shared_from_this(), shape);
}
std::shared_ptr<Tensor> Tensor::relu() {
  return make_binary_op(Op::MAXIMUM, shared_from_this(), tensor(0.0f));
}
std::shared_ptr<Tensor> Tensor::clamp(float lo, float hi) {
  return make_binary_op(
      Op::MINIMUM, make_binary_op(Op::MAXIMUM, shared_from_this(), tensor(lo)),
      tensor(hi));
}

// Movements that change nothing return the operand.
std::shared_ptr<Tensor> Tensor::reshape(std::vector<int> new_shape) {
  int inferred = -1;
  long long known = 1;
  for (size_t i = 0; i < new_shape.size(); i++) {
    if (new_shape[i] == -1) {
      if (inferred >= 0)
        throw std::invalid_argument("reshape to " + shape_to_str(new_shape) +
                                    " infers more than one dimension");
      inferred = static_cast<int>(i);
    } else {
      if (new_shape[i] < 0)
        throw std::invalid_argument("reshape to " + shape_to_str(new_shape) +
                                    " has a negative dimension");
      known *= new_shape[i];
    }
  }
  if (inferred >= 0) {
    if (known == 0 || numel % known != 0)
      throw std::invalid_argument("cannot reshape " + shape_to_str(shape) +
                                  " to " + shape_to_str(new_shape));
    new_shape[inferred] = static_cast<int>(numel / known);
  }
  if (checked_numel(new_shape) != numel)
    throw std::invalid_argument("cannot reshape " + shape_to_str(shape) +
                                " (" + std::to_string(numel) +
                                " elements) to " + shape_to_str(new_shape));
  if (new_shape == shape)
    return shared_from_this();
  return make_unary_op(Op::RESHAPE, shared_from_this(), std::move(new_shape));
}

std::shared_ptr<Tensor> Tensor::flatten(int start_dim) {
  int rank = static_cast<int>(shape.size());
  int start = start_dim < 0 ? start_dim + rank : start_dim;
  if (start < 0 || start > std::max(rank - 1, 0))
    throw std::invalid_argument("flatten start " + std::to_string(start_dim) +
                                " is out of range for shape " +
                                shape_to_str(shape));
  std::vector<int> merged(shape.begin(), shape.begin() + start);
  int tail = 1;
  for (int d = start; d < rank; d++)
    tail *= shape[d];
  merged.push_back(tail);
  return reshape(std::move(merged));
}

std::shared_ptr<Tensor> Tensor::permute(std::vector<int> order) {
  int rank = static_cast<int>(shape.size());
  for (int &axis : order)
    if (axis < 0)
      axis += rank;
  auto out = permuted_shape(shape, order);
  bool identity = true;
  for (int d = 0; d < rank; d++)
    identity = identity && order[d] == d;
  if (identity)
    return shared_from_this();
  auto res = make_unary_op(Op::PERMUTE, shared_from_this(), std::move(out));
  res->permutation = std::move(order);
  return res;
}

std::shared_ptr<Tensor> Tensor::transpose(int axis0, int axis1) {
  int rank = static_cast<int>(shape.size());
  auto axes = normalize_axes(shape, std::vector<int>{axis0});
  int a = axes[0];
  int b = normalize_axes(shape, std::vector<int>{axis1})[0];
  std::vector<int> order(rank);
  std::iota(order.begin(), order.end(), 0);
  std::swap(order[a], order[b]);
  return permute(std::move(order));
}

std::shared_ptr<Tensor> Tensor::expand(std::vector<int> new_shape) {
  if (broadcast_shape(shape, new_shape) != new_shape)
    throw std::invalid_argument("cannot expand " + shape_to_str(shape) +
                                " to " + shape_to_str(new_shape));
  if (new_shape == shape)
    return shared_from_this();
  return make_unary_op(Op::EXPAND, shared_from_this(), std::move(new_shape));
}

std::shared_ptr<Tensor> Tensor::slice(int axis, int start, int stop, int step) {
  const int d = normalize_axes(shape, std::vector<int>{axis})[0];
  if (step < 1)
    throw std::invalid_argument("slice step " + std::to_string(step) +
                                " must be positive");
  const long long n = shape[d];
  auto bound = [n](long long i) { return std::clamp(i < 0 ? i + n : i, 0LL, n); };
  const long long first = bound(start), last = bound(stop);
  const int count = first < last ? static_cast<int>((last - first + step - 1) / step) : 0;
  if (count == shape[d])
    return shared_from_this();
  auto out = shape;
  out[d] = count;
  auto res = make_unary_op(Op::SLICE, shared_from_this(), std::move(out));
  res->starts.assign(shape.size(), 0);
  res->steps.assign(shape.size(), 1);
  // Equal windows build equal nodes: an empty axis starts at 0, and an axis
  // with at most one element steps by 1.
  res->starts[d] = count ? static_cast<int>(first) : 0;
  res->steps[d] = count > 1 ? step : 1;
  return res;
}

std::shared_ptr<Tensor> Tensor::pad(const std::vector<std::pair<int, int>> &widths,
                                    float value) {
  if (widths.size() != shape.size())
    throw std::invalid_argument("pad of " + shape_to_str(shape) + " needs " +
                                std::to_string(shape.size()) +
                                " {before, after} pairs, got " +
                                std::to_string(widths.size()));
  std::vector<int> starts, out;
  for (size_t d = 0; d < shape.size(); d++) {
    auto [before, after] = widths[d];
    if (before < 0 || after < 0)
      throw std::invalid_argument("pad widths {" + std::to_string(before) + ", " +
                                  std::to_string(after) + "} on axis " +
                                  std::to_string(d) + " must be nonnegative");
    const long long extent = static_cast<long long>(shape[d]) + before + after;
    if (extent > max_gather_rows && extent != shape[d])
      throw std::invalid_argument("pad makes axis " + std::to_string(d) + " of " +
                                  shape_to_str(shape) + " " + std::to_string(extent) +
                                  " long; a padded axis holds at most 2^24 elements");
    starts.push_back(before);
    out.push_back(static_cast<int>(extent));
  }
  if (out == shape)
    return shared_from_this();
  check_pad(shape, starts, out);
  auto res = make_unary_op(Op::PAD, shared_from_this(), std::move(out));
  res->starts = std::move(starts);
  res->const_value = value;
  return res;
}

std::span<float> Tensor::values() {
  if (op != Op::ARRAY || !std::holds_alternative<float *>(data) ||
      !std::get<float *>(data))
    throw std::logic_error("values() needs an ARRAY Tensor, not " +
                           op_to_str(op));
  return {std::get<float *>(data), static_cast<size_t>(numel)};
}

std::shared_ptr<Tensor> Tensor::store(const std::shared_ptr<Tensor> &) {
  throw std::logic_error("Tensor::store is not supported: generate() writes "
                         "the result to the caller-supplied output buffer");
}

void Tensor::render(genType type) {
  GenerateOptions options;
  options.backend = type;
  const char *noopt = std::getenv("NOOPT");
  options.optimize = !(noopt && std::strcmp(noopt, "TRUE") == 0);
  std::cout << generate(shared_from_this(), options).source;
}

void Tensor::print_data() {
  if (std::holds_alternative<float *>(data)) {
    for (int i = 0; i < numel; i++) {
      std::cout << std::get<float *>(data)[i] << "\n";
    }
  }
}

Tensor::~Tensor() {
  std::vector<std::shared_ptr<Tensor>> pending = std::move(src);
  while (!pending.empty()) {
    std::shared_ptr<Tensor> t = std::move(pending.back());
    pending.pop_back();
    // Last owner: take its sources so its destructor has nothing to recurse
    // into. Shared Tensors are left to their remaining owners.
    if (t.use_count() == 1) {
      for (auto &s : t->src)
        pending.push_back(std::move(s));
      t->src.clear();
    }
  }
  if (std::holds_alternative<float *>(data)) {
    if (std::get<float *>(data) != nullptr) {
      delete[] std::get<float *>(data);
    }
  }
}

std::shared_ptr<Tensor> operator+(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->add(b);
}

std::shared_ptr<Tensor> operator*(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->mul(b);
}

std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->sub(b);
}

std::shared_ptr<Tensor> operator/(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return a->div(b);
}

std::shared_ptr<Tensor> matmul(const std::shared_ptr<Tensor> &a,
                               const std::shared_ptr<Tensor> &b) {
  if (!a)
    throw std::invalid_argument("MATMUL operand is null");
  return a->matmul(b);
}

std::shared_ptr<Tensor> reduce(const std::shared_ptr<Tensor> &a,
                               ReduceKind kind,
                               std::optional<std::vector<int>> axes,
                               bool keepdims) {
  if (!a)
    throw std::invalid_argument("REDUCE operand is null");
  return a->reduce(kind, std::move(axes), keepdims);
}

std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Sum);
}
std::shared_ptr<Tensor> sum(const std::shared_ptr<Tensor> &a,
                            const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Sum, axes, keepdims);
}
std::shared_ptr<Tensor> mean(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Mean);
}
std::shared_ptr<Tensor> mean(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Mean, axes, keepdims);
}
std::shared_ptr<Tensor>(min)(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Min);
}
std::shared_ptr<Tensor>(min)(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Min, axes, keepdims);
}
std::shared_ptr<Tensor>(max)(const std::shared_ptr<Tensor> &a) {
  return reduce(a, ReduceKind::Max);
}
std::shared_ptr<Tensor>(max)(const std::shared_ptr<Tensor> &a,
                             const std::vector<int> &axes, bool keepdims) {
  return reduce(a, ReduceKind::Max, axes, keepdims);
}

std::shared_ptr<Tensor> maximum(const std::shared_ptr<Tensor> &a,
                                const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::MAXIMUM, a, b);
}
std::shared_ptr<Tensor> minimum(const std::shared_ptr<Tensor> &a,
                                const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::MINIMUM, a, b);
}
std::shared_ptr<Tensor> less(const std::shared_ptr<Tensor> &a,
                             const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::CMPLT, a, b);
}
std::shared_ptr<Tensor> equal(const std::shared_ptr<Tensor> &a,
                              const std::shared_ptr<Tensor> &b) {
  return make_binary_op(Op::CMPEQ, a, b);
}
std::shared_ptr<Tensor> where(const std::shared_ptr<Tensor> &condition,
                              const std::shared_ptr<Tensor> &a,
                              const std::shared_ptr<Tensor> &b) {
  if (!condition || !a || !b)
    throw std::invalid_argument("WHERE operand is null");
  auto shape = broadcast_shape(condition->shape,
                               broadcast_shape(a->shape, b->shape));
  return make_node(Op::WHERE, {condition, a, b}, std::move(shape));
}
std::shared_ptr<Tensor> gather(const std::shared_ptr<Tensor> &table,
                               const std::shared_ptr<Tensor> &ids, int axis) {
  if (!table || !ids)
    throw std::invalid_argument("GATHER operand is null");
  axis = normalize_axes(table->shape, std::vector<int>{axis})[0];
  auto res = make_node(Op::GATHER, {table, ids},
                       gather_shape(table->shape, ids->shape, axis));
  res->axis = axis;
  return res;
}
static std::shared_ptr<Tensor> scatter_node(Op op, const std::shared_ptr<Tensor> &table,
                                            const std::shared_ptr<Tensor> &ids,
                                            const std::shared_ptr<Tensor> &values,
                                            int axis) {
  if (!table || !ids || !values)
    throw std::invalid_argument(op_to_str(op) + " operand is null");
  axis = normalize_axes(table->shape, std::vector<int>{axis})[0];
  auto gathered = gather_shape(table->shape, ids->shape, axis);
  if (values->shape != gathered)
    throw std::invalid_argument(op_to_str(op) + " values " + shape_to_str(values->shape) +
                                " must have shape " + shape_to_str(gathered) +
                                ", which gather gives for these ids");
  auto res = make_node(op, {ids, values, table}, table->shape);
  res->axis = axis;
  return res;
}
std::shared_ptr<Tensor> scatter(const std::shared_ptr<Tensor> &table,
                                const std::shared_ptr<Tensor> &ids,
                                const std::shared_ptr<Tensor> &values, int axis) {
  return scatter_node(Op::SCATTER, table, ids, values, axis);
}
std::shared_ptr<Tensor> scatter_add(const std::shared_ptr<Tensor> &table,
                                    const std::shared_ptr<Tensor> &ids,
                                    const std::shared_ptr<Tensor> &values, int axis) {
  return scatter_node(Op::SCATTER_ADD, table, ids, values, axis);
}
// A vector shaped to broadcast along axis of a rank-`rank` tensor.
static std::shared_ptr<Tensor> along(const std::shared_ptr<Tensor> &vector,
                                     int axis, size_t rank) {
  std::vector<int> shape(rank - static_cast<size_t>(axis), 1);
  shape[0] = vector->shape[0];
  return reshape(vector, std::move(shape));
}
static std::shared_ptr<Tensor> arg_extreme(const std::shared_ptr<Tensor> &a,
                                           ReduceKind kind, int axis,
                                           bool keepdims, const char *name) {
  if (!a)
    throw std::invalid_argument(std::string(name) + ": input is null");
  axis = normalize_axes(a->shape, std::vector<int>{axis})[0];
  const int n = a->shape[axis];
  if (n == 0 || n > max_gather_rows)
    throw std::invalid_argument(std::string(name) + ": axis " +
                                std::to_string(axis) + " of shape " +
                                shape_to_str(a->shape) +
                                " must hold 1 to 2^24 elements");
  // A row holding NaN has a NaN extreme, which equals nothing, so its hits are
  // its NaNs.
  auto extreme = reduce(a, kind, std::vector<int>{axis}, true);
  auto hit = where(equal(a, a), equal(a, extreme), tensor(1.0f));
  auto first = where(hit, along(arange(n), axis, a->shape.size()),
                     tensor(std::numeric_limits<float>::infinity()));
  return detach((min)(first, {axis}, keepdims));
}
std::shared_ptr<Tensor> argmax(const std::shared_ptr<Tensor> &a, int axis,
                               bool keepdims) {
  return arg_extreme(a, ReduceKind::Max, axis, keepdims, "argmax");
}
std::shared_ptr<Tensor> argmin(const std::shared_ptr<Tensor> &a, int axis,
                               bool keepdims) {
  return arg_extreme(a, ReduceKind::Min, axis, keepdims, "argmin");
}
std::shared_ptr<Tensor> cumsum(const std::shared_ptr<Tensor> &a, int axis) {
  if (!a)
    throw std::invalid_argument("cumsum: input is null");
  axis = normalize_axes(a->shape, std::vector<int>{axis})[0];
  const int n = a->shape[axis];
  // out[..., i, ...] sums the copies x[..., j, ...] along a new axis j after
  // axis i. Terms with j > i become -0, and x + (-0) is x for every x.
  std::vector<int> copies = a->shape;
  copies.insert(copies.begin() + axis, n);
  std::vector<int> one_copy = copies;
  one_copy[axis] = 1;
  const size_t rank = copies.size();
  auto positions = arange(n);
  auto later = less(along(positions, axis, rank), along(positions, axis + 1, rank));
  auto terms = where(later, tensor(-0.0f), expand(reshape(a, one_copy), copies));
  return sum(terms, {axis + 1});
}
// x * -1 is exact negation.
std::shared_ptr<Tensor> operator-(const std::shared_ptr<Tensor> &a) {
  return a * tensor(-1.0f);
}

static const std::shared_ptr<Tensor> &operand(const std::shared_ptr<Tensor> &a,
                                              const char *what) {
  if (!a)
    throw std::invalid_argument(std::string(what) + " operand is null");
  return a;
}
std::shared_ptr<Tensor> exp(const std::shared_ptr<Tensor> &a) {
  return operand(a, "EXP")->exp();
}
std::shared_ptr<Tensor> log(const std::shared_ptr<Tensor> &a) {
  return operand(a, "LOG")->log();
}
std::shared_ptr<Tensor> sqrt(const std::shared_ptr<Tensor> &a) {
  return operand(a, "SQRT")->sqrt();
}
std::shared_ptr<Tensor> abs(const std::shared_ptr<Tensor> &a) {
  return operand(a, "ABS")->abs();
}
std::shared_ptr<Tensor> tanh(const std::shared_ptr<Tensor> &a) {
  return operand(a, "TANH")->tanh();
}
std::shared_ptr<Tensor> erf(const std::shared_ptr<Tensor> &a) {
  return operand(a, "ERF")->erf();
}
std::shared_ptr<Tensor> pow(const std::shared_ptr<Tensor> &base,
                            const std::shared_ptr<Tensor> &exponent) {
  return make_binary_op(Op::POW, base, exponent);
}
std::shared_ptr<Tensor> pow(const std::shared_ptr<Tensor> &base, float exponent) {
  return make_binary_op(Op::POW, base, tensor(exponent));
}
std::shared_ptr<Tensor> sin(const std::shared_ptr<Tensor> &a) {
  return operand(a, "SIN")->sin();
}
std::shared_ptr<Tensor> cos(const std::shared_ptr<Tensor> &a) {
  return operand(a, "COS")->cos();
}
std::shared_ptr<Tensor> detach(const std::shared_ptr<Tensor> &a) {
  return operand(a, "DETACH")->detach();
}
std::shared_ptr<Tensor> stateless_uniform(const std::shared_ptr<Tensor> &seed,
                                          std::vector<int> shape, std::uint32_t stream) {
  if (checked_numel(operand(seed, "RAND")->shape) != 1)
    throw std::invalid_argument("stateless_uniform: seed " + shape_to_str(seed->shape) +
                                " must hold one element");
  auto res = make_node(Op::RAND, {seed->shape.empty() ? seed : reshape(seed, {})},
                       std::move(shape));
  res->stream = stream;
  return res;
}
std::shared_ptr<Tensor> relu(const std::shared_ptr<Tensor> &a) {
  return operand(a, "MAXIMUM")->relu();
}
std::shared_ptr<Tensor> clamp(const std::shared_ptr<Tensor> &a, float lo, float hi) {
  return operand(a, "MAXIMUM")->clamp(lo, hi);
}
std::shared_ptr<Tensor> reshape(const std::shared_ptr<Tensor> &a,
                                std::vector<int> shape) {
  return operand(a, "RESHAPE")->reshape(std::move(shape));
}
std::shared_ptr<Tensor> flatten(const std::shared_ptr<Tensor> &a,
                                int start_dim) {
  return operand(a, "RESHAPE")->flatten(start_dim);
}
std::shared_ptr<Tensor> permute(const std::shared_ptr<Tensor> &a,
                                std::vector<int> order) {
  return operand(a, "PERMUTE")->permute(std::move(order));
}
std::shared_ptr<Tensor> transpose(const std::shared_ptr<Tensor> &a,
                                  int axis0, int axis1) {
  return operand(a, "PERMUTE")->transpose(axis0, axis1);
}
std::shared_ptr<Tensor> expand(const std::shared_ptr<Tensor> &a,
                               std::vector<int> shape) {
  return operand(a, "EXPAND")->expand(std::move(shape));
}
std::shared_ptr<Tensor> slice(const std::shared_ptr<Tensor> &a, int axis,
                              int start, int stop, int step) {
  return operand(a, "SLICE")->slice(axis, start, stop, step);
}
std::shared_ptr<Tensor> pad(const std::shared_ptr<Tensor> &a,
                            const std::vector<std::pair<int, int>> &widths, float value) {
  return operand(a, "PAD")->pad(widths, value);
}

std::shared_ptr<Tensor> concat(const std::vector<std::shared_ptr<Tensor>> &tensors,
                               int axis) {
  if (tensors.empty())
    throw std::invalid_argument("concat needs at least one tensor");
  for (const auto &t : tensors)
    operand(t, "concat");
  const auto &first = tensors[0]->shape;
  const int d = normalize_axes(first, std::vector<int>{axis})[0];
  long long total = 0;
  int filled = 0;
  for (const auto &t : tensors) {
    bool same = t->shape.size() == first.size();
    for (size_t k = 0; same && k < first.size(); k++)
      same = static_cast<int>(k) == d || t->shape[k] == first[k];
    if (!same)
      throw std::invalid_argument("concat along axis " + std::to_string(d) + " of " +
                                  shape_to_str(first) + " and " + shape_to_str(t->shape) +
                                  " needs equal ranks and equal extents off that axis");
    total += t->shape[d];
    filled += t->shape[d] > 0;
  }
  if (total > max_gather_rows && filled > 1)
    throw std::invalid_argument("concat makes axis " + std::to_string(d) + " " +
                                std::to_string(total) +
                                " long; concat joins at most 2^24 elements along its axis");
  std::shared_ptr<Tensor> result;
  int offset = 0;
  for (const auto &t : tensors) {
    const int n = t->shape[d];
    if (n == 0)
      continue;
    std::vector<std::pair<int, int>> widths(first.size(), {0, 0});
    widths[d] = {offset, static_cast<int>(total) - offset - n};
    auto part = pad(t, widths, -0.0f);
    result = result ? result + part : part;
    offset += n;
  }
  return result ? result : tensors[0];
}

std::shared_ptr<Tensor> stack(const std::vector<std::shared_ptr<Tensor>> &tensors,
                              int axis) {
  if (tensors.empty())
    throw std::invalid_argument("stack needs at least one tensor");
  for (const auto &t : tensors)
    operand(t, "stack");
  const auto &first = tensors[0]->shape;
  const int rank = static_cast<int>(first.size()) + 1;
  const int d = axis < 0 ? axis + rank : axis;
  if (d < 0 || d >= rank)
    throw std::invalid_argument("stack axis " + std::to_string(axis) +
                                " is out of range for the rank " + std::to_string(rank) +
                                " result of stacking " + shape_to_str(first));
  auto shape = first;
  shape.insert(shape.begin() + d, 1);
  std::vector<std::shared_ptr<Tensor>> parts;
  for (const auto &t : tensors) {
    if (t->shape != first)
      throw std::invalid_argument("stack needs equal shapes, got " + shape_to_str(first) +
                                  " and " + shape_to_str(t->shape));
    parts.push_back(reshape(t, shape));
  }
  return concat(parts, d);
}

std::vector<std::shared_ptr<Tensor>> split(const std::shared_ptr<Tensor> &a,
                                           const std::vector<int> &sizes, int axis) {
  const auto &shape = operand(a, "split")->shape;
  const int d = normalize_axes(shape, std::vector<int>{axis})[0];
  long long total = 0;
  for (int size : sizes) {
    if (size < 0)
      throw std::invalid_argument("split sizes " + shape_to_str(sizes) +
                                  " must be nonnegative");
    total += size;
  }
  if (total != shape[d])
    throw std::invalid_argument("split sizes " + shape_to_str(sizes) + " sum to " +
                                std::to_string(total) + ", not the " +
                                std::to_string(shape[d]) + " elements on axis " +
                                std::to_string(d) + " of " + shape_to_str(shape));
  std::vector<std::shared_ptr<Tensor>> parts;
  int start = 0;
  for (int size : sizes) {
    parts.push_back(slice(a, d, start, start + size));
    start += size;
  }
  return parts;
}

std::vector<std::shared_ptr<Tensor>> split(const std::shared_ptr<Tensor> &a, int size,
                                           int axis) {
  const auto &shape = operand(a, "split")->shape;
  const int d = normalize_axes(shape, std::vector<int>{axis})[0];
  const int n = shape[d];
  if (size < 0 || (size == 0 && n != 0))
    throw std::invalid_argument("split size " + std::to_string(size) +
                                " must be positive for the " + std::to_string(n) +
                                " elements on axis " + std::to_string(d));
  std::vector<int> sizes;
  for (long long start = 0; start < n; start += size)
    sizes.push_back(static_cast<int>(std::min<long long>(size, n - start)));
  if (sizes.empty())
    sizes.push_back(0);
  return split(a, sizes, d);
}
