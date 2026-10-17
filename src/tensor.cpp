#include "tensor.hpp"
#include "graph.hpp"
#include "kernel.hpp"
#include <algorithm>
#include <climits>
#include <cstring>
#include <iostream>
#include <numeric>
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

std::shared_ptr<Tensor> tensor(float value) {
  return std::make_shared<Tensor>(value);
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
