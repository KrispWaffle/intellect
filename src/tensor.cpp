#include "tensor.hpp"
#include "graph.hpp"
#include "kernel.hpp"
#include <climits>
#include <cstring>
#include <iostream>
#include <unordered_set>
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

std::vector<int> elementwise_shape(const std::vector<int> &lhs,
                                   bool lhs_constant,
                                   const std::vector<int> &rhs,
                                   bool rhs_constant) {
  if (lhs == rhs)
    return lhs;
  if (lhs_constant && lhs.empty())
    return rhs;
  if (rhs_constant && rhs.empty())
    return lhs;
  throw std::invalid_argument(
      "elementwise operands need equal shapes or a scalar constant, got " +
      shape_to_str(lhs) + " and " + shape_to_str(rhs));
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
// No ARRAY reachable through src. Walked on demand instead of cached because
// src is public and can be rewired after construction.
static bool is_constant_tensor(const Tensor *root) {
  std::unordered_set<const Tensor *> visited;
  std::vector<const Tensor *> stack{root};
  while (!stack.empty()) {
    const Tensor *t = stack.back();
    stack.pop_back();
    if (!t || !visited.insert(t).second)
      continue;
    if (t->op == Op::ARRAY)
      return false;
    for (auto &s : t->src)
      stack.push_back(s.get());
  }
  return true;
}

std::shared_ptr<Tensor> make_binary_op(Op opcode, std::shared_ptr<Tensor> lhs,
                                       std::shared_ptr<Tensor> rhs) {
  if (!lhs || !rhs)
    throw std::invalid_argument(op_to_str(opcode) + " operand is null");
  // Equal shapes need no walk, so scalar-only chains stay linear to build.
  bool differ = lhs->shape != rhs->shape;
  std::vector<int> out_shape = elementwise_shape(
      lhs->shape, differ && lhs->shape.empty() && is_constant_tensor(lhs.get()),
      rhs->shape, differ && rhs->shape.empty() && is_constant_tensor(rhs.get()));

  auto res = std::make_shared<Tensor>(0.0f);
  res->numel = checked_numel(out_shape);
  res->strides = contiguous_strides(out_shape);
  res->shape = std::move(out_shape);
  res->op = opcode;
  res->src = {lhs, rhs};

  return res;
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
