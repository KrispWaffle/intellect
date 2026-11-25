#include "frontend/autograd.hpp"
#include "compiler/graph.hpp"
#include <algorithm>
#include <deque>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace {
std::string describe(const Tensor &t) {
  return t.op == Op::CUDA_OP ? "cuda_op " + t.cuda_op->entry
                             : op_to_str(t.op) + " " + shape_to_str(t.shape);
}

TensorPtr fit(TensorPtr g, const std::vector<int> &shape) {
  if (g->shape == shape)
    return g;
  auto joint = broadcast_shape(g->shape, shape);
  if (joint != g->shape)
    g = expand(g, joint);
  size_t lead = g->shape.size() - shape.size();
  if (lead) {
    std::vector<int> leading(lead);
    std::iota(leading.begin(), leading.end(), 0);
    g = sum(g, leading);
  }
  std::vector<int> stretched;
  for (size_t d = 0; d < shape.size(); d++)
    if (shape[d] == 1 && g->shape[d] != 1)
      stretched.push_back(static_cast<int>(d));
  if (!stretched.empty())
    g = sum(g, stretched, true);
  if (g->shape != shape)
    throw std::logic_error("gradients: cannot fit a " + shape_to_str(g->shape) +
                           " gradient to " + shape_to_str(shape));
  return g;
}

TensorPtr keep_axes(const TensorPtr &t, const std::vector<int> &kept) {
  return t->numel() == 1 ? t : reshape(t, kept);
}

TensorPtr unslice(TensorPtr g, const std::vector<int> &starts, const std::vector<int> &steps,
                  const std::vector<int> &shape) {
  std::vector<std::pair<int, int>> widths;
  for (size_t d = 0; d < shape.size(); d++) {
    int count = g->shape[d];
    if (count > 1 && steps[d] > 1) {
      auto split = g->shape;
      split.insert(split.begin() + static_cast<long>(d) + 1, 1);
      std::vector<std::pair<int, int>> spread(split.size(), {0, 0});
      spread[d + 1] = {0, steps[d] - 1};
      auto spaced = pad(reshape(g, split), spread);
      auto merged = g->shape;
      merged[d] = count * steps[d];
      count = std::min(merged[d], shape[d] - starts[d]);
      g = slice(reshape(spaced, merged), static_cast<int>(d), 0, count);
    }
    widths.push_back({starts[d], shape[d] - starts[d] - count});
  }
  return pad(g, widths);
}

TensorPtr unpad(TensorPtr g, const std::vector<int> &starts, const std::vector<int> &shape) {
  for (size_t d = 0; d < shape.size(); d++)
    g = slice(g, static_cast<int>(d), starts[d], starts[d] + shape[d]);
  return g;
}

std::vector<Tensor *> topological_order(const TensorPtr &root, bool through_detach = false) {
  std::vector<Tensor *> order;
  std::unordered_set<const Tensor *> done, visiting;
  std::vector<std::pair<Tensor *, bool>> stack{{root.get(), false}};
  while (!stack.empty()) {
    auto [t, resolved] = stack.back();
    stack.pop_back();
    if (resolved) {
      visiting.erase(t);
      done.insert(t);
      order.push_back(t);
      continue;
    }
    if (done.count(t))
      continue;
    if (!visiting.insert(t).second)
      throw std::invalid_argument("gradients: Tensor graph has a cycle");
    stack.push_back({t, true});
    if (t->op == Op::DETACH && !through_detach)
      continue;
    for (auto it = t->src.rbegin(); it != t->src.rend(); ++it) {
      if (!*it)
        throw std::invalid_argument("gradients: " + op_to_str(t->op) +
                                    " has a null source");
      if (!done.count(it->get()))
        stack.push_back({it->get(), false});
    }
  }
  return order;
}

bool linear_in_varying_sources(const Tensor &t, const std::unordered_set<const Tensor *> &varies) {
  auto from = [&](size_t i) { return varies.count(t.src[i].get()) > 0; };
  switch (t.op) {
  case Op::ADD:
  case Op::SUB:
  case Op::RESHAPE:
  case Op::PERMUTE:
  case Op::EXPAND:
  case Op::SLICE:
  case Op::PAD:
  case Op::CUDA_OP:
    return true;
  case Op::MUL:
  case Op::MATMUL:
    return !(from(0) && from(1));
  case Op::DIV:
    return !from(1);
  case Op::WHERE:
    return !from(0);
  case Op::REDUCE:
    return t.reduction.kind == ReduceKind::Sum || t.reduction.kind == ReduceKind::Mean;
  case Op::GATHER:
    return !from(1);
  case Op::SCATTER:
    return !from(0) && !from(1);
  case Op::SCATTER_ADD:
    return !from(0);
  default:
    return false;
  }
}

void require_linear_in(const TensorPtr &expression, const TensorPtr &u, const Tensor &output) {
  std::unordered_set<const Tensor *> varies{u.get()};
  for (Tensor *t : topological_order(expression, true)) {
    if (!std::any_of(t->src.begin(), t->src.end(),
                     [&](const TensorPtr &s) { return varies.count(s.get()) > 0; }))
      continue;
    if (!linear_in_varying_sources(*t, varies))
      throw std::invalid_argument("jvp: differentiating " + describe(output) +
                                  " uses the upstream gradient in " + describe(*t) +
                                  ", which is not linear in it or stops its gradient");
    varies.insert(t);
  }
}

std::vector<TensorPtr> backward(const TensorPtr &output, const std::vector<TensorPtr> &parameters,
                                TensorPtr seed) {
  std::unordered_set<const Tensor *> wanted;
  for (const auto &p : parameters) {
    if (!p)
      throw std::invalid_argument("gradients: parameter is null");
    wanted.insert(p.get());
  }

  auto order = topological_order(output);
  std::unordered_set<const Tensor *> needs;
  for (Tensor *t : order) {
    bool need = wanted.count(t) > 0;
    if (t->op != Op::DETACH)
      for (const auto &s : t->src)
        need = need || needs.count(s.get());
    if (need)
      needs.insert(t);
  }

  std::unordered_map<const Tensor *, TensorPtr> grads;
  grads[output.get()] = std::move(seed);
  auto contribute = [&](const TensorPtr &source, const TensorPtr &g) {
    if (!needs.count(source.get()))
      return;
    auto fitted = fit(g, source->shape);
    auto &slot = grads[source.get()];
    slot = slot ? slot + fitted : fitted;
  };

  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    Tensor *t = *it;
    auto found = grads.find(t);
    if (found == grads.end() || t->src.empty() || t->op == Op::DETACH)
      continue;
    TensorPtr g = found->second;
    if (t->gradient) {
      for (const auto &[source, gradient] : t->gradient(g))
        contribute(source, gradient);
      continue;
    }
    TensorPtr out = t->shared_from_this();
    const TensorPtr &a = t->src[0];
    const TensorPtr &b = t->src.size() > 1 ? t->src[1] : a;
    switch (t->op) {
    case Op::ADD:
      contribute(a, g);
      contribute(b, g);
      break;
    case Op::SUB:
      contribute(a, g);
      contribute(b, -g);
      break;
    case Op::MUL:
      contribute(a, g * b);
      contribute(b, g * a);
      break;
    case Op::DIV:
      contribute(a, g / b);
      contribute(b, -(g * out) / b);
      break;
    case Op::MAXIMUM:
    case Op::MINIMUM: {
      auto a_loses = t->op == Op::MAXIMUM ? less(a, b) : less(b, a);
      auto b_loses = t->op == Op::MAXIMUM ? less(b, a) : less(a, b);
      auto share = where(equal(a, b), g * tensor(0.5f), g);
      contribute(a, where(a_loses, tensor(0.0f), share));
      contribute(b, where(b_loses, tensor(0.0f), share));
      break;
    }
    case Op::CMPLT:
    case Op::CMPEQ:
    case Op::RAND:
      break;
    case Op::WHERE:
      contribute(b, where(a, g, tensor(0.0f)));
      contribute(t->src[2], where(a, tensor(0.0f), g));
      break;
    case Op::EXP:
      contribute(a, g * out);
      break;
    case Op::LOG:
      contribute(a, g / a);
      break;
    case Op::SQRT:
      contribute(a, g / (out + out));
      break;
    case Op::ABS: {
      auto sign = less(tensor(0.0f), a) - less(a, tensor(0.0f));
      contribute(a, g * sign);
      break;
    }
    case Op::TANH:
      contribute(a, g * (tensor(1.0f) - out * out));
      break;
    case Op::ERF:
      contribute(a, g * (tensor(2 * std::numbers::inv_sqrtpi_v<float>) * exp(-(a * a))));
      break;
    case Op::POW: {
      // PyTorch's pow_backward_self and pow_backward_exponent. The base
      // gradient is 0 wherever y == 0, even for an infinite upstream gradient.
      // The exponent gradient is g * 0 where x == 0 and y >= 0, where
      // x^y * log(x) would be NaN or -inf; y >= 0 is false for NaN y.
      auto zero = tensor(0.0f);
      auto zero_exponent = equal(b, zero);
      auto factor = where(zero_exponent, zero, b * pow(a, b - tensor(1.0f)));
      contribute(a, where(zero_exponent, zero, g * factor));
      auto nonnegative = less(zero, b) + equal(b, zero);
      contribute(b, g * where(equal(a, zero) * nonnegative, zero, out * log(a)));
      break;
    }
    case Op::SIN:
      contribute(a, g * cos(a));
      break;
    case Op::COS:
      contribute(a, g * -sin(a));
      break;
    case Op::MATMUL: {
      auto A = a->shape.size() == 1 ? reshape(a, {1, a->shape[0]}) : a;
      auto B = b->shape.size() == 1 ? reshape(b, {b->shape[0], 1}) : b;
      auto G = reshape(g, matmul_shape(A->shape, B->shape));
      if (needs.count(a.get()))
        contribute(a, reshape(fit(matmul(G, transpose(B)), A->shape), a->shape));
      if (needs.count(b.get()))
        contribute(b, reshape(fit(matmul(transpose(A), G), B->shape), b->shape));
      break;
    }
    case Op::REDUCE: {
      const auto &axes = t->reduction.axes;
      auto kept = reduction_shape(a->shape, axes, true);
      auto gk = keep_axes(g, kept);
      switch (t->reduction.kind) {
      case ReduceKind::Sum:
        contribute(a, gk);
        break;
      case ReduceKind::Mean:
        contribute(a, gk / tensor(static_cast<float>(
                               reduction_size(a->shape, axes))));
        break;
      default: {
        auto mask = equal(a, keep_axes(out, kept));
        contribute(a, mask * gk / sum(mask, axes, true));
        break;
      }
      }
      break;
    }
    case Op::RESHAPE:
      contribute(a, reshape(g, a->shape));
      break;
    case Op::PERMUTE: {
      std::vector<int> inverse(t->permutation.size());
      for (size_t d = 0; d < inverse.size(); d++)
        inverse[t->permutation[d]] = static_cast<int>(d);
      contribute(a, permute(g, inverse));
      break;
    }
    case Op::EXPAND:
      contribute(a, g);
      break;
    case Op::SLICE:
      contribute(a, unslice(g, t->starts, t->steps, a->shape));
      break;
    case Op::PAD:
      contribute(a, unpad(g, t->starts, a->shape));
      break;
    case Op::GATHER:
      if (needs.count(a.get()))
        contribute(a, scatter_add(expand(tensor(0.0f), a->shape), b, g, t->axis));
      break;
    case Op::SCATTER:
    case Op::SCATTER_ADD: {
      // PyTorch's index_copy and index_add gradients. Each position's values
      // get its row's gradient, even a repeated id that scatter overwrote,
      // except that an invalid id, which writes nothing, gets +0 where
      // gather would give NaN.
      const int axis = t->axis;
      if (needs.count(b.get())) {
        auto valid = equal(gather(arange(t->shape[axis]), a), a);
        std::vector<int> along(b->shape.size(), 1);
        std::copy(a->shape.begin(), a->shape.end(), along.begin() + axis);
        contribute(b, where(reshape(valid, along), gather(g, a, axis), tensor(0.0f)));
      }
      if (needs.count(t->src[2].get()))
        contribute(t->src[2], t->op == Op::SCATTER
                                  ? scatter(g, a, expand(tensor(0.0f), b->shape), axis)
                                  : g);
      break;
    }
    case Op::CUDA_OP:
      if (std::any_of(t->src.begin(), t->src.end(),
                      [&](const TensorPtr &s) { return needs.count(s.get()) != 0; }))
        throw std::invalid_argument("gradients: cuda_op " + t->cuda_op->entry +
                                    " has no gradient; pass one to cuda_op() to "
                                    "differentiate through it");
      break;
    default:
      throw std::invalid_argument("gradients: cannot differentiate " +
                                  op_to_str(t->op));
    }
  }

  std::vector<TensorPtr> result;
  for (const auto &p : parameters) {
    auto found = grads.find(p.get());
    result.push_back(found != grads.end() ? found->second
                                          : fit(tensor(0.0f), p->shape));
  }
  return result;
}
}

std::vector<TensorPtr> gradients(const TensorPtr &output,
                                 const std::vector<TensorPtr> &parameters) {
  if (!output)
    throw std::invalid_argument("gradients: output is null");
  if (output->numel() != 1)
    throw std::invalid_argument("gradients: output must hold one element, "
                                "not " + shape_to_str(output->shape));
  return backward(output, parameters, fit(tensor(1.0f), output->shape));
}

TensorPtr jvp(const TensorPtr &output, const std::vector<TensorPtr> &inputs,
              const std::vector<TensorPtr> &tangents) {
  if (!output)
    throw std::invalid_argument("jvp: output is null");
  if (tangents.size() != inputs.size())
    throw std::invalid_argument("jvp: " + std::to_string(tangents.size()) + " tangents for " +
                                std::to_string(inputs.size()) + " inputs");
  for (size_t i = 0; i < inputs.size(); i++) {
    if (!inputs[i] || !tangents[i])
      throw std::invalid_argument("jvp: input or tangent " + std::to_string(i) + " is null");
    if (tangents[i]->shape != inputs[i]->shape)
      throw std::invalid_argument("jvp: tangent " + std::to_string(i) + " " +
                                  shape_to_str(tangents[i]->shape) + " must have its input's shape " +
                                  shape_to_str(inputs[i]->shape));
  }
  auto u = std::make_shared<Tensor>(Op::ARRAY, output->shape);
  auto pullback = backward(output, inputs, u);
  auto product = tensor(0.0f);
  for (size_t i = 0; i < inputs.size(); i++)
    product = product + sum(pullback[i] * tangents[i]);
  require_linear_in(product, u, *output);
  TensorPtr result;
  try {
    result = backward(product, {u}, tensor(1.0f))[0];
  } catch (const std::invalid_argument &e) {
    throw std::invalid_argument(std::string("jvp: ") + e.what());
  }
  const std::string kept = "jvp: differentiating " + describe(*output) + " leaves the upstream gradient ";
  const std::string why = ", so a gradient rule's own gradient is not constant in it";
  if (result == u)
    throw std::invalid_argument(kept + "as the result" + why);
  for (Tensor *t : topological_order(result, true))
    if (std::any_of(t->src.begin(), t->src.end(), [&](const TensorPtr &s) { return s == u; }))
      throw std::invalid_argument(kept + "in " + describe(*t) + why);
  return result;
}

std::vector<TensorPtr> vjp(const TensorPtr &output, const std::vector<TensorPtr> &parameters,
                           const TensorPtr &cotangent) {
  if (!output)
    throw std::invalid_argument("vjp: output is null");
  if (!cotangent)
    throw std::invalid_argument("vjp: cotangent is null");
  if (cotangent->shape != output->shape)
    throw std::invalid_argument("vjp: cotangent " + shape_to_str(cotangent->shape) +
                                " must have the output's shape " + shape_to_str(output->shape));
  return backward(output, parameters, cotangent);
}

TensorPtr custom_gradient(const TensorPtr &output, std::vector<TensorPtr> inputs,
                          CustomGradient rule) {
  if (!output)
    throw std::invalid_argument("custom_gradient: output is null");
  if (!rule)
    throw std::invalid_argument("custom_gradient: rule is empty");
  std::unordered_set<const Tensor *> missing, seen{output.get()};
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i])
      throw std::invalid_argument("custom_gradient: input " + std::to_string(i) + " is null");
    missing.insert(inputs[i].get());
  }
  std::deque<const Tensor *> queue{output.get()};
  while (!missing.empty() && !queue.empty()) {
    const Tensor *t = queue.front();
    queue.pop_front();
    if (t->op == Op::DETACH)
      continue;
    for (const auto &s : t->src) {
      if (!s)
        throw std::invalid_argument("custom_gradient: " + describe(*t) + " has a null source");
      missing.erase(s.get());
      if (seen.insert(s.get()).second)
        queue.push_back(s.get());
    }
  }
  for (size_t i = 0; i < inputs.size(); ++i)
    if (missing.count(inputs[i].get()))
      throw std::invalid_argument("custom_gradient: input " + std::to_string(i) + " " +
                                  shape_to_str(inputs[i]->shape) + " does not lie below " +
                                  describe(*output) + " without a detach between them");
  output->gradient = [rule = std::move(rule), inputs = std::move(inputs),
                      node = std::weak_ptr<Tensor>(output)](const TensorPtr &upstream) {
    const auto self = node.lock();
    const std::string who = "gradients: " + describe(*self) + "'s gradient ";
    const auto grads = rule(inputs, self, upstream);
    if (grads.size() != inputs.size())
      throw std::invalid_argument(who + "returned " + std::to_string(grads.size()) +
                                  " tensors for " + std::to_string(inputs.size()) + " inputs");
    std::vector<std::pair<TensorPtr, TensorPtr>> result;
    for (size_t i = 0; i < grads.size(); ++i) {
      if (!grads[i])
        continue;
      if (grads[i]->shape != inputs[i]->shape)
        throw std::invalid_argument(who + std::to_string(i) + " has shape " +
                                    shape_to_str(grads[i]->shape) + ", its input " +
                                    shape_to_str(inputs[i]->shape));
      result.push_back({inputs[i], grads[i]});
    }
    return result;
  };
  return output;
}
