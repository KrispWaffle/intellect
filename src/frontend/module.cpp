#include "frontend/module.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace nn {
void Module::check_name(const std::string &name) const {
  if (name.empty() || name.find('.') != std::string::npos)
    throw std::invalid_argument("Module: name '" + name + "' must be nonempty and contain no '.'");
  auto named = [&](const auto &entry) { return entry.first == name; };
  if (std::any_of(own.begin(), own.end(), named) ||
      std::any_of(children.begin(), children.end(), named))
    throw std::invalid_argument("Module: name '" + name + "' is already registered");
}

TensorPtr Module::register_parameter(std::string name, TensorPtr parameter) {
  check_name(name);
  if (!parameter || parameter->op != Op::ARRAY)
    throw std::invalid_argument("Module: parameter '" + name + "' must be an ARRAY tensor");
  own.emplace_back(std::move(name), parameter);
  return parameter;
}

void Module::add_child(std::string name, std::shared_ptr<Module> child) {
  check_name(name);
  if (!child)
    throw std::invalid_argument("Module: child '" + name + "' is null");
  children.emplace_back(std::move(name), std::move(child));
}

void Module::append_entries(const std::string &prefix,
                            std::vector<std::pair<std::string, TensorPtr>> &entries) const {
  for (const auto &[name, parameter] : own)
    entries.emplace_back(prefix + name, parameter);
  for (const auto &[name, child] : children)
    child->append_entries(prefix + name + ".", entries);
}

std::vector<std::pair<std::string, TensorPtr>> Module::named_parameters() const {
  std::vector<std::pair<std::string, TensorPtr>> entries, unique;
  append_entries("", entries);
  std::unordered_set<const Tensor *> seen;
  for (auto &entry : entries)
    if (seen.insert(entry.second.get()).second)
      unique.push_back(std::move(entry));
  return unique;
}

std::vector<TensorPtr> Module::parameters() const {
  std::vector<TensorPtr> result;
  for (auto &[name, parameter] : named_parameters())
    result.push_back(std::move(parameter));
  return result;
}

StateDict Module::state_dict() const {
  std::vector<std::pair<std::string, TensorPtr>> entries;
  append_entries("", entries);
  return StateDict(entries.begin(), entries.end());
}

IncompatibleKeys Module::load_state_dict(const StateDict &dict, bool strict) {
  std::vector<std::pair<std::string, TensorPtr>> entries;
  append_entries("", entries);
  IncompatibleKeys keys;
  std::vector<std::pair<std::span<const float>, std::span<float>>> copies;
  std::unordered_set<std::string> expected;
  for (const auto &[key, parameter] : entries) {
    expected.insert(key);
    const auto found = dict.find(key);
    if (found == dict.end())
      keys.missing_keys.push_back(key);
    else
      copies.emplace_back(
          detail::checked_entry_values("Module::load_state_dict", key, found->second, parameter->shape),
          parameter->values());
  }
  for (const auto &[key, value] : dict)
    if (!expected.contains(key))
      keys.unexpected_keys.push_back(key);
  if (strict && (!keys.missing_keys.empty() || !keys.unexpected_keys.empty())) {
    auto join = [](const std::vector<std::string> &names) {
      std::string text;
      for (const auto &name : names)
        text += (text.empty() ? "" : ", ") + name;
      return text.empty() ? "none" : text;
    };
    throw std::invalid_argument("Module::load_state_dict: missing keys " + join(keys.missing_keys) +
                                "; unexpected keys " + join(keys.unexpected_keys));
  }
  // A source that shares storage with another target, as when two layers
  // swap, would be read after that target is overwritten, so copy it first.
  std::vector<std::vector<float>> staged;
  staged.reserve(copies.size());
  for (size_t i = 0; i < copies.size(); ++i)
    for (size_t j = 0; j < copies.size(); ++j)
      if (detail::overlaps(copies[i].first, copies[j].second) &&
          !(i == j && copies[i].first.data() == copies[i].second.data())) {
        copies[i].first = staged.emplace_back(copies[i].first.begin(), copies[i].first.end());
        break;
      }
  for (const auto &[source, target] : copies)
    if (source.data() != target.data())
      std::copy(source.begin(), source.end(), target.begin());
  return keys;
}

void Module::train(bool mode) {
  training = mode;
  for (const auto &[name, child] : children)
    child->train(mode);
}

namespace {
// What PyTorch's kaiming_uniform_(weight, a=sqrt(5)) reduces to; it also
// bounds the bias.
float bound(int in_features) {
  return in_features > 0 ? 1.0f / std::sqrt(static_cast<float>(in_features)) : 0.0f;
}
} // namespace

Linear::Linear(int in_features, int out_features, bool bias)
    : weight(uniform({out_features, in_features}, -bound(in_features), bound(in_features))),
      bias(bias ? uniform({out_features}, -bound(in_features), bound(in_features)) : nullptr) {
  register_parameter("weight", weight);
  if (this->bias)
    register_parameter("bias", this->bias);
}

TensorPtr Linear::forward(const TensorPtr &x) const {
  if (!x)
    throw std::invalid_argument("Linear: input is null");
  auto y = matmul(x, transpose(weight));
  return bias ? y + bias : y;
}

namespace {
int checked_groups(int in_channels, int out_channels, int groups) {
  if (groups <= 0 || in_channels % groups != 0 || out_channels % groups != 0)
    throw std::invalid_argument("Conv2d: groups " + std::to_string(groups) +
                                " must be positive and divide " + std::to_string(in_channels) +
                                " input and " + std::to_string(out_channels) + " output channels");
  return groups;
}

TensorPtr conv_uniform(std::vector<int> shape, int in_channels, int groups, Size2 kernel) {
  const float b = bound(checked_numel({in_channels / groups, kernel.height, kernel.width}));
  return uniform(std::move(shape), -b, b);
}
} // namespace

Conv2d::Conv2d(int in_channels, int out_channels, Size2 kernel_size, Size2 stride, Size2 padding,
               Size2 dilation, int groups, bool bias)
    : stride(stride), padding(padding), dilation(dilation),
      groups(checked_groups(in_channels, out_channels, groups)),
      weight(conv_uniform({out_channels, in_channels / groups, kernel_size.height, kernel_size.width},
                          in_channels, groups, kernel_size)),
      bias(bias ? conv_uniform({out_channels}, in_channels, groups, kernel_size) : nullptr) {
  register_parameter("weight", weight);
  if (this->bias)
    register_parameter("bias", this->bias);
}

TensorPtr Conv2d::forward(const TensorPtr &x) const {
  return conv2d(x, weight, bias, stride, padding, dilation, groups);
}

Embedding::Embedding(int num_embeddings, int embedding_dim)
    : weight(normal({num_embeddings, embedding_dim})) {
  register_parameter("weight", weight);
}

TensorPtr Embedding::forward(const TensorPtr &ids) const {
  if (!ids)
    throw std::invalid_argument("Embedding: ids are null");
  return gather(weight, ids, 0);
}

namespace {
TensorPtr filled(const std::vector<int> &shape, float value) {
  return tensor(shape, std::vector<float>(checked_numel(shape), value));
}
} // namespace

LayerNorm::LayerNorm(std::vector<int> normalized_shape, float eps, bool elementwise_affine, bool bias)
    : normalized_shape(std::move(normalized_shape)), eps(eps),
      weight(elementwise_affine ? filled(this->normalized_shape, 1.0f) : nullptr),
      bias(elementwise_affine && bias ? zeros(this->normalized_shape) : nullptr) {
  if (weight)
    register_parameter("weight", weight);
  if (this->bias)
    register_parameter("bias", this->bias);
}

LayerNorm::LayerNorm(int normalized_shape, float eps, bool elementwise_affine, bool bias)
    : LayerNorm(std::vector<int>{normalized_shape}, eps, elementwise_affine, bias) {}

TensorPtr LayerNorm::forward(const TensorPtr &x) const {
  return layer_norm(x, normalized_shape, weight, bias, eps);
}

RMSNorm::RMSNorm(std::vector<int> normalized_shape, std::optional<float> eps, bool elementwise_affine)
    : normalized_shape(std::move(normalized_shape)), eps(eps),
      weight(elementwise_affine ? filled(this->normalized_shape, 1.0f) : nullptr) {
  if (weight)
    register_parameter("weight", weight);
}

RMSNorm::RMSNorm(int normalized_shape, std::optional<float> eps, bool elementwise_affine)
    : RMSNorm(std::vector<int>{normalized_shape}, eps, elementwise_affine) {}

TensorPtr RMSNorm::forward(const TensorPtr &x) const {
  return rms_norm(x, normalized_shape, weight, eps);
}

Dropout::Dropout(float p) : p(p) {
  if (!(p >= 0.0f && p <= 1.0f))
    throw std::invalid_argument("Dropout: p must be in [0, 1], not " + std::to_string(p));
}

TensorPtr Dropout::forward(const TensorPtr &x) const { return dropout(x, p, is_training()); }

namespace {
int checked_embed_dim(int embed_dim, int num_heads, float dropout) {
  if (embed_dim <= 0 || num_heads <= 0 || embed_dim % num_heads)
    throw std::invalid_argument("MultiheadAttention: embed_dim " + std::to_string(embed_dim) +
                                " must be a positive multiple of num_heads " + std::to_string(num_heads));
  if (!(dropout >= 0.0f && dropout <= 1.0f))
    throw std::invalid_argument("MultiheadAttention: dropout must be in [0, 1], not " + std::to_string(dropout));
  return embed_dim;
}

// Softmax over the last axis, except that a row of scores that are all -inf
// gets zero weights where nn::softmax gives NaN, as PyTorch's
// scaled_dot_product_attention. Adding the all -inf indicator to the sum keeps
// that row's division, and so its gradient, finite; other rows add +0 and
// match nn::softmax bit for bit.
TensorPtr attention_weights(const TensorPtr &scores) {
  if (scores->shape.back() == 0)
    return scores;
  const auto top = detach(max(scores, {-1}, true));
  const auto all_masked = equal(top, tensor(-std::numeric_limits<float>::infinity()));
  const auto e = exp(scores - where(all_masked, tensor(0.0f), top));
  return e / (sum(e, {-1}, true) + all_masked);
}

// torch.nn.init.xavier_uniform_'s bound for gain 1.
float xavier_bound(int fan_in, int fan_out) {
  return static_cast<float>(std::sqrt(6.0 / (fan_in + fan_out)));
}

TensorPtr causal_mask(int queries, int keys) {
  std::vector<float> values(checked_numel({queries, keys}), 0.0f);
  for (int i = 0; i < queries; ++i)
    for (int j = i + 1; j < keys; ++j)
      values[static_cast<size_t>(i) * keys + j] = -std::numeric_limits<float>::infinity();
  return tensor({queries, keys}, std::move(values));
}
} // namespace

MultiheadAttention::MultiheadAttention(int embed_dim, int num_heads, float dropout, bool bias, bool batch_first)
    : embed_dim(checked_embed_dim(embed_dim, num_heads, dropout)), num_heads(num_heads), dropout(dropout),
      batch_first(batch_first),
      in_proj_weight(uniform({3 * embed_dim, embed_dim}, -xavier_bound(embed_dim, 3 * embed_dim),
                             xavier_bound(embed_dim, 3 * embed_dim))),
      in_proj_bias(bias ? zeros({3 * embed_dim}) : nullptr),
      out_proj(std::make_shared<Linear>(embed_dim, embed_dim, bias)) {
  register_parameter("in_proj_weight", in_proj_weight);
  if (in_proj_bias) {
    register_parameter("in_proj_bias", in_proj_bias);
    const auto values = out_proj->bias->values();
    std::fill(values.begin(), values.end(), 0.0f);
  }
  register_module("out_proj", out_proj);
}

TensorPtr MultiheadAttention::forward(const TensorPtr &query, const TensorPtr &key, const TensorPtr &value,
                                      const TensorPtr &attn_mask, bool is_causal) const {
  if (!query || !key || !value)
    throw std::invalid_argument("MultiheadAttention: query, key and value must not be null");
  const auto rank = query->shape.size();
  const bool batched = rank == 3;
  // The sequence axis; a batched input has its batch axis at 1 - seq.
  const int seq = batched && batch_first ? 1 : 0;
  if ((rank != 2 && rank != 3) || key->shape.size() != rank || key->shape != value->shape ||
      query->shape.back() != embed_dim || key->shape.back() != embed_dim ||
      (batched && query->shape[1 - seq] != key->shape[1 - seq]))
    throw std::invalid_argument("MultiheadAttention: query " + shape_to_str(query->shape) + ", key " +
                                shape_to_str(key->shape) + " and value " + shape_to_str(value->shape) +
                                " do not fit embed_dim " + std::to_string(embed_dim) +
                                (batch_first ? " with batch_first" : ""));
  const int queries = query->shape[seq], keys = key->shape[seq], head_dim = embed_dim / num_heads;
  if (attn_mask && attn_mask->shape != std::vector<int>{queries, keys})
    throw std::invalid_argument("MultiheadAttention: attn_mask " + shape_to_str(attn_mask->shape) +
                                " must be [L, S] = " + shape_to_str({queries, keys}));
  // From the input's layout split into [..., heads, head_dim] to
  // [N, heads, L, head_dim], or [heads, L, head_dim] unbatched, and back.
  const auto to_heads = batched ? std::vector<int>{1 - seq, 2, seq, 3} : std::vector<int>{1, 0, 2};
  std::vector<int> from_heads(to_heads.size());
  for (size_t axis = 0; axis < to_heads.size(); ++axis)
    from_heads[to_heads[axis]] = static_cast<int>(axis);
  auto project = [&](const TensorPtr &x, int first, int parts) {
    const int start = first * embed_dim, stop = (first + parts) * embed_dim;
    auto y = matmul(x, transpose(slice(in_proj_weight, 0, start, stop)));
    if (in_proj_bias)
      y = y + slice(in_proj_bias, 0, start, stop);
    return y;
  };
  auto heads = [&](const TensorPtr &y) {
    auto shape = y->shape;
    shape.back() = num_heads;
    shape.push_back(head_dim);
    return permute(reshape(y, shape), to_heads);
  };
  const auto qkv = query == key && key == value
                       ? split(project(query, 0, 3), embed_dim, -1)
                       : std::vector<TensorPtr>{project(query, 0, 1), project(key, 1, 1), project(value, 2, 1)};
  auto scores = matmul(heads(qkv[0]), transpose(heads(qkv[1]))) /
                tensor(std::sqrt(static_cast<float>(head_dim)));
  if (attn_mask)
    scores = scores + attn_mask;
  if (is_causal)
    scores = scores + causal_mask(queries, keys);
  const auto weights = nn::dropout(attention_weights(scores), dropout, is_training());
  return out_proj->forward(reshape(permute(matmul(weights, heads(qkv[2])), from_heads), query->shape));
}

Sequential::Sequential(std::initializer_list<Layer> list) {
  for (const auto &layer : list) {
    if (layer.module)
      register_module(std::to_string(layers.size()), layer.module);
    layers.push_back(layer.apply);
  }
}

TensorPtr Sequential::forward(const TensorPtr &x) const {
  TensorPtr y = x;
  for (const auto &layer : layers)
    y = layer(y);
  return y;
}
} // namespace nn
