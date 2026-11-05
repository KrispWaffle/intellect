#include "frontend/module.hpp"
#include <algorithm>
#include <cmath>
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
