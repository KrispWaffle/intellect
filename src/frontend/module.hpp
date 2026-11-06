#ifndef INTELLECT_MODULE_HPP
#define INTELLECT_MODULE_HPP

#include "frontend/nn.hpp"
#include "frontend/state_dict.hpp"
#include <concepts>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nn {
struct IncompatibleKeys {
  std::vector<std::string> missing_keys, unexpected_keys;
};

// A tree of named parameters, as torch.nn.Module. Subclasses register their
// parameters and child modules, usually in their constructor; names are
// nonempty, contain no '.', and are unique among a module's parameters and
// children. Modules are neither copyable nor movable; children are shared.
class Module {
public:
  Module() = default;
  virtual ~Module() = default;
  Module(const Module &) = delete;
  Module &operator=(const Module &) = delete;

  // Own parameters in registration order, then each child's, prefixed with
  // "<child>.". A tensor registered under several names (weight tying) is
  // listed once, under its first name, as PyTorch's remove_duplicate=True.
  std::vector<std::pair<std::string, TensorPtr>> named_parameters() const;
  std::vector<TensorPtr> parameters() const;
  // Every name, tied ones included, mapped to the live parameter tensor.
  StateDict state_dict() const;
  // Copies values into the existing parameter storage, so compiled steps and
  // optimizers see them. Shape mismatches always throw, and with strict so do
  // missing and unexpected keys; otherwise they are returned. Everything is
  // checked before anything is copied, so a throw leaves every parameter
  // unchanged, where PyTorch may have copied some. Values are read as they
  // were before the load, even when they are this module's own tensors.
  IncompatibleKeys load_state_dict(const StateDict &, bool strict = true);
  // Training (the default) or evaluation mode for this module and every
  // descendant, as torch.nn.Module.train() and eval(). A module such as
  // Dropout reads it when forward builds a graph, so it applies to graphs
  // built afterwards.
  void train(bool mode = true);
  void eval() { train(false); }
  bool is_training() const { return training; }

protected:
  // Parameters must be ARRAY tensors. Both return their argument, so a member
  // initializer can register and keep it in one step.
  TensorPtr register_parameter(std::string name, TensorPtr parameter);
  template <std::derived_from<Module> M>
  std::shared_ptr<M> register_module(std::string name, std::shared_ptr<M> module) {
    add_child(std::move(name), module);
    return module;
  }

private:
  std::vector<std::pair<std::string, TensorPtr>> own;
  std::vector<std::pair<std::string, std::shared_ptr<Module>>> children;
  bool training = true;
  void check_name(const std::string &name) const;
  void add_child(std::string name, std::shared_ptr<Module> child);
  void append_entries(const std::string &prefix,
                      std::vector<std::pair<std::string, TensorPtr>> &entries) const;
};

// torch.nn.Linear: weight [out, in], forward(x) = x @ weight^T + bias over the
// last axis of x. Weight and bias start uniform in +-1/sqrt(in_features), the
// distribution PyTorch uses, drawn with nn::uniform rather than PyTorch's
// generator. in_features 0 gives an empty weight and a zero bias.
class Linear : public Module {
public:
  Linear(int in_features, int out_features, bool bias = true);
  TensorPtr forward(const TensorPtr &x) const;
  const TensorPtr weight;
  const TensorPtr bias; // null without bias
};

// torch.nn.Conv2d with zero padding: forward(x) is nn::conv2d(x, weight, bias,
// stride, padding, dilation, groups). weight [out_channels, in_channels /
// groups, kH, kW] and bias [out_channels] start uniform in
// +-1/sqrt(in_channels / groups * kH * kW), the distribution PyTorch uses,
// drawn with nn::uniform. groups must be positive and divide both channel
// counts.
class Conv2d : public Module {
public:
  Conv2d(int in_channels, int out_channels, Size2 kernel_size, Size2 stride = 1, Size2 padding = 0,
         Size2 dilation = 1, int groups = 1, bool bias = true);
  TensorPtr forward(const TensorPtr &x) const;
  const Size2 stride, padding, dilation;
  const int groups;
  const TensorPtr weight;
  const TensorPtr bias; // null without bias
};

// torch.nn.Embedding without padding_idx, max_norm or sparse gradients:
// weight [num_embeddings, embedding_dim] starts N(0, 1), drawn with
// nn::normal, and forward(ids) holds the rows that float ids name, shaped
// ids + [embedding_dim]. An id outside [0, num_embeddings), which PyTorch
// rejects, gives a row of NaN.
class Embedding : public Module {
public:
  Embedding(int num_embeddings, int embedding_dim);
  TensorPtr forward(const TensorPtr &ids) const;
  const TensorPtr weight;
};

// torch.nn.LayerNorm over the last normalized_shape.size() axes; see
// nn::layer_norm. weight starts at ones and bias at zeros, both shaped
// normalized_shape. Without elementwise_affine there are neither, and without
// bias there is no bias.
class LayerNorm : public Module {
public:
  explicit LayerNorm(std::vector<int> normalized_shape, float eps = 1e-5f, bool elementwise_affine = true,
                     bool bias = true);
  explicit LayerNorm(int normalized_shape, float eps = 1e-5f, bool elementwise_affine = true, bool bias = true);
  TensorPtr forward(const TensorPtr &x) const;
  const std::vector<int> normalized_shape;
  const float eps;
  const TensorPtr weight, bias; // null when absent
};

// torch.nn.RMSNorm; see nn::rms_norm. eps nullopt is float32's epsilon, and
// weight starts at ones, shaped normalized_shape, unless elementwise_affine is
// false.
class RMSNorm : public Module {
public:
  explicit RMSNorm(std::vector<int> normalized_shape, std::optional<float> eps = std::nullopt,
                   bool elementwise_affine = true);
  explicit RMSNorm(int normalized_shape, std::optional<float> eps = std::nullopt, bool elementwise_affine = true);
  TensorPtr forward(const TensorPtr &x) const;
  const std::vector<int> normalized_shape;
  const std::optional<float> eps;
  const TensorPtr weight; // null without elementwise_affine
};

// torch.nn.Dropout: forward(x) is nn::dropout(x, p, is_training()), so each
// forward in training mode makes its own mask and one in evaluation mode
// returns x. p outside [0, 1] throws std::invalid_argument.
class Dropout : public Module {
public:
  explicit Dropout(float p = 0.5f);
  TensorPtr forward(const TensorPtr &x) const;
  const float p;
};

// torch.nn.MultiheadAttention with kdim = vdim = embed_dim, without
// add_bias_kv, add_zero_attn or key_padding_mask. in_proj_weight [3E, E]
// starts xavier-uniform and holds the query, key and value projections in
// that order; in_proj_bias [3E] and out_proj's bias start at zero, and
// out_proj is a Linear(E, E) otherwise. Without bias there are neither.
// embed_dim must be a positive multiple of num_heads, and dropout in [0, 1].
class MultiheadAttention : public Module {
public:
  MultiheadAttention(int embed_dim, int num_heads, float dropout = 0.0f, bool bias = true,
                     bool batch_first = false);
  // The attention output alone, as PyTorch's with need_weights=False. query
  // is [L, E], or batched [L, N, E] ([N, L, E] with batch_first), and key and
  // value share one shape with S in place of L. attn_mask [L, S] is added to
  // the scores; is_causal adds -inf where a key comes after its query, so
  // query i sees keys 0 to i. A query whose scores are all -inf attends to
  // nothing, so its output is out_proj's bias. In training mode the weights
  // pass through nn::dropout.
  TensorPtr forward(const TensorPtr &query, const TensorPtr &key, const TensorPtr &value,
                    const TensorPtr &attn_mask = nullptr, bool is_causal = false) const;
  const int embed_dim, num_heads;
  const float dropout;
  const bool batch_first;
  const TensorPtr in_proj_weight, in_proj_bias; // in_proj_bias is null without bias
  const std::shared_ptr<Linear> out_proj;
};

// Applies its layers in order. Layer i is registered as child "i" when it is
// a module, so Sequential{Linear, relu, Linear} has the keys 0.weight, 0.bias,
// 2.weight and 2.bias, as in PyTorch.
class Sequential : public Module {
public:
  // A module with a unary forward, or any other unary callable, such as relu,
  // tanh, nn::silu or a lambda. A callable takes an index but holds no
  // parameters: tensors it captures are not registered.
  class Layer {
  public:
    template <std::derived_from<Module> M>
      requires requires(const M &m, const TensorPtr &x) {
        { m.forward(x) } -> std::convertible_to<TensorPtr>;
      }
    Layer(std::shared_ptr<M> module) : module(module) {
      if (!module)
        throw std::invalid_argument("Sequential: a layer is null");
      apply = [module](const TensorPtr &x) -> TensorPtr { return module->forward(x); };
    }
    template <class F>
      requires std::is_invocable_r_v<TensorPtr, F &, const TensorPtr &>
    Layer(F function) : apply(std::move(function)) {
      if (!apply)
        throw std::invalid_argument("Sequential: a layer is null");
    }
    // The template cannot deduce an overloaded name such as tanh; a pointer
    // parameter picks the unary overload.
    Layer(TensorPtr (*function)(const TensorPtr &))
        : Layer(std::function<TensorPtr(const TensorPtr &)>(function)) {}

  private:
    friend class Sequential;
    std::shared_ptr<Module> module;
    std::function<TensorPtr(const TensorPtr &)> apply;
  };

  Sequential(std::initializer_list<Layer> layers);
  TensorPtr forward(const TensorPtr &x) const;

private:
  std::vector<std::function<TensorPtr(const TensorPtr &)>> layers;
};
} // namespace nn

#endif
