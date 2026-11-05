#ifndef INTELLECT_MODULE_HPP
#define INTELLECT_MODULE_HPP

#include "frontend/nn.hpp"
#include "frontend/state_dict.hpp"
#include <concepts>
#include <functional>
#include <initializer_list>
#include <memory>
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
