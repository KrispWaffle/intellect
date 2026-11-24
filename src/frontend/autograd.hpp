#ifndef AUTOGRAD_HPP
#define AUTOGRAD_HPP

#include "frontend/tensor.hpp"
#include <memory>
#include <vector>

// d(output)/d(parameter) expressions for a one-element output. Unused
// parameters get zeros.
std::vector<std::shared_ptr<Tensor>>
gradients(const std::shared_ptr<Tensor> &output,
          const std::vector<std::shared_ptr<Tensor>> &parameters);

// The vector-Jacobian product: d(sum(output * cotangent))/d(parameter) for an
// output of any shape, with cotangent of output's shape as the upstream
// gradient. cotangent's own sources are not differentiated, as if detached,
// but the results are linear in cotangent and differentiable with respect to it.
std::vector<std::shared_ptr<Tensor>>
vjp(const std::shared_ptr<Tensor> &output,
    const std::vector<std::shared_ptr<Tensor>> &parameters,
    const std::shared_ptr<Tensor> &cotangent);

#endif
