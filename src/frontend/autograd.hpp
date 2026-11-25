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

// The Jacobian-vector product: the derivative of output, of output's shape,
// when each input moves along its tangent, which must have that input's shape.
// It differentiates the vjp with respect to its cotangent, so it shares the
// gradients' values at ties and bounds. Throws std::invalid_argument naming
// the node when a gradient rule's result is not linear in its upstream
// gradient or cannot be differentiated, such as a cuda_op without a gradient.
std::shared_ptr<Tensor> jvp(const std::shared_ptr<Tensor> &output,
                            const std::vector<std::shared_ptr<Tensor>> &inputs,
                            const std::vector<std::shared_ptr<Tensor>> &tangents);

#endif
