#ifndef AUTOGRAD_HPP
#define AUTOGRAD_HPP

#include "frontend/tensor.hpp"
#include <memory>
#include <vector>

// d(output)/d(parameter) expressions for a one-element output. Unused
// parameters get zeros; ties in maximum/minimum/relu go to the rhs.
std::vector<std::shared_ptr<Tensor>>
gradients(const std::shared_ptr<Tensor> &output,
          const std::vector<std::shared_ptr<Tensor>> &parameters);

#endif
