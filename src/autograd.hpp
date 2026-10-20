#ifndef AUTOGRAD_HPP
#define AUTOGRAD_HPP

#include "tensor.hpp"
#include <memory>
#include <vector>

// Reverse-mode differentiation of a lazy expression. Returns, in order, an
// expression for d(output)/d(parameter) with each parameter's shape. output
// must hold exactly one element. A parameter that output does not depend on
// gets a zero expression. Nothing is compiled or run: compile the results
// like any other expression.
//
// less and equal have zero gradient. maximum and minimum send the gradient
// to the operand they selected (the rhs on ties, so relu(0) has gradient 0),
// and max/min reductions split it evenly between tied elements.
std::vector<std::shared_ptr<Tensor>>
gradients(const std::shared_ptr<Tensor> &output,
          const std::vector<std::shared_ptr<Tensor>> &parameters);

#endif
