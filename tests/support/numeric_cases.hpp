#ifndef INTELLECT_NUMERIC_CASES_HPP
#define INTELLECT_NUMERIC_CASES_HPP
#include "intellect.hpp"
#include "reference.hpp"
#include <functional>
using TensorPtr = std::shared_ptr<Tensor>;
using Tensors = std::vector<TensorPtr>;
using Hosts = std::vector<HostTensor>;

struct NumericCase {
  std::string name;
  Hosts inputs; // one array input each, passed to build in this order
  std::function<TensorPtr(const Tensors &)> build;
  std::function<HostTensor(const Hosts &)> ref;
  // Each math library rounds exp, log, tanh, erf, pow, sin and cos its own
  // way, and the x86 assembly backend has none, so it rejects these cases.
  bool calls_math_library = false;
  // nn_tests' tolerance for exp and log; 0 compares bits.
  float tolerance() const { return calls_math_library ? 1e-6f : 0.0f; }
};

std::vector<NumericCase> numeric_cases();
#endif
