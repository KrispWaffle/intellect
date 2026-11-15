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
  Hosts inputs;
  std::function<TensorPtr(const Tensors &)> build;
  std::function<HostTensor(const Hosts &)> ref;
  bool calls_math_library = false;
  float tolerance() const { return calls_math_library ? 1e-6f : 0.0f; }
};

std::vector<NumericCase> numeric_cases();
#endif
