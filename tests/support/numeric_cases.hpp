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
  // 0 compares bits. A case that calls exp or log sets math_library_tolerance:
  // each math library rounds them its own way, and the x86 assembly backend,
  // which has none, rejects the case.
  float tolerance = 0;
};

// nn_tests' tolerance for exp and log; see host_matches.
constexpr float math_library_tolerance = 1e-6f;

std::vector<NumericCase> numeric_cases();
#endif
