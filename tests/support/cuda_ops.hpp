#ifndef INTELLECT_TESTS_CUDA_OPS_HPP
#define INTELLECT_TESTS_CUDA_OPS_HPP

#include "intellect.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace cuda_ops {
inline CudaOp elementwise(const std::string &entry, const std::vector<std::string> &inputs,
                          const std::string &value, std::int64_t n, std::uint32_t block = 64) {
  std::string parameters;
  for (const auto &input : inputs)
    parameters += "const float *" + input + ", ";
  return {"__device__ void " + entry + "(" + parameters + "float *out) {\n"
          "  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
          "  if (i < " + std::to_string(n) + "u) out[i] = " + value + ";\n}\n",
          entry, static_cast<std::uint32_t>((n + block - 1) / block), block, 0};
}

inline TensorPtr times(const TensorPtr &a, const TensorPtr &b) {
  return cuda_op(elementwise("times", {"a", "b"}, "__fmul_rn(a[i], b[i])", a->numel()), {a, b},
                 a->shape);
}
inline TensorPtr axpy(const TensorPtr &a, const TensorPtr &x, const TensorPtr &y,
                      bool gradient_by_op = false) {
  return cuda_op(elementwise("axpy", {"a", "x", "y"}, "__fadd_rn(__fmul_rn(a[i], x[i]), y[i])",
                             a->numel()),
                 {a, x, y}, a->shape,
                 [gradient_by_op](const std::vector<TensorPtr> &in, const TensorPtr &,
                                  const TensorPtr &g) -> std::vector<TensorPtr> {
                   if (gradient_by_op)
                     return {times(g, in[1]), times(g, in[0]), g};
                   return {g * in[1], g * in[0], g};
                 });
}
inline TensorPtr twice(const TensorPtr &x) {
  return cuda_op(elementwise("twice", {"x"}, "__fmul_rn(x[i], 2.0f)", x->numel()), {x}, x->shape);
}
inline TensorPtr sequential_reverse(const TensorPtr &x) {
  const auto n = std::to_string(x->numel());
  return cuda_op({"__device__ void sequential_reverse(const float *x, float *out) {\n"
                  "  for (unsigned i = 0; i < " + n + "u; ++i) out[i] = x[" + n + "u - 1u - i];\n}\n",
                  "sequential_reverse", 1, 1, 0},
                 {x}, x->shape);
}
inline TensorPtr reversed_ids(int n) {
  std::vector<float> ids(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    ids[static_cast<size_t>(i)] = static_cast<float>(n - 1 - i);
  return tensor({n}, ids);
}
}

#endif
