#include "intellect.hpp"
#include "cli/kernel_entry.hpp"

TensorPtr intellect_kernel() {
  auto x = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto w = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  return relu(matmul(x, w) + tensor({2}, {-1, 1}));
}
