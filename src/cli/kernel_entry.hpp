#ifndef INTELLECT_KERNEL_ENTRY_HPP
#define INTELLECT_KERNEL_ENTRY_HPP

#include <memory>

struct Tensor;
using TensorPtr = std::shared_ptr<Tensor>;
TensorPtr intellect_kernel();

#endif
