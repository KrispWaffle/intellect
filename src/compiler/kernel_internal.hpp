#ifndef INTELLECT_KERNEL_INTERNAL_HPP
#define INTELLECT_KERNEL_INTERNAL_HPP

#include "compiler/kernel.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <string>

namespace kernel_detail {
GeneratedKernel render_plan(KernelPlan plan, const GenerateOptions &options);

// Throws std::invalid_argument, naming the binding after who, unless b's
// metadata agrees with itself: dtype FLOAT, numel from shape, F32 storage
// unless an input whose Tensor holds b's storage, and byte_size numel *
// storage_bytes(storage). Every executor that reads narrow inputs checks
// bindings with it; one that still requires numel * 4 bytes refuses them.
void check_binding_layout(const BufferBinding &b, const std::string &who);

// The bytes a run reads for input binding b: t's storage, after checking that
// t is an ARRAY of b's shape and storage that holds its elements. Throws
// std::invalid_argument naming t as what, after who.
std::span<const std::byte> input_bytes(const BufferBinding &b, const std::shared_ptr<const Tensor> &t,
                                       const std::string &who, const std::string &what);
}

#endif
