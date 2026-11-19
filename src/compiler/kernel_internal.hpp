#ifndef INTELLECT_KERNEL_INTERNAL_HPP
#define INTELLECT_KERNEL_INTERNAL_HPP

#include "compiler/kernel.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace kernel_detail {
GeneratedKernel render_plan(KernelPlan plan, const GenerateOptions &options);

void check_binding_layout(const BufferBinding &b, const std::string &who);

std::span<const std::byte> input_bytes(const BufferBinding &b, const std::shared_ptr<const Tensor> &t,
                                       const std::string &who, const std::string &what);

void check_cuda_launch(const std::string &who, const std::string &source, const std::string &entry,
                       std::uint32_t grid, std::uint32_t block, std::uint32_t shared_bytes);
}

#endif
