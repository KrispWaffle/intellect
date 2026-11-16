#ifndef CODEGEN_CUDA_HPP
#define CODEGEN_CUDA_HPP

#include "render/codegen.hpp"
#include "compiler/kernel.hpp"
#include <stdexcept>

namespace cuda_detail {
class CudaSourceLimit final : public std::length_error {
public:
  CudaSourceLimit();
};
}

struct CudaCode {
  std::string source;
  std::vector<KernelLaunch> launches;
};

CudaCode generate_cuda(const KernelPlan &plan,
                       const std::string &kernel_name = "kernel");
CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name,
                       size_t max_source_bytes);
std::vector<KernelLaunch> cuda_launches(const KernelPlan &plan, const std::string &kernel_name);

class CodegenCUDA : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;
};

#endif
