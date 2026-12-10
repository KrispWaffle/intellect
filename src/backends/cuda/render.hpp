#ifndef CODEGEN_CUDA_HPP
#define CODEGEN_CUDA_HPP

#include "render/codegen.hpp"
#include "compiler/kernel.hpp"

struct CudaCode {
  std::string source;
  std::vector<KernelLaunch> launches;
};

CudaCode generate_cuda(const KernelPlan &plan,
                       const std::string &kernel_name = "kernel",
                       Precision precision = Precision::Strict,
                       int cuda_arch = 0);
std::vector<KernelLaunch> cuda_launches(const KernelPlan &plan, const std::string &kernel_name);

#endif
