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

inline std::string cuda_stage_name(const std::string &name, size_t index) {
  return name + "_stage_" + std::to_string(index);
}

struct CudaCode {
  std::string source;
  std::vector<KernelLaunch> launches;
};

CudaCode generate_cuda(const KernelPlan &plan,
                       const std::string &kernel_name = "kernel");
CudaCode generate_cuda(const KernelPlan &plan, const std::string &kernel_name,
                       size_t max_source_bytes);

class CodegenCUDA : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;
};

#endif
