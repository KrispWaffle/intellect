#ifndef CODEGEN_CUDA_HPP
#define CODEGEN_CUDA_HPP

#include "codegen.hpp"

inline std::string cuda_stage_name(const std::string &name, size_t index) {
  return name + "_stage_" + std::to_string(index);
}

class CodegenCUDA : public Codegen {
public:
  std::string generate(const Linearizer &lin,
                       const std::string &kernel_name = "kernel") override;
};

#endif
