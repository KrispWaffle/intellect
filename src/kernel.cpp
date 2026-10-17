#include "kernel.hpp"
#include "linearize.hpp"
#include "render/cstyle.hpp"
#include "render/llvm.hpp"
#include <stdexcept>

static BufferBinding make_binding(size_t index, BufferRole role,
                                  const std::vector<int> &shape,
                                  std::shared_ptr<const Tensor> input) {
  size_t numel = static_cast<size_t>(checked_numel(shape));
  return {index, role,  Dtype::FLOAT, shape, numel, numel * sizeof(float),
          std::move(input)};
}

GeneratedKernel generate(const std::shared_ptr<Tensor> &output,
                         const GenerateOptions &options) {
  // Same rule the renderers enforce; checked first so bad names fail fast.
  validate_kernel_name(options.kernel_name);
  if (options.backend != genType::C && options.backend != genType::LLVM &&
      options.backend != genType::ASM)
    throw std::invalid_argument(
        "unsupported backend genType(" +
        std::to_string(static_cast<int>(options.backend)) + ")");
  if (options.x86_abi != X86ABI::SystemV && options.x86_abi != X86ABI::Windows)
    throw std::invalid_argument(
        "unsupported x86 ABI X86ABI(" +
        std::to_string(static_cast<int>(options.x86_abi)) + ")");
  if (!output)
    throw std::invalid_argument("cannot generate a kernel for a null Tensor");

  ComputationGraph cg;
  IOpPtr root = cg.lower(output);
  const std::vector<int> shape = root->shape;
  if (options.optimize)
    cg.optimize(root);
  Linearizer lin;
  lin.linearize(root);

  GeneratedKernel kernel;
  kernel.kernel_name = options.kernel_name;
  kernel.backend = options.backend;
  kernel.x86_abi = options.x86_abi;
  for (auto &buf : lin.buffers) {
    if (!buf->tensor)
      throw std::logic_error("input ARRAY id " + std::to_string(buf->id) +
                             " lost its Tensor");
    kernel.bindings.push_back(make_binding(
        kernel.bindings.size(), BufferRole::Input, buf->tensor->shape,
        buf->tensor));
  }
  kernel.bindings.push_back(make_binding(kernel.bindings.size(),
                                         BufferRole::Output, shape, nullptr));

  switch (options.backend) {
  case genType::C: {
    CodegenC codegen;
    kernel.source = codegen.generate(lin, options.kernel_name);
    break;
  }
  case genType::LLVM: {
    CodegenLLVM codegen;
    kernel.source = codegen.generate(lin, options.kernel_name);
    break;
  }
  case genType::ASM: {
    CodegenX86 codegen(options.x86_abi);
    kernel.source = codegen.generate(lin, options.kernel_name);
    break;
  }
  }
  return kernel;
}
