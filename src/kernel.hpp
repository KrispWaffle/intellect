#ifndef KERNEL_HPP
#define KERNEL_HPP

#include "graph.hpp"
#include "render/asm.hpp"
#include <memory>
#include <string>
#include <vector>

struct GenerateOptions {
  genType backend = genType::C;
  std::string kernel_name = "kernel";
  bool optimize = true;
  X86ABI x86_abi = native_x86_abi; // used by genType::ASM only
};

enum class BufferRole { Input, Output };

struct BufferBinding {
  size_t argument_index;
  BufferRole role;
  Dtype dtype;
  std::vector<int> shape;
  size_t numel;
  size_t byte_size;
  std::shared_ptr<const Tensor> input; // null for output
};

// bindings lists the kernel's parameters in order: the inputs that survived
// optimization, then the output. The kernel signature is
// void kernel_name(float *buf0, ..., float *output).
struct GeneratedKernel {
  std::string source;
  std::string kernel_name;
  genType backend;
  X86ABI x86_abi;
  std::vector<BufferBinding> bindings;
};

// Validates the graph, then optimizes (if requested), linearizes and renders
// it. Only returns source text: nothing is printed, written or compiled.
GeneratedKernel generate(const std::shared_ptr<Tensor> &output,
                         const GenerateOptions &options = {});

#endif
