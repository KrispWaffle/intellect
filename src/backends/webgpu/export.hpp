#ifndef WEBGPU_EXPORT_HPP
#define WEBGPU_EXPORT_HPP

#include "compiler/kernel.hpp"
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// The folder `intellect export` asked this program to write, from
// INTELLECT_EXPORT_DIR; empty when the program runs any other way.
std::filesystem::path webgpu_export_directory();

// Writes a WGSL kernel for the browser into dir, creating it if needed:
//   <kernel_name>.json         its buffers, its stages with each stage's WGSL
//                              module, its named inputs and its output
//   <kernel_name>.safetensors  the values of its other inputs: an f16 or bf16
//                              input as F16 or BF16 with its bits unchanged,
//                              which the kernels widen as they load; a
//                              float32 input as float16 unless that
//                              overflows, changes an integer or moves a value
//                              by more than 2^-11 of the input's largest
//                              magnitude
//   intellect-webgpu.js        the runtime that loads and runs them
// runtime_inputs names the inputs a page sets on each run, such as token
// ids; each must be one of the kernel's float32 inputs, under one name. Every
// other input is written with the value it holds now, unless all its values
// are +0. Needs no GPU or Dawn.
void export_webgpu(const GeneratedKernel &kernel, const std::filesystem::path &dir,
                   const std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>> &runtime_inputs = {});

// Each ARRAY tensor the page keeps on the GPU between runs, with its new value.
using WebGpuState = std::vector<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>;

// Writes a program with state for the browser, in the same files: output and
// every state's new value compile together as WGSL stages named after name,
// so a subexpression they share runs once. A run computes the output and the
// new values from the old state, then copies each new value over its state on
// the GPU, as a resident jit() function does. A state is float32 and starts
// with the values its tensor holds now, also when runtime_inputs names it so
// that a run may set it. An input whose values are all +0 is not written; a
// new WebGPU buffer starts zeroed.
void export_webgpu(const std::string &name, const std::shared_ptr<Tensor> &output, const WebGpuState &state,
                   const std::filesystem::path &dir,
                   const std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>> &runtime_inputs = {});

#endif
