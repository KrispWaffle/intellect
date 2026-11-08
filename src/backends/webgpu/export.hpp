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
//   <kernel_name>.safetensors  the values of its other inputs, as float16
//                              unless that overflows or changes an integer
//   intellect-webgpu.js        the runtime that loads and runs them
// runtime_inputs names the inputs a page sets on each run, such as token
// ids; each must be one of the kernel's inputs. Every other input is written
// with the value it holds now. Needs no GPU or Dawn.
void export_webgpu(const GeneratedKernel &kernel, const std::filesystem::path &dir,
                   const std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>> &runtime_inputs = {});

#endif
