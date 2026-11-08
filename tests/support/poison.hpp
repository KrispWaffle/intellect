#ifndef INTELLECT_TESTS_POISON_HPP
#define INTELLECT_TESTS_POISON_HPP

// run() returns a zero-filled vector, so a kernel that writes nothing still
// matches an expected zero. These helpers run into two buffers filled with
// different bit patterns: an element the kernel leaves unwritten keeps a
// different value in each and fails here. No expected value is needed, so
// this also covers NaN results and comparisons against another kernel.
// Failures throw, like check(); suites with their own check() include this.
#include <bit>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// run_into(span) must leave the span holding the kernel's output. A CUDA
// caller uploads the span into its device output before launching, because
// CudaJitKernel::run_into overwrites the span with whatever the device holds.
template <class RunInto>
std::vector<float> poisoned(size_t numel, const std::string &what, RunInto run_into) {
  std::vector<float> first(numel, std::bit_cast<float>(0x7fc0deadu));
  std::vector<float> second(numel, std::bit_cast<float>(0xdeadbeefu));
  run_into(std::span<float>(first));
  run_into(std::span<float>(second));
  for (size_t i = 0; i < numel; ++i)
    if (std::bit_cast<uint32_t>(first[i]) != std::bit_cast<uint32_t>(second[i]))
      throw std::runtime_error(what + ": output " + std::to_string(i) + " not written");
  return first;
}

// Poisons host kernels (JitKernel, CPU Kernel). For a CUDA or WebGPU kernel,
// whose run_into copies the device output over the span, it only checks that
// two runs agree.
template <class Kernel>
std::vector<float> run_poisoned(const Kernel &kernel, const std::string &what) {
  return poisoned(kernel.generated().bindings.back().numel, what,
                  [&](std::span<float> out) { kernel.run_into(out); });
}

#endif
