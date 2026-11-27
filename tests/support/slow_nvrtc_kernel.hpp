#ifndef INTELLECT_TESTS_SUPPORT_SLOW_NVRTC_KERNEL_HPP
#define INTELLECT_TESTS_SUPPORT_SLOW_NVRTC_KERNEL_HPP

#include <string>

inline std::string kernel_nvrtc_compiles_for_minutes() {
  std::string source = "extern \"C\" __global__ void intellect_slow(float *out, const float *in) {\n  float a = in[threadIdx.x];\n";
  for (int i = 0; i < 2000; ++i)
    source += "  a = a * " + std::to_string(1.0001 + i * 1e-7) + "f + in[(threadIdx.x + " + std::to_string(i) +
              ") & 255] * sinf(a);\n";
  return source + "  out[threadIdx.x] = a;\n}\n";
}

#endif
