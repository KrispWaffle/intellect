#ifndef INTELLECT_TESTS_GPU_TOLERANCE_HPP
#define INTELLECT_TESTS_GPU_TOLERANCE_HPP

#include <cmath>
#include <string>
#include <vector>

// WGSL does not promise correctly rounded arithmetic: division may be off by
// 2.5 ulp and exp, log, sin and the other builtins by more, so results are
// compared with a tolerance instead of bit for bit.
inline std::string mismatch(const std::vector<float> &got, const std::vector<float> &want, float relative) {
  if (got.size() != want.size())
    return "size " + std::to_string(got.size()) + ", expected " + std::to_string(want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = got[i], w = want[i];
    bool ok;
    if (std::isnan(w)) ok = std::isnan(g);
    else if (std::isinf(w)) ok = g == w;
    else ok = std::isfinite(g) && std::fabs(g - w) <= 1e-6f + relative * std::fabs(w);
    if (!ok)
      return "output " + std::to_string(i) + " is " + std::to_string(g) + ", expected " +
             std::to_string(w);
  }
  return {};
}

#endif
