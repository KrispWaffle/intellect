#ifndef INTELLECT_TESTS_CUDA_CONTEXTS_HPP
#define INTELLECT_TESTS_CUDA_CONTEXTS_HPP

#include "backends/cuda/driver_compat.hpp"
#include "check.hpp"
#include <stdexcept>
#include <string>

inline void driver(CUresult result, const char *api) {
  if (result == CUDA_SUCCESS) return;
  const char *name = nullptr; cuGetErrorName(result, &name);
  throw std::runtime_error(std::string(api) + ": " + (name ? name : "CUDA error"));
}
inline CUcontext current_context() {
  CUcontext c = nullptr; driver(cuCtxGetCurrent(&c), "cuCtxGetCurrent"); return c;
}
// Pushes two caller contexts, A below B, so a test can check that library calls
// leave the caller's whole context stack as they found it.
struct CallerContexts {
  CUcontext previous = nullptr, a = nullptr, b = nullptr;
  CallerContexts() {
    previous = current_context();
    CUdevice device; driver(cuDeviceGet(&device, 0), "cuDeviceGet");
    try {
      driver(cuda_detail::create_context(&a, 0, device), "cuCtxCreate A");
      driver(cuda_detail::create_context(&b, 0, device), "cuCtxCreate B");
    } catch (...) { if (b) cuCtxDestroy(b); if (a) cuCtxDestroy(a); throw; }
  }
  ~CallerContexts() noexcept { if (b) cuCtxDestroy(b); if (a) cuCtxDestroy(a); }
  void preserved(const std::string &what) const {
    check(current_context() == b, what + " current B");
    CUcontext p = nullptr; driver(cuCtxPopCurrent(&p), "cuCtxPopCurrent B");
    check(p == b && current_context() == a, what + " A below B");
    driver(cuCtxPopCurrent(&p), "cuCtxPopCurrent A");
    check(p == a && current_context() == previous, what + " entire caller stack");
    driver(cuCtxPushCurrent(a), "cuCtxPushCurrent A");
    driver(cuCtxPushCurrent(b), "cuCtxPushCurrent B");
  }
  CallerContexts(const CallerContexts &) = delete;
  CallerContexts &operator=(const CallerContexts &) = delete;
};

#endif
