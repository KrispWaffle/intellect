#pragma once

#include <cuda.h>

namespace cuda_detail {
// CUDA 13 adds optional context parameters. nullptr retains the ordinary
// context semantics used by CUDA 12 (including the current-context stack).
inline CUresult create_context(CUcontext *context, unsigned int flags, CUdevice device) {
#if CUDA_VERSION >= 13000
  return cuCtxCreate(context, nullptr, flags, device);
#else
  return cuCtxCreate(context, flags, device);
#endif
}
}
