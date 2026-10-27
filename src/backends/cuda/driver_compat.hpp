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
// CUDA 12 folds the error node and update result into one info struct.
inline CUresult update_graph_exec(CUgraphExec exec, CUgraph graph) {
#if CUDA_VERSION >= 12000
  CUgraphExecUpdateResultInfo info{};
  return cuGraphExecUpdate(exec, graph, &info);
#else
  CUgraphNode node = nullptr;
  CUgraphExecUpdateResult result{};
  return cuGraphExecUpdate(exec, graph, &node, &result);
#endif
}
}
