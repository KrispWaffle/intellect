// Launches the work trace.cpp records: dependent kernels on a stream, the
// same kernels captured as a graph, and a graph of kernels that depend on
// nothing. Each launch has a grid of its own width, so a descriptor in the
// trace names its launch. Run with LD_PRELOAD=trace.so TRACE_OUT=<file>.
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x)                                                   \
  do {                                                             \
    CUresult r_ = (x);                                             \
    if (r_) {                                                      \
      fprintf(stderr, "%s failed: %d\n", #x, (int)r_);             \
      exit(1);                                                     \
    }                                                              \
  } while (0)

static const char ptx[] =
    ".version 7.0\n.target sm_80\n.address_size 64\n"
    ".visible .entry add_one(.param .u64 in, .param .u64 out) {\n"
    "  .reg .u32 %r<4>; .reg .u64 %rd<6>; .reg .f32 %f<3>;\n"
    "  ld.param.u64 %rd1, [in]; ld.param.u64 %rd2, [out];\n"
    "  mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x; mad.lo.u32 %r1, %r1, %r2, %r3;\n"
    "  mul.wide.u32 %rd3, %r1, 4; add.u64 %rd4, %rd1, %rd3; add.u64 %rd5, %rd2, %rd3;\n"
    "  ld.global.f32 %f1, [%rd4]; add.f32 %f2, %f1, 0f3F800000; st.global.f32 [%rd5], %f2;\n"
    "  ret;\n}\n";

enum { stages = 4, block = 128 };
static CUfunction add_one;
static CUstream stream;
static CUdeviceptr buffers[stages + 1];
static void (*mark)(void);
static void (*dump)(const char *);

static void launch(int stage, int grid) {
  void *params[] = {&buffers[stage], &buffers[stage + 1]};
  CHECK(cuLaunchKernel(add_one, grid, 1, 1, block, 1, 1, 0, stream, params, NULL));
}

int main(void) {
  mark = (void (*)(void))dlsym(RTLD_DEFAULT, "trace_mark");
  dump = (void (*)(const char *))dlsym(RTLD_DEFAULT, "trace_dump");
  if (!mark || !dump) {
    fprintf(stderr, "run with LD_PRELOAD=trace.so\n");
    return 1;
  }
  CHECK(cuInit(0));
  CUdevice device;
  CUcontext context;
  CHECK(cuDeviceGet(&device, 0));
  CHECK(cuDevicePrimaryCtxRetain(&context, device));
  CHECK(cuCtxSetCurrent(context));
  CUmodule module;
  CHECK(cuModuleLoadData(&module, ptx));
  CHECK(cuModuleGetFunction(&add_one, module, "add_one"));
  for (int i = 0; i <= stages; ++i) {
    CHECK(cuMemAlloc(&buffers[i], 1 << 20));
    CHECK(cuMemsetD32(buffers[i], 0, (1 << 20) / 4));
  }
  CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  for (int i = 0; i < stages; ++i) launch(i, 100 + i);
  CHECK(cuStreamSynchronize(stream));

  mark();
  launch(0, 90);
  CHECK(cuStreamSynchronize(stream));
  dump("one launch, grid 90");

  mark();
  for (int i = 0; i < stages; ++i) launch(i, 110 + i);
  CHECK(cuStreamSynchronize(stream));
  dump("4 dependent launches on a stream, grids 110-113");

  CUgraph captured;
  CUgraphExec captured_exec;
  mark();
  CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
  for (int i = 0; i < stages; ++i) launch(i, 120 + i);
  CHECK(cuStreamEndCapture(stream, &captured));
  CHECK(cuGraphInstantiate(&captured_exec, captured, 0));
  CHECK(cuGraphLaunch(captured_exec, stream));
  CHECK(cuStreamSynchronize(stream));
  dump("capturing, instantiating and first replay of a graph of 4 dependent launches, grids 120-123");
  mark();
  CHECK(cuGraphLaunch(captured_exec, stream));
  CHECK(cuStreamSynchronize(stream));
  dump("a captured graph of 4 dependent launches, grids 120-123, second replay");

  CUgraph independent;
  CUgraphExec independent_exec;
  CHECK(cuGraphCreate(&independent, 0));
  for (int i = 0; i < stages; ++i) {
    void *params[] = {&buffers[i], &buffers[i + 1]};
    CUDA_KERNEL_NODE_PARAMS p = {0};
    p.func = add_one;
    p.gridDimX = 130 + i, p.gridDimY = 1, p.gridDimZ = 1;
    p.blockDimX = block, p.blockDimY = 1, p.blockDimZ = 1;
    p.kernelParams = params;
    CUgraphNode node;
    CHECK(cuGraphAddKernelNode(&node, independent, NULL, 0, &p));
  }
  CHECK(cuGraphInstantiate(&independent_exec, independent, 0));
  CHECK(cuGraphLaunch(independent_exec, stream));
  CHECK(cuStreamSynchronize(stream));
  mark();
  CHECK(cuGraphLaunch(independent_exec, stream));
  CHECK(cuStreamSynchronize(stream));
  dump("a graph of 4 launches with no dependences, grids 130-133, second replay");
  return 0;
}
