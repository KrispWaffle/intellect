// Records what libcuda sends on its compute channels from their creation up to
// the end of one launch, so trace.cpp's dump holds the context's setup and not
// only launches. Run with LD_PRELOAD=trace.so TRACE_OUT=<file>; methods.py
// lists the methods.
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
    ".visible .entry nothing(.param .u64 out) {\n  ret;\n}\n";

int main(void) {
  void (*dump)(const char *) = (void (*)(const char *))dlsym(RTLD_DEFAULT, "trace_dump");
  if (!dump) {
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
  CUfunction nothing;
  CHECK(cuModuleLoadData(&module, ptx));
  CHECK(cuModuleGetFunction(&nothing, module, "nothing"));
  CUdeviceptr out;
  CHECK(cuMemAlloc(&out, 4));
  void *params[] = {&out};
  CHECK(cuLaunchKernel(nothing, 1, 1, 1, 32, 1, 1, 0, 0, params, NULL));
  CHECK(cuCtxSynchronize());
  dump("setup and one launch");
  return 0;
}
