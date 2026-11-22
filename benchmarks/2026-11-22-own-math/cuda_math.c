//   cc -O2 cuda_math.c -I$CUDA/include -L$CUDA/lib64 -lnvrtc -lcuda -o cuda_math
#include <cuda.h>
#include <nvrtc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define N (1 << 24)
#define CK(x) do { CUresult r_ = (x); if (r_) { printf("%s failed %d\n", #x, r_); exit(1); } } while (0)

static char *read_file(const char *path) {
  FILE *fp = fopen(path, "rb");
  if (!fp) { printf("cannot open %s\n", path); exit(1); }
  fseek(fp, 0, SEEK_END); long n = ftell(fp); rewind(fp);
  char *text = calloc(n + 1, 1);
  if (fread(text, 1, n, fp) != (size_t)n) exit(1);
  fclose(fp);
  return text;
}

static const char kernels[] = "#define N (1 << 24)\n#define CHAIN 32\n#define K(name, expr)                                                          \\\n  extern \"C\" __global__ void name##_mem(float *o, const float *a, const float *b) {       \\\n    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \\\n    if (i < N) { float x = a[i], y = b[i]; o[i] = expr; }                      \\\n  }                                                                            \\\n  extern \"C\" __global__ void name##_chain(float *o, const float *a, const float *b) {     \\\n    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \\\n    if (i < N) { float x = a[i], y = b[i], s = 0;                              \\\n      for (int k = 0; k < CHAIN; k++) { s += expr; x = x * 0.999f + 0.001f; }  \\\n      o[i] = s; }                                                              \\\n  }\nK(own_exp, intellect_expf(x)) K(lib_exp, expf(x))\nK(own_log, intellect_logf(x)) K(lib_log, logf(x))\nK(own_tanh, intellect_tanhf(x)) K(lib_tanh, tanhf(x))\nK(own_erf, intellect_erff(x)) K(lib_erf, erff(x))\nK(own_sin, intellect_sinf(x)) K(lib_sin, sinf(x))\nK(own_cos, intellect_cosf(x)) K(lib_cos, cosf(x))\nK(own_pow, intellect_powf(x, y)) K(lib_pow, powf(x, y))\n";

static char *device_source(void) {
  char *math = read_file("intellect_math.h");
  const char *table = "static const float intellect_rempi_table";
  char *at = strstr(math, table);
  size_t n = strlen(math) + strlen(kernels) + 256;
  char *out = calloc(n, 1);
  strcat(out, "#define intellect_inline static __device__ __forceinline__\n");
  if (at) { strncat(out, math, at - math); strcat(out, "__device__ "); strcat(out, at); } else strcat(out, math);
  strcat(out, kernels);
  return out;
}
static CUmodule mod;
static float run(const char *name, CUdeviceptr o, CUdeviceptr a, CUdeviceptr b) {
  CUfunction f; CK(cuModuleGetFunction(&f, mod, name));
  void *args[] = {&o, &a, &b};
  CUevent s, e; cuEventCreate(&s, 0); cuEventCreate(&e, 0);
  float t[21];
  CK(cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, 0, args, 0));
  for (int r = 0; r < 21; r++) {
    cuEventRecord(s, 0); cuLaunchKernel(f, N / 256, 1, 1, 256, 1, 1, 0, 0, args, 0); cuEventRecord(e, 0); cuEventSynchronize(e);
    cuEventElapsedTime(&t[r], s, e);
  }
  for (int i = 0; i < 21; i++) for (int j = i + 1; j < 21; j++) if (t[j] < t[i]) { float x = t[i]; t[i] = t[j]; t[j] = x; }
  return t[10];
}
int main(void) {
  char *src = device_source();
  CK(cuInit(0)); CUdevice dev; CK(cuDeviceGet(&dev, 0)); CUcontext ctx; CK(cuCtxCreate(&ctx, 0, dev));
  int maj, min; cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  char arch[64]; snprintf(arch, sizeof arch, "--gpu-architecture=compute_%d%d", maj, min);
  const char *opts[] = {arch, "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++17"};
  nvrtcProgram p; nvrtcCreateProgram(&p, src, "k.cu", 0, 0, 0);
  if (nvrtcCompileProgram(p, 5, opts)) { size_t l; nvrtcGetProgramLogSize(p, &l); char *log = malloc(l); nvrtcGetProgramLog(p, log); puts(log); return 1; }
  size_t pl; nvrtcGetPTXSize(p, &pl); char *ptx = malloc(pl); nvrtcGetPTX(p, ptx);
  CK(cuModuleLoadData(&mod, ptx));
  CUdeviceptr a, b, o; CK(cuMemAlloc(&a, N * 4)); CK(cuMemAlloc(&b, N * 4)); CK(cuMemAlloc(&o, N * 4));
  float *h = malloc(N * 4), *g = malloc(N * 4);
  const char *names[] = {"exp", "log", "tanh", "erf", "sin", "cos", "pow"};
  float lo[] = {-10, 1e-3f, -5, -3, -10, -10, 1e-3f}, hi[] = {10, 100, 5, 3, 10, 10, 10};
  unsigned s = 1;
  for (int c = 0; c < 7; c++) {
    for (int i = 0; i < N; i++) { s = s * 1664525u + 1013904223u; h[i] = lo[c] + (hi[c] - lo[c]) * (s >> 8) * 0x1p-24f;
                                  s = s * 1664525u + 1013904223u; g[i] = -3 + 6 * (s >> 8) * 0x1p-24f; }
    cuMemcpyHtoD(a, h, N * 4); cuMemcpyHtoD(b, g, N * 4);
    char k[4][64]; snprintf(k[0], 64, "lib_%s_mem", names[c]); snprintf(k[1], 64, "own_%s_mem", names[c]);
    snprintf(k[2], 64, "lib_%s_chain", names[c]); snprintf(k[3], 64, "own_%s_chain", names[c]);
    float lm = run(k[0], o, a, b), om = run(k[1], o, a, b), lc = run(k[2], o, a, b), oc = run(k[3], o, a, b);
    printf("%-5s 16M: driver %.3f ms own %.3f ms | 32 calls each: driver %.3f ms own %.3f ms (own %.2fx the driver's time)\n",
           names[c], lm, om, lc, oc, oc / lc);
  }
  return 0;
}
