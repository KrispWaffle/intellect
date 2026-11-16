// What cuBLAS reaches on tc_sweep.cpp's shapes, as a ceiling for the
// prototype, not something intellect calls: float32 with TF32 disallowed
// (CUBLAS_COMPUTE_32F_PEDANTIC), TF32 (CUBLAS_COMPUTE_32F_FAST_TF32), and half
// inputs with float32 accumulation. The half inputs are converted before
// timing. Times are medians of 7 GPU-event samples after one warm-up, the
// variant order rotating each sample.
//   nvcc -O2 -arch=native -o cublas_ceiling cublas_ceiling.cu -lcublas && ./cublas_ceiling
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#define CHECK(x) do { if ((x) != 0) { std::fprintf(stderr, "%s failed at line %d\n", #x, __LINE__); std::exit(1); } } while (0)

__global__ void to_half(const float *in, __half *out, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    out[i] = __float2half_rn(in[i]);
}

struct Case { const char *name; int b, m, k, n; bool transposed; };

int main() {
  const Case cases[] = {
      {"matmul 1024^3", 1, 1024, 1024, 1024, false},
      {"matmul 2048^3", 1, 2048, 2048, 2048, false},
      {"attention QK^T 12x512x64x512", 12, 512, 64, 512, true},
      {"attention PV 12x512x512x64", 12, 512, 512, 64, false},
  };
  const char *names[] = {"cublas_fp32", "cublas_tf32", "cublas_half"};
  cublasHandle_t handle;
  CHECK(cublasCreate(&handle));
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  std::printf("case,variant,reps,ms,tflops\n");
  for (const Case &c : cases) {
    const size_t na = size_t(c.b) * c.m * c.k, nb = size_t(c.b) * c.k * c.n, nc = size_t(c.b) * c.m * c.n;
    std::vector<float> host(na + nb);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (float &x : host) x = u(rng);
    float *a, *b, *out;
    __half *ha, *hb;
    CHECK(cudaMalloc(&a, (na + nb) * sizeof(float)));
    CHECK(cudaMalloc(&out, nc * sizeof(float)));
    CHECK(cudaMalloc(&ha, (na + nb) * sizeof(__half)));
    b = a + na;
    hb = ha + na;
    CHECK(cudaMemcpy(a, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    to_half<<<256, 256>>>(a, ha, na + nb);
    CHECK(cudaDeviceSynchronize());
    // Row-major out = A B is column-major out^T = B^T A^T: cuBLAS's first
    // operand is B, n x k, and its second A, k x m.
    const float one = 1.0f, zero = 0.0f;
    auto run = [&](int v) {
      const bool half = v == 2;
      const cublasComputeType_t compute = v == 0 ? CUBLAS_COMPUTE_32F_PEDANTIC
                                        : v == 1 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      const cudaDataType_t type = half ? CUDA_R_16F : CUDA_R_32F;
      const void *pa = half ? (const void *)ha : a, *pb = half ? (const void *)hb : b;
      CHECK(cublasGemmStridedBatchedEx(handle, c.transposed ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, c.n, c.m, c.k,
                                       &one, pb, type, c.transposed ? c.k : c.n, (long long)c.k * c.n, pa, type, c.k,
                                       (long long)c.m * c.k, &zero, out, CUDA_R_32F, c.n, (long long)c.m * c.n, c.b,
                                       compute, CUBLAS_GEMM_DEFAULT));
    };
    auto time = [&](int v, int reps) {
      CHECK(cudaEventRecord(start));
      for (int r = 0; r < reps; ++r) run(v);
      CHECK(cudaEventRecord(stop));
      CHECK(cudaEventSynchronize(stop));
      float ms = 0;
      CHECK(cudaEventElapsedTime(&ms, start, stop));
      return double(ms) / reps;
    };
    for (int v = 0; v < 3; ++v) time(v, 1);
    double single = 1e9;
    for (int v = 0; v < 3; ++v) single = std::min(single, time(v, 1));
    const int reps = std::clamp(int(20.0 / std::max(single, 1e-4)), 1, 2000);
    std::vector<double> times[3];
    for (int i = -1; i < 7; ++i)
      for (int p = 0; p < 3; ++p) {
        const int v = (i + 1 + p) % 3;
        const double t = time(v, reps);
        if (i >= 0) times[v].push_back(t);
      }
    for (int v = 0; v < 3; ++v) {
      std::vector<float> got(nc);
      CHECK(cudaMemset(out, 0, nc * sizeof(float)));
      run(v);
      CHECK(cudaMemcpy(got.data(), out, nc * sizeof(float), cudaMemcpyDeviceToHost));
      double sum = 0;
      for (size_t i = 0; i < c.n; ++i) sum += got[i] * got[i];
      if (!(sum > 0) || !std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); })) {
        std::fprintf(stderr, "%s %s wrote nothing or a nonfinite output\n", c.name, names[v]);
        return 1;
      }
    }
    for (int v = 0; v < 3; ++v) {
      std::sort(times[v].begin(), times[v].end());
      const double ms = times[v][3];
      std::printf("\"%s\",%s,%d,%.6g,%.4g\n", c.name, names[v], reps, ms, 2.0 * c.b * c.m * c.n * c.k / ms / 1e9);
    }
    CHECK(cudaFree(a));
    CHECK(cudaFree(out));
    CHECK(cudaFree(ha));
  }
  return 0;
}
