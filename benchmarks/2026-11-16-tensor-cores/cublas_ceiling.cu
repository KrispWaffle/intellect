// What cuBLAS reaches on tc_sweep.cpp's shapes, as a ceiling for the
// prototype, not something intellect calls: float32 with TF32 disallowed
// (CUBLAS_COMPUTE_32F_PEDANTIC), TF32 (CUBLAS_COMPUTE_32F_FAST_TF32), and half
// inputs with float32 accumulation. The half inputs are converted before
// timing. Times are medians of 7 GPU-event samples after one warm-up, the
// variant order rotating each sample. Before each checked call and each
// timed batch the output is filled with NaN. Every output of a checked call
// must differ from a float64 reference by less than 2^-8 of sum_k |a b|, and
// every timed batch must compare equal to its variant's checked output. Each
// case also checks that a skipped call fails the check, and each batched case
// that a call covering only its first batch fails it.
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
  bool failed = false;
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
    std::vector<double> exact(nc, 0.0), abs_sum(nc, 0.0);
    for (int p = 0; p < c.b; ++p)
      for (int i = 0; i < c.m; ++i)
        for (int q = 0; q < c.k; ++q) {
          const double x = host[(size_t(p) * c.m + i) * c.k + q];
          const size_t row = (size_t(p) * c.m + i) * c.n;
          for (int j = 0; j < c.n; ++j) {
            const double y = x * host[na + (c.transposed ? (size_t(p) * c.n + j) * c.k + q
                                                         : (size_t(p) * c.k + q) * c.n + j)];
            exact[row + j] += y;
            abs_sum[row + j] += std::fabs(y);
          }
        }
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
    auto run = [&](int v, int batches) {
      const bool half = v == 2;
      const cublasComputeType_t compute = v == 0 ? CUBLAS_COMPUTE_32F_PEDANTIC
                                        : v == 1 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
      const cudaDataType_t type = half ? CUDA_R_16F : CUDA_R_32F;
      const void *pa = half ? (const void *)ha : a, *pb = half ? (const void *)hb : b;
      CHECK(cublasGemmStridedBatchedEx(handle, c.transposed ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, c.n, c.m, c.k,
                                       &one, pb, type, c.transposed ? c.k : c.n, (long long)c.k * c.n, pa, type, c.k,
                                       (long long)c.m * c.k, &zero, out, CUDA_R_32F, c.n, (long long)c.m * c.n, batches,
                                       compute, CUBLAS_GEMM_DEFAULT));
    };
    auto time = [&](int v, int reps) {
      CHECK(cudaEventRecord(start));
      for (int r = 0; r < reps; ++r) run(v, c.b);
      CHECK(cudaEventRecord(stop));
      CHECK(cudaEventSynchronize(stop));
      float ms = 0;
      CHECK(cudaEventElapsedTime(&ms, start, stop));
      return double(ms) / reps;
    };
    std::vector<float> got(nc);
    auto poison = [&] { CHECK(cudaMemset(out, 0xff, nc * sizeof(float))); };
    auto download = [&] { CHECK(cudaMemcpy(got.data(), out, nc * sizeof(float), cudaMemcpyDeviceToHost)); };
    auto wrong = [&] {
      for (size_t i = 0; i < nc; ++i)
        if (!(std::fabs(double(got[i]) - exact[i]) < abs_sum[i] / 256)) return true;
      return false;
    };
    poison();
    download();
    if (!wrong()) {
      std::fprintf(stderr, "%s: a skipped call passed the check\n", c.name);
      return 1;
    }
    if (c.b > 1) {
      poison();
      run(1, 1);
      download();
      if (!wrong()) {
        std::fprintf(stderr, "%s: a call of one batch passed the check\n", c.name);
        return 1;
      }
    }
    std::vector<float> checked[3];
    for (int v = 0; v < 3; ++v) {
      poison();
      run(v, c.b);
      download();
      if (wrong()) {
        std::fprintf(stderr, "%s %s: an output is unwritten or wrong\n", c.name, names[v]);
        return 1;
      }
      checked[v] = got;
    }
    auto batch = [&](int v, int reps) {
      poison();
      const double ms = time(v, reps);
      download();
      if (got != checked[v]) {
        std::fprintf(stderr, "%s %s: a timed batch differs from the checked call\n", c.name, names[v]);
        failed = true;
      }
      return ms;
    };
    double single = 1e9;
    for (int v = 0; v < 3; ++v) single = std::min(single, batch(v, 1));
    const int reps = std::clamp(int(20.0 / std::max(single, 1e-4)), 1, 2000);
    std::vector<double> times[3];
    for (int i = -1; i < 7; ++i)
      for (int p = 0; p < 3; ++p) {
        const int v = (i + 1 + p) % 3;
        const double t = batch(v, reps);
        if (i >= 0) times[v].push_back(t);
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
  return failed;
}
