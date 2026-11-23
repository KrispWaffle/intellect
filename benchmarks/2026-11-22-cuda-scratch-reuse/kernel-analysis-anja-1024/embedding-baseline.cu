extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i6 = (int)tid;
  int v8 = i6 / 1024;
  float v9 = buf0[v8];
  int v10 = (v9 >= 0.0f && v9 < __uint_as_float(0x44800000u)) ? __float2int_rz(v9) : 0;
  float v11 = __int2float_rn(v10);
  float v12 = (v11 == v9) ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);
  int v13 = i6 % 1024;
  int v14 = v10 * 1024;
  int v15 = v13 + v14;
  float v16 = buf1[v15];
  float v18 = (v12 != 0.0f) ? v16 : __uint_as_float(0x7fc00000u);
  scratch2[i6] = v18;
}
extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i21 = (int)tid;
  float v23 = scratch2[i21];
  float v24 = __fmul_rn(__uint_as_float(0x3f800000u), v23);
  float v25 = __fadd_rn(v24, v24);
  scratch3[i21] = v25;
}
extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *output) {
  const unsigned long long warp = (unsigned long long)blockIdx.x * 8ull + threadIdx.x / 32u;
  if (warp >= 2048ull) return;
  const unsigned long long row = warp / 2ull;
  const unsigned long long column = warp % 2ull * 512ull + threadIdx.x % 32u;
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; j++)
    if (column + 32ull * j < 1024ull)
      acc[j] = __uint_as_float(0x00000000u);
  const float k = __int2float_rn((int)(row % 1024ull));
  const unsigned long long position = row / 1024ull * 1024ull;
  for (unsigned long long first = 0; first < 1024ull; first += 32ull) {
    const unsigned long long p = first + threadIdx.x % 32u;
    unsigned hits = __ballot_sync(0xffffffffu, p < 1024ull && buf0[p] == k);
    while (hits) {
      const unsigned long long q = first + (unsigned)(__ffs(hits) - 1);
      hits &= hits - 1u;
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (column + 32ull * j < 1024ull)
          acc[j] = __fadd_rn(acc[j], scratch3[(position + q) * 1024ull + column + 32ull * j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 16; j++)
    if (column + 32ull * j < 1024ull)
      output[row * 1024ull + column + 32ull * j] = acc[j];
}
