extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *output) {
  extern __shared__ float tile[];
  float *a_tile = tile, *b_tile = tile + 256;
  const unsigned tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const unsigned long long block = (unsigned long long)blockIdx.x;
  const unsigned long long batch = block / 4096ull;
  const unsigned long long row = (block / 64ull % 64ull) * 16ull + ty;
  const unsigned long long col = (block % 64ull) * 16ull + tx;
  const unsigned long long a_base = 0ull;
  const unsigned long long b_base = 0ull;
  float acc = __uint_as_float(0u);
  for (unsigned long long base = 0; base < 1024ull; base += 16ull) {
    a_tile[ty * 16 + tx] = (row < 1024ull && base + tx < 1024ull) ? buf0[a_base + row * 1024ull + base + tx] : __uint_as_float(0u);
    b_tile[ty * 16 + tx] = (col < 1024ull && base + ty < 1024ull) ? buf1[b_base + (base + ty) * 1024ull + col] : __uint_as_float(0u);
    __syncthreads();
    const int valid = (1024ull - base < 16ull) ? (int)(1024ull - base) : 16;
    if (row < 1024ull && col < 1024ull) {
      for (int p = 0; p < valid; p++)
        acc = __fadd_rn(acc, __fmul_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx]));
    }
    __syncthreads();
  }
  if (row < 1024ull && col < 1024ull) {
    const unsigned long long index = (batch * 1024ull + row) * 1024ull + col;
    acc = __fadd_rn(acc, buf2[0ull + ((index / 1ull) % 1024ull) * 1ull]);
    output[index] = acc;
  }
}
