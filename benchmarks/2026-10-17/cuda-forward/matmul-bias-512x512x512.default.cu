extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *output) {
  extern __shared__ float tile[];
  float *a_tile = tile, *b_tile = tile + 256;
  const unsigned tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const unsigned long long block = (unsigned long long)blockIdx.x;
  const unsigned long long batch = block / 1024ull;
  const unsigned long long row = (block / 32ull % 32ull) * 16ull + ty;
  const unsigned long long col = (block % 32ull) * 16ull + tx;
  const unsigned long long a_base = 0ull;
  const unsigned long long b_base = 0ull;
  float acc = __uint_as_float(0u);
  for (unsigned long long base = 0; base < 512ull; base += 16ull) {
    a_tile[ty * 16 + tx] = (row < 512ull && base + tx < 512ull) ? buf0[a_base + row * 512ull + base + tx] : __uint_as_float(0u);
    b_tile[ty * 16 + tx] = (col < 512ull && base + ty < 512ull) ? buf1[b_base + (base + ty) * 512ull + col] : __uint_as_float(0u);
    __syncthreads();
    const int valid = (512ull - base < 16ull) ? (int)(512ull - base) : 16;
    if (row < 512ull && col < 512ull) {
      for (int p = 0; p < valid; p++)
        acc = __fadd_rn(acc, __fmul_rn(a_tile[ty * 16 + p], b_tile[p * 16 + tx]));
    }
    __syncthreads();
  }
  if (row < 512ull && col < 512ull) {
    const unsigned long long index = (batch * 512ull + row) * 512ull + col;
    acc = __fadd_rn(acc, buf2[0ull + ((index / 1ull) % 512ull) * 1ull]);
    output[index] = acc;
  }
}
