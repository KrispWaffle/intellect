extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 56797ull) return;
  int i5 = (int)tid;
  int v7 = i5 / 3341;
  int v9 = v7 * 257;
  int v10 = i5 % 257;
  int v11 = v9 + v10;
  float v12 = buf0[v11];
  int v13 = i5 / 257;
  int v15 = v13 % 13;
  float v16 = buf1[v15];
  float v17 = __fmul_rn(v12, v16);
  int v18 = i5 % 257;
  float v19 = buf2[v18];
  float v20 = __fadd_rn(v17, v19);
  output[i5] = v20;
}
