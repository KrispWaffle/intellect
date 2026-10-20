extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 525825ull) return;
  int i5 = (int)tid;
  int v7 = i5 / 1025;
  float v8 = buf0[v7];
  int v9 = i5 % 1025;
  float v10 = buf1[v9];
  float v11 = __fmul_rn(v8, v10);
  int v12 = i5 % 1025;
  float v13 = buf2[v12];
  float v14 = __fadd_rn(v11, v13);
  output[i5] = v14;
}
