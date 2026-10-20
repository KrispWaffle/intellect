extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 5265ull) return;
  int i5 = (int)tid;
  int v7 = i5 / 81;
  int v9 = v7 * 97;
  int v10 = i5 % 81;
  float v11 = __uint_as_float(0x00000000u);
  float v12 = v11;
  for (int i13 = 0; i13 < 97; i13++) {
    int v14 = v9 + i13;
    int v15 = i13 * 81;
    int v16 = v10 + v15;
    float v17 = buf0[v14];
    float v18 = buf1[v16];
    float v19 = __fmul_rn(v17, v18);
    float v20 = v12;
    float v21 = __fadd_rn(v20, v19);
    v12 = v21;
  }
  float v24 = v12;
  float v25 = buf2[v10];
  float v26 = __fadd_rn(v24, v25);
  output[i5] = v26;
}
