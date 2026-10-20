extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i4 = (int)tid;
  int v6 = i4 / 1024;
  int v7 = v6 * 1024;
  int v8 = i4 % 1024;
  float v9 = __uint_as_float(0x00000000u);
  float v10 = v9;
  for (int i11 = 0; i11 < 1024; i11++) {
    int v12 = v7 + i11;
    int v13 = i11 * 1024;
    int v14 = v8 + v13;
    float v15 = buf0[v12];
    float v16 = buf1[v14];
    float v17 = __fmul_rn(v15, v16);
    float v18 = v10;
    float v19 = __fadd_rn(v18, v17);
    v10 = v19;
  }
  float v22 = v10;
  output[i4] = v22;
}
