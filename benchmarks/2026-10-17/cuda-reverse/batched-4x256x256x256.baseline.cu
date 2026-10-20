extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 262144ull) return;
  int i4 = (int)tid;
  int v6 = i4 / 65536;
  int v7 = v6 * 65536;
  int v9 = i4 / 256;
  int v10 = v9 % 256;
  int v11 = v10 * 256;
  int v12 = v7 + v11;
  int v13 = v6 * 65536;
  int v14 = i4 % 256;
  int v15 = v13 + v14;
  float v16 = __uint_as_float(0x00000000u);
  float v17 = v16;
  for (int i18 = 0; i18 < 256; i18++) {
    int v19 = v12 + i18;
    int v20 = i18 * 256;
    int v21 = v15 + v20;
    float v22 = buf0[v19];
    float v23 = buf1[v21];
    float v24 = __fmul_rn(v22, v23);
    float v25 = v17;
    float v26 = __fadd_rn(v25, v24);
    v17 = v26;
  }
  float v29 = v17;
  output[i4] = v29;
}
