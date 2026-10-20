extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 30720ull) return;
  int i4 = (int)tid;
  int v6 = i4 / 160;
  int v8 = v6 * 257;
  int v9 = i4 % 160;
  float v10 = __uint_as_float(0x00000000u);
  float v11 = v10;
  for (int i12 = 0; i12 < 257; i12++) {
    int v13 = v8 + i12;
    int v14 = i12 * 160;
    int v15 = v9 + v14;
    float v16 = buf0[v13];
    float v17 = buf1[v15];
    float v18 = __fmul_rn(v16, v17);
    float v19 = v11;
    float v20 = __fadd_rn(v19, v18);
    v11 = v20;
  }
  float v23 = v11;
  output[i4] = v23;
}
