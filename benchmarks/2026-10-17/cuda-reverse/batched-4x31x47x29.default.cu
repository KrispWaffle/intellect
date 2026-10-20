extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 3596ull) return;
  int i4 = (int)tid;
  int v6 = i4 / 899;
  int v8 = v6 * 1457;
  int v10 = i4 / 29;
  int v12 = v10 % 31;
  int v14 = v12 * 47;
  int v15 = v8 + v14;
  int v17 = v6 * 1363;
  int v18 = i4 % 29;
  int v19 = v17 + v18;
  float v20 = __uint_as_float(0x00000000u);
  float v21 = v20;
  for (int i22 = 0; i22 < 47; i22++) {
    int v23 = v15 + i22;
    int v24 = i22 * 29;
    int v25 = v19 + v24;
    float v26 = buf0[v23];
    float v27 = buf1[v25];
    float v28 = __fmul_rn(v26, v27);
    float v29 = v21;
    float v30 = __fadd_rn(v29, v28);
    v21 = v30;
  }
  float v33 = v21;
  output[i4] = v33;
}
