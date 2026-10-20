extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 2622ull) return;
  int i4 = (int)tid;
  int v6 = i4 / 1311;
  int v8 = v6 * 851;
  int v10 = i4 / 19;
  int v12 = v10 % 23;
  int v14 = v12 * 37;
  int v15 = v8 + v14;
  int v17 = i4 / 437;
  int v19 = v17 % 3;
  int v21 = v19 * 703;
  int v22 = i4 % 19;
  int v23 = v21 + v22;
  float v24 = __uint_as_float(0x00000000u);
  float v25 = v24;
  for (int i26 = 0; i26 < 37; i26++) {
    int v27 = v15 + i26;
    int v28 = i26 * 19;
    int v29 = v23 + v28;
    float v30 = buf0[v27];
    float v31 = buf1[v29];
    float v32 = __fmul_rn(v30, v31);
    float v33 = v25;
    float v34 = __fadd_rn(v33, v32);
    v25 = v34;
  }
  float v37 = v25;
  output[i4] = v37;
}
