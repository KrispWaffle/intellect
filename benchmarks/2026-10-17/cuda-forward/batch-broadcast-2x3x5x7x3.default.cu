extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 90ull) return;
  int i4 = (int)tid;
  int v6 = i4 / 45;
  int v8 = v6 * 35;
  int v10 = i4 / 3;
  int v12 = v10 % 5;
  int v14 = v12 * 7;
  int v15 = v8 + v14;
  int v17 = i4 / 15;
  int v18 = v17 % 3;
  int v20 = v18 * 21;
  int v21 = i4 % 3;
  int v22 = v20 + v21;
  float v23 = __uint_as_float(0x00000000u);
  float v24 = v23;
  for (int i25 = 0; i25 < 7; i25++) {
    int v26 = v15 + i25;
    int v27 = i25 * 3;
    int v28 = v22 + v27;
    float v29 = buf0[v26];
    float v30 = buf1[v28];
    float v31 = __fmul_rn(v29, v30);
    float v32 = v24;
    float v33 = __fadd_rn(v32, v31);
    v24 = v33;
  }
  float v36 = v24;
  output[i4] = v36;
}
