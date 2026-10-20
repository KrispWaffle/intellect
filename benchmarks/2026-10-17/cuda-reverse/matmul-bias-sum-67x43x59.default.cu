extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 3953ull) return;
  int i6 = (int)tid;
  int v8 = i6 / 59;
  int v10 = v8 * 43;
  int v11 = i6 % 59;
  float v12 = __uint_as_float(0x00000000u);
  float v13 = v12;
  for (int i14 = 0; i14 < 43; i14++) {
    int v15 = v10 + i14;
    int v16 = i14 * 59;
    int v17 = v11 + v16;
    float v18 = buf0[v15];
    float v19 = buf1[v17];
    float v20 = __fmul_rn(v18, v19);
    float v21 = v13;
    float v22 = __fadd_rn(v21, v20);
    v13 = v22;
  }
  float v25 = v13;
  float v26 = buf2[v11];
  float v27 = __fadd_rn(v25, v26);
  scratch3[i6] = v27;
}
extern "C" __global__ void kernel_stage_1(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 67ull) return;
  int i31 = (int)tid;
  int v33 = i31 * 59;
  float v34 = __uint_as_float(0x00000000u);
  float v35 = v34;
  for (int i36 = 0; i36 < 59; i36++) {
    int v37 = v33 + i36;
    float v38 = scratch3[v37];
    float v39 = v35;
    float v40 = __fadd_rn(v39, v38);
    v35 = v40;
  }
  float v43 = v35;
  output[i31] = v43;
}
