extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 77ull) return;
  int i7 = (int)tid;
  int v9 = i7 / 11;
  int v11 = v9 * 13;
  int v12 = i7 % 11;
  float v13 = __uint_as_float(0x00000000u);
  float v14 = v13;
  for (int i15 = 0; i15 < 13; i15++) {
    int v16 = v11 + i15;
    int v17 = i15 * 11;
    int v18 = v12 + v17;
    float v19 = buf0[v16];
    float v20 = buf1[v18];
    float v21 = __fmul_rn(v19, v20);
    float v22 = v14;
    float v23 = __fadd_rn(v22, v21);
    v14 = v23;
  }
  float v26 = v14;
  scratch3[i7] = v26;
}
extern "C" __global__ void kernel_stage_1(float *buf0, float *buf1, float *buf2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 77ull) return;
  int i29 = (int)tid;
  float v30 = scratch3[i29];
  int v32 = i29 % 11;
  float v33 = buf2[v32];
  float v34 = __fadd_rn(v30, v33);
  scratch4[i29] = v34;
}
extern "C" __global__ void kernel_stage_2(float *buf0, float *buf1, float *buf2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 7ull) return;
  int i38 = (int)tid;
  int v40 = i38 * 11;
  float v41 = __uint_as_float(0x00000000u);
  float v42 = v41;
  for (int i43 = 0; i43 < 11; i43++) {
    int v44 = v40 + i43;
    float v45 = scratch4[v44];
    float v46 = v42;
    float v47 = __fadd_rn(v46, v45);
    v42 = v47;
  }
  float v50 = v42;
  output[i38] = v50;
}
