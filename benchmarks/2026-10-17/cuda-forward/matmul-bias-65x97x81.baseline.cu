extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 5265ull) return;
  int i6 = (int)tid;
  int v8 = i6 / 81;
  int v10 = v8 * 97;
  int v11 = i6 % 81;
  float v12 = __uint_as_float(0x00000000u);
  float v13 = v12;
  for (int i14 = 0; i14 < 97; i14++) {
    int v15 = v10 + i14;
    int v16 = i14 * 81;
    int v17 = v11 + v16;
    float v18 = buf0[v15];
    float v19 = buf1[v17];
    float v20 = __fmul_rn(v18, v19);
    float v21 = v13;
    float v22 = __fadd_rn(v21, v20);
    v13 = v22;
  }
  float v25 = v13;
  scratch3[i6] = v25;
}
extern "C" __global__ void kernel_stage_1(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 5265ull) return;
  int i28 = (int)tid;
  float v29 = scratch3[i28];
  int v31 = i28 % 81;
  float v32 = buf2[v31];
  float v33 = __fadd_rn(v29, v32);
  output[i28] = v33;
}
