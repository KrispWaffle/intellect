extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 30720ull) return;
  int i6 = (int)tid;
  int v8 = i6 / 15360;
  int v10 = v8 * 6144;
  int v12 = i6 / 80;
  int v14 = v12 % 64;
  int v16 = v14 * 96;
  int v17 = v10 + v16;
  int v19 = i6 / 5120;
  int v21 = v19 % 3;
  int v23 = v21 * 7680;
  int v24 = i6 % 80;
  int v25 = v23 + v24;
  float v26 = __uint_as_float(0x00000000u);
  float v27 = v26;
  for (int i28 = 0; i28 < 96; i28++) {
    int v29 = v17 + i28;
    int v30 = i28 * 80;
    int v31 = v25 + v30;
    float v32 = buf0[v29];
    float v33 = buf1[v31];
    float v34 = __fmul_rn(v32, v33);
    float v35 = v27;
    float v36 = __fadd_rn(v35, v34);
    v27 = v36;
  }
  float v39 = v27;
  scratch3[i6] = v39;
}
extern "C" __global__ void kernel_stage_1(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 30720ull) return;
  int i42 = (int)tid;
  float v43 = scratch3[i42];
  int v45 = i42 / 5120;
  int v47 = v45 % 3;
  int v49 = v47 * 80;
  int v50 = i42 % 80;
  int v51 = v49 + v50;
  float v52 = buf2[v51];
  float v53 = __fadd_rn(v43, v52);
  output[i42] = v53;
}
