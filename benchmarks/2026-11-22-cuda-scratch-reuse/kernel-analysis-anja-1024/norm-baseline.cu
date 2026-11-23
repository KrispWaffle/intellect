extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i8 = (int)tid;
  int v9 = i8 * 1024;
  float v11 = __uint_as_float(0x00000000u);
  for (int i12 = 0; i12 < 1024; i12++) {
    int v13 = v9 + i12;
    float v14 = buf0[v13];
    float v15 = v11;
    float v16 = __fadd_rn(v15, v14);
    v11 = v16;
  }
  float v19 = v11;
  float v21 = __fmul_rn(v19, __uint_as_float(0x3a800000u));
  scratch3[i8] = v21;
}
extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i25 = (int)tid;
  float v26 = buf0[i25];
  int v27 = i25 / 1024;
  float v28 = scratch3[v27];
  float v29 = __fsub_rn(v26, v28);
  float v30 = __fmul_rn(v29, v29);
  scratch4[i25] = v30;
}
extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i33 = (int)tid;
  int v34 = i33 * 1024;
  float v36 = __uint_as_float(0x00000000u);
  for (int i37 = 0; i37 < 1024; i37++) {
    int v38 = v34 + i37;
    float v39 = scratch4[v38];
    float v40 = v36;
    float v41 = __fadd_rn(v40, v39);
    v36 = v41;
  }
  float v44 = v36;
  float v46 = __fmul_rn(v44, __uint_as_float(0x3a800000u));
  scratch5[i33] = v46;
}
extern "C" __global__ void kernel_stage_3(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i49 = (int)tid;
  float v50 = buf0[i49];
  int v51 = i49 / 1024;
  float v52 = scratch3[v51];
  float v53 = __fsub_rn(v50, v52);
  float v54 = scratch5[v51];
  float v56 = __fadd_rn(v54, __uint_as_float(0x3727c5acu));
  float v57 = __fsqrt_rn(v56);
  float v58 = __fdiv_rn(v53, v57);
  int v59 = i49 % 1024;
  float v60 = buf1[v59];
  float v61 = __fmul_rn(v58, v60);
  float v62 = buf2[v59];
  float v63 = __fadd_rn(v61, v62);
  output[i49] = v63;
}
