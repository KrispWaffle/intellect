extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i7 = (int)tid;
  int v9 = i7 % 1024;
  int v10 = v9 * 1024;
  int v11 = i7 / 1024;
  int v12 = v10 + v11;
  float v13 = buf0[v12];
  scratch2[i7] = v13;
}
extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i16 = (int)tid;
  int v18 = i16 / 1024;
  int v19 = v18 * 1024;
  int v20 = i16 % 1024;
  float v22 = __uint_as_float(0x00000000u);
  for (int i23 = 0; i23 < 1024; i23++) {
    int v24 = v19 + i23;
    float v25 = buf0[v24];
    int v26 = i23 * 1024;
    int v27 = v20 + v26;
    float v28 = buf1[v27];
    float v29 = __fmul_rn(v25, v28);
    float v30 = v22;
    float v31 = __fadd_rn(v30, v29);
    v22 = v31;
  }
  float v34 = v22;
  scratch3[i16] = v34;
}
extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i37 = (int)tid;
  float v39 = scratch3[i37];
  float v40 = __fmul_rn(__uint_as_float(0x3f800000u), v39);
  float v41 = __fadd_rn(v40, v40);
  scratch4[i37] = v41;
}
extern "C" __global__ void kernel_stage_3(const float *__restrict__ buf0, const float *__restrict__ buf1, float *scratch2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i44 = (int)tid;
  int v46 = i44 / 1024;
  int v47 = v46 * 1024;
  int v48 = i44 % 1024;
  float v50 = __uint_as_float(0x00000000u);
  for (int i51 = 0; i51 < 1024; i51++) {
    int v52 = v47 + i51;
    float v53 = scratch2[v52];
    int v54 = i51 * 1024;
    int v55 = v48 + v54;
    float v56 = scratch4[v55];
    float v57 = __fmul_rn(v53, v56);
    float v58 = v50;
    float v59 = __fadd_rn(v58, v57);
    v50 = v59;
  }
  float v62 = v50;
  output[i44] = v62;
}
