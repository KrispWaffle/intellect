extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i13 = (int)tid;
  int v14 = i13 * 1024;
  float v15 = buf2[v14];
  float v16 = v15;
  for (int i17 = 1; i17 < 1024; i17++) {
    int v18 = v14 + i17;
    float v19 = buf2[v18];
    float v20 = v16;
    float v21 = (v20 > v19 || v20 != v20) ? v20 : v19;
    v16 = v21;
  }
  float v24 = v16;
  scratch3[i13] = v24;
}
extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i28 = (int)tid;
  float v29 = buf2[i28];
  int v30 = i28 / 1024;
  float v31 = scratch3[v30];
  float v32 = __fsub_rn(v29, v31);
  float v33 = expf(v32);
  scratch4[i28] = v33;
}
extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i36 = (int)tid;
  int v37 = i36 * 1024;
  float v39 = __uint_as_float(0x00000000u);
  for (int i40 = 0; i40 < 1024; i40++) {
    int v41 = v37 + i40;
    float v42 = scratch4[v41];
    float v43 = v39;
    float v44 = __fadd_rn(v43, v42);
    v39 = v44;
  }
  float v47 = v39;
  scratch5[i36] = v47;
}
extern "C" __global__ void kernel_stage_3(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i50 = (int)tid;
  int v51 = i50 / 1024;
  float v52 = buf0[v51];
  int v53 = i50 % 1024;
  float v54 = buf1[v53];
  float v55 = (v52 == v54) ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);
  float v56 = buf2[i50];
  float v57 = scratch3[v51];
  float v58 = __fsub_rn(v56, v57);
  float v59 = scratch5[v51];
  float v60 = logf(v59);
  float v61 = __fsub_rn(v58, v60);
  float v63 = (v55 != 0.0f) ? v61 : __uint_as_float(0x00000000u);
  scratch6[i50] = v63;
}
extern "C" __global__ void kernel_stage_4(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i66 = (int)tid;
  int v67 = i66 * 1024;
  float v69 = __uint_as_float(0x00000000u);
  for (int i70 = 0; i70 < 1024; i70++) {
    int v71 = v67 + i70;
    float v72 = scratch6[v71];
    float v73 = v69;
    float v74 = __fadd_rn(v73, v72);
    v69 = v74;
  }
  float v77 = v69;
  scratch7[i66] = v77;
}
extern "C" __global__ void kernel_stage_5(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i80 = (int)tid;
  float v81 = buf0[i80];
  int v82 = (v81 >= 0.0f && v81 < __uint_as_float(0x44800000u)) ? __float2int_rz(v81) : 0;
  float v83 = __int2float_rn(v82);
  float v84 = (v83 == v81) ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);
  float v87 = (v84 != 0.0f) ? __uint_as_float(0x00000000u) : __uint_as_float(0x7fc00000u);
  scratch8[i80] = v87;
}
extern "C" __global__ void kernel_stage_6(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i90 = (int)tid;
  float v91 = scratch7[i90];
  float v92 = scratch8[i90];
  float v93 = __fadd_rn(v91, v92);
  scratch9[i90] = v93;
}
extern "C" __global__ void kernel_stage_7(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1ull) return;
  int i97 = (int)tid;
  float v100 = __uint_as_float(0x00000000u);
  for (int i101 = 0; i101 < 1024; i101++) {
    float v102 = scratch9[i101];
    float v103 = v100;
    float v104 = __fadd_rn(v103, v102);
    v100 = v104;
  }
  float v107 = v100;
  scratch10[i97] = v107;
}
extern "C" __global__ void kernel_stage_8(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1ull) return;
  int i110 = (int)tid;
  float v112 = scratch10[0];
  float v114 = __fmul_rn(v112, __uint_as_float(0xba800000u));
  output[i110] = v114;
}
