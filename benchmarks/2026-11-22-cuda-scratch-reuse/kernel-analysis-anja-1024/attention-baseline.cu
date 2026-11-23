extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i14 = (int)tid;
  int v16 = i14 % 1024;
  int v17 = v16 * 1024;
  int v18 = i14 / 1024;
  int v19 = v17 + v18;
  float v20 = buf1[v19];
  scratch5[i14] = v20;
}
extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i23 = (int)tid;
  int v25 = i23 / 1024;
  int v26 = v25 * 1024;
  int v27 = i23 % 1024;
  float v29 = __uint_as_float(0x00000000u);
  for (int i30 = 0; i30 < 1024; i30++) {
    int v31 = v26 + i30;
    float v32 = buf0[v31];
    int v33 = i30 * 1024;
    int v34 = v27 + v33;
    float v35 = scratch5[v34];
    float v36 = __fmul_rn(v32, v35);
    float v37 = v29;
    float v38 = __fadd_rn(v37, v36);
    v29 = v38;
  }
  float v41 = v29;
  scratch6[i23] = v41;
}
extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i44 = (int)tid;
  float v45 = scratch6[i44];
  float v47 = __fmul_rn(v45, __uint_as_float(0x3d000000u));
  int v49 = i44 / 1024;
  float v50 = buf2[v49];
  int v51 = i44 % 1024;
  float v52 = buf3[v51];
  float v53 = (v50 < v52) ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);
  float v56 = (v53 != 0.0f) ? __uint_as_float(0xce6e6b28u) : __uint_as_float(0x00000000u);
  float v57 = __fadd_rn(v47, v56);
  scratch7[i44] = v57;
}
extern "C" __global__ void kernel_stage_3(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i61 = (int)tid;
  int v62 = i61 * 1024;
  float v63 = scratch7[v62];
  float v64 = v63;
  for (int i65 = 1; i65 < 1024; i65++) {
    int v66 = v62 + i65;
    float v67 = scratch7[v66];
    float v68 = v64;
    float v69 = (v68 > v67 || v68 != v68) ? v68 : v67;
    v64 = v69;
  }
  float v72 = v64;
  scratch8[i61] = v72;
}
extern "C" __global__ void kernel_stage_4(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i75 = (int)tid;
  float v76 = scratch7[i75];
  int v77 = i75 / 1024;
  float v78 = scratch8[v77];
  float v79 = __fsub_rn(v76, v78);
  float v80 = expf(v79);
  scratch9[i75] = v80;
}
extern "C" __global__ void kernel_stage_5(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i83 = (int)tid;
  int v84 = i83 * 1024;
  float v86 = __uint_as_float(0x00000000u);
  for (int i87 = 0; i87 < 1024; i87++) {
    int v88 = v84 + i87;
    float v89 = scratch9[v88];
    float v90 = v86;
    float v91 = __fadd_rn(v90, v89);
    v86 = v91;
  }
  float v94 = v86;
  scratch10[i83] = v94;
}
extern "C" __global__ void kernel_stage_6(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i97 = (int)tid;
  float v98 = scratch9[i97];
  int v99 = i97 / 1024;
  float v100 = scratch10[v99];
  float v101 = __fdiv_rn(v98, v100);
  scratch11[i97] = v101;
}
extern "C" __global__ void kernel_stage_7(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, const float *__restrict__ buf3, const float *__restrict__ buf4, float *scratch5, float *scratch6, float *scratch7, float *scratch8, float *scratch9, float *scratch10, float *scratch11, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i104 = (int)tid;
  int v105 = i104 / 1024;
  int v106 = v105 * 1024;
  int v107 = i104 % 1024;
  float v109 = __uint_as_float(0x00000000u);
  for (int i110 = 0; i110 < 1024; i110++) {
    int v111 = v106 + i110;
    float v112 = scratch11[v111];
    int v113 = i110 * 1024;
    int v114 = v107 + v113;
    float v115 = buf4[v114];
    float v116 = __fmul_rn(v112, v115);
    float v117 = v109;
    float v118 = __fadd_rn(v117, v116);
    v109 = v118;
  }
  float v121 = v109;
  output[i104] = v121;
}
