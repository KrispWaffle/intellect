extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i6 = (int)tid;
  int v8 = i6 / 1024;
  int v9 = v8 * 1024;
  int v10 = i6 % 1024;
  float v11 = __uint_as_float(0x00000000u);
  float v12 = v11;
  for (int i13 = 0; i13 < 1024; i13++) {
    int v14 = v9 + i13;
    int v15 = i13 * 1024;
    int v16 = v10 + v15;
    float v17 = buf0[v14];
    float v18 = buf1[v16];
    float v19 = __fmul_rn(v17, v18);
    float v20 = v12;
    float v21 = __fadd_rn(v20, v19);
    v12 = v21;
  }
  float v24 = v12;
  scratch3[i6] = v24;
}
extern "C" __global__ void kernel_stage_1(float *buf0, float *buf1, float *buf2, float *scratch3, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i27 = (int)tid;
  float v28 = scratch3[i27];
  int v30 = i27 % 1024;
  float v31 = buf2[v30];
  float v32 = __fadd_rn(v28, v31);
  output[i27] = v32;
}
