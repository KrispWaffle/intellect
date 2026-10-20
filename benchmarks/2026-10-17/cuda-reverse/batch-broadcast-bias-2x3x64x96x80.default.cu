extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *buf2, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 30720ull) return;
  int i5 = (int)tid;
  int v7 = i5 / 15360;
  int v9 = v7 * 6144;
  int v11 = i5 / 80;
  int v13 = v11 % 64;
  int v15 = v13 * 96;
  int v16 = v9 + v15;
  int v18 = i5 / 5120;
  int v20 = v18 % 3;
  int v22 = v20 * 7680;
  int v23 = i5 % 80;
  int v24 = v22 + v23;
  float v25 = __uint_as_float(0x00000000u);
  float v26 = v25;
  for (int i27 = 0; i27 < 96; i27++) {
    int v28 = v16 + i27;
    int v29 = i27 * 80;
    int v30 = v24 + v29;
    float v31 = buf0[v28];
    float v32 = buf1[v30];
    float v33 = __fmul_rn(v31, v32);
    float v34 = v26;
    float v35 = __fadd_rn(v34, v33);
    v26 = v35;
  }
  float v38 = v26;
  int v39 = v20 * 80;
  int v40 = v39 + v23;
  float v41 = buf2[v40];
  float v42 = __fadd_rn(v38, v41);
  output[i5] = v42;
}
