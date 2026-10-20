extern "C" __global__ void kernel_stage_0(float *buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1271ull) return;
  int i3 = (int)tid;
  int v5 = i3 / 41;
  int v7 = v5 * 1517;
  int v8 = i3 % 41;
  int v9 = v7 + v8;
  float v10 = __uint_as_float(0x00000000u);
  float v11 = v10;
  for (int i13 = 0; i13 < 37; i13++) {
    int v14 = i13 * 41;
    int v15 = v9 + v14;
    float v16 = buf0[v15];
    float v17 = v11;
    float v18 = __fadd_rn(v17, v16);
    v11 = v18;
  }
  float v21 = v11;
  float v22 = __uint_as_float(0x42140000u);
  float v23 = __fdiv_rn(v21, v22);
  output[i3] = v23;
}
