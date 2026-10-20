extern "C" __global__ void kernel_stage_0(float *buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 257ull) return;
  int i3 = (int)tid;
  int v5 = i3 * 513;
  float v6 = __uint_as_float(0x00000000u);
  float v7 = v6;
  for (int i8 = 0; i8 < 513; i8++) {
    int v9 = v5 + i8;
    float v10 = buf0[v9];
    float v11 = v7;
    float v12 = __fadd_rn(v11, v10);
    v7 = v12;
  }
  float v15 = v7;
  output[i3] = v15;
}
