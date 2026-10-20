extern "C" __global__ void kernel_stage_0(float *buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i3 = (int)tid;
  int v4 = i3 * 1024;
  float v5 = __uint_as_float(0x00000000u);
  float v6 = v5;
  for (int i7 = 0; i7 < 1024; i7++) {
    int v8 = v4 + i7;
    float v9 = buf0[v8];
    float v10 = v6;
    float v11 = __fadd_rn(v10, v9);
    v6 = v11;
  }
  float v14 = v6;
  output[i3] = v14;
}
