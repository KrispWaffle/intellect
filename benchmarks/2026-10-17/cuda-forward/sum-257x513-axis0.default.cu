extern "C" __global__ void kernel_stage_0(float *buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 513ull) return;
  int i3 = (int)tid;
  float v4 = __uint_as_float(0x00000000u);
  float v5 = v4;
  for (int i7 = 0; i7 < 257; i7++) {
    int v8 = i7 * 513;
    int v9 = i3 + v8;
    float v10 = buf0[v9];
    float v11 = v5;
    float v12 = __fadd_rn(v11, v10);
    v5 = v12;
  }
  float v15 = v5;
  output[i3] = v15;
}
