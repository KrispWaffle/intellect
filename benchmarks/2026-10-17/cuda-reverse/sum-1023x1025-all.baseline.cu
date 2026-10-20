extern "C" __global__ void kernel_stage_0(float *buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1ull) return;
  int i3 = (int)tid;
  float v4 = __uint_as_float(0x00000000u);
  float v5 = v4;
  for (int i7 = 0; i7 < 1048575; i7++) {
    float v8 = buf0[i7];
    float v9 = v5;
    float v10 = __fadd_rn(v9, v8);
    v5 = v10;
  }
  float v13 = v5;
  output[i3] = v13;
}
