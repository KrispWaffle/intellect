extern "C" __global__ void kernel_stage_0(float *buf0, float *buf1, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1048576ull) return;
  int i4 = (int)tid;
  float v5 = buf0[i4];
  float v6 = buf1[i4];
  float v7 = __fmul_rn(v5, v6);
  float v8 = __fadd_rn(v7, v5);
  output[i4] = v8;
}
