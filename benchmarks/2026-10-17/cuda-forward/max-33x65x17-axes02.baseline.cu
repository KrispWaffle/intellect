extern "C" __global__ void kernel_stage_0(float *buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 65ull) return;
  int i3 = (int)tid;
  int v5 = i3 * 17;
  float v6 = buf0[v5];
  float v7 = v6;
  for (int i9 = 1; i9 < 561; i9++) {
    int v10 = i9 % 17;
    int v11 = i9 / 17;
    int v13 = v11 * 1105;
    int v14 = v10 + v13;
    int v15 = v5 + v14;
    float v16 = buf0[v15];
    float v17 = v7;
    float v18 = (v17 > v16 || v17 != v17) ? v17 : v16;
    v7 = v18;
  }
  float v21 = v7;
  output[i3] = v21;
}
