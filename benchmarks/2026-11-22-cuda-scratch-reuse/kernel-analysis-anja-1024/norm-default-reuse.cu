extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *output) {
  __shared__ float row_terms[1024];
  __shared__ float row_stats[2];
  const unsigned lane = threadIdx.x;
  const int row = (int)blockIdx.x;
  {
    for (int j = (int)threadIdx.x; j < 1024; j += (int)blockDim.x) {
      const float v0 = buf0[row * 1024 + j];
      row_terms[j] = v0;
    }
  }
  __syncthreads();
  {
    float acc = __uint_as_float(0u);
    for (int j = (int)lane; j < 1024; j += (int)blockDim.x)
      acc = __fadd_rn(acc, row_terms[j]);
    for (unsigned offset = 16u; offset > 0u; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, acc, offset);
      acc = __fadd_rn(acc, other);
    }
    __shared__ float tree_value[8];
    if (lane % 32u == 0u) {
      tree_value[lane / 32u] = acc;
    }
    __syncthreads();
    if (lane < 32u) {
      if (lane < 8u) {
        acc = tree_value[lane];
      }
      for (unsigned offset = 4u; offset > 0u; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, acc, offset);
        acc = __fadd_rn(acc, other);
      }
    }
    if (lane == 0u) row_stats[0] = __fmul_rn(acc, __uint_as_float(0x3a800000u));
  }
  __syncthreads();
  {
    for (int j = (int)threadIdx.x; j < 1024; j += (int)blockDim.x) {
      const float v1 = buf0[row * 1024 + j];
      const float v2 = __fsub_rn(v1, row_stats[0]);
      const float v3 = __fmul_rn(v2, v2);
      row_terms[j] = v3;
    }
  }
  __syncthreads();
  {
    float acc = __uint_as_float(0u);
    for (int j = (int)lane; j < 1024; j += (int)blockDim.x)
      acc = __fadd_rn(acc, row_terms[j]);
    for (unsigned offset = 16u; offset > 0u; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, acc, offset);
      acc = __fadd_rn(acc, other);
    }
    __shared__ float tree_value[8];
    if (lane % 32u == 0u) {
      tree_value[lane / 32u] = acc;
    }
    __syncthreads();
    if (lane < 32u) {
      if (lane < 8u) {
        acc = tree_value[lane];
      }
      for (unsigned offset = 4u; offset > 0u; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, acc, offset);
        acc = __fadd_rn(acc, other);
      }
    }
    if (lane == 0u) row_stats[1] = __fmul_rn(acc, __uint_as_float(0x3a800000u));
  }
  __syncthreads();
  {
    const float v6 = __fadd_rn(row_stats[1], __uint_as_float(0x3727c5acu));
    const float v7 = __fsqrt_rn(v6);
    for (int j = (int)threadIdx.x; j < 1024; j += (int)blockDim.x) {
      const float v4 = buf0[row * 1024 + j];
      const float v5 = __fsub_rn(v4, row_stats[0]);
      const float v8 = __fdiv_rn(v5, v7);
      const float v9 = buf1[j];
      const float v10 = __fmul_rn(v8, v9);
      const float v11 = buf2[j];
      const float v12 = __fadd_rn(v10, v11);
      output[row * 1024 + j] = v12;
    }
  }
}
