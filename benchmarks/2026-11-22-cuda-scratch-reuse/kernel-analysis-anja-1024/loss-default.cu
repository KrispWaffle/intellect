extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 1024ull) return;
  int i7 = (int)tid;
  float v8 = buf0[i7];
  int v9 = (v8 >= 0.0f && v8 < __uint_as_float(0x44800000u)) ? __float2int_rz(v8) : 0;
  float v10 = __int2float_rn(v9);
  float v11 = (v10 == v8) ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);
  float v14 = (v11 != 0.0f) ? __uint_as_float(0x00000000u) : __uint_as_float(0x7fc00000u);
  scratch3[i7] = v14;
}
extern "C" __global__ void kernel_stage_1(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *output) {
  __shared__ float row_terms[1024];
  __shared__ float row_stats[3];
  const unsigned lane = threadIdx.x;
  const int row = (int)blockIdx.x;
  {
    for (int j = (int)threadIdx.x; j < 1024; j += (int)blockDim.x) {
      const float v0 = buf2[row * 1024 + j];
      row_terms[j] = v0;
    }
  }
  __syncthreads();
  {
    float acc = row_terms[0];
    int at = 0;
    for (int j = 1 + (int)lane; j < 1024; j += (int)blockDim.x) {
      const float term = row_terms[j];
      if (!(acc > term || acc != acc)) {
        acc = term;
        at = j;
      }
    }
    for (unsigned offset = 16u; offset > 0u; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, acc, offset);
      const int other_at = __shfl_down_sync(0xffffffffu, at, offset);
      if (other != other ? (acc == acc || other_at < at) : (acc == acc && (other > acc || (other == acc && other_at > at)))) {
        acc = other;
        at = other_at;
      }
    }
    __shared__ float tree_value[8];
    __shared__ int tree_at[8];
    if (lane % 32u == 0u) {
      tree_value[lane / 32u] = acc;
      tree_at[lane / 32u] = at;
    }
    __syncthreads();
    if (lane < 32u) {
      if (lane < 8u) {
        acc = tree_value[lane];
        at = tree_at[lane];
      }
      for (unsigned offset = 4u; offset > 0u; offset >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, acc, offset);
        const int other_at = __shfl_down_sync(0xffffffffu, at, offset);
        if (other != other ? (acc == acc || other_at < at) : (acc == acc && (other > acc || (other == acc && other_at > at)))) {
          acc = other;
          at = other_at;
        }
      }
    }
    if (lane == 0u) row_stats[0] = acc;
  }
  __syncthreads();
  {
    for (int j = (int)threadIdx.x; j < 1024; j += (int)blockDim.x) {
      const float v1 = buf2[row * 1024 + j];
      const float v2 = __fsub_rn(v1, row_stats[0]);
      const float v3 = expf(v2);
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
    if (lane == 0u) row_stats[1] = acc;
  }
  __syncthreads();
  {
    const float v9 = logf(row_stats[1]);
    for (int j = (int)threadIdx.x; j < 1024; j += (int)blockDim.x) {
      const float v4 = buf0[row];
      const float v5 = buf1[j];
      const float v6 = (v4 == v5) ? __uint_as_float(0x3f800000u) : __uint_as_float(0u);
      const float v7 = buf2[row * 1024 + j];
      const float v8 = __fsub_rn(v7, row_stats[0]);
      const float v10 = __fsub_rn(v8, v9);
      const float v11 = (v6 != 0.0f) ? v10 : __uint_as_float(0x00000000u);
      row_terms[j] = v11;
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
    if (lane == 0u) row_stats[2] = acc;
  }
  __syncthreads();
  {
    const float v12 = scratch3[row];
    const float v13 = __fadd_rn(row_stats[2], v12);
    if (threadIdx.x == 0u) scratch4[row] = v13;
  }
}
extern "C" __global__ void kernel_stage_2(const float *__restrict__ buf0, const float *__restrict__ buf1, const float *__restrict__ buf2, float *scratch3, float *scratch4, float *output) {
  const unsigned lane = threadIdx.x;
  unsigned long long tid = blockIdx.x;
  if (tid >= 1ull) return;
  int i64 = (int)tid;
  float v67 = __uint_as_float(0x00000000u);
  for (long long i68_ = 0 + (long long)lane; i68_ < 1024; i68_ += 128) {
    int i68 = (int)i68_;
    float v69 = scratch4[i68];
    float v70 = v67;
    float v71 = __fadd_rn(v70, v69);
    v67 = v71;
  }
  for (unsigned offset = 16u; offset > 0u; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, v67, offset);
    v67 = __fadd_rn(v67, other);
  }
  __shared__ float tree_value[4];
  if (lane % 32u == 0u) {
    tree_value[lane / 32u] = v67;
  }
  __syncthreads();
  if (lane < 32u) {
    if (lane < 4u) {
      v67 = tree_value[lane];
    }
    for (unsigned offset = 2u; offset > 0u; offset >>= 1) {
      const float other = __shfl_down_sync(0xffffffffu, v67, offset);
      v67 = __fadd_rn(v67, other);
    }
  }
  if (lane != 0u) return;
  float v74 = v67;
  float v76 = __fmul_rn(v74, __uint_as_float(0xba800000u));
  if (lane == 0u) output[i64] = v76;
}
