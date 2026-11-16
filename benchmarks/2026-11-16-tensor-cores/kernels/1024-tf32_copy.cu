__device__ __forceinline__ unsigned tf32_(float x) {
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}
// The pair's first element goes to the low half, as an mma fragment wants it.
__device__ __forceinline__ unsigned half2_(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float lhs_(const float *s, int m, int k) { return s[m * 16 + k]; }
__device__ __forceinline__ float rhs_(const float *s, int k, int n) { return s[1024 + k * 64 + n]; }
extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, float *output) {
  extern __shared__ float shared[];
  const unsigned long long tid = blockIdx.x, lid = threadIdx.x;
  int i4 = (int)(tid / 16ull);
  int i5 = (int)(tid % 16ull);
  int i6 = (int)(lid / 16ull);
  int i7 = (int)(lid % 16ull);
  int v9 = i4 * 65536;
  int v11 = i5 * 64;
  int v12 = v9 + v11;
  int v14 = i6 * 1024;
  int v15 = v12 + v14;
  int v16 = v15 + i7;
  int v17 = v16 + 16;
  int v19 = v16 + 32;
  int v21 = v16 + 48;
  int v23 = v16 + 16384;
  int v25 = v16 + 16400;
  int v27 = v16 + 16416;
  int v29 = v16 + 16432;
  int v31 = v16 + 32768;
  int v33 = v16 + 32784;
  int v35 = v16 + 32800;
  int v37 = v16 + 32816;
  int v39 = v16 + 49152;
  int v41 = v16 + 49168;
  int v43 = v16 + 49184;
  int v45 = v16 + 49200;
  int v46 = v9 + v14;
  int v47 = v11 + i7;
  int v48 = v47 + 16;
  int v49 = v47 + 32;
  int v50 = v47 + 48;
  int v51 = v46 + 16384;
  int v52 = v46 + 32768;
  int v53 = v46 + 49152;
  const int w_ = (int)(lid / 32ull), lane_ = (int)(lid % 32ull);
  const int wm_ = w_ / 2, wn_ = w_ % 2, g_ = lane_ / 4, t_ = lane_ % 4;
  float acc_[4][4] = {};
  for (int i88 = 0; i88 < 64; i88++) {
    int v89 = i6 * 16;
    int v90 = v89 + i7;
    int v91 = v46 + i7;
    int v92 = i88 * 16;
    int v93 = v91 + v92;
    float v94 = buf0[v93];
    (shared + 0)[v90] = __uint_as_float(tf32_(v94));
    int v97 = v90 + 256;
    int v98 = v93 + 16384;
    float v99 = buf0[v98];
    (shared + 0)[v97] = __uint_as_float(tf32_(v99));
    int v102 = v90 + 512;
    int v103 = v93 + 32768;
    float v104 = buf0[v103];
    (shared + 0)[v102] = __uint_as_float(tf32_(v104));
    int v107 = v90 + 768;
    int v108 = v93 + 49152;
    float v109 = buf0[v108];
    (shared + 0)[v107] = __uint_as_float(tf32_(v109));
    int v112 = i6 % 4;
    int v113 = v112 * 16;
    int v114 = v11 + v113;
    int v115 = i6 / 4;
    int v116 = v115 * 1024;
    int v117 = v114 + v116;
    int v118 = v117 + i7;
    int v119 = i88 * 16384;
    int v120 = v118 + v119;
    float v121 = buf1[v120];
    (shared + 1024)[v90] = __uint_as_float(tf32_(v121));
    int v124 = v120 + 4096;
    float v125 = buf1[v124];
    (shared + 1024)[v97] = __uint_as_float(tf32_(v125));
    int v128 = v120 + 8192;
    float v129 = buf1[v128];
    (shared + 1024)[v102] = __uint_as_float(tf32_(v129));
    int v132 = v120 + 12288;
    float v133 = buf1[v132];
    (shared + 1024)[v107] = __uint_as_float(tf32_(v133));
    __syncthreads();

    #pragma unroll
    for (int s_ = 0; s_ < 16; s_ += 8) {
      const int m_ = 16 * wm_ + g_, k_ = s_ + t_;
      const unsigned a0 = __float_as_uint(lhs_(shared, m_, k_)), a1 = __float_as_uint(lhs_(shared, m_ + 8, k_));
      const unsigned a2 = __float_as_uint(lhs_(shared, m_, k_ + 4)), a3 = __float_as_uint(lhs_(shared, m_ + 8, k_ + 4));
      #pragma unroll
      for (int j_ = 0; j_ < 4; ++j_) {
        const int n_ = 32 * wn_ + 8 * j_ + g_;
        const unsigned b0 = __float_as_uint(rhs_(shared, k_, n_)), b1 = __float_as_uint(rhs_(shared, k_ + 4, n_));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc_[j_][0]), "+f"(acc_[j_][1]), "+f"(acc_[j_][2]), "+f"(acc_[j_][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }
  {
    const int origin_ = v16 - i6 * 1024 - i7;
    #pragma unroll
    for (int j_ = 0; j_ < 4; ++j_) {
      const int at_ = origin_ + (16 * wm_ + g_) * 1024 + 32 * wn_ + 8 * j_ + 2 * t_;
      output[at_] = acc_[j_][0];
      output[at_ + 1] = acc_[j_][1];
      output[at_ + 8 * 1024] = acc_[j_][2];
      output[at_ + 8 * 1024 + 1] = acc_[j_][3];
    }
  }
}
