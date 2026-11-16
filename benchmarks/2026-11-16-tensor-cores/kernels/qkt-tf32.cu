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
__device__ __forceinline__ float rhs_(const float *s, int k, int n) {
  return s[1024 + n / 16 * 256 + k * 16 + (n % 16 + k) % 16];
}
extern "C" __global__ void kernel_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, float *output) {
  extern __shared__ float shared[];
  const unsigned long long tid = blockIdx.x, lid = threadIdx.x;
  int i4 = (int)(tid / 64ull);
  int i6 = (int)((tid / 8ull) % 8ull);
  int i7 = (int)(tid % 8ull);
  int i9 = (int)(lid / 16ull);
  int i10 = (int)(lid % 16ull);
  int v12 = i4 * 262144;
  int v14 = i6 * 32768;
  int v15 = v12 + v14;
  int v17 = i7 * 64;
  int v18 = v15 + v17;
  int v20 = i9 * 512;
  int v21 = v18 + v20;
  int v22 = v21 + i10;
  int v23 = v22 + 16;
  int v25 = v22 + 32;
  int v27 = v22 + 48;
  int v29 = v22 + 8192;
  int v31 = v22 + 8208;
  int v33 = v22 + 8224;
  int v35 = v22 + 8240;
  int v37 = v22 + 16384;
  int v39 = v22 + 16400;
  int v41 = v22 + 16416;
  int v43 = v22 + 16432;
  int v45 = v22 + 24576;
  int v47 = v22 + 24592;
  int v49 = v22 + 24608;
  int v51 = v22 + 24624;
  int v52 = i4 * 32768;
  int v54 = i6 * 4096;
  int v55 = v52 + v54;
  int v56 = i9 * 64;
  int v57 = v55 + v56;
  int v58 = i7 * 4096;
  int v59 = v52 + v58;
  int v60 = i10 * 64;
  int v61 = v59 + v60;
  int v63 = v61 + 1024;
  int v65 = v61 + 2048;
  int v67 = v61 + 3072;
  int v68 = v57 + 1024;
  int v69 = v57 + 2048;
  int v70 = v57 + 3072;
  const int w_ = (int)(lid / 32ull), lane_ = (int)(lid % 32ull);
  const int wm_ = w_ / 2, wn_ = w_ % 2, g_ = lane_ / 4, t_ = lane_ % 4;
  float acc_[4][4] = {};
  for (int i106 = 0; i106 < 4; i106++) {
    int v107 = i9 * 16;
    int v108 = v107 + i10;
    int v109 = v57 + i10;
    int v110 = i106 * 16;
    int v111 = v109 + v110;
    float v112 = buf0[v111];
    (shared + 0)[v108] = v112;
    int v115 = v108 + 256;
    int v116 = v111 + 1024;
    float v117 = buf0[v116];
    (shared + 0)[v115] = v117;
    int v119 = v108 + 512;
    int v120 = v111 + 2048;
    float v121 = buf0[v120];
    (shared + 0)[v119] = v121;
    int v124 = v108 + 768;
    int v125 = v111 + 3072;
    float v126 = buf0[v125];
    (shared + 0)[v124] = v126;
    int v128 = i9 + i10;
    int v129 = v128 % 16;
    int v130 = i10 * 16;
    int v131 = v130 + v129;
    int v132 = v59 + v56;
    int v133 = v132 + i10;
    int v134 = v133 + v110;
    float v135 = buf1[v134];
    (shared + 1024)[v131] = v135;
    int v137 = v131 + 256;
    int v138 = v134 + 1024;
    float v139 = buf1[v138];
    (shared + 1024)[v137] = v139;
    int v141 = v131 + 512;
    int v142 = v134 + 2048;
    float v143 = buf1[v142];
    (shared + 1024)[v141] = v143;
    int v145 = v131 + 768;
    int v146 = v134 + 3072;
    float v147 = buf1[v146];
    (shared + 1024)[v145] = v147;
    __syncthreads();

    #pragma unroll
    for (int s_ = 0; s_ < 16; s_ += 8) {
      const int m_ = 16 * wm_ + g_, k_ = s_ + t_;
      const unsigned a0 = tf32_(lhs_(shared, m_, k_)), a1 = tf32_(lhs_(shared, m_ + 8, k_));
      const unsigned a2 = tf32_(lhs_(shared, m_, k_ + 4)), a3 = tf32_(lhs_(shared, m_ + 8, k_ + 4));
      #pragma unroll
      for (int j_ = 0; j_ < 4; ++j_) {
        const int n_ = 32 * wn_ + 8 * j_ + g_;
        const unsigned b0 = tf32_(rhs_(shared, k_, n_)), b1 = tf32_(rhs_(shared, k_ + 4, n_));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc_[j_][0]), "+f"(acc_[j_][1]), "+f"(acc_[j_][2]), "+f"(acc_[j_][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }
    __syncthreads();
  }
  {
    const int origin_ = v22 - i9 * 512 - i10;
    #pragma unroll
    for (int j_ = 0; j_ < 4; ++j_) {
      const int at_ = origin_ + (16 * wm_ + g_) * 512 + 32 * wn_ + 8 * j_ + 2 * t_;
      output[at_] = acc_[j_][0];
      output[at_ + 1] = acc_[j_][1];
      output[at_ + 8 * 512] = acc_[j_][2];
      output[at_ + 8 * 512 + 1] = acc_[j_][3];
    }
  }
}
