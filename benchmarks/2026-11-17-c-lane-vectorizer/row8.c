/* The smallest C that shows #108: 8 lanes along one output row, each
 * summing in order over K = 32 the shared value x times its own column.
 *
 *   gcc -O2 -fno-fast-math -ffp-contract=off -DN=8 -S row8.c -fopt-info-vec
 *
 * With N = 8 the lanes are the whole row, so one iteration's loads of b
 * continue the last one's. GCC 13 and 14 report "loop vectorized" and emit 64
 * shuffles; -fdump-tree-vect-details shows "Build SLP failed: not grouped load"
 * on x. With N = 16 the loads leave a gap, the loop vectorizer gives up, and
 * the basic-block vectorizer keeps two vector accumulators with one broadcast
 * of x per iteration. */
void row8(const float *restrict a, const float *restrict b, float *restrict out, int m) {
  for (int i = 0; i < m; i++) {
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
    for (int k = 0; k < 32; k++) {
      float x = a[i * 32 + k];
      const float *r = b + k * N;
      c0 = c0 + x * r[0]; c1 = c1 + x * r[1]; c2 = c2 + x * r[2]; c3 = c3 + x * r[3];
      c4 = c4 + x * r[4]; c5 = c5 + x * r[5]; c6 = c6 + x * r[6]; c7 = c7 + x * r[7];
    }
    float *o = out + i * N;
    o[0] = c0; o[1] = c1; o[2] = c2; o[3] = c3; o[4] = c4; o[5] = c5; o[6] = c6; o[7] = c7;
  }
}
