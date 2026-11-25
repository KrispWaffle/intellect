// Times expert_rows.c over random codes: the best of 7 calls on the core it is pinned to, and a hash of the
// 18,432 outputs, which every variant must share.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
void expert_rows_stage_0(const unsigned char *restrict buf0, float *restrict buf1, const unsigned char *restrict buf2, float *restrict buf3, float *restrict output, int begin, int end);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main(void) {
  size_t codes = (size_t)128 * 2304 * 2304 / 2, scales = (size_t)128 * 2304 * 144;
  unsigned char *b0 = malloc(codes), *b2 = malloc(scales);
  unsigned s = 12345;
  for (size_t i = 0; i < codes; i++) { s = s * 1664525u + 1013904223u; b0[i] = s >> 24; }
  for (size_t i = 0; i < scales; i++) { s = s * 1664525u + 1013904223u; b2[i] = (s >> 24) & 0x7e; }
  float ids[8] = {3, 17, 40, 41, 77, 90, 101, 127}, x[2304], *out = malloc(18432 * sizeof(float));
  for (int i = 0; i < 2304; i++) { s = s * 1664525u + 1013904223u; x[i] = (float)(int)(s >> 20) / 4096.0f - 0.5f; }
  double best = 1e9;
  for (int r = 0; r < 7; r++) {
    double t = now();
    expert_rows_stage_0(b0, ids, b2, x, out, 0, 18432);
    t = now() - t; if (t < best) best = t;
  }
  unsigned h = 0; for (int i = 0; i < 18432; i++) { unsigned u; memcpy(&u, &out[i], 4); h = h * 31 + u; }
  printf("%.2f ms, %.2f G values/s, hash %08x\n", best * 1e3, 42467328.0 / best / 1e9, h);
  return 0;
}
