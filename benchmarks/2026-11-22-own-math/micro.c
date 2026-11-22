//   cc -O2 -fno-fast-math -ffp-contract=off -fno-math-errno [-march=native] micro.c -lm
#include "intellect_math.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N (1 << 20)
#define ROUNDS 21

static float a[N], b[N], out[N];

#define LOOP1(name, f)                                                              \
  __attribute__((noinline)) static void name(float *restrict o, const float *restrict x) { \
    for (int i = 0; i < N; i++)                                                     \
      o[i] = f(x[i]);                                                               \
  }
LOOP1(own_exp, intellect_expf)
LOOP1(lib_exp, expf)
LOOP1(own_log, intellect_logf)
LOOP1(lib_log, logf)
LOOP1(own_tanh, intellect_tanhf)
LOOP1(lib_tanh, tanhf)
LOOP1(own_erf, intellect_erff)
LOOP1(lib_erf, erff)
LOOP1(own_sin, intellect_sinf)
LOOP1(lib_sin, sinf)
LOOP1(own_cos, intellect_cosf)
LOOP1(lib_cos, cosf)
__attribute__((noinline)) static void own_pow(float *restrict o, const float *restrict x, const float *restrict y) {
  for (int i = 0; i < N; i++)
    o[i] = intellect_powf(x[i], y[i]);
}
__attribute__((noinline)) static void lib_pow(float *restrict o, const float *restrict x, const float *restrict y) {
  for (int i = 0; i < N; i++)
    o[i] = powf(x[i], y[i]);
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static int cmp(const void *p, const void *q) {
  double x = *(const double *)p, y = *(const double *)q;
  return x < y ? -1 : x > y;
}
static void fill(float lo, float hi) {
  unsigned s = 12345;
  for (int i = 0; i < N; i++) {
    s = s * 1664525u + 1013904223u;
    a[i] = lo + (hi - lo) * (float)(s >> 8) * 0x1p-24f;
    s = s * 1664525u + 1013904223u;
    b[i] = -3.0f + 6.0f * (float)(s >> 8) * 0x1p-24f;
  }
}

typedef void (*l1)(float *restrict, const float *restrict);
static double time1(l1 f) {
  double t[ROUNDS];
  f(out, a);
  for (int r = 0; r < ROUNDS; r++) {
    double s = now();
    f(out, a);
    t[r] = now() - s;
  }
  qsort(t, ROUNDS, sizeof t[0], cmp);
  return t[ROUNDS / 2] * 1e3;
}
static double time_pow(void (*f)(float *restrict, const float *restrict, const float *restrict)) {
  double t[ROUNDS];
  f(out, a, b);
  for (int r = 0; r < ROUNDS; r++) {
    double s = now();
    f(out, a, b);
    t[r] = now() - s;
  }
  qsort(t, ROUNDS, sizeof t[0], cmp);
  return t[ROUNDS / 2] * 1e3;
}

int main(int argc, char **argv) {
  const char *tag = argc > 1 ? argv[1] : "";
  static const struct {
    const char *name;
    l1 own, lib;
    float lo, hi;
  } cases[] = {{"exp", own_exp, lib_exp, -10, 10},      {"log", own_log, lib_log, 1e-3f, 100},
               {"tanh", own_tanh, lib_tanh, -5, 5},     {"erf", own_erf, lib_erf, -3, 3},
               {"sin", own_sin, lib_sin, -10, 10},      {"cos", own_cos, lib_cos, -10, 10},
               {"sin-large", own_sin, lib_sin, -1e4f, 1e4f}};
  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
    fill(cases[c].lo, cases[c].hi);
    double o = time1(cases[c].own), l = time1(cases[c].lib);
    printf("%s %-9s libm %7.3f ms  own %7.3f ms  %5.2fx\n", tag, cases[c].name, l, o, l / o);
  }
  fill(1e-3f, 10);
  double o = time_pow(own_pow), l = time_pow(lib_pow);
  printf("%s %-9s libm %7.3f ms  own %7.3f ms  %5.2fx\n", tag, "pow", l, o, l / o);
  return 0;
}
