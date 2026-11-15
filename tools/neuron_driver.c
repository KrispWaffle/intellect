#include <stdio.h>

void forward_pass(float *x, float *w, float *b, float *out);

int main(void) {
  float x[3] = {1.5f, 2.0f, 3.5f};
  float w[3] = {0.5f, 0.1f, -0.5f};
  float b[3] = {0.1f, 0.1f, 0.1f};
  float out[3] = {0};

  forward_pass(x, w, b, out);
  printf("%g %g %g\n", out[0], out[1], out[2]);
  return 0;
}
