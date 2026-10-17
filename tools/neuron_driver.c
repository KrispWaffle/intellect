/* Example caller for the CLI's neuron kernel (out = x * w + b):
 *
 *   build/intellect --name forward_pass --bindings --output build/neuron.c
 *   gcc -std=c11 tools/neuron_driver.c build/neuron.c -o build/neuron
 *
 * Argument order follows the arg0..arg3 lines printed by --bindings; the
 * caller allocates every buffer, including the output.
 */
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
