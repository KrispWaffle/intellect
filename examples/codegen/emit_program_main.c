#include "normalize.h"
#include <stdio.h>

int main(void) {
  static float weights[NORMALIZE_WEIGHTS_BYTES / sizeof(float)];
  const float x[NORMALIZE_X_ELEMENTS] = {0.0f, 1.25f, 2.5f, 3.75f, 5.0f};
  float y[NORMALIZE_Y_ELEMENTS];
  FILE *file = fopen("normalize.bin", "rb");
  int i;
  if (!file || fread(weights, 1, sizeof weights, file) != sizeof weights) {
    fprintf(stderr, "cannot read normalize.bin\n");
    return 1;
  }
  fclose(file);
  normalize(x, y, weights);
  for (i = 0; i < NORMALIZE_Y_ELEMENTS; i++)
    printf("%g%c", y[i], i + 1 < NORMALIZE_Y_ELEMENTS ? ' ' : '\n');
  return 0;
}
