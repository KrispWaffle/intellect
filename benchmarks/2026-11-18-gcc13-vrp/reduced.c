void f(float x, float y, float *o, int n) {
  for (int i = 0; i < n; i++) {
    float r = (x > 0.0f || x != x) ? x : 0.0f;
    float m = (r > x) ? r : x;
    o[i] = m - y;
  }
}
