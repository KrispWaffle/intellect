// intellect_e4m3 as the C renderer wrote it before #196. expert_rows.c keeps its own definition only when
// this one is not included first.
#define intellect_e4m3 intellect_e4m3
static inline float intellect_e4m3(unsigned int c) {
  union { unsigned int u; float f; } o;
  const unsigned int n = c & 0x7fu;
  if (c & 0x78u)
    o.u = n == 0x7fu ? 0x7ff00000u : (n << 20) + 0x3c000000u;
  else
    o.f = (float)n * 0x1p-9f;
  o.u |= (c & 0x80u) << 24;
  return o.f;
}
