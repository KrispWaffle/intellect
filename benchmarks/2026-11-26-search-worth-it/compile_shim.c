// compile_shim.c: an LD_PRELOAD library that times every NVRTC compile and
// every CUDA module load of a process and prints, at exit, one line each:
//   compile-shim nvrtc|load count=N total_s=T max_ms=M p50_ms=P p99_ms=Q
// cuModuleLoadDataEx is where the driver compiles PTX to the GPU's code, or
// finds it in its cache (CUDA_CACHE_PATH).
//   cc -O2 -shared -fPIC compile_shim.c -o compile_shim.so -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { capacity = 1 << 20 };
static double nvrtc[capacity], loads[capacity];
static size_t nvrtc_count, load_count;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static void record(double *times, size_t *count, double seconds) {
  size_t at = __atomic_fetch_add(count, 1, __ATOMIC_RELAXED);
  if (at < capacity) times[at] = seconds;
}

int nvrtcCompileProgram(void *program, int count, const char *const *options) {
  static int (*real)(void *, int, const char *const *);
  if (!real) real = (int (*)(void *, int, const char *const *))dlsym(RTLD_NEXT, "nvrtcCompileProgram");
  double start = now();
  int result = real(program, count, options);
  record(nvrtc, &nvrtc_count, now() - start);
  return result;
}

int cuModuleLoadDataEx(void *module, const void *image, unsigned count, void *options, void **values) {
  static int (*real)(void *, const void *, unsigned, void *, void **);
  if (!real) real = (int (*)(void *, const void *, unsigned, void *, void **))dlsym(RTLD_NEXT, "cuModuleLoadDataEx");
  double start = now();
  int result = real(module, image, count, options, values);
  record(loads, &load_count, now() - start);
  return result;
}

static int ascending(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static void report(const char *name, double *times, size_t count) {
  if (count > capacity) count = capacity;
  double total = 0;
  for (size_t i = 0; i < count; i++) total += times[i];
  qsort(times, count, sizeof *times, ascending);
  fprintf(stderr, "compile-shim %s count=%zu total_s=%.3f max_ms=%.1f p50_ms=%.1f p99_ms=%.1f\n", name, count, total,
          count ? 1e3 * times[count - 1] : 0, count ? 1e3 * times[count / 2] : 0,
          count ? 1e3 * times[count * 99 / 100] : 0);
}

__attribute__((destructor)) static void finish(void) {
  report("nvrtc", nvrtc, nvrtc_count);
  report("load", loads, load_count);
}
