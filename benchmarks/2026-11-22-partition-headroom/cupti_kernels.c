// Records every kernel's GPU start and end through CUPTI's activity API. The
// CUDA driver loads it into any process given CUDA_INJECTION64_PATH, and it
// writes name,start_ns,end_ns rows to $CUPTI_KERNELS_OUT at exit.
//   cc -shared -fPIC -I/usr/local/cuda-12.8/include -I/usr/local/cuda-12.8/extras/CUPTI/include cupti_kernels.c \
//       -L/usr/local/cuda-12.8/extras/CUPTI/lib64 -lcupti \
//       -Wl,-rpath,/usr/local/cuda-12.8/extras/CUPTI/lib64 -o libcupti_kernels.so
#include <cupti.h>
#include <stdio.h>
#include <stdlib.h>

static FILE *out;

static void CUPTIAPI requested(uint8_t **buffer, size_t *size, size_t *max_records) {
  *size = 8 << 20;
  *buffer = aligned_alloc(8, *size);
  *max_records = 0;
}

static void CUPTIAPI completed(CUcontext context, uint32_t stream, uint8_t *buffer, size_t size,
                               size_t valid) {
  (void)context;
  (void)stream;
  (void)size;
  CUpti_Activity *record = NULL;
  while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS)
    if (record->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
      const CUpti_ActivityKernel9 *k = (const CUpti_ActivityKernel9 *)record;
      fprintf(out, "%s,%llu,%llu\n", k->name, (unsigned long long)k->start,
              (unsigned long long)k->end);
    }
  free(buffer);
}

static void finish(void) {
  cuptiActivityFlushAll(1);
  fclose(out);
}

int InitializeInjection(void) {
  const char *path = getenv("CUPTI_KERNELS_OUT");
  out = fopen(path ? path : "kernels.csv", "w");
  if (!out)
    return 0;
  fprintf(out, "name,start_ns,end_ns\n");
  cuptiActivityRegisterCallbacks(requested, completed);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  atexit(finish);
  return 1;
}
