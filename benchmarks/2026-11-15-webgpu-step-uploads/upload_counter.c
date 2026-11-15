// Counts the uploads intellect's WebGPU backend makes. Build it against the
// real Dawn and point INTELLECT_DAWN at it: intellect looks up every other
// wgpu* symbol in the dependency, and this file's wgpuQueueWriteBuffer first.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*WriteBuffer)(void *, void *, uint64_t, const void *, size_t);

static unsigned long long calls, bytes;

void wgpuQueueWriteBuffer(void *queue, void *buffer, uint64_t offset, const void *data, size_t size) {
  static WriteBuffer real;
  if (!real) real = (WriteBuffer)dlsym(RTLD_NEXT, "wgpuQueueWriteBuffer");
  ++calls;
  bytes += size;
  real(queue, buffer, offset, data, size);
}

void upload_counts(unsigned long long *call_count, unsigned long long *byte_count) {
  *call_count = calls;
  *byte_count = bytes;
}
