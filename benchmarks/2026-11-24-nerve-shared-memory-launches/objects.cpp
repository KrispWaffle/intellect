// An LD_PRELOAD library that logs every object a process allocates through
// NVIDIA's kernel module and every control call it makes, with their
// parameter bytes, to $OBJECTS_OUT: the setup that never appears in a
// channel's commands. Run a libcuda program and a Nerve program under it and
// compare the logs by class and command.
#include "backends/nerve/abi.hpp"
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <sys/ioctl.h>
#include <unistd.h>

using namespace nvidia_abi;

namespace {
std::mutex mutex;
int (*real_ioctl)(int, unsigned long, ...);

const char *device_of(int fd) {
  static char link[256];
  char path[64];
  std::snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
  const ssize_t n = readlink(path, link, sizeof link - 1);
  if (n < 0) return "";
  link[n] = 0;
  return link;
}

void bytes(FILE *out, const void *at, std::uint32_t count) {
  const auto *b = static_cast<const std::uint8_t *>(at);
  for (std::uint32_t i = 0; i < count && i < 512; i += 4) {
    std::uint32_t word = 0;
    std::memcpy(&word, b + i, std::min<std::uint32_t>(4, count - i));
    std::fprintf(out, " %08x", word);
  }
}

void note(int fd, unsigned long request, void *argument, int result) {
  const char *device = device_of(fd);
  const bool uvm = std::strstr(device, "nvidia-uvm") != nullptr;
  if (!uvm && !std::strstr(device, "nvidia")) return;
  const char *path = std::getenv("OBJECTS_OUT");
  FILE *out = path ? std::fopen(path, "a") : stderr;
  if (!out) return;
  const unsigned nr = _IOC_NR(request);
  if (uvm) {
    std::fprintf(out, "uvm %lu result %d:", request, result);
    bytes(out, argument, 96);
  } else if (nr == NV_ESC_RM_ALLOC) {
    auto *p = static_cast<NVOS21_PARAMETERS *>(argument);
    std::fprintf(out, "alloc class 0x%x parent 0x%x new 0x%x status 0x%x size %u:", p->hClass, p->hObjectParent, p->hObjectNew,
                 p->status, p->paramsSize);
    if (p->pAllocParms) bytes(out, reinterpret_cast<const void *>(p->pAllocParms), p->paramsSize ? p->paramsSize : 160);
  } else if (nr == NV_ESC_RM_CONTROL) {
    auto *p = static_cast<NVOS54_PARAMETERS *>(argument);
    std::fprintf(out, "control 0x%x object 0x%x status 0x%x size %u:", p->cmd, p->hObject, p->status, p->paramsSize);
    if (p->params) bytes(out, reinterpret_cast<const void *>(p->params), p->paramsSize);
  } else if (nr == NV_ESC_RM_ALLOC_MEMORY) {
    auto *p = static_cast<nv_ioctl_nvos02_parameters_with_fd *>(argument);
    std::fprintf(out, "alloc_memory class 0x%x flags 0x%x limit 0x%llx status 0x%x", p->params.hClass, p->params.flags,
                 static_cast<unsigned long long>(p->params.limit), p->params.status);
  } else if (nr == NV_ESC_RM_MAP_MEMORY) {
    auto *p = static_cast<nv_ioctl_nvos33_parameters_with_fd *>(argument);
    std::fprintf(out, "map_memory memory 0x%x length 0x%llx flags 0x%x status 0x%x", p->params.hMemory,
                 static_cast<unsigned long long>(p->params.length), p->params.flags, p->params.status);
  } else {
    std::fprintf(out, "escape 0x%x", nr);
  }
  std::fprintf(out, "\n");
  if (out != stderr) std::fclose(out);
}
}

extern "C" int ioctl(int fd, unsigned long request, ...) {
  va_list list;
  va_start(list, request);
  void *argument = va_arg(list, void *);
  va_end(list);
  if (!real_ioctl) real_ioctl = reinterpret_cast<int (*)(int, unsigned long, ...)>(dlsym(RTLD_NEXT, "ioctl"));
  const int result = real_ioctl(fd, request, argument);
  std::lock_guard lock(mutex);
  note(fd, request, argument, result);
  return result;
}
