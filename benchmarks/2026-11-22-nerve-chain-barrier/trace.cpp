// An LD_PRELOAD library that records what libcuda submits to the GPU. It
// watches the ioctls that map memory for the host and the GPU and that create
// channels, so it can turn a GPU address back into the host memory libcuda
// wrote. A program calls trace_mark() before the work to look at and
// trace_dump(label) after it; trace_dump writes every GPFIFO segment each
// compute channel was given since the mark, and every launch descriptor a
// segment or an earlier descriptor points at, to $TRACE_OUT. decode.py names
// the methods and descriptor fields.
#include "backends/nerve/abi.hpp"
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <set>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using namespace nvidia_abi;

namespace {
struct HostRange {
  NvHandle memory;
  std::uint64_t offset, bytes;
  std::uint8_t *host;
};
struct GpuRange {
  NvHandle memory;
  std::uint64_t base, bytes, offset;
};
struct Ring {
  NvHandle channel, userd;
  std::uint64_t base, userd_offset;
  std::uint32_t entries, put = 0;
  bool compute = false;
};
struct Pending {
  int fd;
  NvHandle memory;
  std::uint64_t offset, bytes;
};

std::mutex mutex;
std::vector<HostRange> hosts;
std::vector<GpuRange> gpus;
std::vector<Ring> rings;
std::vector<Pending> pending;

constexpr unsigned long UVM_MAP_EXTERNAL_ALLOCATION_NR = 33;
constexpr std::uint32_t compute_classes[] = {AMPERE_COMPUTE_B, BLACKWELL_COMPUTE_B};
constexpr std::uint32_t channel_classes[] = {AMPERE_CHANNEL_GPFIFO_A, BLACKWELL_CHANNEL_GPFIFO_A};

template <class T, size_t N> bool among(T value, const T (&list)[N]) {
  for (T v : list)
    if (v == value) return true;
  return false;
}

void *host_of(NvHandle memory, std::uint64_t offset, std::uint64_t bytes) {
  for (const HostRange &h : hosts)
    if (h.memory == memory && offset >= h.offset && offset + bytes <= h.offset + h.bytes) return h.host + (offset - h.offset);
  return nullptr;
}
void *translate(std::uint64_t address, std::uint64_t bytes) {
  for (const GpuRange &g : gpus)
    if (address >= g.base && address + bytes <= g.base + g.bytes)
      return host_of(g.memory, g.offset + (address - g.base), bytes);
  return nullptr;
}

int (*real_ioctl)(int, unsigned long, ...);
void *(*real_mmap)(void *, size_t, int, int, int, off_t);

bool is_nvidia(int fd, const char *which) {
  char path[64], link[256] = {};
  std::snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
  if (readlink(path, link, sizeof link - 1) < 0) return false;
  return std::strstr(link, which) != nullptr;
}

void note(int fd, unsigned long request, void *argument) {
  if (is_nvidia(fd, "nvidia-uvm")) {
    if (_IOC_NR(request) == UVM_MAP_EXTERNAL_ALLOCATION_NR && request == UVM_MAP_EXTERNAL_ALLOCATION_NR) {
      auto *p = static_cast<UVM_MAP_EXTERNAL_ALLOCATION_PARAMS *>(argument);
      if (!p->rmStatus) gpus.push_back({p->hMemory, p->base, p->length, p->offset});
    }
    return;
  }
  if (!is_nvidia(fd, "nvidia")) return;
  const unsigned nr = _IOC_NR(request);
  if (nr == NV_ESC_RM_MAP_MEMORY) {
    auto *p = static_cast<nv_ioctl_nvos33_parameters_with_fd *>(argument);
    if (!p->params.status) pending.push_back({p->fd, p->params.hMemory, p->params.offset, p->params.length});
  } else if (nr == NV_ESC_RM_ALLOC_MEMORY) {
    auto *p = static_cast<nv_ioctl_nvos02_parameters_with_fd *>(argument);
    if (!p->params.status && p->params.pMemory)
      hosts.push_back({p->params.hObjectNew, 0, p->params.limit + 1, static_cast<std::uint8_t *>(p->params.pMemory)});
  } else if (nr == NV_ESC_RM_ALLOC) {
    auto *p = static_cast<NVOS21_PARAMETERS *>(argument);
    if (p->status) return;
    if (among(p->hClass, channel_classes)) {
      auto *c = static_cast<NV_CHANNEL_ALLOC_PARAMS *>(p->pAllocParms);
      rings.push_back({p->hObjectNew, c->hUserdMemory[0], c->gpFifoOffset, c->userdOffset[0], c->gpFifoEntries});
    } else if (among(p->hClass, compute_classes)) {
      for (Ring &r : rings)
        if (r.channel == p->hObjectParent) r.compute = true;
    }
  }
}

volatile std::uint32_t *gp_put(const Ring &r) {
  return static_cast<volatile std::uint32_t *>(host_of(r.userd, r.userd_offset + USERD_GPPUT, 4));
}

std::uint64_t bits(const std::uint32_t *q, qmd::Field f) {
  std::uint64_t value = 0;
  for (unsigned bit = f.high + 1; bit-- > f.low;) value = value << 1 | ((q[bit / 32] >> (bit % 32)) & 1);
  return value << f.shift;
}

void dump_descriptor(FILE *out, std::uint64_t address, std::set<std::uint64_t> &seen) {
  while (address && seen.insert(address).second) {
    auto *q = static_cast<const std::uint32_t *>(translate(address, qmd::version3.words * 4));
    const qmd::Format &format = q && bits(q, qmd::v5::QMD_MAJOR_VERSION) == 5 ? qmd::version5 : qmd::version3;
    if (q && &format == &qmd::version5) q = static_cast<const std::uint32_t *>(translate(address, format.words * 4));
    std::fprintf(out, "descriptor 0x%llx", static_cast<unsigned long long>(address));
    if (!q) {
      std::fprintf(out, " unmapped\n");
      return;
    }
    for (unsigned i = 0; i < format.words; ++i) std::fprintf(out, " %08x", q[i]);
    std::fprintf(out, "\n");
    address = bits(q, format.dependent_qmd0_enable) ? bits(q, format.dependent_qmd0_pointer) : 0;
  }
}
}

extern "C" {
int ioctl(int fd, unsigned long request, ...) {
  va_list list;
  va_start(list, request);
  void *argument = va_arg(list, void *);
  va_end(list);
  if (!real_ioctl) real_ioctl = reinterpret_cast<int (*)(int, unsigned long, ...)>(dlsym(RTLD_NEXT, "ioctl"));
  const int result = real_ioctl(fd, request, argument);
  if (result == 0) {
    std::lock_guard lock(mutex);
    note(fd, request, argument);
  }
  return result;
}

void *mmap(void *at, size_t bytes, int protection, int flags, int fd, off_t offset) {
  if (!real_mmap) real_mmap = reinterpret_cast<void *(*)(void *, size_t, int, int, int, off_t)>(dlsym(RTLD_NEXT, "mmap"));
  void *mapped = real_mmap(at, bytes, protection, flags, fd, offset);
  if (mapped == MAP_FAILED || fd < 0) return mapped;
  std::lock_guard lock(mutex);
  for (size_t i = 0; i < pending.size(); ++i)
    if (pending[i].fd == fd) {
      hosts.push_back({pending[i].memory, pending[i].offset, pending[i].bytes, static_cast<std::uint8_t *>(mapped)});
      pending.erase(pending.begin() + long(i));
      break;
    }
  return mapped;
}
void *mmap64(void *at, size_t bytes, int protection, int flags, int fd, off_t offset) {
  return mmap(at, bytes, protection, flags, fd, offset);
}

void trace_mark() {
  std::lock_guard lock(mutex);
  for (Ring &r : rings)
    if (auto *put = gp_put(r)) r.put = *put;
}

void trace_dump(const char *label) {
  std::lock_guard lock(mutex);
  const char *path = std::getenv("TRACE_OUT");
  FILE *out = path ? std::fopen(path, "a") : stderr;
  if (!out) std::abort();
  std::fprintf(out, "scenario %s\n", label);
  std::set<std::uint64_t> seen;
  for (Ring &r : rings) {
    volatile std::uint32_t *put = gp_put(r);
    auto *ring = static_cast<const std::uint64_t *>(translate(r.base, std::uint64_t(r.entries) * 8));
    if (!put || !ring) {
      std::fprintf(out, "channel 0x%x unmapped\n", r.channel);
      continue;
    }
    for (std::uint32_t i = r.put; i != *put; i = (i + 1) % r.entries) {
      const std::uint64_t entry = ring[i], address = entry & 0xfffffffffcull;
      const std::uint32_t words = static_cast<std::uint32_t>((entry >> 42) & 0x1fffff);
      auto *w = static_cast<const std::uint32_t *>(translate(address, std::uint64_t(words) * 4));
      std::fprintf(out, "segment channel 0x%x%s entry %u address 0x%llx words %u", r.channel, r.compute ? " compute" : "", i,
                   static_cast<unsigned long long>(address), words);
      if (!w) {
        std::fprintf(out, " unmapped\n");
        continue;
      }
      for (std::uint32_t k = 0; k < words; ++k) std::fprintf(out, " %08x", w[k]);
      std::fprintf(out, "\n");
      constexpr std::uint32_t inline_data = 0x320;
      for (std::uint32_t k = 0; k < words;) {
        const std::uint32_t header = w[k], op = header >> 29, count = (header >> 16) & 0x1fff;
        const std::uint32_t method = (header & 0xfff) << 2;
        if (op == 4) {
          ++k;
          continue;
        }
        std::uint32_t inline_qmd[qmd::version5.words] = {};
        bool inlined = false;
        for (std::uint32_t j = 0; j < count && k + 1 + j < words; ++j) {
          const std::uint32_t m = op == 3 ? method : op == 5 && j ? method + 4 : method + 4 * j, value = w[k + 1 + j];
          if (m == NVC6C0_SEND_PCAS_A) dump_descriptor(out, std::uint64_t(value) << 8, seen);
          if (m >= inline_data && m < inline_data + 4 * qmd::version5.words) {
            inline_qmd[(m - inline_data) / 4] = value;
            inlined = true;
          }
        }
        if (inlined) {
          const qmd::Format &format = bits(inline_qmd, qmd::v5::QMD_MAJOR_VERSION) == 5 ? qmd::version5 : qmd::version3;
          if (bits(inline_qmd, format.dependent_qmd0_enable))
            dump_descriptor(out, bits(inline_qmd, format.dependent_qmd0_pointer), seen);
        }
        k += 1 + count;
      }
    }
    r.put = *put;
  }
  if (out != stderr) std::fclose(out);
}
}

