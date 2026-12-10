#include "backends/nerve/device_internal.hpp"
#include "frontend/tensor.hpp"
#include <limits>
#include <stdexcept>

namespace {
[[noreturn]] void fail(const std::string &message) { throw std::runtime_error("nerve: " + message); }
}

#if INTELLECT_ENABLE_NERVE
#include "backends/nerve/abi.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace nvidia_abi;
namespace qmd = nvidia_abi::qmd;
using nerve_detail::DriverParameters, nerve_detail::Generation;

namespace {
[[noreturn]] void reject(const std::string &message) { throw std::invalid_argument("nerve: " + message); }

constexpr int verified_branches[] = {575, 595};

// Compiled code also reads a memory descriptor, at word 70 for sm_86 and sm_89
// and 214 for sm_120. libcuda leaves it zero, so no layout names it.
constexpr DriverParameters ampere_parameters{
    .words = 88, .block_dim_word = 0, .grid_dim_word = 3, .windows_word = 6, .stack_top_word = 10};
constexpr DriverParameters blackwell_parameters{
    .words = 224, .block_dim_word = 216, .grid_dim_word = 220, .windows_word = 188, .stack_top_word = 223};
constexpr Generation generations[] = {
    {"Blackwell (RTX 50 series)", BLACKWELL_COMPUTE_B, BLACKWELL_CHANNEL_GPFIFO_A, BLACKWELL_DMA_COPY_B, HOPPER_USERMODE_A, 0xa04,
     "sm_120", &qmd::version5, blackwell_parameters, true},
    {"Ada (RTX 40 series)", ADA_COMPUTE_A, AMPERE_CHANNEL_GPFIFO_A, AMPERE_DMA_COPY_B, TURING_USERMODE_A, 0x809, "sm_89",
     &qmd::version3, ampere_parameters, false},
    {"Ampere (RTX 30 series)", AMPERE_COMPUTE_B, AMPERE_CHANNEL_GPFIFO_A, AMPERE_DMA_COPY_B, TURING_USERMODE_A, 0x806, "sm_86",
     &qmd::version3, ampere_parameters, true},
};

constexpr std::uint64_t page = 4096, huge_page = 2u << 20;
constexpr std::uint64_t slab_bytes = 2u << 20;
constexpr std::uint32_t ring_entries = 1024, command_slot_bytes = 128;
// Channel semaphores only reach 40 bit addresses, so everything stays below that.
constexpr std::uint64_t address_base = 0x1000000000ull, address_bytes = (1ull << 40) - address_base;
constexpr std::uint64_t channel_range_bytes = 0x4000000;
enum Signal : unsigned { compute_slot, copy_slot };

std::uint64_t round_up(std::uint64_t value, std::uint64_t to) { return (value + to - 1) / to * to; }

std::string errno_text() { return std::strerror(errno); }

int retried_ioctl(int fd, unsigned long request, void *argument) {
  int result;
  do result = ioctl(fd, request, argument);
  while (result < 0 && (errno == EINTR || errno == EAGAIN));
  return result;
}
template <class T> void escape(int fd, unsigned number, T &parameters, const char *what) {
  if (retried_ioctl(fd, _IOWR(NV_IOCTL_MAGIC, number, T), &parameters) < 0) fail(std::string(what) + ": " + errno_text());
}
[[noreturn]] void fail_status(const char *what, std::uint32_t status) {
  char text[16];
  std::snprintf(text, sizeof text, "0x%x", status);
  fail(std::string(what) + " failed with driver status " + text);
}
template <class T> void uvm_call(int fd, unsigned long command, T &parameters, const char *what) {
  if (retried_ioctl(fd, command, &parameters) < 0) fail(std::string(what) + ": " + errno_text());
  if (parameters.rmStatus) fail_status(what, parameters.rmStatus);
}

constexpr std::uint32_t high(std::uint64_t value) { return static_cast<std::uint32_t>(value >> 32); }
constexpr std::uint32_t low(std::uint64_t value) { return static_cast<std::uint32_t>(value); }

const char *error_name(std::uint32_t code) {
  switch (code) {
  case 13: return "a kernel raised a graphics engine exception";
  case 31: return "a kernel read or wrote an address nothing is mapped at";
  case 32: return "the command stream was invalid";
  case 43: return "the GPU stopped processing";
  case 69: return "a kernel hit an illegal instruction or state";
  default: return "the channel was reset";
  }
}

// Warp errors that RM's own kernel log named for the codes the SM reported, on
// the GPUs Nerve was verified on. __trap() raises an illegal instruction
// encoding, and a shared or local access out of range, such as a stack
// overflow, an out-of-range address.
const char *warp_error_name(std::uint32_t code) {
  switch (code) {
  case 0x9: return "an illegal instruction encoding";
  case 0xe: return "an out-of-range address";
  case 0xf: return "a misaligned address";
  default: return nullptr;
  }
}

std::string hex(std::uint64_t value) {
  char text[24];
  std::snprintf(text, sizeof text, "0x%llx", static_cast<unsigned long long>(value));
  return text;
}

// NV_PFAULT_ACCESS_TYPE in NVIDIA's dev_fault.h, the same on Ampere and Blackwell.
const char *access_name(std::uint32_t type) {
  switch (type) {
  case 0: return "reading";
  case 1: return "writing";
  case 2: case 4: return "atomically updating";
  case 3: return "prefetching";
  case 8: return "reading physical address";
  case 9: return "writing physical address";
  case 10: return "atomically updating physical address";
  case 11: return "prefetching physical address";
  default: return "accessing";
  }
}
}

namespace nerve_detail {
struct Commands {
  std::uint32_t words[command_slot_bytes / 4];
  std::uint32_t count = 0;
  void add(std::uint32_t subchannel, std::uint32_t method, std::initializer_list<std::uint32_t> values) {
    if (count + 1 + values.size() > std::size(words)) fail("a submission outgrew its command buffer");
    words[count++] = method_header(subchannel, method, static_cast<std::uint32_t>(values.size()));
    for (std::uint32_t value : values) words[count++] = value;
  }
  void append(const Commands &other) {
    if (count + other.count > std::size(words)) fail("a submission outgrew its command buffer");
    std::memcpy(words + count, other.words, other.count * 4);
    count += other.count;
  }
};

const Generation &generation_of(const std::string &gpu, std::span<const std::uint32_t> classes, std::uint32_t sm_version) {
  auto lists = [&](std::uint32_t c) { return std::find(classes.begin(), classes.end(), c) != classes.end(); };
  std::string verified_on;
  for (const Generation &g : generations)
    if (g.verified) verified_on += (verified_on.empty() ? "; Nerve was verified on " : " and ") + std::string(g.name);
  const Generation *g = std::find_if(std::begin(generations), std::end(generations), [&](const Generation &g) { return lists(g.compute); });
  if (g == std::end(generations)) throw Unavailable("nerve: " + gpu + " is of no GPU generation Nerve knows" + verified_on);
  if (!g->verified) throw Unavailable("nerve: " + gpu + " is " + g->name + ", which Nerve has not been verified on" + verified_on);
  if (sm_version != g->sm_version || !lists(g->channel) || !lists(g->copy) || !lists(g->doorbell)) {
    char reported[16];
    std::snprintf(reported, sizeof reported, "0x%x", sm_version);
    throw Unavailable("nerve: " + gpu + " reports a shader model (" + reported + ") or classes unlike the " + g->name +
                      " GPU Nerve was verified on");
  }
  return *g;
}

std::optional<std::uint64_t> Ranges::take(std::uint64_t bytes, std::uint64_t alignment) {
  for (auto it = free.begin(); it != free.end(); ++it) {
    const std::uint64_t start = it->first, length = it->second, aligned = round_up(start, alignment);
    if (aligned - start > length || bytes > length - (aligned - start)) continue;
    free.erase(it);
    if (aligned > start) free[start] = aligned - start;
    if (aligned + bytes < start + length) free[aligned + bytes] = start + length - (aligned + bytes);
    return aligned;
  }
  return std::nullopt;
}
void Ranges::give(std::uint64_t at, std::uint64_t bytes) {
  auto next = free.lower_bound(at);
  if (next != free.end() && next->first == at + bytes) {
    bytes += next->second;
    next = free.erase(next);
  }
  if (next != free.begin()) {
    auto previous = std::prev(next);
    if (previous->first + previous->second == at) {
      previous->second += bytes;
      return;
    }
  }
  free[at] = bytes;
}
bool Ranges::whole(std::uint64_t base, std::uint64_t bytes) const {
  return free.size() == 1 && free.begin()->first == base && free.begin()->second == bytes;
}

std::uint32_t Gpu::rm_alloc(std::uint32_t parent, std::uint32_t object_class, void *params, const char *what) {
  NVOS21_PARAMETERS p{};
  p.hRoot = root;
  p.hObjectParent = parent;
  p.hClass = object_class;
  p.pAllocParms = params;
  escape(ctl, NV_ESC_RM_ALLOC, p, what);
  if (p.status) fail_status(what, p.status);
  return p.hObjectNew;
}
void Gpu::rm_free(std::uint32_t handle) noexcept {
  NVOS00_PARAMETERS p{};
  p.hRoot = root;
  p.hObjectOld = handle;
  retried_ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS), &p);
}
template <class T> void Gpu::rm_control(std::uint32_t object, std::uint32_t command, T &params, const char *what) {
  NVOS54_PARAMETERS p{};
  p.hClient = root;
  p.hObject = object;
  p.cmd = command;
  p.params = &params;
  p.paramsSize = sizeof(T);
  escape(ctl, NV_ESC_RM_CONTROL, p, what);
  if (p.status) fail_status(what, p.status);
}

// The module ties each host mapping to the file descriptor it was requested
// on, so every mapping takes a descriptor of its own.
int Gpu::device_fd() {
  const std::string path = "/dev/nvidia" + std::to_string(minor);
  const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) fail("opening " + path + ": " + errno_text());
  nv_ioctl_register_fd_t registration{ctl};
  if (retried_ioctl(fd, _IOWR(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD, nv_ioctl_register_fd_t), &registration) < 0) {
    const std::string why = errno_text();
    ::close(fd);
    fail("registering " + path + ": " + why);
  }
  return fd;
}

void Gpu::map_host(Memory &m, std::uint32_t flags, bool system) {
  m.map_fd = system ? ::open("/dev/nvidiactl", O_RDWR | O_CLOEXEC) : device_fd();
  if (m.map_fd < 0) fail("opening /dev/nvidiactl: " + errno_text());
  nv_ioctl_nvos33_parameters_with_fd p{};
  p.fd = m.map_fd;
  p.params.hClient = root;
  p.params.hDevice = device;
  p.params.hMemory = m.handle;
  p.params.length = m.bytes;
  p.params.flags = flags;
  try {
    escape(ctl, NV_ESC_RM_MAP_MEMORY, p, "mapping GPU memory");
    if (p.params.status) fail_status("mapping GPU memory", p.params.status);
    void *at = mmap(nullptr, m.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, m.map_fd, 0);
    if (at == MAP_FAILED) fail("mapping GPU memory: " + errno_text());
    m.host = static_cast<std::uint8_t *>(at);
  } catch (...) {
    ::close(m.map_fd);
    m.map_fd = -1;
    throw;
  }
}

void Gpu::map_gpu(Memory &m) {
  const std::uint64_t alignment = m.bytes >= 4 * huge_page ? huge_page : page;
  const auto address = addresses.take(m.bytes, alignment);
  if (!address) fail("out of GPU address space");
  m.address = *address;
  try {
    UVM_CREATE_EXTERNAL_RANGE_PARAMS range{};
    range.base = m.address;
    range.length = m.bytes;
    uvm_call(uvm, UVM_CREATE_EXTERNAL_RANGE, range, "reserving a GPU address range");
    auto map = std::make_unique<UVM_MAP_EXTERNAL_ALLOCATION_PARAMS>();
    map->base = m.address;
    map->length = m.bytes;
    std::memcpy(map->perGpuAttributes[0].gpuUuid.uuid, uuid, sizeof uuid);
    map->perGpuAttributes[0].gpuMappingType = UvmGpuMappingTypeReadWriteAtomic;
    map->gpuAttributesCount = 1;
    map->rmCtrlFd = ctl;
    map->hClient = root;
    map->hMemory = m.handle;
    try {
      uvm_call(uvm, UVM_MAP_EXTERNAL_ALLOCATION, *map, "mapping memory for the GPU");
    } catch (...) {
      unmap_gpu(m.address, m.bytes);
      throw;
    }
  } catch (...) {
    addresses.give(m.address, m.bytes);
    m.address = 0;
    throw;
  }
}

void Gpu::unmap_gpu(std::uint64_t address, std::uint64_t bytes) noexcept {
  if (branch == 575) {
    UVM_FREE_PARAMS_575 p{};
    p.base = address;
    p.length = bytes;
    retried_ioctl(uvm, UVM_FREE, &p);
  } else {
    UVM_FREE_PARAMS p{};
    p.base = address;
    retried_ioctl(uvm, UVM_FREE, &p);
  }
}

Memory Gpu::allocate_video(std::uint64_t bytes, bool contiguous) {
  const bool huge = bytes >= 4 * huge_page;
  Memory m;
  m.bytes = round_up(bytes, huge ? huge_page : page);
  NV_MEMORY_ALLOCATION_PARAMS p{};
  p.owner = root;
  p.type = NVOS32_TYPE_IMAGE;
  p.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
            NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM;
  p.attr = (contiguous ? NVOS32_ATTR_PHYSICALITY_CONTIGUOUS : NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS) |
           (huge ? NVOS32_ATTR_PAGE_SIZE_HUGE : 0);
  p.attr2 = NVOS32_ATTR2_GPU_CACHEABLE_YES | (huge ? NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB : 0) | NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;
  p.format = 6;
  p.alignment = huge ? huge_page : page;
  p.limit = m.bytes - 1;
  p.size = m.bytes;
  NVOS21_PARAMETERS request{};
  request.hRoot = root;
  request.hObjectParent = device;
  request.hClass = NV1_MEMORY_USER;
  request.pAllocParms = &p;
  escape(ctl, NV_ESC_RM_ALLOC, request, "allocating GPU memory");
  if (request.status == NV_ERR_NO_MEMORY) throw std::bad_alloc();
  if (request.status) fail_status("allocating GPU memory", request.status);
  m.handle = request.hObjectNew;
  return m;
}

Memory Gpu::allocate(std::uint64_t bytes) {
  Memory m = allocate_video(bytes, false);
  try {
    map_gpu(m);
  } catch (...) {
    rm_free(m.handle);
    throw;
  }
  return m;
}

Memory Gpu::allocate_notifier() {
  Memory m;
  m.bytes = page;
  NV_MEMORY_ALLOCATION_PARAMS p{};
  p.owner = root;
  p.type = NVOS32_TYPE_NOTIFIER;
  p.flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE |
            NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT;
  p.attr = NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS | NVOS32_ATTR_LOCATION_PCI;
  p.attr2 = NVOS32_ATTR2_GPU_CACHEABLE_NO | NVOS32_ATTR2_ZBC_PREFER_NO_ZBC;
  p.format = 6;
  p.alignment = page;
  p.limit = m.bytes - 1;
  p.size = m.bytes;
  m.handle = rm_alloc(device, NV01_MEMORY_SYSTEM, &p, "allocating an error notifier");
  try {
    map_gpu(m);
    map_host(m, 0, true);
  } catch (...) {
    release(m);
    throw;
  }
  std::memset(m.host, 0, sizeof(NvNotification));
  return m;
}

Memory Gpu::allocate_pinned(std::uint64_t bytes) {
  Memory m;
  m.bytes = round_up(bytes, page);
  m.pinned = true;
  void *at = mmap(nullptr, m.bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
  if (at == MAP_FAILED) fail("allocating host memory: " + errno_text());
  m.host = static_cast<std::uint8_t *>(at);
  try {
    nv_ioctl_nvos02_parameters_with_fd p{};
    p.fd = -1;
    p.params.hRoot = root;
    p.params.hObjectParent = device;
    p.params.hObjectNew = ++next_pinned_handle;
    p.params.hClass = NV01_MEMORY_SYSTEM_OS_DESCRIPTOR;
    p.params.flags = NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS | NVOS02_FLAGS_COHERENCY_CACHED | NVOS02_FLAGS_MAPPING_NO_MAP;
    p.params.pMemory = at;
    p.params.limit = m.bytes - 1;
    escape(dev, NV_ESC_RM_ALLOC_MEMORY, p, "pinning host memory");
    if (p.params.status) fail_status("pinning host memory", p.params.status);
    m.handle = p.params.hObjectNew;
    map_gpu(m);
  } catch (...) {
    if (m.handle) rm_free(m.handle);
    munmap(at, m.bytes);
    throw;
  }
  return m;
}

void Gpu::release(Memory &m) noexcept {
  if (!m.handle) return;
  drain_before_free();
  if (m.host && !m.pinned) munmap(m.host, m.bytes);
  if (m.map_fd >= 0) ::close(m.map_fd);
  rm_free(m.handle);
  if (m.address) {
    unmap_gpu(m.address, m.bytes);
    addresses.give(m.address, m.bytes);
  }
  if (m.pinned) munmap(m.host, m.bytes);
  m = {};
}

void Gpu::add_slab(std::uint64_t bytes) {
  Slab slab;
  slab.memory = allocate_video(std::max(slab_bytes, round_up(bytes, slab_bytes)), true);
  try {
    map_gpu(slab.memory);
    map_host(slab.memory, NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED, false);
  } catch (...) {
    if (slab.memory.address) {
      unmap_gpu(slab.memory.address, slab.memory.bytes);
      addresses.give(slab.memory.address, slab.memory.bytes);
    }
    rm_free(slab.memory.handle);
    throw;
  }
  slab.free = Ranges(0, slab.memory.bytes);
  slabs.push_back(std::move(slab));
}

Control Gpu::take_control(std::uint64_t bytes, std::uint64_t alignment) {
  bytes = round_up(bytes, 64);
  std::optional<std::uint64_t> at;
  size_t i = 0;
  while (i < slabs.size() && !(at = slabs[i].free.take(bytes, alignment))) ++i;
  if (!at) {
    add_slab(bytes);
    at = slabs[i].free.take(bytes, alignment);
  }
  Control c;
  c.bytes = bytes;
  c.slab = i;
  c.host = slabs[i].memory.host + *at;
  c.address = slabs[i].memory.address + *at;
  return c;
}

void Gpu::give_control(Control &c) noexcept {
  if (!c.host) return;
  drain_before_free();
  Slab &slab = slabs[c.slab];
  slab.free.give(c.address - slab.memory.address, c.bytes);
  c = {};
}

void Gpu::open_channel(Channel &c, std::uint32_t engine_class, std::uint32_t slots) {
  c.notifier = allocate_notifier();
  c.ring = take_control(ring_entries * 8, page);
  c.userd = take_control(page, page);
  c.commands = take_control(slots * command_slot_bytes, page);
  std::memset(c.userd.host, 0, page);
  const Memory &slab = slabs[c.userd.slab].memory;
  NV_CHANNEL_ALLOC_PARAMS p{};
  p.hObjectError = c.notifier.handle;
  p.hObjectBuffer = slabs[c.ring.slab].memory.handle;
  p.gpFifoOffset = c.ring.address;
  p.gpFifoEntries = ring_entries;
  p.hContextShare = share;
  p.hUserdMemory[0] = slab.handle;
  p.userdOffset[0] = c.userd.address - slab.address;
  c.handle = rm_alloc(group, generation->channel, &p, "creating a channel");
  c.object = rm_alloc(c.handle, engine_class, nullptr, "creating an engine object");
  NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token{0xffffffff};
  rm_control(c.handle, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, token, "reading the work submit token");
  c.token = token.workSubmitToken;
  UVM_REGISTER_CHANNEL_PARAMS registration{};
  std::memcpy(registration.gpuUuid.uuid, uuid, sizeof uuid);
  registration.rmCtrlFd = ctl;
  registration.hClient = root;
  registration.hChannel = c.handle;
  const auto base = addresses.take(channel_range_bytes, page);
  if (!base) fail("out of GPU address space");
  registration.base = *base;
  registration.length = channel_range_bytes;
  uvm_call(uvm, UVM_REGISTER_CHANNEL, registration, "registering a channel");
}

void Gpu::identify() {
  auto unavailable = [](const std::string &why) { throw Unavailable("nerve: " + why); };
  ctl = ::open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
  if (ctl < 0) unavailable("opening /dev/nvidiactl: " + errno_text() + " (is NVIDIA's kernel module loaded?)");
  uvm = ::open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
  uvm_mm = ::open("/dev/nvidia-uvm", O_RDWR | O_CLOEXEC);
  if (uvm < 0 || uvm_mm < 0) unavailable("opening /dev/nvidia-uvm: " + errno_text());
  root = rm_alloc(0, NV01_ROOT_CLIENT, nullptr, "creating a client");

  auto version = std::make_unique<NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_V2_PARAMS>();
  rm_control(root, NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2, *version, "reading the driver version");
  driver.assign(version->driverVersionBuffer, strnlen(version->driverVersionBuffer, sizeof version->driverVersionBuffer));
  branch = std::atoi(driver.c_str());
  if (std::find(std::begin(verified_branches), std::end(verified_branches), branch) == std::end(verified_branches))
    unavailable("driver " + driver + " is not a verified release; this backend was verified on the 575 and 595 branches");

  std::vector<nv_ioctl_card_info_t> cards(64);
  if (retried_ioctl(ctl, _IOC(_IOC_READ | _IOC_WRITE, NV_IOCTL_MAGIC, NV_ESC_CARD_INFO, cards.size() * sizeof(nv_ioctl_card_info_t)),
                    cards.data()) < 0)
    fail("listing GPUs: " + errno_text());
  std::erase_if(cards, [](const nv_ioctl_card_info_t &card) { return !card.valid; });
  if (ordinal < 0 || static_cast<size_t>(ordinal) >= cards.size())
    unavailable("no GPU with ordinal " + std::to_string(ordinal) + "; the kernel module lists " + std::to_string(cards.size()));
  minor = cards[ordinal].minor_number;
  dev = device_fd();

  NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS id{};
  id.gpuId = cards[ordinal].gpu_id;
  rm_control(root, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2, id, "identifying the GPU");
  NV0080_ALLOC_PARAMETERS device_params{};
  device_params.deviceId = id.deviceInstance;
  device_params.hClientShare = root;
  device = rm_alloc(root, NV01_DEVICE_0, &device_params, "opening the GPU");
  NV2080_ALLOC_PARAMETERS subdevice_params{};
  subdevice = rm_alloc(device, NV20_SUBDEVICE_0, &subdevice_params, "opening the GPU");

  auto read_name = [&](auto params) {
    rm_control(subdevice, NV2080_CTRL_CMD_GPU_GET_NAME_STRING, params, "reading the GPU name");
    name.assign(params.ascii, strnlen(params.ascii, sizeof params.ascii));
  };
  if (branch == 575) read_name(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS_575{});
  else read_name(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS{});

  NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS count{};
  rm_control(device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, count, "listing GPU classes");
  std::vector<std::uint32_t> classes(count.numClasses);
  NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS list{};
  list.numClasses = count.numClasses;
  list.classList = classes.data();
  rm_control(device, NV0080_CTRL_CMD_GPU_GET_CLASSLIST, list, "listing GPU classes");
  NV2080_CTRL_GR_INFO info[] = {{NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS, 0},
                                {NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC, 0},
                                {NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC, 0},
                                {NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM, 0},
                                {NV2080_CTRL_GR_INFO_INDEX_SM_VERSION, 0}};
  NV2080_CTRL_GR_GET_INFO_PARAMS gr{};
  gr.grInfoListSize = std::size(info);
  gr.grInfoList = info;
  rm_control(subdevice, NV2080_CTRL_CMD_GR_GET_INFO, gr, "reading the GPU's layout");
  gpcs = info[0].data, tpcs_per_gpc = info[1].data, sms_per_tpc = info[2].data, warps_per_sm = info[3].data;
  const std::uint32_t sm_version = info[4].data;
  generation = &generation_of(name, classes, sm_version);
  sass_version = ((sm_version & 0xf00) >> 4) | (sm_version & 0xf);
}

void Gpu::bring_up() {
  UVM_INITIALIZE_PARAMS initialize{};
  uvm_call(uvm, UVM_INITIALIZE, initialize, "initializing UVM");
  UVM_MM_INITIALIZE_PARAMS mm{};
  mm.uvmFd = uvm;
  const char *attaching = "attaching UVM to this process";
  if (retried_ioctl(uvm_mm, UVM_MM_INITIALIZE, &mm) < 0) fail(std::string(attaching) + ": " + errno_text());
  // UVM answers NOTHING_TO_DO where it does not track processes.
  if (mm.rmStatus && mm.rmStatus != NV_WARN_NOTHING_TO_DO) fail_status(attaching, mm.rmStatus);

  Memory doorbell;
  doorbell.handle = rm_alloc(subdevice, generation->doorbell, nullptr, "opening the doorbell");
  doorbell.bytes = USERMODE_BYTES;
  map_host(doorbell, 0, false);
  registers = reinterpret_cast<volatile std::uint32_t *>(doorbell.host);
  registers_fd = doorbell.map_fd;

  NV2080_CTRL_PERF_BOOST_PARAMS boost{NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX | NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES |
                                          NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_PRIORITY_HIGH,
                                      NV2080_CTRL_PERF_BOOST_DURATION_INFINITE};
  rm_control(subdevice, NV2080_CTRL_CMD_PERF_BOOST, boost, "requesting full clocks");

  NV_VASPACE_ALLOCATION_PARAMETERS space{};
  space.vaBase = 0x1000;
  space.vaSize = 0x1fffffb000000ull;
  space.flags = NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING | NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED;
  vaspace = rm_alloc(device, FERMI_VASPACE_A, &space, "creating a GPU address space");
  NV2080_CTRL_GPU_GET_GID_INFO_PARAMS gid{};
  gid.flags = NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY;
  gid.length = sizeof uuid;
  rm_control(subdevice, NV2080_CTRL_CMD_GPU_GET_GID_INFO, gid, "reading the GPU's identifier");
  std::memcpy(uuid, gid.data, sizeof uuid);
  UVM_REGISTER_GPU_PARAMS register_gpu{};
  std::memcpy(register_gpu.gpu_uuid.uuid, uuid, sizeof uuid);
  register_gpu.rmCtrlFd = -1;
  uvm_call(uvm, UVM_REGISTER_GPU, register_gpu, "registering the GPU with UVM");
  UVM_REGISTER_GPU_VASPACE_PARAMS register_space{};
  std::memcpy(register_space.gpuUuid.uuid, uuid, sizeof uuid);
  register_space.rmCtrlFd = ctl;
  register_space.hClient = root;
  register_space.hVaSpace = vaspace;
  uvm_call(uvm, UVM_REGISTER_GPU_VASPACE, register_space, "registering the address space with UVM");
  addresses = Ranges(address_base, address_bytes);

  NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS group_params{};
  group_params.engineType = NV2080_ENGINE_TYPE_GRAPHICS;
  group = rm_alloc(device, KEPLER_CHANNEL_GROUP_A, &group_params, "creating a channel group");
  NV_CTXSHARE_ALLOCATION_PARAMETERS share_params{};
  share_params.hVASpace = vaspace;
  share_params.flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC;
  share = rm_alloc(group, FERMI_CONTEXT_SHARE_A, &share_params, "creating a context share");

  open_channel(compute, generation->compute, command_slots);
  open_channel(copy, generation->copy, copy_command_slots);
  NV83DE_ALLOC_PARAMETERS attach{0, root, compute.object};
  debugger = rm_alloc(device, GT200_DEBUGGER, &attach, "attaching a debugger");
  NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS schedule{};
  schedule.bEnable = 1;
  rm_control(group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, schedule, "scheduling the channels");

  signal = allocate_pinned(page);
  finished_stages = take_control(64, 64);
  std::memset(finished_stages.host, 0, 64);
  staging = allocate_pinned(2 * staging_chunk_bytes);
}

void Gpu::close() noexcept {
  // Freeing the client frees every object under it; the mappings and file
  // descriptors are this process's to drop.
  for (Memory *m : {&signal, &staging})
    if (m->host) munmap(m->host, m->bytes);
  for (Channel *c : {&compute, &copy}) {
    if (c->notifier.host) munmap(c->notifier.host, c->notifier.bytes);
    if (c->notifier.map_fd >= 0) ::close(c->notifier.map_fd);
  }
  for (Slab &slab : slabs) {
    if (slab.memory.host) munmap(slab.memory.host, slab.memory.bytes);
    if (slab.memory.map_fd >= 0) ::close(slab.memory.map_fd);
  }
  if (registers) munmap(const_cast<std::uint32_t *>(registers), USERMODE_BYTES);
  if (registers_fd >= 0) ::close(registers_fd);
  if (root) {
    NVOS00_PARAMETERS p{};
    p.hRoot = root;
    p.hObjectOld = root;
    retried_ioctl(ctl, _IOWR(NV_IOCTL_MAGIC, NV_ESC_RM_FREE, NVOS00_PARAMETERS), &p);
  }
  for (int fd : {dev, uvm_mm, uvm, ctl})
    if (fd >= 0) ::close(fd);
}

Gpu::Gpu(int ordinal, bool identify_only) : ordinal(ordinal) {
  try {
    identify();
    if (!identify_only) bring_up();
  } catch (...) {
    close();
    throw;
  }
}
Gpu::~Gpu() noexcept { close(); }

void Gpu::throw_if_poisoned() const {
  if (poisoned) fail("the context is unusable after an earlier GPU error: " + poison);
}

void Gpu::submit(Channel &c, std::uint64_t address, std::uint32_t words) {
  std::uint64_t entry = gpfifo_entry(address, words);
  std::memcpy(c.ring.host + c.put * 8, &entry, 8);
  c.put = (c.put + 1) % ring_entries;
  // A channel still running queued work reads GPPut without a doorbell, so the
  // entry and its commands must land first.
  _mm_sfence();
  std::memcpy(c.userd.host + USERD_GPPUT, &c.put, 4);
  // The ring, GPPut, the commands and a kernel's arguments are written through
  // write-combined mappings of GPU memory, and must be in that memory before
  // the doorbell is. The fence empties the CPU's buffers and keeps the read
  // behind them, which a store fence does not; reading GPPut back returns once
  // the GPU has taken every such write. Without the read a doorbell overtakes
  // them when another context keeps the GPU busy, and the GPU never looks at
  // the submission.
  _mm_mfence();
  const std::uint32_t landed = *reinterpret_cast<const volatile std::uint32_t *>(c.userd.host + USERD_GPPUT);
  (void)landed;
  registers[USERMODE_DOORBELL / 4] = c.token;
}

void Gpu::wait(unsigned slot, std::uint32_t sequence) {
  auto *signals = reinterpret_cast<std::uint32_t *>(signal.host);
  constexpr std::uint32_t spins_per_error_check = 1024;
  constexpr auto spin_before_yielding = std::chrono::milliseconds(1);
  std::chrono::steady_clock::time_point yield_from;
  for (std::uint32_t spins = 1;; ++spins) {
    if (static_cast<std::int32_t>(std::atomic_ref<std::uint32_t>(signals[slot]).load(std::memory_order_acquire) - sequence) >= 0) return;
    _mm_pause();
    if (spins % spins_per_error_check) continue;
    for (const Channel *c : {&compute, &copy}) {
      NvNotification error;
      std::memcpy(&error, c->notifier.host, sizeof error);
      if (!error.status) continue;
      poisoned = true;
      // The channel stops at a fault, so the oldest unfinished submission faulted.
      const std::uint32_t oldest = std::atomic_ref<std::uint32_t>(signals[compute_slot]).load(std::memory_order_relaxed) + 1;
      const bool queued = c == &compute && static_cast<std::int32_t>(submitted - oldest) >= 0;
      const Work none{c == &compute ? "computing" : "copying", {}};
      const Work &running = queued ? *submissions[oldest % command_slots] : none;
      poison = "error " + std::to_string(error.info32) + " while " + running.what + ": " + error_name(error.info32);
      const std::uint32_t done = *reinterpret_cast<const volatile std::uint32_t *>(finished_stages.host);
      const std::string stage = done < running.stages.size() ? "stage " + running.stages[done].name : "";
      NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_PARAMS faults{};
      try {
        rm_control(debugger, NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO, faults, "reading the faulting address");
      } catch (const std::runtime_error &unread) {
        poison += std::string("; ") + unread.what();
      }
      const bool mmu = faults.count && faults.count <= std::size(faults.mmuFaultInfoList);
      if (mmu) {
        const auto &newest = faults.mmuFaultInfoList[faults.count - 1];
        // The MMU reports the 4 KiB page an access hit, not its address.
        poison += "; " + (stage.empty() ? std::string("the GPU") : stage) + " faulted " + access_name(newest.accessType) +
                  " the page at " + hex(newest.faultAddress);
      }
      // A misaligned access to an unmapped page raises both.
      std::string warp, unread;
      try {
        if (c == &compute) warp = warp_error(running, done);
      } catch (const std::runtime_error &e) {
        unread = e.what();
      }
      if (!warp.empty()) poison += "; " + warp;
      else if (!mmu && !stage.empty()) poison += "; " + stage + " was running";
      if (!unread.empty()) poison += "; " + unread;
      fail("the GPU reported " + poison + "; the context is now unusable");
    }
    const auto now = std::chrono::steady_clock::now();
    if (spins == spins_per_error_check) yield_from = now + spin_before_yielding;
    else if (now > yield_from) std::this_thread::yield();
  }
}

std::string Gpu::warp_error(const Work &running, size_t stage) {
  auto mapping = std::make_unique<NV2080_CTRL_GR_GET_SM_TO_GPC_TPC_MAPPINGS_PARAMS>();
  auto states = std::make_unique<NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS>();
  rm_control(subdevice, NV2080_CTRL_CMD_GR_GET_SM_TO_GPC_TPC_MAPPINGS, *mapping, "counting the SMs");
  const std::uint32_t sms = mapping->smCount;
  std::optional<NV83DE_SM_ERROR_STATE_REGISTERS> first;
  std::uint32_t reporting = 0;
  for (std::uint32_t start = 0; start < sms; start += NV83DE_CTRL_DEBUG_MAX_SMS_PER_CALL) {
    *states = {};
    states->hTargetChannel = compute.handle;
    states->startingSM = start;
    states->numSMsToRead = std::min(sms - start, NV83DE_CTRL_DEBUG_MAX_SMS_PER_CALL);
    rm_control(debugger, NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES, *states, "reading the SMs' error state");
    for (std::uint32_t i = 0; i < states->numSMsToRead; ++i) {
      const auto &sm = states->smErrorStateArray[i];
      if (!(sm.hwwWarpEsr & WARP_ESR_ERROR_MASK)) continue;
      ++reporting;
      if (!first) first = sm;
    }
  }
  if (!first) return "";
  const std::uint32_t code = first->hwwWarpEsr & WARP_ESR_ERROR_MASK;
  const std::uint64_t pc = first->hwwWarpEsrPc64;
  auto holds = [&](size_t s) { return s < running.stages.size() && pc - running.stages[s].code_address < running.stages[s].code_bytes; };
  for (size_t s = 0; !holds(stage) && s < running.stages.size(); ++s)
    if (holds(s)) stage = s;
  std::string text = stage < running.stages.size() ? "stage " + running.stages[stage].name : "the GPU";
  const char *name = warp_error_name(code);
  text += std::string(" stopped on ") + (name ? std::string(name) + " (warp error " + hex(code) + ")" : "warp error " + hex(code));
  if (first->hwwEsrAddr) text += " accessing " + hex(first->hwwEsrAddr);
  text += holds(stage) ? " at offset " + hex(pc - running.stages[stage].code_address) + " of its code" : " at " + hex(pc);
  return text + ", on " + std::to_string(reporting) + (reporting == 1 ? " SM" : " SMs");
}

void Gpu::queue(const Commands &body, const std::shared_ptr<const Work> &work, bool wait_for_idle) {
  const std::uint32_t sequence = submitted + 1;
  finish(sequence - command_slots);
  const std::uint64_t stages_word = finished_stages_signal(), sequence_word = signal.address + compute_slot * 4;
  // Host methods run in channel order. A submission's launches end with the
  // channel's acquire of the finished-stages word (launch()), which holds
  // back the release at the end and the next submission's commands until they
  // finish, so the reset at the start follows the previous launches. One
  // without launches, or whose launches also write timestamps, which the
  // acquire does not order, waits for the GPU to go idle as well.
  Commands c;
  c.add(SUBCHANNEL_HOST, NVC56F_SEM_ADDR_LO, {low(stages_word), high(stages_word), 0, 0, NVC56F_SEM_EXECUTE_RELEASE});
  c.append(body);
  c.add(SUBCHANNEL_HOST, NVC56F_SEM_ADDR_LO,
        {low(sequence_word), high(sequence_word), sequence, 0,
         wait_for_idle ? NVC56F_SEM_EXECUTE_RELEASE_WFI : NVC56F_SEM_EXECUTE_RELEASE});
  const std::uint64_t at = (sequence % command_slots) * command_slot_bytes;
  std::memcpy(compute.commands.host + at, c.words, c.count * 4);
  submit(compute, compute.commands.address + at, c.count);
  // Copying the pointer on every launch cost a waited-for launch 0.08 us.
  if (std::shared_ptr<const Work> &slot = submissions[sequence % command_slots]; slot != work) slot = work;
  submitted = sequence;
  ++compute_submissions;
}

void Gpu::launch(std::uint64_t descriptor, const std::shared_ptr<const Work> &work, std::uint64_t start_stamp) {
  Commands c;
  if (caches_stale) {
    ++cache_invalidations;
    c.add(SUBCHANNEL_COMPUTE, NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI,
          {NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_INSTRUCTION | NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA |
           NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT});
  }
  if (start_stamp)
    c.add(SUBCHANNEL_HOST, NVC56F_SEM_ADDR_LO,
          {low(start_stamp), high(start_stamp), start_stamp_payload, 0,
           NVC56F_SEM_EXECUTE_RELEASE_WFI | NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT | NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP});
  c.add(SUBCHANNEL_COMPUTE, NVC6C0_SEND_PCAS_A, {static_cast<std::uint32_t>(descriptor >> 8)});
  c.add(SUBCHANNEL_COMPUTE, NVC6C0_SEND_SIGNALING_PCAS2_B, {NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE});
  // Each launch descriptor counts itself into the finished-stages word as it
  // finishes, so the word reaches the number of launches once the last one
  // finished, its writes made visible to the host by its barrier. The channel
  // waits for that here, as libcuda's channel waits for its kernel's release.
  // A launch that raised a warp error makes no release, so the run reports its
  // own error; on Blackwell it still counts as finished for a wait-for-idle.
  const std::uint64_t stages_word = finished_stages_signal();
  c.add(SUBCHANNEL_HOST, NVC56F_SEM_ADDR_LO,
        {low(stages_word), high(stages_word), static_cast<std::uint32_t>(work->stages.size()), 0, NVC56F_SEM_EXECUTE_ACQ_CIRC_GEQ});
  queue(c, work, start_stamp != 0);
  caches_stale = false;
}

void Gpu::finish(std::uint32_t sequence) {
  if (static_cast<std::int32_t>(finished - sequence) >= 0) return;
  throw_if_poisoned();
  wait(compute_slot, sequence);
  finished = sequence;
}
void Gpu::drain() { finish(submitted); }

// After a fault the channel has stopped, so no launch still uses the memory.
void Gpu::drain_before_free() noexcept {
  try {
    drain();
  } catch (const std::exception &) {
  }
}

std::uint64_t Gpu::finished_stages_signal() const { return finished_stages.address; }

std::uint32_t Gpu::queue_copy(std::uint64_t to, std::uint64_t from, std::uint32_t bytes, unsigned slot) {
  const std::uint64_t released = signal.address + copy_slot * 4;
  const std::uint32_t sequence = ++copies;
  Commands c;
  if (!copy.bound) c.add(SUBCHANNEL_COPY, SET_OBJECT, {generation->copy});
  c.add(SUBCHANNEL_COPY, NVC6B5_OFFSET_IN_UPPER, {high(from), low(from), high(to), low(to)});
  c.add(SUBCHANNEL_COPY, NVC6B5_LINE_LENGTH_IN, {bytes, 1});
  c.add(SUBCHANNEL_COPY, NVC6B5_SET_SEMAPHORE_A, {high(released), low(released), sequence});
  c.add(SUBCHANNEL_COPY, NVC6B5_LAUNCH_DMA,
        {NVC6B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED | NVC6B5_LAUNCH_DMA_FLUSH_ENABLE |
         NVC6B5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD | NVC6B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH |
         NVC6B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH});
  const std::uint64_t at = slot * command_slot_bytes;
  std::memcpy(copy.commands.host + at, c.words, c.count * 4);
  submit(copy, copy.commands.address + at, c.count);
  copy.bound = true;
  ++copy_submissions;
  return sequence;
}

void Gpu::upload(std::uint64_t address, const void *data, std::uint64_t bytes) {
  drain();
  if (!bytes) return;
  const auto *from = static_cast<const std::uint8_t *>(data);
  std::uint32_t queued[2] = {};
  std::uint64_t k = 0;
  for (std::uint64_t done = 0; done < bytes; done += staging_chunk_bytes, ++k) {
    const unsigned half = k % 2;
    const std::uint64_t part = std::min(staging_chunk_bytes, bytes - done);
    if (k >= 2) wait(copy_slot, queued[half]);
    std::memcpy(staging.host + half * staging_chunk_bytes, from + done, part);
    queued[half] = queue_copy(address + done, staging.address + half * staging_chunk_bytes, static_cast<std::uint32_t>(part), half);
  }
  wait(copy_slot, copies);
}

void Gpu::download(void *data, std::uint64_t address, std::uint64_t bytes) {
  drain();
  if (!bytes) return;
  auto *to = static_cast<std::uint8_t *>(data);
  const std::uint64_t chunks = (bytes - 1) / staging_chunk_bytes + 1;
  std::uint32_t queued[2] = {};
  auto part = [&](std::uint64_t k) { return std::min(staging_chunk_bytes, bytes - k * staging_chunk_bytes); };
  auto queue = [&](std::uint64_t k) {
    const unsigned half = k % 2;
    queued[half] = queue_copy(staging.address + half * staging_chunk_bytes, address + k * staging_chunk_bytes,
                              static_cast<std::uint32_t>(part(k)), half);
  };
  for (std::uint64_t k = 0; k < std::min<std::uint64_t>(chunks, 2); ++k) queue(k);
  for (std::uint64_t k = 0; k < chunks; ++k) {
    const unsigned half = k % 2;
    wait(copy_slot, queued[half]);
    std::memcpy(to + k * staging_chunk_bytes, staging.host + half * staging_chunk_bytes, part(k));
    if (k + 2 < chunks) queue(k + 2);
  }
}

void Gpu::need_stack(std::uint32_t bytes_per_thread) {
  bytes_per_thread = static_cast<std::uint32_t>(round_up(bytes_per_thread, 32));
  if (bytes_per_thread <= stack_bytes) return;
  const std::uint64_t per_tpc = round_up(round_up(std::uint64_t(bytes_per_thread) * 32, 0x200) * warps_per_sm * sms_per_tpc, 0x8000);
  static const auto configuring = std::make_shared<const Work>(Work{"configuring kernel stack memory", {}});
  Memory grown = allocate(round_up(per_tpc * tpcs_per_gpc * gpcs, 0x20000));
  Commands c;
  if (!compute.bound) {
    c.add(SUBCHANNEL_COMPUTE, SET_OBJECT, {generation->compute});
    c.add(SUBCHANNEL_COMPUTE, NVC6C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A, {high(stack_window), low(stack_window)});
    c.add(SUBCHANNEL_COMPUTE, NVC6C0_SET_SHADER_SHARED_MEMORY_WINDOW_A, {high(shared_window), low(shared_window)});
  }
  c.add(SUBCHANNEL_COMPUTE, NVC6C0_SET_SHADER_LOCAL_MEMORY_A, {high(grown.address), low(grown.address)});
  c.add(SUBCHANNEL_COMPUTE, NVC6C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, {high(per_tpc), low(per_tpc), 0xff});
  try {
    queue(c, configuring, true);
    drain();
  } catch (...) {
    release(grown);
    throw;
  }
  compute.bound = true;
  release(stack);
  stack = grown;
  stack_bytes = bytes_per_thread;
}

}
#endif

NerveAvailability nerve_availability(int device) {
#if INTELLECT_ENABLE_NERVE
  try {
    const nerve_detail::Gpu identified(device, true);
    return {true, identified.name + ", driver " + identified.driver};
  } catch (const nerve_detail::Unavailable &e) {
    return {false, e.what()};
  }
#else
  (void)device;
  return {false, "nerve: built without Nerve support (INTELLECT_ENABLE_NERVE=0)"};
#endif
}

NerveContext::NerveContext(std::shared_ptr<nerve_detail::Gpu> state) : state(std::move(state)) {}
NerveContext::~NerveContext() noexcept = default;
NerveContext::NerveContext(const NerveContext &) noexcept = default;
NerveContext &NerveContext::operator=(const NerveContext &) noexcept = default;
NerveContext::NerveContext(NerveContext &&) noexcept = default;
NerveContext &NerveContext::operator=(NerveContext &&) noexcept = default;

const std::shared_ptr<nerve_detail::Gpu> &NerveContext::checked() const {
  if (!state) throw std::logic_error("nerve: context was moved from");
  return state;
}

NerveDeviceBuffer::NerveDeviceBuffer(std::unique_ptr<Impl> impl) : impl(std::move(impl)) {}
NerveDeviceBuffer::~NerveDeviceBuffer() noexcept = default;
NerveDeviceBuffer::NerveDeviceBuffer(NerveDeviceBuffer &&) noexcept = default;
NerveDeviceBuffer &NerveDeviceBuffer::operator=(NerveDeviceBuffer &&) noexcept = default;

NerveDeviceBuffer::Impl &NerveDeviceBuffer::checked() const {
  if (!impl) throw std::logic_error("nerve: device buffer was moved from");
  return *impl;
}
const std::vector<int> &NerveDeviceBuffer::shape() const { return checked().shape; }
Dtype NerveDeviceBuffer::dtype() const { return checked(), Dtype::FLOAT; }
size_t NerveDeviceBuffer::numel() const { return checked().count; }
size_t NerveDeviceBuffer::byte_size() const { return checked().bytes; }
bool NerveDeviceBuffer::initialized() const { return checked().ready || !checked().bytes; }

#if INTELLECT_ENABLE_NERVE
NerveContext NerveContext::create(int device) { return NerveContext(std::make_shared<nerve_detail::Gpu>(device)); }
int NerveContext::device() const { return checked()->ordinal; }
std::string NerveContext::device_name() const { return checked()->name; }
std::string NerveContext::driver_version() const { return checked()->driver; }

NerveDeviceBuffer::Impl::~Impl() noexcept {
  if (!memory.handle) return;
  std::lock_guard lock(state->mutex);
  state->release(memory);
}

NerveDeviceBuffer NerveContext::allocate(std::vector<int> shape) const {
  const auto &device = checked();
  size_t count;
  try { count = static_cast<size_t>(checked_numel(shape)); }
  catch (const std::overflow_error &e) { reject(e.what()); }
  if (count > std::numeric_limits<size_t>::max() / sizeof(float)) reject("buffer byte size overflows");
  auto p = std::make_unique<NerveDeviceBuffer::Impl>();
  p->state = device;
  p->shape = std::move(shape);
  p->count = count;
  p->bytes = count * sizeof(float);
  std::lock_guard lock(device->mutex);
  device->throw_if_poisoned();
  if (p->bytes) p->memory = device->allocate(p->bytes);
  return NerveDeviceBuffer(std::move(p));
}

void NerveDeviceBuffer::upload(std::span<const float> input) {
  Impl &p = checked();
  if (input.size() != p.count || (!input.data() && p.count)) reject("upload size or storage is invalid");
  std::lock_guard lock(p.state->mutex);
  p.state->throw_if_poisoned();
  if (!p.bytes) return;
  p.ready = false;
  p.state->upload(p.memory.address, input.data(), p.bytes);
  p.ready = true;
}

void NerveDeviceBuffer::download(std::span<float> output) const {
  Impl &p = checked();
  if (output.size() != p.count || (!output.data() && p.count)) reject("download size or storage is invalid");
  if (p.bytes && !p.ready) throw std::logic_error("nerve: buffer is uninitialized");
  std::lock_guard lock(p.state->mutex);
  p.state->throw_if_poisoned();
  if (!p.bytes) return;
  p.state->download(output.data(), p.memory.address, p.bytes);
}
#else
namespace {
[[noreturn]] void disabled() { fail("built without Nerve support (INTELLECT_ENABLE_NERVE=0)"); }
}
NerveContext NerveContext::create(int) { disabled(); }
int NerveContext::device() const { disabled(); }
std::string NerveContext::device_name() const { disabled(); }
std::string NerveContext::driver_version() const { disabled(); }
NerveDeviceBuffer NerveContext::allocate(std::vector<int>) const { disabled(); }
NerveDeviceBuffer::Impl::~Impl() noexcept = default;
void NerveDeviceBuffer::upload(std::span<const float>) { disabled(); }
void NerveDeviceBuffer::download(std::span<float>) const { disabled(); }
#endif
