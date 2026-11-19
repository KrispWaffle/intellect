// Asks NVIDIA's kernel module, as the calling user, for each object, control
// and register access that program-counter sampling needs, against the client,
// subdevice, channel group, channel and debugger of a live NerveContext, and
// prints the driver's status for each. The last line is the verdict. See
// README.md.
#include "compiler/graph.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>
// Nerve keeps its handles private. Only this program's view of the two
// headers changes; the library is linked as built.
#define private public
#include "backends/nerve/device_internal.hpp"
#undef private
#include "backends/nerve/abi.hpp"

namespace abi = nvidia_abi;

namespace {
constexpr std::uint32_t GF100_PROFILER = 0x90cc, MAXWELL_PROFILER_CONTEXT = 0xb1cc, MAXWELL_PROFILER_DEVICE = 0xb2cc;
constexpr std::uint32_t NV83DE_CTRL_CMD_DEBUG_EXEC_REG_OPS = 0x83de031d, NV2080_CTRL_CMD_GPU_EXEC_REG_OPS = 0x20800122;
constexpr std::uint32_t NVB0CC_CTRL_CMD_POWER_REQUEST_FEATURES = 0xb0cc0301, NVB0CC_CTRL_CMD_POWER_RELEASE_FEATURES = 0xb0cc0302,
                        NVB0CC_CTRL_CMD_RESERVE_HWPM_LEGACY = 0xb0cc0101, NVB0CC_CTRL_CMD_RELEASE_HWPM_LEGACY = 0xb0cc0102,
                        NVB0CC_CTRL_CMD_RESERVE_PM_AREA_PC_SAMPLER = 0xb0cc010b,
                        NVB0CC_CTRL_CMD_RELEASE_PM_AREA_PC_SAMPLER = 0xb0cc010c,
                        NVB0CC_CTRL_CMD_ALLOC_PMA_STREAM = 0xb0cc0105, NVB0CC_CTRL_CMD_FREE_PMA_STREAM = 0xb0cc0106,
                        NVB0CC_CTRL_CMD_BIND_PM_RESOURCES = 0xb0cc0107, NVB0CC_CTRL_CMD_UNBIND_PM_RESOURCES = 0xb0cc0108,
                        NVB0CC_CTRL_CMD_PMA_STREAM_UPDATE_GET_PUT = 0xb0cc0109,
                        NVB0CC_CTRL_CMD_RESERVE_HES = 0xb0cc0113, NVB0CC_CTRL_CMD_RELEASE_HES = 0xb0cc0114;
constexpr std::uint32_t NVB0CC_CTRL_HES_CWD = 1;
// tinygrad's _prof_init request: ELCG, BLCG, ELPG, idle slowdown and VAT each
// set to DISABLE (1) in its 2-bit field. RELEASE is 3 in the same fields.
constexpr std::uint32_t power_features_off = 1u << 0 | 1u << 2 | 1u << 6 | 1u << 8 | 1u << 10;
constexpr std::uint32_t power_features_release = 3u << 0 | 3u << 2 | 3u << 6 | 3u << 8 | 3u << 10;
constexpr std::uint64_t pma_buffer_bytes = 4u << 20;

// Layouts from NVIDIA's headers; layouts.c prints the same values at
// 575.57.08 and 595.99.02.
struct NVB1CC_ALLOC_PARAMETERS { abi::NvHandle hSubDevice; };
struct NVB2CC_ALLOC_PARAMETERS { abi::NvHandle hClientTarget, hContextTarget; };
struct NV2080_CTRL_GPU_REG_OP {
  std::uint8_t regOp, regType, regStatus, regQuad;
  std::uint32_t regGroupMask, regSubGroupMask, regOffset, regValueHi, regValueLo, regAndNMaskHi, regAndNMaskLo;
};
struct NV83DE_CTRL_DEBUG_EXEC_REG_OPS_PARAMS {
  std::uint8_t bNonTransactional;
  std::uint32_t regOpCount;
  NV2080_CTRL_GPU_REG_OP regOps[100];
};
struct NV2080_CTRL_GPU_EXEC_REG_OPS_PARAMS {
  abi::NvHandle hClientTarget, hChannelTarget;
  std::uint32_t bNonTransactional, reserved00[2], regOpCount;
  alignas(8) NV2080_CTRL_GPU_REG_OP *regOps;
  alignas(8) std::uint32_t routeFlags;
  alignas(8) std::uint64_t route;
};
struct NVB0CC_CTRL_POWER_REQUEST_FEATURES_PARAMS { std::uint32_t globalStatus, controlMask, statusMask; };
struct NVB0CC_CTRL_POWER_RELEASE_FEATURES_PARAMS { std::uint32_t controlMask; };
struct NVB0CC_CTRL_RESERVE_HWPM_LEGACY_PARAMS { std::uint8_t ctxsw; };
struct NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS {
  abi::NvHandle hMemPmaBuffer;
  alignas(8) std::uint64_t pmaBufferOffset, pmaBufferSize;
  abi::NvHandle hMemPmaBytesAvailable;
  alignas(8) std::uint64_t pmaBytesAvailableOffset;
  std::uint8_t ctxsw;
  std::uint32_t pmaChannelIdx;
  alignas(8) std::uint64_t pmaBufferVA;
};
struct NVB0CC_CTRL_FREE_PMA_STREAM_PARAMS { std::uint32_t pmaChannelIdx; };
struct NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS {
  std::uint64_t bytesConsumed;
  std::uint8_t bUpdateAvailableBytes, bWait;
  alignas(8) std::uint64_t bytesAvailable;
  std::uint8_t bReturnPut;
  alignas(8) std::uint64_t putPtr;
  std::uint32_t pmaChannelIdx;
  std::uint8_t bOverflowStatus;
};
struct NVB0CC_CTRL_RESERVE_HES_PARAMS {
  std::uint32_t type;
  std::uint8_t ctxsw;
};
struct NVB0CC_CTRL_RELEASE_HES_PARAMS { std::uint32_t type; };
static_assert(sizeof(NVB1CC_ALLOC_PARAMETERS) == 4 && sizeof(NVB2CC_ALLOC_PARAMETERS) == 8);
static_assert(sizeof(NV2080_CTRL_GPU_REG_OP) == 32 && offsetof(NV2080_CTRL_GPU_REG_OP, regOffset) == 12 &&
              offsetof(NV2080_CTRL_GPU_REG_OP, regValueLo) == 20);
static_assert(sizeof(NV83DE_CTRL_DEBUG_EXEC_REG_OPS_PARAMS) == 3208 &&
              offsetof(NV83DE_CTRL_DEBUG_EXEC_REG_OPS_PARAMS, regOps) == 8);
static_assert(sizeof(NV2080_CTRL_GPU_EXEC_REG_OPS_PARAMS) == 48 &&
              offsetof(NV2080_CTRL_GPU_EXEC_REG_OPS_PARAMS, regOpCount) == 20 &&
              offsetof(NV2080_CTRL_GPU_EXEC_REG_OPS_PARAMS, regOps) == 24);
static_assert(sizeof(NVB0CC_CTRL_POWER_REQUEST_FEATURES_PARAMS) == 12 &&
              offsetof(NVB0CC_CTRL_POWER_REQUEST_FEATURES_PARAMS, controlMask) == 4);
static_assert(sizeof(NVB0CC_CTRL_POWER_RELEASE_FEATURES_PARAMS) == 4 && sizeof(NVB0CC_CTRL_RESERVE_HWPM_LEGACY_PARAMS) == 1);
static_assert(sizeof(NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS) == 56 &&
              offsetof(NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS, pmaBufferSize) == 16 &&
              offsetof(NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS, hMemPmaBytesAvailable) == 24 &&
              offsetof(NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS, ctxsw) == 40 &&
              offsetof(NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS, pmaChannelIdx) == 44 &&
              offsetof(NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS, pmaBufferVA) == 48);
static_assert(sizeof(NVB0CC_CTRL_FREE_PMA_STREAM_PARAMS) == 4);
static_assert(sizeof(NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS) == 48 &&
              offsetof(NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS, bUpdateAvailableBytes) == 8 &&
              offsetof(NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS, bWait) == 9 &&
              offsetof(NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS, bytesAvailable) == 16 &&
              offsetof(NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS, pmaChannelIdx) == 40 &&
              offsetof(NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS, bOverflowStatus) == 44);
static_assert(sizeof(NVB0CC_CTRL_RESERVE_HES_PARAMS) == 8 && sizeof(NVB0CC_CTRL_RELEASE_HES_PARAMS) == 4);

// Registers tinygrad's ops_nv.py programs for PC sampling, read (never
// written) here. NV_PMC_BOOT_0, which RM's generic code reads on every GPU
// (gpu_access.c), is the control on both sets. NV_PTIMER_TIME_0 is a second
// control on Ampere only: the 595 headers do not place it on Blackwell.
struct Register {
  std::uint32_t offset;
  const char *what;
};
constexpr Register ampere_registers[] = {
    {0x000000, "NV_PMC_BOOT_0 (control)"},
    {0x009400, "NV_PTIMER_TIME_0 (control)"},
    {0x24a620, "PMASYS + 0x620, tinygrad writes 0x2000007"},
    {0x24a65c, "PMASYS + 0x65c, tinygrad writes 0xffffffff"},
    {0x244000, "PMAGPC + 0x0, tinygrad sets bit 8"},
    {0x419b04, "GR_GPC + 0x304, tinygrad's PC sampling enable"},
    {0x180508, "GPC 0 TPC 0 SM 0 + 0x108, tinygrad writes 0x20"},
};
constexpr Register blackwell_registers[] = {
    {0x000000, "NV_PMC_BOOT_0 (control)"},
    {0x2b1128, "PMASYS + 0x128, tinygrad writes 480"},
    {0x2b0a10, "PMAGPC + 0xa10, tinygrad writes 0x80000002"},
    {0x2b0a24, "PMAGPC + 0xa24, tinygrad writes 0x04000001"},
    {0x424304, "GR_GPC + 0x304, tinygrad's PC sampling enable"},
    {0x200908, "GPC 0 TPC 0 SM 0 + 0x108, tinygrad writes 0xa0"},
};
std::span<const Register> registers_of(const nerve_detail::Generation &g) {
  if (std::string_view(g.target) == "sm_120") return blackwell_registers;
  return ampere_registers;
}
constexpr std::uint8_t REG_OP_READ_32 = 0, REG_OP_TYPE_GLOBAL = 0;

const char *status_name(std::uint32_t status) {
  static const std::map<std::uint32_t, const char *> names = {
      {0x00, "NV_OK"},
      {0x1b, "NV_ERR_INSUFFICIENT_PERMISSIONS"},
      {0x1f, "NV_ERR_INVALID_ARGUMENT"},
      {0x22, "NV_ERR_INVALID_CLASS"},
      {0x24, "NV_ERR_INVALID_COMMAND"},
      {0x33, "NV_ERR_INVALID_OBJECT_HANDLE"},
      {0x36, "NV_ERR_INVALID_OBJECT_PARENT"},
      {0x38, "NV_ERR_INVALID_OPERATION"},
      {0x40, "NV_ERR_INVALID_STATE"},
      {0x56, "NV_ERR_NOT_SUPPORTED"},
      {0x57, "NV_ERR_OBJECT_NOT_FOUND"},
  };
  const auto found = names.find(status);
  return found == names.end() ? "(see nvstatuscodes.h)" : found->second;
}

std::string status_text(std::uint32_t status) {
  char hex[8];
  std::snprintf(hex, sizeof hex, "0x%02x", status);
  return std::string(hex) + " " + status_name(status);
}

std::string read_line_starting(const char *path, const char *prefix) {
  std::ifstream in(path);
  for (std::string line; std::getline(in, line);)
    if (line.rfind(prefix, 0) == 0) return line;
  return std::string(prefix) + " (not found in " + path + ")";
}

// Calls on Nerve's own client that report the driver's status instead of throwing.
struct Client {
  nerve_detail::Device &d;

  // Frees what it allocates unless `kept` is given, which then holds the handle.
  std::uint32_t alloc(std::uint32_t parent, std::uint32_t object_class, void *params, std::uint32_t *kept = nullptr) {
    abi::NVOS21_PARAMETERS p{};
    p.hRoot = d.root;
    p.hObjectParent = parent;
    p.hClass = object_class;
    p.pAllocParms = params;
    if (ioctl(d.ctl, _IOWR(abi::NV_IOCTL_MAGIC, abi::NV_ESC_RM_ALLOC, abi::NVOS21_PARAMETERS), &p) < 0)
      throw std::runtime_error("the allocation ioctl itself failed: " + std::string(std::strerror(errno)));
    if (p.status == 0) {
      if (kept) *kept = p.hObjectNew;
      else free(p.hObjectNew);
    }
    return p.status;
  }
  std::uint32_t free(std::uint32_t handle) {
    abi::NVOS00_PARAMETERS p{};
    p.hRoot = d.root;
    p.hObjectOld = handle;
    if (ioctl(d.ctl, _IOWR(abi::NV_IOCTL_MAGIC, abi::NV_ESC_RM_FREE, abi::NVOS00_PARAMETERS), &p) < 0)
      throw std::runtime_error("the free ioctl itself failed: " + std::string(std::strerror(errno)));
    return p.status;
  }
  std::uint32_t control(std::uint32_t object, std::uint32_t command, void *params, std::uint32_t bytes) {
    abi::NVOS54_PARAMETERS p{};
    p.hClient = d.root;
    p.hObject = object;
    p.cmd = command;
    p.params = params;
    p.paramsSize = bytes;
    if (ioctl(d.ctl, _IOWR(abi::NV_IOCTL_MAGIC, abi::NV_ESC_RM_CONTROL, abi::NVOS54_PARAMETERS), &p) < 0)
      throw std::runtime_error("the control ioctl itself failed: " + std::string(std::strerror(errno)));
    return p.status;
  }
};

void report(const char *route, const std::string &call, std::uint32_t status) {
  std::printf("%-30s %-70s %s\n", route, call.c_str(), status_text(status).c_str());
}

void report_registers(std::span<const Register> registers, std::span<const NV2080_CTRL_GPU_REG_OP> ops) {
  for (size_t i = 0; i < ops.size(); ++i)
    std::printf("    0x%06x %-50s regStatus 0x%02x value 0x%08x\n", ops[i].regOffset, registers[i].what, ops[i].regStatus,
                ops[i].regValueLo);
}

// One step of tinygrad's profiler bring-up and the control that undoes it.
struct Step {
  std::string name;
  std::function<std::uint32_t()> take;
  std::function<void()> show;              // prints outputs after a successful take
  const char *undo_name;                   // nullptr when there is nothing to undo
  std::function<std::uint32_t()> undo;
  bool pc_sampling;                        // false for RESERVE_HES, which is not PC sampling
  bool decides;                            // the verdict needs this step
};

// Walks tinygrad's order on a profiler object the driver handed out, releases
// what succeeded in reverse, frees the object, and returns the verdict.
std::string walk_sampler_path(Client &client, nerve_detail::Device &d, std::uint32_t profiler) {
  nerve_detail::Memory buffer = d.allocate_pinned(pma_buffer_bytes), bytes_available = d.allocate_notifier();
  auto control = [&](std::uint32_t command, void *params, std::uint32_t bytes) { return client.control(profiler, command, params, bytes); };

  NVB0CC_CTRL_POWER_REQUEST_FEATURES_PARAMS power{0, power_features_off, 0};
  NVB0CC_CTRL_POWER_RELEASE_FEATURES_PARAMS power_release{power_features_release};
  NVB0CC_CTRL_RESERVE_HWPM_LEGACY_PARAMS hwpm{0};
  NVB0CC_CTRL_ALLOC_PMA_STREAM_PARAMS stream{};
  stream.hMemPmaBuffer = buffer.handle;
  stream.pmaBufferSize = buffer.bytes;
  stream.hMemPmaBytesAvailable = bytes_available.handle;
  stream.pmaBufferVA = buffer.address;
  NVB0CC_CTRL_FREE_PMA_STREAM_PARAMS free_stream{};
  NVB0CC_CTRL_PMA_STREAM_UPDATE_GET_PUT_PARAMS get_put{};
  get_put.bUpdateAvailableBytes = 1;
  get_put.bWait = 0;
  NVB0CC_CTRL_RESERVE_HES_PARAMS hes{NVB0CC_CTRL_HES_CWD, 0};
  NVB0CC_CTRL_RELEASE_HES_PARAMS hes_release{NVB0CC_CTRL_HES_CWD};

  const Step steps[] = {
      {"POWER_REQUEST_FEATURES (ELCG, BLCG, ELPG, idle slowdown, VAT off)",
       [&] { return control(NVB0CC_CTRL_CMD_POWER_REQUEST_FEATURES, &power, sizeof power); },
       [&] { std::printf("    globalStatus 0x%x statusMask 0x%x\n", power.globalStatus, power.statusMask); },
       "POWER_RELEASE_FEATURES",
       [&] { return control(NVB0CC_CTRL_CMD_POWER_RELEASE_FEATURES, &power_release, sizeof power_release); }, true, false},
      {"ALLOC_PMA_STREAM (4 MiB pinned buffer, 4 KiB bytes-available buffer)",
       [&] { return control(NVB0CC_CTRL_CMD_ALLOC_PMA_STREAM, &stream, sizeof stream); },
       [&] {
         std::printf("    pmaChannelIdx %u pmaBufferVA 0x%llx\n", stream.pmaChannelIdx,
                     static_cast<unsigned long long>(stream.pmaBufferVA));
       },
       "FREE_PMA_STREAM",
       [&] {
         free_stream.pmaChannelIdx = stream.pmaChannelIdx;
         return control(NVB0CC_CTRL_CMD_FREE_PMA_STREAM, &free_stream, sizeof free_stream);
       },
       true, true},
      {"RESERVE_HWPM_LEGACY (ctxsw 0)", [&] { return control(NVB0CC_CTRL_CMD_RESERVE_HWPM_LEGACY, &hwpm, sizeof hwpm); }, {},
       "RELEASE_HWPM_LEGACY", [&] { return control(NVB0CC_CTRL_CMD_RELEASE_HWPM_LEGACY, nullptr, 0); }, true, false},
      {"RESERVE_PM_AREA_PC_SAMPLER", [&] { return control(NVB0CC_CTRL_CMD_RESERVE_PM_AREA_PC_SAMPLER, nullptr, 0); }, {},
       "RELEASE_PM_AREA_PC_SAMPLER", [&] { return control(NVB0CC_CTRL_CMD_RELEASE_PM_AREA_PC_SAMPLER, nullptr, 0); }, true, true},
      {"BIND_PM_RESOURCES", [&] { return control(NVB0CC_CTRL_CMD_BIND_PM_RESOURCES, nullptr, 0); }, {}, "UNBIND_PM_RESOURCES",
       [&] { return control(NVB0CC_CTRL_CMD_UNBIND_PM_RESOURCES, nullptr, 0); }, true, true},
      {"PMA_STREAM_UPDATE_GET_PUT (update available bytes, no wait)",
       [&] {
         get_put.pmaChannelIdx = stream.pmaChannelIdx;
         return control(NVB0CC_CTRL_CMD_PMA_STREAM_UPDATE_GET_PUT, &get_put, sizeof get_put);
       },
       [&] {
         std::printf("    bytesAvailable %llu bOverflowStatus %u\n", static_cast<unsigned long long>(get_put.bytesAvailable),
                     get_put.bOverflowStatus);
       },
       nullptr, {}, true, false},
      {"RESERVE_HES type CWD (not PC sampling)",
       [&] { return control(NVB0CC_CTRL_CMD_RESERVE_HES, &hes, sizeof hes); }, {}, "RELEASE_HES",
       [&] { return control(NVB0CC_CTRL_CMD_RELEASE_HES, &hes_release, sizeof hes_release); }, false, false},
  };

  std::vector<const Step *> held;
  std::string refused;
  bool reachable = true;
  for (const Step &step : steps) {
    const std::uint32_t status = step.take();
    report("PC sampler path", step.name, status);
    if (status == 0) {
      if (step.show) step.show();
      if (step.undo) held.push_back(&step);
      continue;
    }
    if (step.decides) reachable = false;
    if (step.pc_sampling) refused += (refused.empty() ? "" : ", ") + step.name.substr(0, step.name.find(' ')) + " (" + status_text(status) + ")";
  }
  for (auto step = held.rbegin(); step != held.rend(); ++step) report("PC sampler release", (*step)->undo_name, (*step)->undo());
  report("PC sampler release", "free MAXWELL_PROFILER_DEVICE", client.free(profiler));
  d.release(bytes_available);
  d.release(buffer);

  if (reachable)
    return std::string("PC sampler reserved, streamed and bound ") + (geteuid() ? "without root" : "as root") + " on this GPU";
  return "PC sampler not reachable: the driver refused " + refused;
}
}

int main() {
  NerveContext context = NerveContext::create(0);
  nerve_detail::Device &d = *context.state;
  Client client{d};

  std::printf("device %s, driver %s, euid %u\n", d.name.c_str(), d.driver.c_str(), geteuid());
  std::printf("%s\n", read_line_starting("/proc/self/status", "CapEff").c_str());
  std::printf("%s\n", read_line_starting("/proc/driver/nvidia/params", "RmProfilingAdminOnly").c_str());
  std::printf("Nerve handles: client 0x%x subdevice 0x%x channel group 0x%x compute channel 0x%x debugger 0x%x\n\n",
              d.root, d.subdevice, d.group, d.compute.handle, d.debugger);

  abi::NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS count{};
  client.control(d.device, abi::NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &count, sizeof count);
  std::vector<std::uint32_t> classes(count.numClasses);
  abi::NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS list{count.numClasses, classes.data()};
  report("class list", "GPU_GET_CLASSLIST on the device", client.control(d.device, abi::NV0080_CTRL_CMD_GPU_GET_CLASSLIST, &list, sizeof list));
  for (std::uint32_t c : {GF100_PROFILER, MAXWELL_PROFILER_CONTEXT, MAXWELL_PROFILER_DEVICE})
    std::printf("    class 0x%04x %s\n", c, std::find(classes.begin(), classes.end(), c) != classes.end() ? "listed" : "not listed");
  std::printf("\n");

  NVB2CC_ALLOC_PARAMETERS tinygrads{d.root, d.group}, device_wide{0, 0};
  std::uint32_t profiler = 0;
  const std::uint32_t allocated = client.alloc(d.subdevice, MAXWELL_PROFILER_DEVICE, &tinygrads, &profiler);
  report("profiler object", "MAXWELL_PROFILER_DEVICE on the subdevice, target = channel group", allocated);
  std::string verdict = "PC sampler not reachable: the kernel module refused MAXWELL_PROFILER_DEVICE (" + status_text(allocated) + ")";
  if (allocated == 0) {
    try {
      verdict = walk_sampler_path(client, d, profiler);
    } catch (const std::exception &e) {
      report("PC sampler release", "free MAXWELL_PROFILER_DEVICE", client.free(profiler));
      verdict = std::string("probe could not finish the PC sampler path: ") + e.what();
    }
  }
  report("profiler object", "MAXWELL_PROFILER_DEVICE on the subdevice, no target", client.alloc(d.subdevice, MAXWELL_PROFILER_DEVICE, &device_wide));
  report("profiler object", "MAXWELL_PROFILER_DEVICE on the device (a parent it refuses)", client.alloc(d.device, MAXWELL_PROFILER_DEVICE, &tinygrads));
  NVB1CC_ALLOC_PARAMETERS on_subdevice{d.subdevice};
  report("profiler object", "MAXWELL_PROFILER_CONTEXT on the channel group", client.alloc(d.group, MAXWELL_PROFILER_CONTEXT, &on_subdevice));
  report("profiler object", "MAXWELL_PROFILER_CONTEXT on the compute channel", client.alloc(d.compute.handle, MAXWELL_PROFILER_CONTEXT, &on_subdevice));
  report("profiler object", "GF100_PROFILER on the subdevice", client.alloc(d.subdevice, GF100_PROFILER, nullptr));
  report("profiler object", "GF100_PROFILER on the channel group", client.alloc(d.group, GF100_PROFILER, nullptr));
  std::printf("\n");

  for (auto [object, name] : {std::pair{d.subdevice, "subdevice"}, std::pair{d.group, "channel group"}, std::pair{d.debugger, "debugger"}})
    report("profiler control elsewhere", std::string("RESERVE_PM_AREA_PC_SAMPLER on the ") + name,
           client.control(object, NVB0CC_CTRL_CMD_RESERVE_PM_AREA_PC_SAMPLER, nullptr, 0));
  std::printf("\n");

  const std::span<const Register> registers = registers_of(*d.generation);
  auto read_ops = [&] {
    std::vector<NV2080_CTRL_GPU_REG_OP> ops(registers.size());
    for (size_t i = 0; i < ops.size(); ++i) {
      ops[i].regOp = REG_OP_READ_32;
      ops[i].regType = REG_OP_TYPE_GLOBAL;
      ops[i].regOffset = registers[i].offset;
      ops[i].regAndNMaskLo = 0xffffffff;
    }
    return ops;
  };
  auto debugger_ops = std::make_unique<NV83DE_CTRL_DEBUG_EXEC_REG_OPS_PARAMS>();
  debugger_ops->bNonTransactional = 1;
  debugger_ops->regOpCount = static_cast<std::uint32_t>(registers.size());
  const auto ops = read_ops();
  std::copy(ops.begin(), ops.end(), debugger_ops->regOps);
  report("register reads", "DEBUG_EXEC_REG_OPS on Nerve's debugger, non-transactional",
         client.control(d.debugger, NV83DE_CTRL_CMD_DEBUG_EXEC_REG_OPS, debugger_ops.get(), sizeof *debugger_ops));
  report_registers(registers, {debugger_ops->regOps, registers.size()});

  auto subdevice_ops = read_ops();
  NV2080_CTRL_GPU_EXEC_REG_OPS_PARAMS on_the_subdevice{};
  on_the_subdevice.bNonTransactional = 1;
  on_the_subdevice.regOpCount = static_cast<std::uint32_t>(subdevice_ops.size());
  on_the_subdevice.regOps = subdevice_ops.data();
  report("register reads", "GPU_EXEC_REG_OPS on the subdevice, non-transactional",
         client.control(d.subdevice, NV2080_CTRL_CMD_GPU_EXEC_REG_OPS, &on_the_subdevice, sizeof on_the_subdevice));
  report_registers(registers, subdevice_ops);

  std::printf("\nverdict: %s\n", verdict.c_str());
  return 0;
}
