#ifndef NERVE_ABI_HPP
#define NERVE_ABI_HPP

// The part of the NVIDIA kernel module's user interface this backend calls:
// resource manager (RM) escapes on /dev/nvidiactl and /dev/nvidiaN, UVM
// ioctls on /dev/nvidia-uvm, channel methods, and the Blackwell launch
// descriptor. Names, layouts and values are NVIDIA's, transcribed from
// open-gpu-kernel-modules 595.99.02 (nvos.h, nv-ioctl.h, uvm_ioctl.h, the
// class and control headers) and from clcec0qmd.h; every size below was
// checked against those headers. The interface is not stable across driver
// branches, so nerve_availability() accepts only the branches listed in
// device.cpp.
//
// Copyright (c) NVIDIA CORPORATION. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.

#include <cstdint>

namespace nvidia_abi {
using NvHandle = std::uint32_t;
using NvP64 = void *;

// ioctl(fd, _IOWR('F', escape, parameters)).
inline constexpr char NV_IOCTL_MAGIC = 'F';
inline constexpr unsigned NV_ESC_CARD_INFO = 200, NV_ESC_REGISTER_FD = 201;
inline constexpr unsigned NV_ESC_RM_ALLOC_MEMORY = 0x27, NV_ESC_RM_FREE = 0x29, NV_ESC_RM_CONTROL = 0x2a,
                          NV_ESC_RM_ALLOC = 0x2b, NV_ESC_RM_MAP_MEMORY = 0x4e, NV_ESC_RM_MAP_MEMORY_DMA = 0x57;

struct NVOS00_PARAMETERS { // free
  NvHandle hRoot, hObjectParent, hObjectOld;
  std::uint32_t status;
};
struct NVOS02_PARAMETERS { // allocate memory from a description
  NvHandle hRoot, hObjectParent, hObjectNew;
  std::uint32_t hClass, flags;
  alignas(8) NvP64 pMemory;
  std::uint64_t limit;
  std::uint32_t status;
};
struct nv_ioctl_nvos02_parameters_with_fd {
  NVOS02_PARAMETERS params;
  int fd;
};
struct NVOS21_PARAMETERS { // allocate an object
  NvHandle hRoot, hObjectParent, hObjectNew;
  std::uint32_t hClass;
  NvP64 pAllocParms;
  std::uint32_t paramsSize, status;
};
struct NVOS33_PARAMETERS { // map memory into the process
  NvHandle hClient, hDevice, hMemory;
  alignas(8) std::uint64_t offset;
  std::uint64_t length;
  NvP64 pLinearAddress;
  std::uint32_t status, flags;
};
struct nv_ioctl_nvos33_parameters_with_fd {
  NVOS33_PARAMETERS params;
  int fd;
};
struct NVOS46_PARAMETERS { // map memory into a GPU virtual range
  NvHandle hClient, hDevice, hDma, hMemory;
  std::uint64_t offset, length;
  std::uint32_t flags, flags2, kindOverride;
  alignas(8) std::uint64_t dmaOffset;
  std::uint32_t status;
};
struct NVOS54_PARAMETERS { // control
  NvHandle hClient, hObject;
  std::uint32_t cmd, flags;
  NvP64 params;
  std::uint32_t paramsSize, status;
};
struct nv_ioctl_card_info_t {
  std::uint8_t valid;
  struct {
    std::uint32_t domain;
    std::uint8_t bus, slot, function;
    std::uint16_t vendor_id, device_id;
  } pci_info;
  std::uint32_t gpu_id;
  std::uint16_t interrupt_line;
  alignas(8) std::uint64_t reg_address;
  std::uint64_t reg_size, fb_address, fb_size;
  std::uint32_t minor_number;
  std::uint8_t dev_name[10];
};
struct nv_ioctl_register_fd_t {
  int ctl_fd;
};
static_assert(sizeof(NVOS00_PARAMETERS) == 16 && sizeof(NVOS02_PARAMETERS) == 48 && sizeof(NVOS21_PARAMETERS) == 32);
static_assert(sizeof(NVOS33_PARAMETERS) == 48 && sizeof(NVOS46_PARAMETERS) == 64 && sizeof(NVOS54_PARAMETERS) == 32);
static_assert(sizeof(nv_ioctl_nvos02_parameters_with_fd) == 56 && sizeof(nv_ioctl_nvos33_parameters_with_fd) == 56);
static_assert(sizeof(nv_ioctl_card_info_t) == 72 && sizeof(nv_ioctl_register_fd_t) == 4);

// Classes.
inline constexpr std::uint32_t NV01_ROOT_CLIENT = 0x41, NV01_DEVICE_0 = 0x80, NV20_SUBDEVICE_0 = 0x2080,
                               NV01_MEMORY_VIRTUAL = 0x70, NV01_MEMORY_SYSTEM = 0x3e, NV1_MEMORY_USER = 0x40,
                               NV01_MEMORY_SYSTEM_OS_DESCRIPTOR = 0x71, FERMI_VASPACE_A = 0x90f1,
                               KEPLER_CHANNEL_GROUP_A = 0xa06c, FERMI_CONTEXT_SHARE_A = 0x9067,
                               BLACKWELL_CHANNEL_GPFIFO_A = 0xc96f, HOPPER_USERMODE_A = 0xc661,
                               BLACKWELL_COMPUTE_B = 0xcec0, BLACKWELL_DMA_COPY_B = 0xcab5;

// Allocation parameters.
struct NV0080_ALLOC_PARAMETERS {
  std::uint32_t deviceId;
  NvHandle hClientShare, hTargetClient, hTargetDevice;
  std::uint32_t flags;
  alignas(8) std::uint64_t vaSpaceSize;
  std::uint64_t vaStartInternal, vaLimitInternal;
  std::uint32_t vaMode;
};
struct NV2080_ALLOC_PARAMETERS {
  std::uint32_t subDeviceId;
};
struct NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS {
  std::uint64_t offset, limit;
  NvHandle hVASpace;
};
struct NV_MEMORY_ALLOCATION_PARAMS {
  std::uint32_t owner, type, flags, width, height;
  std::int32_t pitch;
  std::uint32_t attr, attr2, format, comprCovg, zcullCovg;
  alignas(8) std::uint64_t rangeLo;
  std::uint64_t rangeHi, size, alignment, offset, limit;
  NvP64 address;
  std::uint32_t ctagOffset;
  NvHandle hVASpace;
  std::uint32_t internalflags, tag;
  std::int32_t numaNode;
};
struct NV_VASPACE_ALLOCATION_PARAMETERS {
  std::uint32_t index, flags;
  std::uint64_t vaSize, vaStartInternal, vaLimitInternal;
  std::uint32_t bigPageSize;
  alignas(8) std::uint64_t vaBase;
  std::uint32_t pasid;
};
struct NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS {
  NvHandle hObjectError, hObjectEccError, hVASpace;
  std::uint32_t engineType;
  std::uint8_t bIsCallingContextVgpuPlugin;
};
struct NV_CTXSHARE_ALLOCATION_PARAMETERS {
  NvHandle hVASpace;
  std::uint32_t flags, subctxId;
};
struct NV_CHANNEL_ALLOC_PARAMS {
  NvHandle hObjectError, hObjectBuffer;
  std::uint64_t gpFifoOffset;
  std::uint32_t gpFifoEntries, flags;
  NvHandle hContextShare, hVASpace;
  NvHandle hUserdMemory[8];
  std::uint64_t userdOffset[8];
  std::uint32_t engineType;
  std::uint32_t unused[59]; // fields this backend leaves zero
};
static_assert(sizeof(NV0080_ALLOC_PARAMETERS) == 56 && sizeof(NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS) == 24);
static_assert(sizeof(NV_MEMORY_ALLOCATION_PARAMS) == 128 && sizeof(NV_VASPACE_ALLOCATION_PARAMETERS) == 56);
static_assert(sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS) == 20 && sizeof(NV_CTXSHARE_ALLOCATION_PARAMETERS) == 12);
static_assert(sizeof(NV_CHANNEL_ALLOC_PARAMS) == 368 && sizeof(NV2080_ALLOC_PARAMETERS) == 4);

inline constexpr std::uint32_t NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED = 0x8,
                               NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING = 0x40,
                               NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC = 0x1, NV2080_ENGINE_TYPE_GRAPHICS = 0x1;
// NV_MEMORY_ALLOCATION_PARAMS, fields already shifted into place.
inline constexpr std::uint32_t NVOS32_TYPE_IMAGE = 0, NVOS32_TYPE_NOTIFIER = 13;
inline constexpr std::uint32_t NVOS32_ALLOC_FLAGS_IGNORE_BANK_PLACEMENT = 0x1, NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE = 0x100,
                               NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED = 0x4000,
                               NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED = 0x8000, NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM = 0x10000;
inline constexpr std::uint32_t NVOS32_ATTR_PAGE_SIZE_HUGE = 3u << 23, NVOS32_ATTR_LOCATION_PCI = 1u << 25,
                               NVOS32_ATTR_PHYSICALITY_CONTIGUOUS = 2u << 27,
                               NVOS32_ATTR_PHYSICALITY_ALLOW_NONCONTIGUOUS = 3u << 27;
inline constexpr std::uint32_t NVOS32_ATTR2_ZBC_PREFER_NO_ZBC = 1, NVOS32_ATTR2_GPU_CACHEABLE_YES = 1u << 2,
                               NVOS32_ATTR2_GPU_CACHEABLE_NO = 2u << 2, NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB = 1u << 20;
inline constexpr std::uint32_t NVOS02_FLAGS_PHYSICALITY_NONCONTIGUOUS = 1u << 4, NVOS02_FLAGS_COHERENCY_CACHED = 1u << 12,
                               NVOS02_FLAGS_MAPPING_NO_MAP = 1u << 30;
inline constexpr std::uint32_t NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED = 2u << 23;
inline constexpr std::uint32_t NVOS46_FLAGS_CACHE_SNOOP_ENABLE = 1u << 4, NVOS46_FLAGS_PAGE_SIZE_4KB = 1u << 8,
                               NVOS46_FLAGS_DMA_OFFSET_FIXED_TRUE = 1u << 15;

// Controls.
inline constexpr std::uint32_t NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION_V2 = 0x13e, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 = 0x205,
                               NV0080_CTRL_CMD_GPU_GET_CLASSLIST = 0x800201, NV2080_CTRL_CMD_GPU_GET_NAME_STRING = 0x20800110,
                               NV2080_CTRL_CMD_GPU_GET_GID_INFO = 0x2080014a, NV2080_CTRL_CMD_PERF_BOOST = 0x2080200a,
                               NV2080_CTRL_CMD_GR_GET_INFO = 0x20801201, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE = 0xa06c0101,
                               NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN = 0xc36f0108;
struct NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_V2_PARAMS {
  char driverVersionBuffer[256], versionBuffer[256], driverBranch[256], titleBuffer[256];
  std::uint32_t changelistNumber, officialChangelistNumber;
};
struct NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS {
  std::uint32_t gpuId, gpuFlags, deviceInstance, subDeviceInstance, sliStatus, boardId, gpuInstance;
  std::int32_t numaId;
};
struct NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS {
  std::uint32_t numClasses;
  alignas(8) NvP64 classList;
};
struct NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS {
  std::uint32_t gpuNameStringFlags;
  char ascii[64];
};
struct NV2080_CTRL_GPU_GET_GID_INFO_PARAMS {
  std::uint32_t index, flags, length;
  std::uint8_t data[256];
};
inline constexpr std::uint32_t NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY = 0x2;
struct NV2080_CTRL_PERF_BOOST_PARAMS {
  std::uint32_t flags, duration;
};
// CUDA_YES, CUDA_PRIORITY_HIGH and CMD_BOOST_TO_MAX: what libcuda asks for.
inline constexpr std::uint32_t NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_MAX = (1u << 4) | (1u << 6) | 2u;
struct NV2080_CTRL_GR_INFO {
  std::uint32_t index, data;
};
struct NV2080_CTRL_GR_GET_INFO_PARAMS {
  std::uint32_t grInfoListSize;
  alignas(8) NvP64 grInfoList;
  struct {
    std::uint32_t flags;
    alignas(8) std::uint64_t route;
  } grRouteInfo;
};
inline constexpr std::uint32_t NV2080_CTRL_GR_INFO_INDEX_SM_VERSION = 0xc, NV2080_CTRL_GR_INFO_INDEX_MAX_WARPS_PER_SM = 0xd,
                               NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_GPCS = 0x14,
                               NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_TPC_PER_GPC = 0x17,
                               NV2080_CTRL_GR_INFO_INDEX_LITTER_NUM_SM_PER_TPC = 0x20;
struct NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS {
  std::uint8_t bEnable, bSkipSubmit, bSkipEnable;
};
struct NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS {
  std::uint32_t workSubmitToken;
};
static_assert(sizeof(NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_V2_PARAMS) == 1032);
static_assert(sizeof(NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS) == 32 && sizeof(NV0080_CTRL_GPU_GET_CLASSLIST_PARAMS) == 16);
static_assert(sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS) == 68 && sizeof(NV2080_CTRL_GPU_GET_GID_INFO_PARAMS) == 268);
static_assert(sizeof(NV2080_CTRL_GR_GET_INFO_PARAMS) == 32 && sizeof(NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS) == 3);
static_assert(sizeof(NV2080_CTRL_PERF_BOOST_PARAMS) == 8 && sizeof(NV2080_CTRL_GR_INFO) == 8);
static_assert(sizeof(NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS) == 4);

// UVM: ioctl(fd, command, parameters), with the status in rmStatus.
inline constexpr unsigned long UVM_INITIALIZE = 0x30000001, UVM_REGISTER_GPU_VASPACE = 25, UVM_REGISTER_CHANNEL = 27,
                               UVM_MAP_EXTERNAL_ALLOCATION = 33, UVM_FREE = 34, UVM_REGISTER_GPU = 37,
                               UVM_CREATE_EXTERNAL_RANGE = 73, UVM_MM_INITIALIZE = 75;
struct NvProcessorUuid {
  std::uint8_t uuid[16];
};
struct UVM_INITIALIZE_PARAMS {
  std::uint64_t flags;
  std::uint32_t rmStatus;
};
struct UVM_MM_INITIALIZE_PARAMS {
  std::int32_t uvmFd;
  std::uint32_t rmStatus;
};
struct UVM_REGISTER_GPU_PARAMS {
  NvProcessorUuid gpu_uuid;
  std::uint8_t numaEnabled;
  std::int32_t numaNodeId, rmCtrlFd;
  NvHandle hClient, hSmcPartRef;
  std::uint32_t rmStatus;
};
struct UVM_REGISTER_GPU_VASPACE_PARAMS {
  NvProcessorUuid gpuUuid;
  std::int32_t rmCtrlFd;
  NvHandle hClient, hVaSpace;
  std::uint32_t rmStatus;
};
struct UVM_REGISTER_CHANNEL_PARAMS {
  NvProcessorUuid gpuUuid;
  std::int32_t rmCtrlFd;
  NvHandle hClient, hChannel;
  alignas(8) std::uint64_t base;
  std::uint64_t length;
  std::uint32_t rmStatus;
};
struct UVM_CREATE_EXTERNAL_RANGE_PARAMS {
  std::uint64_t base, length;
  std::uint32_t rmStatus;
};
struct UvmGpuMappingAttributes {
  NvProcessorUuid gpuUuid;
  std::uint32_t gpuMappingType, gpuCachingType, gpuFormatType, gpuElementBits, gpuCompressionType;
};
inline constexpr std::uint32_t UvmGpuMappingTypeReadWriteAtomic = 1;
struct UVM_MAP_EXTERNAL_ALLOCATION_PARAMS {
  std::uint64_t base, length, offset;
  UvmGpuMappingAttributes perGpuAttributes[256];
  std::uint64_t gpuAttributesCount;
  std::int32_t rmCtrlFd;
  NvHandle hClient, hMemory;
  std::uint32_t rmStatus;
};
struct UVM_FREE_PARAMS {
  std::uint64_t base;
  std::uint32_t rmStatus;
};
static_assert(sizeof(UVM_REGISTER_GPU_PARAMS) == 40 && sizeof(UVM_REGISTER_GPU_VASPACE_PARAMS) == 32);
static_assert(sizeof(UVM_REGISTER_CHANNEL_PARAMS) == 56 && sizeof(UVM_CREATE_EXTERNAL_RANGE_PARAMS) == 24);
static_assert(sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS) == 9264 && sizeof(UVM_FREE_PARAMS) == 16);
static_assert(sizeof(UVM_INITIALIZE_PARAMS) == 16 && sizeof(UVM_MM_INITIALIZE_PARAMS) == 8 && sizeof(UvmGpuMappingAttributes) == 36);

// What RM writes into a channel's error notifier.
struct NvNotification {
  std::uint64_t timeStamp;
  std::uint32_t info32;
  std::uint16_t info16, status;
};
static_assert(sizeof(NvNotification) == 16);

// Channel. USERD is 0x200 bytes with GPPut, the index after the last GPFIFO
// entry to run, at 0x8c; the work submit token goes to the usermode region's
// doorbell register.
inline constexpr std::uint32_t USERD_GPPUT = 0x8c, USERMODE_DOORBELL = 0x90, USERMODE_BYTES = 0x10000;
// A GPFIFO entry runs `words` 32 bit words at a GPU address.
constexpr std::uint64_t gpfifo_entry(std::uint64_t address, std::uint32_t words) {
  return address | (std::uint64_t(words) << 42) | (1ull << 41);
}
// The header of `count` consecutive method writes starting at `method`.
constexpr std::uint32_t method_header(std::uint32_t subchannel, std::uint32_t method, std::uint32_t count) {
  return (2u << 28) | (count << 16) | (subchannel << 13) | (method >> 2);
}
inline constexpr std::uint32_t SUBCHANNEL_HOST = 0, SUBCHANNEL_COMPUTE = 1, SUBCHANNEL_COPY = 4;
inline constexpr std::uint32_t SET_OBJECT = 0x0;
// Host: address low, address high (40 bit addresses), payload low, payload high, execute.
inline constexpr std::uint32_t NVC56F_SEM_ADDR_LO = 0x5c;
inline constexpr std::uint32_t NVC56F_SEM_EXECUTE_RELEASE_WFI = 1u | (1u << 20); // release once the channel idles
// Compute.
inline constexpr std::uint32_t NVC6C0_SET_SHADER_SHARED_MEMORY_WINDOW_A = 0x2a0, NVC6C0_SEND_PCAS_A = 0x2b4,
                               NVC6C0_SEND_SIGNALING_PCAS2_B = 0x2c0, NVC6C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A = 0x2e4,
                               NVC6C0_SET_SHADER_LOCAL_MEMORY_A = 0x790, NVC6C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A = 0x7b0;
inline constexpr std::uint32_t NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE = 0x9;
// Drops what the GPU cached of instructions, global data and constants.
inline constexpr std::uint32_t NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI = 0x1698;
inline constexpr std::uint32_t NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_ALL = 1u | (1u << 4) | (1u << 12);
// Copy: source high, source low, destination high, destination low at
// OFFSET_IN_UPPER; LINE_LENGTH_IN is followed by LINE_COUNT.
inline constexpr std::uint32_t NVC6B5_SET_SEMAPHORE_A = 0x240, NVC6B5_LAUNCH_DMA = 0x300, NVC6B5_OFFSET_IN_UPPER = 0x400,
                               NVC6B5_LINE_LENGTH_IN = 0x418;
inline constexpr std::uint32_t NVC6B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED = 2, NVC6B5_LAUNCH_DMA_FLUSH_ENABLE = 1u << 2,
                               NVC6B5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD = 1u << 3,
                               NVC6B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH = 1u << 7,
                               NVC6B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH = 1u << 8;

// The Blackwell launch descriptor (queue meta data, version 5.0): 0x60 words
// of bit fields, given as {high bit, low bit}.
namespace qmd {
struct Field {
  unsigned high, low;
};
inline constexpr unsigned words = 0x60;
inline constexpr Field QMD_GROUP_ID{149, 144}, QMD_TYPE{153, 151}, RELEASE0_ENABLE{288, 288},
    RELEASE0_STRUCTURE_SIZE{290, 289}, DEPENDENT_QMD0_ENABLE{336, 336}, DEPENDENT_QMD0_ACTION{339, 337},
    DEPENDENT_QMD0_PREFETCH{340, 340}, DEPENDENT_QMD0_POINTER{415, 384}, SASS_VERSION{455, 448},
    API_VISIBLE_CALL_LIMIT{456, 456}, SAMPLER_INDEX{457, 457}, QMD_MAJOR_VERSION{471, 468},
    INVALIDATE_SHADER_DATA_CACHE{475, 475}, RELEASE_SEMAPHORE0_ADDR_LOWER{511, 480},
    RELEASE_SEMAPHORE0_ADDR_UPPER{536, 512}, RELEASE_SEMAPHORE0_PAYLOAD_LOWER{575, 544}, CWD_MEMBAR_TYPE{625, 624},
    PROGRAM_ADDRESS_LOWER_SHIFTED4{1055, 1024}, PROGRAM_ADDRESS_UPPER_SHIFTED4{1076, 1056},
    PROGRAM_PREFETCH_SIZE{1085, 1077}, CTA_THREAD_DIMENSION0{1103, 1088}, CTA_THREAD_DIMENSION1{1119, 1104},
    CTA_THREAD_DIMENSION2{1127, 1120}, REGISTER_COUNT{1136, 1128}, BARRIER_COUNT{1141, 1137},
    SHARED_MEMORY_SIZE_SHIFTED7{1162, 1152}, MIN_SM_CONFIG_SHARED_MEM_SIZE{1168, 1163},
    MAX_SM_CONFIG_SHARED_MEM_SIZE{1174, 1169}, TARGET_SM_CONFIG_SHARED_MEM_SIZE{1180, 1175},
    SHADER_LOCAL_MEMORY_HIGH_SIZE_SHIFTED4{1215, 1200}, GRID_WIDTH{1279, 1248}, GRID_HEIGHT{1295, 1280},
    GRID_DEPTH{1327, 1312}, PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED{1919, 1888},
    PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED{1936, 1920};
// Constant buffers 0 to 7.
inline constexpr unsigned constant_buffers = 8;
constexpr Field CONSTANT_BUFFER_ADDR_LOWER_SHIFTED6(unsigned i) { return {1375 + i * 64, 1344 + i * 64}; }
constexpr Field CONSTANT_BUFFER_ADDR_UPPER_SHIFTED6(unsigned i) { return {1394 + i * 64, 1376 + i * 64}; }
constexpr Field CONSTANT_BUFFER_SIZE_SHIFTED4(unsigned i) { return {1407 + i * 64, 1395 + i * 64}; }
constexpr Field CONSTANT_BUFFER_VALID(unsigned i) { return {1856 + i * 4, 1856 + i * 4}; }
constexpr Field CONSTANT_BUFFER_INVALIDATE(unsigned i) { return {1859 + i * 4, 1859 + i * 4}; }
inline constexpr std::uint32_t QMD_TYPE_GRID_CTA = 2, RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD = 1,
                               DEPENDENT_QMD_ACTION_QMD_SCHEDULE = 1, CWD_MEMBAR_TYPE_L1_SYSMEMBAR = 1,
                               CWD_MEMBAR_TYPE_L1_MEMBAR = 3;
}
}

#endif
