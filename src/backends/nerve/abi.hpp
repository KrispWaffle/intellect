#ifndef NERVE_ABI_HPP
#define NERVE_ABI_HPP

// Names, layouts and values are NVIDIA's, transcribed from
// open-gpu-kernel-modules 595.99.02 (nvos.h, nv-ioctl.h, uvm_ioctl.h, the
// class and control headers) and from clc6c0qmd.h and clcec0qmd.h, and
// checked at 575.57.08. A comment marks each structure that differs there.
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
#include <span>

namespace nvidia_abi {
using NvHandle = std::uint32_t;
using NvP64 = void *;

inline constexpr char NV_IOCTL_MAGIC = 'F';
inline constexpr unsigned NV_ESC_CARD_INFO = 200, NV_ESC_REGISTER_FD = 201;
inline constexpr unsigned NV_ESC_RM_ALLOC_MEMORY = 0x27, NV_ESC_RM_FREE = 0x29, NV_ESC_RM_CONTROL = 0x2a,
                          NV_ESC_RM_ALLOC = 0x2b, NV_ESC_RM_MAP_MEMORY = 0x4e;

struct NVOS00_PARAMETERS {
  NvHandle hRoot, hObjectParent, hObjectOld;
  std::uint32_t status;
};
struct NVOS02_PARAMETERS {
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
struct NVOS21_PARAMETERS {
  NvHandle hRoot, hObjectParent, hObjectNew;
  std::uint32_t hClass;
  NvP64 pAllocParms;
  std::uint32_t paramsSize, status;
};
struct NVOS33_PARAMETERS {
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
struct NVOS54_PARAMETERS {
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
static_assert(sizeof(NVOS33_PARAMETERS) == 48 && sizeof(NVOS54_PARAMETERS) == 32);
static_assert(sizeof(nv_ioctl_nvos02_parameters_with_fd) == 56 && sizeof(nv_ioctl_nvos33_parameters_with_fd) == 56);
static_assert(sizeof(nv_ioctl_card_info_t) == 72 && sizeof(nv_ioctl_register_fd_t) == 4);

inline constexpr std::uint32_t NV_ERR_NO_MEMORY = 0x51, NV_WARN_NOTHING_TO_DO = 0x10006;
inline constexpr std::uint32_t NV01_ROOT_CLIENT = 0x41, NV01_DEVICE_0 = 0x80, NV20_SUBDEVICE_0 = 0x2080,
                               NV01_MEMORY_SYSTEM = 0x3e, NV1_MEMORY_USER = 0x40,
                               NV01_MEMORY_SYSTEM_OS_DESCRIPTOR = 0x71, FERMI_VASPACE_A = 0x90f1,
                               KEPLER_CHANNEL_GROUP_A = 0xa06c, FERMI_CONTEXT_SHARE_A = 0x9067;
inline constexpr std::uint32_t TURING_USERMODE_A = 0xc461, AMPERE_CHANNEL_GPFIFO_A = 0xc56f, AMPERE_COMPUTE_B = 0xc7c0,
                               AMPERE_DMA_COPY_B = 0xc7b5, ADA_COMPUTE_A = 0xc9c0, HOPPER_USERMODE_A = 0xc661,
                               BLACKWELL_CHANNEL_GPFIFO_A = 0xc96f, BLACKWELL_COMPUTE_B = 0xcec0,
                               BLACKWELL_DMA_COPY_B = 0xcab5;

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
// 575 ends before pasid, at 48 bytes. RM copies as many bytes as its own
// layout has, so 575 reads the same fields from this one.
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
  std::uint32_t unused[59];
};
static_assert(sizeof(NV0080_ALLOC_PARAMETERS) == 56);
static_assert(sizeof(NV_MEMORY_ALLOCATION_PARAMS) == 128 && sizeof(NV_VASPACE_ALLOCATION_PARAMETERS) == 56);
static_assert(sizeof(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS) == 20 && sizeof(NV_CTXSHARE_ALLOCATION_PARAMETERS) == 12);
static_assert(sizeof(NV_CHANNEL_ALLOC_PARAMS) == 368 && sizeof(NV2080_ALLOC_PARAMETERS) == 4);

inline constexpr std::uint32_t NV_VASPACE_ALLOCATION_FLAGS_IS_EXTERNALLY_OWNED = 0x8,
                               NV_VASPACE_ALLOCATION_FLAGS_ENABLE_PAGE_FAULTING = 0x40,
                               NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC = 0x1, NV2080_ENGINE_TYPE_GRAPHICS = 0x1;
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
// RM accepts only its own size of a control's parameters. 575 still has
// room for a UTF-16 copy of the name, which 595 dropped.
struct NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS {
  std::uint32_t gpuNameStringFlags;
  char ascii[64];
};
struct NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS_575 {
  std::uint32_t gpuNameStringFlags;
  union {
    char ascii[64];
    std::uint16_t unicode[64];
  };
};
struct NV2080_CTRL_GPU_GET_GID_INFO_PARAMS {
  std::uint32_t index, flags, length;
  std::uint8_t data[256];
};
inline constexpr std::uint32_t NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY = 0x2;
struct NV2080_CTRL_PERF_BOOST_PARAMS {
  std::uint32_t flags, duration;
};
inline constexpr std::uint32_t NV2080_CTRL_PERF_BOOST_FLAGS_CMD_BOOST_TO_MAX = 2u, NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_YES = 1u << 4,
                               NV2080_CTRL_PERF_BOOST_FLAGS_CUDA_PRIORITY_HIGH = 1u << 6,
                               NV2080_CTRL_PERF_BOOST_DURATION_INFINITE = 0xffffffff;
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
static_assert(sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS) == 68 && sizeof(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS_575) == 132);
static_assert(sizeof(NV2080_CTRL_GPU_GET_GID_INFO_PARAMS) == 268);
static_assert(sizeof(NV2080_CTRL_GR_GET_INFO_PARAMS) == 32 && sizeof(NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS) == 3);
static_assert(sizeof(NV2080_CTRL_PERF_BOOST_PARAMS) == 8 && sizeof(NV2080_CTRL_GR_INFO) == 8);
static_assert(sizeof(NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS) == 4);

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
// UVM copies its own size of every parameter block. 575 also takes the
// range's length, which 595 dropped.
struct UVM_FREE_PARAMS {
  std::uint64_t base;
  std::uint32_t rmStatus;
};
struct UVM_FREE_PARAMS_575 {
  std::uint64_t base, length;
  std::uint32_t rmStatus;
};
static_assert(sizeof(UVM_REGISTER_GPU_PARAMS) == 40 && sizeof(UVM_REGISTER_GPU_VASPACE_PARAMS) == 32);
static_assert(sizeof(UVM_REGISTER_CHANNEL_PARAMS) == 56 && sizeof(UVM_CREATE_EXTERNAL_RANGE_PARAMS) == 24);
static_assert(sizeof(UVM_MAP_EXTERNAL_ALLOCATION_PARAMS) == 9264 && sizeof(UVM_FREE_PARAMS) == 16 && sizeof(UVM_FREE_PARAMS_575) == 24);
static_assert(sizeof(UVM_INITIALIZE_PARAMS) == 16 && sizeof(UVM_MM_INITIALIZE_PARAMS) == 8 && sizeof(UvmGpuMappingAttributes) == 36);

inline constexpr std::uint32_t GT200_DEBUGGER = 0x83de, NV83DE_CTRL_CMD_DEBUG_READ_MMU_FAULT_INFO = 0x83de0328;
struct NV83DE_ALLOC_PARAMETERS {
  NvHandle hDebuggerClient_Obsolete, hAppClient, hClass3dObject;
};
struct NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_ENTRY {
  std::uint64_t faultAddress;
  std::uint32_t faultType, accessType;
};
struct NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_PARAMS {
  NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_ENTRY mmuFaultInfoList[4];
  std::uint32_t count;
};
static_assert(sizeof(NV83DE_ALLOC_PARAMETERS) == 12 && sizeof(NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_ENTRY) == 16);
static_assert(sizeof(NV83DE_CTRL_DEBUG_READ_MMU_FAULT_INFO_PARAMS) == 72);
// The SM error state RM keeps for a channel: each SM's warp error, the
// program counter of the warp that raised it and, for an access, its address.
inline constexpr std::uint32_t NV83DE_CTRL_CMD_DEBUG_READ_ALL_SM_ERROR_STATES = 0x83de030c, NV83DE_CTRL_DEBUG_MAX_SMS_PER_CALL = 100;
struct NV83DE_SM_ERROR_STATE_REGISTERS {
  std::uint32_t hwwGlobalEsr, hwwWarpEsr, hwwWarpEsrPc, hwwGlobalEsrReportMask, hwwWarpEsrReportMask;
  std::uint64_t hwwEsrAddr, hwwWarpEsrPc64;
  std::uint32_t hwwCgaEsr, hwwCgaEsrReportMask;
};
struct NV83DE_MMU_FAULT_INFO {
  std::uint8_t valid;
  std::uint32_t faultInfo;
};
struct NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS {
  NvHandle hTargetChannel;
  std::uint32_t numSMsToRead;
  NV83DE_SM_ERROR_STATE_REGISTERS smErrorStateArray[NV83DE_CTRL_DEBUG_MAX_SMS_PER_CALL];
  std::uint32_t mmuFaultInfo;
  NV83DE_MMU_FAULT_INFO mmuFault;
  std::uint32_t startingSM;
};
// RM's numbering of the SMs, which the SM error state uses; it refuses to read more SMs than there are.
inline constexpr std::uint32_t NV2080_CTRL_CMD_GR_GET_SM_TO_GPC_TPC_MAPPINGS = 0x2080120f;
struct NV2080_CTRL_GR_GET_SM_TO_GPC_TPC_MAPPINGS_PARAMS {
  struct {
    std::uint32_t gpcId, tpcId;
  } smId[240];
  std::uint32_t smCount;
  struct {
    std::uint32_t flags;
    alignas(8) std::uint64_t route;
  } grRouteInfo;
};
static_assert(sizeof(NV2080_CTRL_GR_GET_SM_TO_GPC_TPC_MAPPINGS_PARAMS) == 1944);
// NV_PGRAPH_PRI_GPC0_TPC0_SM0_HWW_WARP_ESR_ERROR, the low half of hwwWarpEsr.
inline constexpr std::uint32_t WARP_ESR_ERROR_MASK = 0xffff;
static_assert(sizeof(NV83DE_SM_ERROR_STATE_REGISTERS) == 48 && sizeof(NV83DE_MMU_FAULT_INFO) == 8);
static_assert(sizeof(NV83DE_CTRL_DEBUG_READ_ALL_SM_ERROR_STATES_PARAMS) == 4824);

struct NvNotification {
  std::uint64_t timeStamp;
  std::uint32_t info32;
  std::uint16_t info16, status;
};
static_assert(sizeof(NvNotification) == 16);

inline constexpr std::uint32_t USERD_GPPUT = 0x8c, USERMODE_DOORBELL = 0x90, USERMODE_BYTES = 0x10000;
constexpr std::uint64_t gpfifo_entry(std::uint64_t address, std::uint32_t words) {
  return address | (std::uint64_t(words) << 42) | (1ull << 41);
}
constexpr std::uint32_t method_header(std::uint32_t subchannel, std::uint32_t method, std::uint32_t count) {
  return (2u << 28) | (count << 16) | (subchannel << 13) | (method >> 2);
}
inline constexpr std::uint32_t SUBCHANNEL_HOST = 0, SUBCHANNEL_COMPUTE = 1, SUBCHANNEL_COPY = 4;
inline constexpr std::uint32_t SET_OBJECT = 0x0;
// The methods after SEM_ADDR_LO take the address's high 8 bits, the payload's
// low and high words, and SEM_EXECUTE.
inline constexpr std::uint32_t NVC56F_SEM_ADDR_LO = 0x5c;
inline constexpr std::uint32_t NVC56F_SEM_EXECUTE_RELEASE = 1u, NVC56F_SEM_EXECUTE_RELEASE_WFI = 1u | (1u << 20),
                               NVC56F_SEM_EXECUTE_ACQ_CIRC_GEQ = 3u;
// A release with the timestamp bit writes the payload, then the GPU's nanosecond timer.
inline constexpr std::uint32_t NVC56F_SEM_EXECUTE_PAYLOAD_SIZE_64BIT = 1u << 24, NVC56F_SEM_EXECUTE_RELEASE_TIMESTAMP = 1u << 25;
inline constexpr std::uint32_t NVC6C0_SET_SHADER_SHARED_MEMORY_WINDOW_A = 0x2a0, NVC6C0_SEND_PCAS_A = 0x2b4,
                               NVC6C0_SEND_SIGNALING_PCAS2_B = 0x2c0, NVC6C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A = 0x2e4,
                               NVC6C0_SET_SHADER_LOCAL_MEMORY_A = 0x790, NVC6C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A = 0x7b0;
inline constexpr std::uint32_t NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_PREFETCH_SCHEDULE = 0x9;
inline constexpr std::uint32_t NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI = 0x1698;
inline constexpr std::uint32_t NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_INSTRUCTION = 1u,
                               NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_GLOBAL_DATA = 1u << 4,
                               NVC6C0_INVALIDATE_SHADER_CACHES_NO_WFI_CONSTANT = 1u << 12;
// The methods after OFFSET_IN_UPPER take the source's low word and the
// destination's high and low words; LINE_COUNT follows LINE_LENGTH_IN.
inline constexpr std::uint32_t NVC6B5_SET_SEMAPHORE_A = 0x240, NVC6B5_LAUNCH_DMA = 0x300, NVC6B5_OFFSET_IN_UPPER = 0x400,
                               NVC6B5_LINE_LENGTH_IN = 0x418;
inline constexpr std::uint32_t NVC6B5_LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED = 2, NVC6B5_LAUNCH_DMA_FLUSH_ENABLE = 1u << 2,
                               NVC6B5_LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD = 1u << 3,
                               NVC6B5_LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH = 1u << 7,
                               NVC6B5_LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH = 1u << 8;

namespace qmd {
struct Field {
  unsigned high, low;
  unsigned shift = 0;
  unsigned stride = 0;
  constexpr Field at(unsigned i) const { return {high + i * stride, low + i * stride, shift, stride}; }
};
struct Split {
  Field lower, upper;
  constexpr Split at(unsigned i) const { return {lower.at(i), upper.at(i)}; }
};
struct Setting {
  Field field;
  std::uint32_t value;
};
struct Release {
  Split address;
  Field payload_lower, structure_size, enable;
};
struct Format {
  unsigned words;
  std::span<const Setting> fixed;
  std::span<const Setting> starts_next;
  Field sass_version, register_count, shared_memory_size, min_sm_config_shared_mem_size,
      target_sm_config_shared_mem_size, shader_local_memory_high_size, grid_width, grid_height, grid_depth,
      cta_thread_dimension0, cta_thread_dimension1, cta_thread_dimension2;
  Split program_address, program_prefetch_addr;
  Field program_prefetch_size;
  Split constant_buffer_addr;
  Field constant_buffer_size, constant_buffer_valid;
  // Fetches a constant buffer once the launch has started.
  Setting constant_buffer_prefetch_post;
  Field cwd_membar_type, dependent_qmd0_enable, dependent_qmd0_action, dependent_qmd0_prefetch, dependent_qmd0_pointer;
  Release release0, release1;
};
inline constexpr unsigned constant_buffers = 8;
// libcuda's graph links bind the next launch's constant buffer 0 here and
// prefetch it. NVRTC's cubins use buffers 0 and 2 to 4.
inline constexpr unsigned next_launch_constants = 5;
inline constexpr std::uint32_t CWD_MEMBAR_TYPE_L1_SYSMEMBAR = 1, CWD_MEMBAR_TYPE_L1_MEMBAR = 3,
                               DEPENDENT_QMD_ACTION_QMD_SCHEDULE = 1, RELEASE_STRUCTURE_SIZE_SEMAPHORE_FOUR_WORDS = 0,
                               RELEASE_STRUCTURE_SIZE_SEMAPHORE_ONE_WORD = 1;

inline constexpr std::uint32_t QMD_TYPE_GRID_CTA = 2, API_VISIBLE_CALL_LIMIT_NO_CHECK = 1, SAMPLER_INDEX_VIA_HEADER_INDEX = 1;
inline constexpr std::uint32_t sm_shared_memory_kib[] = {32, 64, 100};
constexpr std::uint32_t sm_config_shared_mem_size(std::uint32_t kib) { return kib * 1024 / 4096 + 1; }

namespace v3 {
inline constexpr Field QMD_GROUP_ID{133, 128}, SM_GLOBAL_CACHING_ENABLE{134, 134}, INVALIDATE_SHADER_DATA_CACHE{189, 189},
    API_VISIBLE_CALL_LIMIT{378, 378}, SAMPLER_INDEX{382, 382}, MAX_SM_CONFIG_SHARED_MEM_SIZE{574, 569},
    QMD_MAJOR_VERSION{583, 580}, BARRIER_COUNT{767, 763};
}
inline constexpr Setting version3_fixed[] = {
    {v3::QMD_MAJOR_VERSION, 3},
    {v3::QMD_GROUP_ID, 0x3f},
    {v3::SM_GLOBAL_CACHING_ENABLE, 1},
    {v3::API_VISIBLE_CALL_LIMIT, API_VISIBLE_CALL_LIMIT_NO_CHECK},
    {v3::SAMPLER_INDEX, SAMPLER_INDEX_VIA_HEADER_INDEX},
    {v3::BARRIER_COUNT, 1},
    {v3::MAX_SM_CONFIG_SHARED_MEM_SIZE, sm_config_shared_mem_size(100)},
    // A launch reads what earlier launches and the host wrote; without this an
    // SM serves it from data it cached before those writes.
    {v3::INVALIDATE_SHADER_DATA_CACHE, 1},
};
inline constexpr Format version3{
    .words = 0x40,
    .fixed = version3_fixed,
    .sass_version = {1663, 1656},
    .register_count = {656, 648}, // REGISTER_COUNT_V
    .shared_memory_size = {561, 544},
    .min_sm_config_shared_mem_size = {567, 562},
    .target_sm_config_shared_mem_size = {662, 657},
    .shader_local_memory_high_size = {1623, 1600},
    .grid_width = {415, 384}, // CTA_RASTER_WIDTH
    .grid_height = {431, 416},
    .grid_depth = {463, 448},
    .cta_thread_dimension0 = {607, 592},
    .cta_thread_dimension1 = {623, 608},
    .cta_thread_dimension2 = {639, 624},
    .program_address = {{1567, 1536}, {1584, 1568}},
    .program_prefetch_addr = {{287, 256, 8}, {1640, 1632}},
    .program_prefetch_size = {1649, 1641},
    .constant_buffer_addr = {{1055, 1024, 0, 64}, {1072, 1056, 0, 64}},
    .constant_buffer_size = {1087, 1075, 4, 64},
    .constant_buffer_valid = {640, 640, 0, 1},
    .constant_buffer_prefetch_post = {{1073, 1073, 0, 64}, 1},
    .cwd_membar_type = {369, 368},
    .dependent_qmd0_enable = {512, 512},
    .dependent_qmd0_action = {515, 513},
    .dependent_qmd0_prefetch = {516, 516},
    .dependent_qmd0_pointer = {511, 480, 8},
    .release0 = {.address = {{799, 768}, {807, 800}}, .payload_lower = {863, 832}, .structure_size = {831, 830}, .enable = {823, 823}},
    .release1 = {.address = {{927, 896}, {935, 928}}, .payload_lower = {991, 960}, .structure_size = {959, 958}, .enable = {951, 951}},
};

namespace v5 {
inline constexpr Field QMD_GROUP_ID{149, 144}, QMD_TYPE{153, 151}, CWD_MEMBAR_TASK_CHASING_ENABLE{350, 350},
    API_VISIBLE_CALL_LIMIT{456, 456}, SAMPLER_INDEX{457, 457}, QMD_MAJOR_VERSION{471, 468},
    INVALIDATE_SHADER_DATA_CACHE{475, 475}, BARRIER_COUNT{1141, 1137}, MAX_SM_CONFIG_SHARED_MEM_SIZE{1174, 1169};
}
inline constexpr Setting version5_fixed[] = {
    {v5::QMD_MAJOR_VERSION, 5},
    {v5::QMD_GROUP_ID, 0x3f},
    {v5::QMD_TYPE, QMD_TYPE_GRID_CTA},
    {v5::API_VISIBLE_CALL_LIMIT, API_VISIBLE_CALL_LIMIT_NO_CHECK},
    {v5::SAMPLER_INDEX, SAMPLER_INDEX_VIA_HEADER_INDEX},
    {v5::BARRIER_COUNT, 1},
    {v5::MAX_SM_CONFIG_SHARED_MEM_SIZE, sm_config_shared_mem_size(100)},
    {v5::INVALIDATE_SHADER_DATA_CACHE, 1},
};
// libcuda sets this on each link of a CUDA graph that ends with L1_MEMBAR.
inline constexpr Setting version5_starts_next[] = {{v5::CWD_MEMBAR_TASK_CHASING_ENABLE, 1}};
inline constexpr Format version5{
    .words = 0x60,
    .fixed = version5_fixed,
    .starts_next = version5_starts_next,
    .sass_version = {455, 448},
    .register_count = {1136, 1128},
    .shared_memory_size = {1162, 1152, 7},
    .min_sm_config_shared_mem_size = {1168, 1163},
    .target_sm_config_shared_mem_size = {1180, 1175},
    .shader_local_memory_high_size = {1215, 1200, 4},
    .grid_width = {1279, 1248},
    .grid_height = {1295, 1280},
    .grid_depth = {1327, 1312},
    .cta_thread_dimension0 = {1103, 1088},
    .cta_thread_dimension1 = {1119, 1104},
    .cta_thread_dimension2 = {1127, 1120},
    .program_address = {{1055, 1024, 4}, {1076, 1056}},
    .program_prefetch_addr = {{1919, 1888, 8}, {1936, 1920}},
    .program_prefetch_size = {1085, 1077},
    .constant_buffer_addr = {{1375, 1344, 6, 64}, {1394, 1376, 0, 64}},
    .constant_buffer_size = {1407, 1395, 4, 64},
    .constant_buffer_valid = {1856, 1856, 0, 4},
    .constant_buffer_prefetch_post = {{1858, 1857, 0, 4}, 2}, // CONSTANT_BUFFER_PREFETCH: PREFETCH_POST
    .cwd_membar_type = {625, 624},
    .dependent_qmd0_enable = {336, 336},
    .dependent_qmd0_action = {339, 337},
    .dependent_qmd0_prefetch = {340, 340},
    .dependent_qmd0_pointer = {415, 384, 8},
    .release0 = {.address = {{511, 480}, {536, 512}}, .payload_lower = {575, 544}, .structure_size = {290, 289}, .enable = {288, 288}},
    .release1 = {.address = {{799, 768}, {824, 800}}, .payload_lower = {863, 832}, .structure_size = {306, 305}, .enable = {304, 304}},
};
}
}

#endif
