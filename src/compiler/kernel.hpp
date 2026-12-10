#ifndef KERNEL_HPP
#define KERNEL_HPP

#include "compiler/graph.hpp"
#include "compiler/linearize.hpp"
#include "render/asm.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Numerical precision contract for generated kernels. Strict keeps exact
// float32 rounding without FMA or Tensor Cores. Fast-precision modes opt in
// to FMA and, on sm_80+ CUDA GPUs, inline-PTX mma.sync Tensor Core loops with
// float32 accumulation (falling back to double-buffered FMA FP32 on older
// targets or shapes outside the 64x64x16 tile).
enum class Precision {
  Strict,
  FMA,
  TF32,
  FP16,
  BF16,
};

inline bool fast_precision(Precision precision) noexcept {
  return precision != Precision::Strict;
}

inline bool tensor_core_precision(Precision precision) noexcept {
  return precision == Precision::TF32 || precision == Precision::FP16 ||
         precision == Precision::BF16;
}

struct GenerateOptions {
  genType backend = genType::C;
  std::string kernel_name = "kernel";
  bool optimize = true;
  X86ABI x86_abi = native_x86_abi; // used by genType::ASM only
  ScheduleMode schedule = ScheduleMode::Default;
  Precision precision = Precision::Strict;
  // Optional CUDA compute capability target (e.g. 80 for sm_80, 75 for sm_75).
  // 0 emits __CUDA_ARCH__-guarded source that adapts at NVRTC compile time.
  int cuda_arch = 0;
};

struct BufferBinding {
  size_t argument_index;
  BufferRole role;
  Dtype dtype; // FLOAT: what every load of the buffer yields
  std::vector<int> shape;
  size_t numel;
  size_t byte_size; // storage_size(storage, numel)
  std::shared_ptr<const Tensor> input; // null for scratch and output
  // input's storage type, F32 for scratch and output.
  StorageType storage = StorageType::F32;
};

struct KernelLaunch {
  std::string entry_name;
  std::uint32_t grid_x;
  std::uint32_t block_x = 256;
  size_t output_numel;
  size_t destination_buffer;
  std::vector<size_t> read_buffers;
  StageSchedule schedule;
  std::uint32_t shared_bytes = 0;
  // WGSL: a module with only this stage's entry point and the helpers it
  // calls.
  std::string source;
};

inline std::string stage_name(const std::string &kernel_name, size_t stage) {
  return kernel_name + "_stage_" + std::to_string(stage);
}

// One stage of a C kernel, in execution order. Stage k writes the k-th
// nonempty scratch or output binding, whose numel n cpu_stage_outputs gives.
// Its source defines
//   void stage_name(kernel_name, k)(float *restrict p0, ..., float *restrict pm,
//                                   int begin, int end)
// whose pointer parameter i is binding buffers[i]. A stage that calls powf
// omits restrict. It runs iterations
// [begin, end) of the stage, for 0 <= begin <= end <= iterations. Each iteration writes its own outputs: one,
// or one per lane of its Unroll axes, with the outputs left over in a last
// iteration when the lanes do not divide n (a loop nest's tail). Calls on
// disjoint ranges of one stage may run concurrently. A stage reads earlier
// stages' scratch, so every range of stage k must finish before stage k + 1
// starts.
struct CpuStage {
  // Estimated scalar instructions for the whole stage. Each instruction of one
  // iteration counts once per trip of its enclosing inner loops, times the
  // iterations of its nest.
  double work;
  size_t iterations;
  // Binding indices of the stage function's pointer parameters, ascending:
  // the bindings it reads, then the one it writes.
  std::vector<size_t> buffers;
};

// The output count n of each C stage, in execution order: the numel of each
// nonempty scratch or output binding.
std::vector<size_t> cpu_stage_outputs(const std::vector<BufferBinding> &bindings);

// Parameters follow binding order: inputs, scratch, then output.
// Pointer ABI: void kernel_name(float *buf0, ..., float *output), where a
// narrow input is a const pointer to its bytes(): unsigned short * for F16 and
// BF16, unsigned char * for the types of 8 bits or fewer.
// In C source that function calls each stage over its full range.
// CUDA source qualifies input pointers const and __restrict__, and C stage
// functions qualify their pointers restrict unless they call powf.
// Callers allocate byte_size bytes per scratch/output buffer; initialization
// is unnecessary, except that the output of a ScatterInPlace stage must hold
// its table. These buffers must not overlap each other or any input.
// Inputs are read-only and may alias each other.
struct GeneratedKernel {
  std::string source;
  std::string kernel_name;
  genType backend;
  X86ABI x86_abi;
  std::vector<BufferBinding> bindings;
  std::vector<KernelLaunch> launches; // CUDA and WGSL
  std::vector<CpuStage> cpu_stages;   // C only
  KernelPlan plan;
  // The mode the plan was made under. It tells search_schedule whether another
  // plan may add this kernel's sums in another order.
  ScheduleMode schedule = ScheduleMode::Baseline;
  Precision precision = Precision::Strict;
  std::uint64_t viz_id = 0; // its entry in the viz trace; 0 when not traced
};

// source defines extern "C" __global__ void entry(const float *in0, ..., float *out):
// one pointer per input, in order, then the output; each a contiguous float32 buffer.
// Every run launches entry<<<grid, block, shared_bytes>>> once.
struct CudaSourceKernel {
  std::string source;
  std::string entry;
  std::vector<std::vector<int>> inputs;
  std::vector<int> output;
  std::uint32_t grid = 0, block = 0;  // 0 is rejected, so an unset field never runs
  std::uint32_t shared_bytes = 0;     // dynamic shared memory
};

// Validates the graph, then optimizes (if requested), linearizes and renders
// it. Only returns source text: nothing is printed, written or compiled.
GeneratedKernel generate(const std::shared_ptr<Tensor> &output,
                         const GenerateOptions &options = {});

#endif
