#ifndef KERNEL_HPP
#define KERNEL_HPP

#include "compiler/graph.hpp"
#include "compiler/linearize.hpp"
#include "render/asm.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct GenerateOptions {
  genType backend = genType::C;
  std::string kernel_name = "kernel";
  bool optimize = true;
  X86ABI x86_abi = native_x86_abi; // used by genType::ASM only
  ScheduleMode schedule = ScheduleMode::Default;
};

struct BufferBinding {
  size_t argument_index;
  BufferRole role;
  Dtype dtype; // FLOAT: what every load of the buffer yields
  std::vector<int> shape;
  size_t numel;
  size_t byte_size; // numel * storage_bytes(storage)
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
// Pointer ABI: void kernel_name(float *buf0, ..., float *output), where an F16
// or BF16 input is a const unsigned short * to its bytes().
// In C source that function calls each stage over its full range.
// CUDA source qualifies input pointers const and __restrict__, and C stage
// functions qualify their pointers restrict unless they call powf.
// Callers allocate byte_size bytes per scratch/output buffer; initialization
// is unnecessary. These buffers must not overlap each other or any input.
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

// Throws std::invalid_argument("<who>: ...") unless source is nonempty and names
// entry, entry is a valid kernel name, and the launch fits every CUDA device:
// grid 1 to 2^31 - 1 blocks, block 1 to 1024 threads, shared_bytes at most 48 KiB.
void check_cuda_launch(const std::string &who, const std::string &source, const std::string &entry,
                       std::uint32_t grid, std::uint32_t block, std::uint32_t shared_bytes);

// Validates the graph, then optimizes (if requested), linearizes and renders
// it. Only returns source text: nothing is printed, written or compiled.
GeneratedKernel generate(const std::shared_ptr<Tensor> &output,
                         const GenerateOptions &options = {});

#endif
