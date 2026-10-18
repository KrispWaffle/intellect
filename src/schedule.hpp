#ifndef SCHEDULE_HPP
#define SCHEDULE_HPP

#include "graph.hpp"
#include <string>
#include <vector>

enum class BufferRole { Input, Scratch, Output };

// One kernel parameter, in DEFINE_GLOBAL order. Input source is the lowered
// ARRAY it reads; Scratch and Output source is the node the stage computes.
struct BufferDescriptor {
  BufferRole role;
  std::vector<int> shape;
  IOpPtr source;
};

enum class ScheduleMode { Baseline, Default };
enum class ScheduleKind { Scalar, CudaMatmul, CpuOutputBlock, CudaReduction };

struct StageSchedule {
  ScheduleKind kind = ScheduleKind::Scalar;
  int tile_m = 0;
  int tile_n = 0;
  int tile_k = 0;
  int output_block = 0;
  int reduction_chunk = 0;
};

struct StagePlan {
  IOpPtr value;
  IOpPtr compute;
  size_t destination_buffer;
  std::vector<size_t> read_buffers;
  StageSchedule schedule;
  std::string reason;
};

struct KernelPlan {
  IOpPtr root;
  std::vector<BufferDescriptor> buffer_specs;
  std::vector<StagePlan> stages;
};

// Contiguous view of an ordinary 2D MATMUL (outer M, extent K, inner N) or of
// a REDUCE over adjacent axes, whose operand is [outer, extent, inner] with
// output [outer, inner]. Validates the compute and immediate operand metadata;
// throws for malformed metadata, overflowing shapes or other layouts.
struct ContiguousLayout {
  int outer;
  int extent;
  int inner;
};
ContiguousLayout contiguous_layout(const IOp &compute);

KernelPlan plan_stages(const IOpPtr &root, genType backend,
                       ScheduleMode mode = ScheduleMode::Baseline);
void validate_plan(const KernelPlan &plan, genType backend);
std::string schedule_name(ScheduleKind kind);
std::string pretty_print_plan(const KernelPlan &plan);

#endif
