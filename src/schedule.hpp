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
enum class ScheduleKind { Scalar, CudaMatmul };

struct StageSchedule {
  ScheduleKind kind = ScheduleKind::Scalar;
  int tile_m = 0;
  int tile_n = 0;
  int tile_k = 0;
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

KernelPlan plan_stages(const IOpPtr &root, genType backend,
                       ScheduleMode mode = ScheduleMode::Baseline);
void validate_plan(const KernelPlan &plan, genType backend);
std::string schedule_name(ScheduleKind kind);
std::string pretty_print_plan(const KernelPlan &plan);

#endif
