#ifndef SCHEDULE_HPP
#define SCHEDULE_HPP

#include "compiler/graph.hpp"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

enum class BufferRole { Input, Scratch, Output };

// One kernel parameter, in DEFINE_GLOBAL order. Input source is the lowered
// ARRAY it reads; Scratch and Output source is the node the stage computes.
struct BufferDescriptor {
  BufferRole role;
  std::vector<int> shape;
  IOpPtr source;
};

// Baseline keeps the scalar evaluation order bit for bit. Default also keeps
// it, except that C and LLVM split long sums (CpuSplitSum). Fast is Default
// plus CUDA tree sum/mean reductions, inside row groups too, which
// reassociate additions.
enum class ScheduleMode { Baseline, Default, Fast };
// CudaRow and CudaTreeRow are row groups (see RowGroup). CudaRow sums each row
// on one thread in index order; CudaTreeRow sums across the block, as
// CudaTreeReduction does. WgslTreeReduction gives each output one workgroup
// of reduction_chunk invocations that stride its terms and combine them in a
// tree, reassociating sums. WgslOutputBlock gives each invocation tile_m x
// tile_n outputs of a sum, mean or matmul: tile_m neighbors along output axis
// lane_axis times tile_n along the later axis lane_axis_n, each in its own
// accumulator in the scalar order, so one load of a factor serves every lane
// along an axis the factor does not vary over. Either count may be 1, with
// its axis 0. CpuSplitSum adds a C or LLVM sum or mean into
// cpu_split_sum_lanes partial sums, so the native compiler can keep them in
// vector registers; see Linearizer::emit_reduce for the order.
// CpuOutputLanes computes output_block (4 or 8) outputs of a C or LLVM
// reduction in one step loop: neighbors along output axis lane_axis, each in
// its own accumulator in the scalar order, so they share every read that does
// not depend on that axis. Its stage runs numel / output_block iterations;
// see StageDescriptor.
// CpuScatter runs a C, LLVM or assembly SCATTER or SCATTER_ADD by id position
// instead of by output element: each iteration copies one slice of the table
// along the axes before the scatter axis, then applies the ids to it in
// ascending order. Every element sees the scalar schedule's sequence of
// updates, so results match it bit for bit; see Linearizer::emit_scatter_stage.
// CudaScatter is the CUDA form, rendered from the plan: one warp per chunk of
// each table row (see CudaScatterChunks), which holds the chunk in registers
// and adds (or writes) each position whose id names the row, in ascending
// order, skipping the rest. Its linearized stage stays the scalar per-element
// program.
enum class ScheduleKind { Scalar, CudaMatmul, CpuOutputBlock, CudaReduction,
                          CudaTreeReduction, CudaRow, CudaTreeRow, WgslTreeReduction,
                          CpuSplitSum, CpuOutputLanes, CpuScatter, CudaScatter,
                          WgslOutputBlock };
inline constexpr int cpu_split_sum_lanes = 8;

inline bool is_row_kind(ScheduleKind kind) {
  return kind == ScheduleKind::CudaRow || kind == ScheduleKind::CudaTreeRow;
}

struct StageSchedule {
  ScheduleKind kind = ScheduleKind::Scalar;
  int tile_m = 0;
  int tile_n = 0;
  int tile_k = 0;
  int output_block = 0;
  int reduction_chunk = 0;  // row kinds: threads per block
  int reduction_blocks = 0; // CudaTreeReduction only
  int lane_axis = 0;        // CpuOutputLanes and WgslOutputBlock only
  int lane_axis_n = 0;      // WgslOutputBlock only
  bool operator==(const StageSchedule &) const = default;
};

// The edge of a CudaMatmul output tile: 16, or 64 with each thread keeping
// 4x4 outputs in registers. Both step K by 16. 0 marks an unsupported tile.
inline int cuda_matmul_tile(const StageSchedule &s) {
  const bool legal = s.kind == ScheduleKind::CudaMatmul && s.tile_m == s.tile_n &&
                     (s.tile_m == 16 || s.tile_m == 64) && s.tile_k == 16;
  return legal ? s.tile_m : 0;
}

// The tile kernel loads a 32x32 operand tile itself, so it takes only unfused
// stages over contiguous suffix axes. Scalar and Staged render the linearized
// stage, epilogues and any axis layout included.
enum class CudaReductionKernel { Scalar, Tile, Staged };

struct CudaReductionLayout {
  int output_block;
  int reduction_chunk;
  std::uint32_t threads;
  std::uint32_t shared_bytes;
  CudaReductionKernel kernel;
  std::uint64_t blocks(std::uint64_t outputs) const {
    return (outputs + output_block - 1) / output_block;
  }
};
inline constexpr CudaReductionLayout cuda_reduction_layouts[] = {
    {32, 0, 32, 0, CudaReductionKernel::Scalar},                           // scalar32
    {32, 32, 256, 32 * 33 * sizeof(float), CudaReductionKernel::Tile},     // tile32
    {1, 4096, 256, 2 * 4096 * sizeof(float), CudaReductionKernel::Staged}, // staged4096
};
// Without cuFuncSetAttribute a block gets at most 48 KiB of dynamic shared memory.
static_assert(std::all_of(std::begin(cuda_reduction_layouts), std::end(cuda_reduction_layouts),
                          [](const auto &l) { return l.shared_bytes <= 48 * 1024; }));

inline const CudaReductionLayout *cuda_reduction_layout(const StageSchedule &s) {
  if (s.kind != ScheduleKind::CudaReduction) return nullptr;
  for (const auto &layout : cuda_reduction_layouts)
    if (layout.output_block == s.output_block && layout.reduction_chunk == s.reduction_chunk)
      return &layout;
  return nullptr;
}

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

// Contiguous view of one matrix of a MATMUL whose operands both have rank 2 or
// more (outer M, extent K, inner N), or of a REDUCE over adjacent axes, whose
// operand is [outer, extent, inner] with output [outer, inner]. Validates the
// compute and immediate operand metadata; throws for malformed metadata,
// overflowing shapes, vector matmuls or other layouts.
struct ContiguousLayout {
  int outer;
  int extent;
  int inner;
};
ContiguousLayout contiguous_layout(const IOp &compute);

// Element c of node lives at sum(c[d] * strides[d]) in source's contiguous
// buffer. source is node itself unless node is a RESHAPE/PERMUTE chain; empty
// when a reshape regroups a non-contiguous permutation.
struct StridedView {
  IOpPtr source;
  std::vector<std::int64_t> strides;
};
std::optional<StridedView> strided_view(const IOpPtr &node);
// Output o of a MATMUL of rank-2-or-more operands, row-major over its
// [batch..., M, N] result, reads operand src[side] at the sum of these terms
// plus k times the operand's K stride. A term adds o / divisor % extent *
// stride, where extent 0 means o / divisor needs no modulus. Axes of extent 1,
// broadcast batch axes among them, have no term. strides are the operand's
// from matmul_operand.
struct MatmulTerm {
  std::int64_t divisor, extent, stride;
};
std::vector<MatmulTerm> matmul_terms(const IOp &compute, int side,
                                     const std::vector<std::int64_t> &strides);
// Where a matmul reads an operand: its own buffer when buffers holds it, else
// in place through its fused RESHAPE/PERMUTE chain.
StridedView matmul_operand(const std::vector<BufferDescriptor> &buffers,
                           const IOpPtr &operand);
// An EXPAND of a CONST, which has the constant's value at every index.
bool broadcast_constant(const IOp &node);

// A CUDA row stage launches one block per row of shape [lead..., columns] and
// evaluates value's unmaterialized reductions in that block, each over the
// last axis of shape. Terminals are constants, inputs, materialized values and
// in-place views of inputs or materialized values; they may have any shape.
// value has shape or [lead..., 1], and every other node broadcasts into shape,
// so each block computes only its own row's values. reductions is in
// dependency order and includes value when it is a reduction.
struct RowGroup {
  std::vector<int> shape;
  int rows;
  int columns;
  std::vector<IOpPtr> reductions;
};
// nullopt unless value's expression, down to the materialized nodes, is a row
// group with at least one reduction that also either holds two reductions or
// writes the full row shape. One reduction with a per-row value is left to the
// reduction epilogue schedules.
std::optional<RowGroup> row_group(const IOpPtr &value,
                                  const std::unordered_set<const IOp *> &materialized);

// A CUDA tree reduction gives each output reduction_chunk threads, a power of
// two from 32 to 1024. One-warp outputs pack output_block = 8 to a block; wider
// outputs own their block (output_block = 1) and may split their terms across
// reduction_blocks blocks, a power of two up to 32, whose partials the last
// block to finish folds in a fixed order. Min/max keep the scalar result bit
// for bit; sum/mean reassociate the additions.
StageSchedule tree_reduction_schedule(int threads, int blocks = 1);

// How a CudaScatter splits a nonempty scatter's table: rows are the indices of
// the axes up to and including the scatter axis, each width elements wide.
// A row splits into chunks of at most 512 columns, one warp each, whose lanes
// hold per_lane columns: lane l the chunk's columns l, l + 32, ... A row of 64
// takes one warp of 2 columns a lane, a row of 768 two warps of 12.
struct CudaScatterChunks {
  std::uint64_t rows, width, chunks, per_lane;
  std::uint64_t warps() const { return rows * chunks; }
};
CudaScatterChunks cuda_scatter_chunks(const IOp &scatter);

KernelPlan plan_stages(const IOpPtr &root, genType backend,
                       ScheduleMode mode = ScheduleMode::Default);
void validate_plan(const KernelPlan &plan, genType backend);
std::string schedule_name(ScheduleKind kind);
std::string pretty_print_plan(const KernelPlan &plan);

// Whether the stage's schedule may add terms in another order than the scalar
// schedule: a CPU split sum, a tree sum or mean, and any tree row group.
bool reassociates(const StagePlan &stage);
// The schedules plan.stages[stage] may take while every other stage keeps its
// own: the stage's schedule first, then each other one from a fixed list per
// backend and operation that validate_plan accepts and that does not
// reassociate, so every candidate computes the same bits. Partition and fusion
// do not change. A stage whose own schedule reassociates has no other
// candidate, and neither has any WGSL stage.
std::vector<StageSchedule> schedule_candidates(const KernelPlan &plan, size_t stage,
                                               genType backend);

#endif
