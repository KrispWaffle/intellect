#ifndef SCHEDULE_HPP
#define SCHEDULE_HPP

#include "compiler/graph.hpp"
#include "compiler/loop_nest.hpp"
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
// it, except where sum_order lets it reorder sums: C and LLVM split sums and
// WGSL tree sums. Fast is Default plus CUDA tree sum/mean reductions, inside
// row groups too.
enum class ScheduleMode { Baseline, Default, Fast };

// Whether a stage may combine a sum's terms in another order than its scalar
// loop: Strict keeps that order and so the scalar bits; Reordered lets a
// schedule group, split or tree the sum's steps. Min and max select one term,
// so their schedules keep the scalar result under either setting.
enum class SumOrder { Strict, Reordered };
// The order `mode` plans sums in on `backend`. plan_stages validates its plan
// under it, so no schedule it picks reorders a sum where this is Strict.
SumOrder sum_order(ScheduleMode mode, genType backend);

// Scalar is the stage's loop nest as the linearizer lowers it, after the
// schedule's transformations (see loop_nest.hpp). Every other kind is a
// handwritten kernel and takes no transformations.
// CudaRow and CudaTreeRow are row groups (see RowGroup). CudaRow sums each row
// on one thread in index order; CudaTreeRow sums across the block, as
// CudaTreeReduction does. WgslTreeReduction gives each output one workgroup
// of reduction_chunk invocations that stride its terms and combine them in a
// tree, reassociating sums.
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
enum class ScheduleKind { Scalar, CudaMatmul, CudaReduction, CudaTreeReduction, CudaRow,
                          CudaTreeRow, WgslTreeReduction, CpuScatter, CudaScatter };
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
  // Applied in order to the stage's loop nest; see loop_nest(const StagePlan &).
  std::vector<Transform> transforms;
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
// Throws std::invalid_argument for a plan the backend cannot run, or that
// reorders a sum (see reassociates) under SumOrder::Strict. An explicit plan
// may reorder any sum, so that is the default.
void validate_plan(const KernelPlan &plan, genType backend,
                   SumOrder order = SumOrder::Reordered);
std::string schedule_name(ScheduleKind kind);
// A schedule's name in a printed plan: its transformations when it has any
// ("split(0,8)+unroll(0,4)"), else schedule_name of its kind.
std::string schedule_text(const StageSchedule &schedule);
std::string pretty_print_plan(const KernelPlan &plan);

// The stage's loop nest after its schedule's transformations: one Loop axis
// over its output and, for a matmul or reduction with a nonempty domain, one
// Reduce axis over K or the reduced elements, transformed in order. Throws
// std::invalid_argument for a transformation the nest does not allow (see
// loop_nest.hpp) or the stage cannot run:
//  - lanes or partial sums on a stage without a matmul or reduction, or with
//    an empty output or domain, which keep the scalar constant lowering;
//  - partial sums on anything but a sum or mean, or together with lanes.
LoopNest loop_nest(const StagePlan &stage);
// stage's schedule plus the transformations that compute `lanes` neighbors
// along output axis `axis` side by side, each in the scalar order. Throws
// std::invalid_argument when the stage's nest has no loop axis that holds
// them, as when lanes does not divide the axis.
StageSchedule unroll_axis(const StagePlan &stage, int axis, int lanes);
// The schedule that computes `width` neighbors of a stage's flat output side
// by side, {Unroll, 0, width}, with a tail when width does not divide the
// output. Where width divides the last output axis the lanes lie along it and
// share every read it does not change; otherwise a group may cross into the
// next row, and each lane reads its own.
StageSchedule unroll_flat(int width);
// stage's schedule plus the transformation that adds its sum's terms into
// `partials` partial sums.
StageSchedule group_sum(const StagePlan &stage, int partials = cpu_split_sum_lanes);

// Whether the stage's schedule may add a sum's terms in another order than
// the scalar schedule: a sum or mean in partial sums or a tree, and any tree
// row group. SumOrder::Strict forbids exactly these.
bool reassociates(const StagePlan &stage);
// The schedules plan.stages[stage] may take while every other stage keeps its
// own: the stage's schedule first, then each other one from a fixed list per
// backend and operation that validate_plan accepts and that does not
// reassociate, so every candidate computes the same bits. Partition and fusion
// do not change.
// A stage whose own schedule reassociates has no other candidate, and neither
// has any WGSL stage.
std::vector<StageSchedule> schedule_candidates(const KernelPlan &plan, size_t stage,
                                               genType backend);

#endif
