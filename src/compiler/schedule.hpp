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
// it, except where sum_order lets it reorder sums and means: C, LLVM and WGSL
// group them into partials, and CUDA folds them as trees, inside row groups
// too. A reordered sum rounds differently from Baseline's and repeats bit for
// bit.
enum class ScheduleMode { Baseline, Default };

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
// CudaReduction is the 32x32 shared tile of a reduction (see
// cuda_reduction_layouts), which keeps the scalar order.
// CudaTreeRow is a row group (see RowGroup): one block per row, which sums
// across the block as a grouped CUDA reduction does (see
// tree_reduction_schedule), so its sums and means reassociate.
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
enum class ScheduleKind { Scalar, CudaReduction, CudaTreeRow, CpuScatter, CudaScatter };
inline constexpr int cpu_split_sum_lanes = 8;
// Every partial sum of a C or LLVM stage repeats the stage's body in its source.
inline constexpr int max_cpu_partial_sums = 64;


struct StageSchedule {
  ScheduleKind kind = ScheduleKind::Scalar;
  int output_block = 0;
  int reduction_chunk = 0; // CudaTreeRow: threads per block
  // Applied in order to the stage's loop nest; see loop_nest(const StagePlan &).
  std::vector<Transform> transforms;
  bool operator==(const StageSchedule &) const = default;
};

// The layouts a CudaReduction schedule may name by output_block and
// reduction_chunk. There is one, the 32x32 tile: a block of 256 threads loads
// 32 outputs by 32 consecutive terms into shared memory, and 32 of its threads
// add each output's terms in index order. The kernel loads the operand tile
// itself, so it takes only unfused stages over contiguous suffix axes.
struct CudaReductionLayout {
  int output_block;
  int reduction_chunk;
  std::uint32_t threads;
  std::uint32_t shared_bytes;
  std::uint64_t blocks(std::uint64_t outputs) const {
    return (outputs + output_block - 1) / output_block;
  }
};
inline constexpr CudaReductionLayout cuda_reduction_layouts[] = {
    {32, 32, 256, 32 * 33 * sizeof(float)},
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

// How CUDA runs a reduction whose nest has Group axes: a tree. Each output
// gets `threads` threads, a power of two from 32 to 1024, one partial each.
// One-warp outputs pack 8 to a block; wider outputs own their block and may
// split their terms across `blocks` blocks, a power of two up to 32, whose
// partials the last block to finish folds. Min/max keep the scalar result bit
// for bit; sum/mean reassociate the additions.
struct CudaTree {
  int threads = 0, blocks = 1;
  int outputs_per_block() const { return threads == 32 ? 8 : 1; }
};
// The tree of a schedule's Group transformations: the first groups the 32
// lanes of a warp, the second a block's warps, the third the blocks. nullopt
// without a Group; validate_plan rejects other amounts on CUDA.
std::optional<CudaTree> cuda_tree(const StageSchedule &schedule);
// {Group 32}, {Group threads / 32} when threads is above 32 and {Group blocks}
// when blocks is above 1, on the reduce axis of an untransformed nest. Throws
// std::invalid_argument for other threads or blocks than a CudaTree has.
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
//  - lanes or partials on a stage without a matmul or reduction, or with an
//    empty output or domain, which keep the scalar constant lowering;
//  - partials on anything but a reduction, or together with lanes.
LoopNest loop_nest(const StagePlan &stage);
// Whether the schedule groups its reduction's steps into partials.
bool groups_steps(const StageSchedule &schedule);
// Whether the schedule gives its nest Local axes: the stage is then the
// program of one thread of a GPU block.
bool block_local(const StageSchedule &schedule);
// stage's schedule plus the transformations that compute `lanes` neighbors
// along output axis `axis` side by side, each in the scalar order. Throws
// std::invalid_argument when the stage's nest has no loop axis that holds
// them, as when lanes does not divide the axis.
StageSchedule unroll_axis(const StagePlan &stage, int axis, int lanes);
// A CUDA matmul tile as transformations of a stage whose output is
// [batch..., M, N]: the low 16 rows and the low 16 columns of a tile are a
// block's 256 threads (Local), each thread computes lanes x lanes outputs 16
// rows and 16 columns apart (Unroll), and K runs in chunks of `steps` steps
// whose operand tiles the block first copies to shared memory (Share). With
// 1 lane this is the 16x16 tile, with 4 the 64x64 register tile. M or N that
// 16 * lanes does not divide is padded up to a multiple of it (Pad). Throws
// std::invalid_argument unless lanes is 1 to 8 and the stage a matmul of
// rank 2 or more with a nonempty output of at least 2 rows and 2 columns and
// K of at least 1.
StageSchedule shared_tile(const StagePlan &stage, int lanes, int steps = 16);
// A CUDA reduction tile as transformations of an unfused reduction over
// trailing axes, whose operand holds each output's terms side by side:
// `outputs` neighboring outputs are a block's threads (Local), and the terms
// run in chunks of `steps` steps whose tile, outputs by steps, the block
// first copies to shared memory, a warp loading neighbors (Share). Each
// thread then adds its own output's terms in the scalar order, so the tile
// keeps Baseline's bits for every kind. An output count that `outputs` does
// not divide is padded up to a multiple of it (Pad). Throws
// std::invalid_argument for another stage, an empty output or domain, or
// fewer than 2 outputs to a block.
// Of blocks of 32 to 256 outputs and chunks of 16 to 64 steps, 64 by 32 was
// the fastest on eight of ten reductions of 32 to 1,024 terms and within 2%
// on a ninth; on 4,096 sums of 64 terms a chunk of 64 steps took 0.81 of its
// time (RTX 5070, benchmarks/2026-11-13-cuda-reduction-tile/probe.csv).
inline constexpr int reduction_tile_outputs = 64, reduction_tile_steps = 32;
StageSchedule reduction_tile(const StagePlan &stage, int outputs = reduction_tile_outputs,
                             int steps = reduction_tile_steps);
// The schedule that computes `width` neighbors of a stage's flat output side
// by side, {Unroll, 0, width}, with a tail when width does not divide the
// output. Where width divides the last output axis the lanes lie along it and
// share every read it does not change; otherwise a group may cross into the
// next row, and each lane reads its own.
StageSchedule unroll_flat(int width);
// stage's schedule plus the transformation that deals its reduction's steps
// across `partials` partials. C and LLVM take one such group of up to 64
// partial sums of a sum or mean; WGSL one of 64 to 256, a workgroup's
// invocations, of any reduction; CUDA those of tree_reduction_schedule.
StageSchedule group_sum(const StagePlan &stage, int partials = cpu_split_sum_lanes);

// Whether the stage's schedule may add a sum's terms in another order than
// the scalar schedule: a grouped sum or mean, and any tree row group.
// SumOrder::Strict forbids exactly these.
bool reassociates(const StagePlan &stage);
// The most terms of a sum or mean that plan.stages[stage] adds in another
// order than the scalar schedule: a grouped reduction's count, or the columns
// of a tree row group that holds a sum or mean; 0 for any other stage. Two
// orders of a sum of n terms of one sign round at most 2 n u of the sum apart
// (u = 2^-24) while no partial sum overflows.
std::uint64_t reordered_terms(const KernelPlan &plan, size_t stage);
// The schedules plan.stages[stage] may take while every other stage keeps its
// own: the stage's schedule first, then each other one from a fixed list per
// backend and operation that validate_plan accepts. Partition and fusion do
// not change. No WGSL stage has another candidate.
// Under SumOrder::Strict no candidate reassociates, so each computes the same
// bits, and a stage whose own schedule reassociates has no other candidate.
// Under SumOrder::Reordered the list also holds the schedules that add a sum
// or mean in another order: CUDA trees and tree row groups, C and LLVM split
// sums, and the strict schedules of a stage that reassociates.
std::vector<StageSchedule> schedule_candidates(const KernelPlan &plan, size_t stage,
                                               genType backend,
                                               SumOrder sums = SumOrder::Strict);

#endif
