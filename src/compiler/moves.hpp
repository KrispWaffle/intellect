#ifndef MOVES_HPP
#define MOVES_HPP

#include "compiler/schedule.hpp"
#include <functional>
#include <vector>

// The schedules one move away from plan.stages[stage]'s own, while every
// other stage keeps its schedule: what a schedule search may try next.
// Partition and fusion do not change. Each move is a plan validate_plan
// accepts and the backend lowers; the stage's own schedule is not among them,
// and none repeats. With `wanted`, only the moves it accepts are checked and
// returned.
//
// A matmul or reduction with a nonempty output and domain moves through loop
// transformations (see loop_nest.hpp), on C, LLVM and CUDA:
//  - Steps, from any schedule: one more Share, Group, Unroll or Local,
//    after the Split or Pad that gives it its axis.
//    A Share or a Group takes the Reduce axis: chunks of 16, 32 or 64 steps
//    (CUDA, in a nest with Local axes), or 8, 4, 16, 2 or 32 partials of a
//    reduction.
//    An Unroll of 8, 4, 16, 2 or 32 lanes, or on CUDA a Local of 32, 64 or
//    16 threads, takes positions of a Loop axis: from where an output
//    dimension starts in it, after a Split if that is inside the axis, while
//    the nest has no padded axis; or the axis's inner positions, unless the
//    axis below already holds lanes (for a Local, threads), which a larger
//    amount of that step would be. A Local of the whole untransformed output
//    pads it first where its amount does not divide.
//  - Seeds, from the schedule without transformations only: the recipe
//    ScheduleMode::Default gives the stage, then the named builders'. A tile
//    is several transformations that are slow or illegal one at a time, so a
//    search that could only add one would not get through them.
//    C and LLVM matmuls: unroll_flat of 32, 16, 8 and 4 lanes.
//    CUDA matmuls: shared_tile of 4, 1, 2, 8, 3, 6, 5 and 7 lanes.
//    CUDA reductions: reduction_tile of 64x32, 64x64, 128x32 and 32x32
//    outputs by steps, and tree_reduction_schedule of 32, 256 and 1024
//    threads, the last also across 8 and 32 blocks.
//  - Back, from a schedule with transformations: without its last one (and
//    the Splits and Pads then left at its end, which serve nothing), and
//    without any.
// A CUDA row group moves to its other thread counts, and an unfused scatter
// between its lowering and the scalar stage. Other stages, and every WGSL
// stage, have no move; an assembly stage has only the scatter's.
//
// Under SumOrder::Strict no move reassociates (see reassociates), and a stage
// whose own schedule does has none: every other schedule would change its
// bits. Under SumOrder::Reordered a sum or mean may be grouped, a grouped one
// regrouped or returned to the scalar order, and a row group resized.
//
// The order is the order to try them in, since a budget can end a search
// before the list does. Seeds come first: they are the recipes with
// measurements behind them, the stage's own recipe before the builders',
// each builder starting with the arguments Default uses. Then the steps:
// Share, which completes a tile; Group; Unroll, innermost dimension first;
// Local, which without a Share only reshapes blocks. Amounts start with the
// ones the recipe's rules pick. Last the two moves back, which pay off only
// when the schedule they leave was a mistake.
std::vector<StageSchedule>
schedule_moves(const KernelPlan &plan, size_t stage, genType backend,
               SumOrder sums = SumOrder::Strict,
               const std::function<bool(const StageSchedule &)> &wanted = {});

#endif
