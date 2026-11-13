#ifndef LOOP_NEST_HPP
#define LOOP_NEST_HPP

#include <string>
#include <vector>

// A stage runs a nest of loops: over the positions of its output and, inside
// them, over the steps of its matmul or reduction, when it has one. An axis
// is one loop of that nest. It runs one digit of the stage's flat output index
// (Loop, Local, Unroll) or of its step (Reduce, Group, Shared): the values
// (index / stride) % extent. In a nest with padded axes (see
// TransformKind::Pad) the output axes are the digits of the padded index.
enum class AxisKind {
  // Output positions, one iteration each. The backend decides how iterations
  // run: CPU loops, or a GPU thread or invocation each.
  Loop,
  // Output positions that are the threads of one GPU block, one iteration
  // each: a nest's Local axes together count a block's threads, and its Loop
  // axes its blocks. A nest without one leaves the blocks to the backend.
  Local,
  // Output positions computed side by side in one iteration, each in an
  // accumulator of its own that adds its terms in the scalar order. Such
  // lanes share every read that does not depend on their axis.
  Unroll,
  // Steps in order, each output in one accumulator.
  Reduce,
  // Steps dealt across partials: with P the product of the nest's Group
  // extents, step r of a sum adds into partial r % P, each from +0 in
  // ascending r. The partials then fold along one Group axis after another,
  // the innermost first: along an axis of n partials, partial j + half adds
  // into partial j for half = n / 2, n / 4, ..., 1. So the sum's terms combine
  // in another order than the scalar loop's. A min or max folds to the scalar
  // loop's result. C and LLVM keep the partials in accumulators of one
  // iteration; CUDA and WGSL give each to a thread of a block, which is why a
  // nest may group more than once: a CUDA block folds within each warp, then
  // across its warps, then across blocks.
  Group,
  // The steps of one chunk of the Reduce axis above it, in order. Before a
  // chunk, the threads of a block copy every operand element the block reads
  // in it into the block's shared memory, each element once, and the chunk's
  // steps read them there. Each output still adds its terms in the scalar
  // order.
  Shared,
};

struct Axis {
  AxisKind kind;
  int stride, extent;
  bool operator==(const Axis &) const = default;
};

// One change to a loop nest. axis indexes the nest the change applies to, so
// a later transformation counts the axes an earlier one added.
enum class TransformKind {
  // Cuts a Loop axis in two: an inner axis of `amount` positions and an outer
  // one of the rest. On its own it changes neither what the stage computes
  // nor how it loops; it gives a later transformation its axis.
  Split,
  // Turns the inner `amount` positions of a Loop axis into an Unroll axis.
  // `amount` need not divide the untransformed axis over the whole output:
  // the outputs then run in groups of `amount` lanes and one last group of
  // the outputs left over, the nest's tail.
  Unroll,
  // Deals the steps of the Reduce axis across `amount` partials: the axis
  // becomes groups of `amount` steps and a Group axis. Applied again, it deals
  // those groups in turn, adding a Group axis outside the ones before it.
  Group,
  // Turns the inner `amount` positions of a Loop axis into a Local axis.
  Local,
  // Cuts the Reduce axis into chunks of `amount` steps, the last of them
  // short when `amount` does not divide the steps, and a Shared axis.
  Share,
  // Rounds the extent of a Loop axis up to a multiple of `amount`, so that
  // blocks, lanes and tiles divide an axis whatever its extent. The axis then
  // runs positions past its end: an iteration or lane at one stores nothing,
  // and reads at position 0 of the axis whatever it would have read at its
  // own, so no read leaves a buffer.
  Pad,
};

struct Transform {
  TransformKind kind;
  int axis, amount;
  bool operator==(const Transform &) const = default;
};

// Every lane repeats the stage's body in its source.
inline constexpr int max_unrolled_lanes = 64;
// The partials of one Group axis: a CUDA block has at most 1024 threads.
inline constexpr int max_group = 1024;
inline constexpr int max_group_axes = 3;
// The threads of one block, the product of the Local extents.
inline constexpr int max_local_threads = 1024;
// The steps of one shared chunk.
inline constexpr int max_shared_steps = 1024;

// A padded axis: digit (index / stride) % extent of the padded index, whose
// values below `real` are positions of the output. Splitting the axis leaves
// the digit as it is.
struct PaddedDigit {
  int stride, extent, real;
  bool operator==(const PaddedDigit &) const = default;
};

// Outermost first: the output axes by falling stride, then the step axes.
// outputs and steps count the values of each index; steps is 0 when the stage
// has no matmul or reduction loop. The output axes run `positions` values of
// the padded index, which is `outputs` unless an axis is padded: the padded
// digits by rising stride are in pads, and every other digit of the padded
// index is that digit of the output index. The Reduce axis above the Group axes runs
// ceil(steps / partials) groups, the last of them short when the partials do
// not divide steps.
// With a tail, the first axis counts only the whole groups of the Unroll axis
// after it, so the axes cover outputs - tail positions, and one more
// iteration computes the last `tail` outputs as lanes.
struct LoopNest {
  std::vector<Axis> axes;
  int outputs = 0, steps = 0;
  int tail = 0;
  int positions = 0;
  std::vector<PaddedDigit> pads;
  // Outputs per iteration: the product of the Unroll extents.
  int lanes() const;
  // Partials per output: the product of the Group extents.
  int partials() const;
  // The Group extents, outermost first.
  std::vector<int> groups() const;
  // Threads per block: the product of the Local extents, or 0 without one.
  int threads() const;
  // Steps per shared chunk: the Shared extent, or 0 without one.
  int shared_steps() const;
};

// The nest of one Loop axis over outputs and, when steps is not 0, one Reduce
// axis over steps, after transforms in order. Throws std::invalid_argument for
// a transformation its nest does not allow:
//  - an axis outside the nest, or of the wrong kind;
//  - a Split or Unroll amount below 2 or that does not divide its axis, and a
//    Split amount that is the whole axis. An Unroll of the untransformed
//    first axis may leave a tail if its amount is below the axis; a nest
//    with a tail takes no further Split or Unroll of its first axis;
//  - more than max_unrolled_lanes lanes;
//  - a Group amount that is no power of two from 2 to max_group, and more
//    than max_group_axes Groups;
//  - a Local amount below 2 or that does not divide its axis, and more than
//    max_local_threads threads;
//  - a Share amount outside 2 to max_shared_steps, a second Share, and a
//    Share together with a Group;
//  - a Pad amount below 2 or that divides its axis already, a Pad of an axis
//    inside a padded digit or of a nest with a tail, and padded positions
//    beyond the int range.
LoopNest loop_nest(int outputs, int steps, const std::vector<Transform> &transforms);

// "split(0,64)+pad(1,16)+unroll(0,8)"; empty for no transformations.
std::string transforms_text(const std::vector<Transform> &transforms);

#endif
