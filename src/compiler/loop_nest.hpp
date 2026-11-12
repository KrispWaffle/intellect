#ifndef LOOP_NEST_HPP
#define LOOP_NEST_HPP

#include <string>
#include <vector>

// A stage runs a nest of loops: over the positions of its output and, inside
// them, over the steps of its matmul or reduction, when it has one. An axis
// is one loop of that nest. It runs one digit of the stage's flat output index
// (Loop, Unroll) or of its step (Reduce, Group): the values
// (index / stride) % extent.
enum class AxisKind {
  // Output positions, one iteration each. The backend decides how iterations
  // run: CPU loops, or a GPU thread or invocation each.
  Loop,
  // Output positions computed side by side in one iteration, each in an
  // accumulator of its own that adds its terms in the scalar order. Such
  // lanes share every read that does not depend on their axis.
  Unroll,
  // Steps in order, each output in one accumulator.
  Reduce,
  // Steps dealt across partial sums: step r adds into partial r % extent, and
  // the partials fold after the loop (see Linearizer::emit_reduce), so the
  // sum's terms combine in another order than the scalar loop's.
  Group,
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
  // Deals the steps of the Reduce axis across `amount` partial sums: the
  // axis becomes groups of `amount` steps and a Group axis.
  Group,
};

struct Transform {
  TransformKind kind;
  int axis, amount;
  bool operator==(const Transform &) const = default;
};

// Every lane repeats the stage's body in its source.
inline constexpr int max_unrolled_lanes = 64;
inline constexpr int max_partial_sums = 64;

// Outermost first: the output axes by falling stride, then the step axes.
// outputs and steps count the values of each index; steps is 0 when the stage
// has no matmul or reduction loop. The Reduce axis above a Group axis runs
// ceil(steps / partials) groups, the last of them short when the partials do
// not divide steps.
// With a tail, the first axis counts only the whole groups of the Unroll axis
// after it, so the axes cover outputs - tail positions, and one more
// iteration computes the last `tail` outputs as lanes.
struct LoopNest {
  std::vector<Axis> axes;
  int outputs = 0, steps = 0;
  int tail = 0;
  // Outputs per iteration: the product of the Unroll extents.
  int lanes() const;
  // Partial sums per output: the Group extent, or 1.
  int partials() const;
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
//  - a Group amount that is no power of two from 2 to max_partial_sums, and a
//    second Group.
LoopNest loop_nest(int outputs, int steps, const std::vector<Transform> &transforms);

// "split(0,64)+unroll(0,8)"; empty for no transformations.
std::string transforms_text(const std::vector<Transform> &transforms);

#endif
