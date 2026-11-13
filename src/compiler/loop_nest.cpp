#include "compiler/loop_nest.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace {
const char *transform_name(TransformKind kind) {
  switch (kind) {
  case TransformKind::Split:
    return "split";
  case TransformKind::Unroll:
    return "unroll";
  case TransformKind::Group:
    return "group";
  case TransformKind::Local:
    return "local";
  case TransformKind::Share:
    return "share";
  case TransformKind::Pad:
    return "pad";
  }
  throw std::invalid_argument("unknown loop transformation");
}

std::string text(const Transform &t) {
  return std::string(transform_name(t.kind)) + "(" + std::to_string(t.axis) + "," +
         std::to_string(t.amount) + ")";
}

void apply(LoopNest &nest, const Transform &t) {
  auto reject = [&](const std::string &why) {
    throw std::invalid_argument(text(t) + ": " + why);
  };
  if (t.axis < 0 || static_cast<size_t>(t.axis) >= nest.axes.size())
    reject("the nest has " + std::to_string(nest.axes.size()) + " axes");
  const auto at = nest.axes.begin() + t.axis;
  const Axis axis = *at;
  switch (t.kind) {
  case TransformKind::Local: {
    if (axis.kind != AxisKind::Loop)
      reject("needs a loop axis over output positions");
    if (t.axis == 0 && nest.tail)
      reject("the first axis of a nest with a tail holds whole groups only");
    if (t.amount < 2 || t.amount > axis.extent || axis.extent % t.amount)
      reject("needs an amount of 2 or more that divides the axis's " +
             std::to_string(axis.extent) + " positions");
    if (std::max(nest.threads(), 1) > max_local_threads / t.amount)
      reject("leaves more than " + std::to_string(max_local_threads) + " threads in a block");
    const Axis inner{AxisKind::Local, axis.stride, t.amount};
    if (t.amount == axis.extent) {
      *at = inner;
      return;
    }
    *at = {AxisKind::Loop, axis.stride * t.amount, axis.extent / t.amount};
    nest.axes.insert(at + 1, inner);
    return;
  }
  case TransformKind::Pad: {
    if (axis.kind != AxisKind::Loop)
      reject("needs a loop axis over output positions");
    if (nest.tail)
      reject("a nest with a tail takes no padded axis");
    if (t.amount < 2 || axis.extent % t.amount == 0)
      reject("needs a multiple of 2 or more that does not divide the axis's " +
             std::to_string(axis.extent) + " positions already");
    const long long end = static_cast<long long>(axis.stride) * axis.extent;
    for (const PaddedDigit &pad : nest.pads)
      if (axis.stride < static_cast<long long>(pad.stride) * pad.extent && pad.stride < end)
        reject("the axis is part of a padded digit already");
    const long long padded = (axis.extent / t.amount + 1LL) * t.amount;
    if (nest.positions / axis.extent * padded > std::numeric_limits<int>::max())
      reject("pads the nest beyond the int index range");
    // Every digit above the axis moves up with it.
    auto above = [&](int stride) { return static_cast<int>(stride / axis.extent * padded); };
    for (auto outer = nest.axes.begin(); outer != at; ++outer)
      outer->stride = above(outer->stride);
    for (PaddedDigit &pad : nest.pads)
      if (pad.stride > axis.stride)
        pad.stride = above(pad.stride);
    nest.positions = above(nest.positions);
    nest.pads.insert(std::find_if(nest.pads.begin(), nest.pads.end(),
                                  [&](const PaddedDigit &pad) { return pad.stride > axis.stride; }),
                     {axis.stride, static_cast<int>(padded), axis.extent});
    at->extent = static_cast<int>(padded);
    return;
  }
  case TransformKind::Share:
    if (axis.kind != AxisKind::Reduce || nest.partials() != 1 || nest.shared_steps())
      reject("needs the reduce axis of a nest with no group or shared axis");
    if (t.amount < 2 || t.amount > max_shared_steps)
      reject("needs chunks of 2 to " + std::to_string(max_shared_steps) + " steps");
    *at = {AxisKind::Reduce, t.amount, axis.extent / t.amount + (axis.extent % t.amount != 0)};
    nest.axes.insert(at + 1, {AxisKind::Shared, 1, t.amount});
    return;
  case TransformKind::Split:
  case TransformKind::Unroll: {
    const bool unroll = t.kind == TransformKind::Unroll;
    if (axis.kind != AxisKind::Loop)
      reject("needs a loop axis over output positions");
    if (t.axis == 0 && nest.tail)
      reject("the first axis of a nest with a tail holds whole groups only");
    // Only the stage's whole output can end in a short group: its last one.
    const bool whole = t.axis == 0 && axis.stride == 1 && axis.extent == nest.outputs;
    if (t.amount > axis.extent)
      reject("asks for more than the axis's " + std::to_string(axis.extent) + " positions");
    const bool divides = t.amount >= 2 && axis.extent % t.amount == 0;
    const bool ragged = unroll && whole && t.amount >= 2 && t.amount < axis.extent && !divides;
    if (!divides && !ragged)
      reject("needs an amount of 2 or more that divides the axis's " +
             std::to_string(axis.extent) + " positions");
    if (unroll && nest.lanes() > max_unrolled_lanes / t.amount)
      reject("leaves more than " + std::to_string(max_unrolled_lanes) + " lanes");
    if (ragged)
      nest.tail = axis.extent % t.amount;
    const Axis inner{unroll ? AxisKind::Unroll : AxisKind::Loop, axis.stride, t.amount};
    if (t.amount == axis.extent) {
      if (!unroll)
        reject("needs an amount below the axis's " + std::to_string(axis.extent) + " positions");
      *at = inner;
      return;
    }
    *at = {AxisKind::Loop, axis.stride * t.amount, axis.extent / t.amount};
    nest.axes.insert(at + 1, inner);
    return;
  }
  case TransformKind::Group:
    if (axis.kind != AxisKind::Reduce || nest.shared_steps())
      reject("needs the reduce axis of a nest with no shared axis");
    if (nest.groups().size() == static_cast<size_t>(max_group_axes))
      reject("the nest has " + std::to_string(max_group_axes) + " group axes already");
    if (t.amount < 2 || t.amount > max_group || (t.amount & (t.amount - 1)))
      reject("needs a power of two from 2 to " + std::to_string(max_group) + " partials");
    *at = {AxisKind::Reduce, axis.stride * t.amount,
           axis.extent / t.amount + (axis.extent % t.amount != 0)};
    nest.axes.insert(at + 1, {AxisKind::Group, axis.stride, t.amount});
    return;
  }
  reject("unknown loop transformation");
}
} // namespace

int LoopNest::lanes() const {
  int count = 1;
  for (const Axis &axis : axes)
    if (axis.kind == AxisKind::Unroll)
      count *= axis.extent;
  return count;
}

int LoopNest::partials() const {
  int count = 1;
  for (const Axis &axis : axes)
    if (axis.kind == AxisKind::Group)
      count *= axis.extent;
  return count;
}

int LoopNest::threads() const {
  int count = 0;
  for (const Axis &axis : axes)
    if (axis.kind == AxisKind::Local)
      count = std::max(count, 1) * axis.extent;
  return count;
}

int LoopNest::shared_steps() const {
  for (const Axis &axis : axes)
    if (axis.kind == AxisKind::Shared)
      return axis.extent;
  return 0;
}

std::vector<int> LoopNest::groups() const {
  std::vector<int> extents;
  for (const Axis &axis : axes)
    if (axis.kind == AxisKind::Group)
      extents.push_back(axis.extent);
  return extents;
}

LoopNest loop_nest(int outputs, int steps, const std::vector<Transform> &transforms) {
  LoopNest nest{{{AxisKind::Loop, 1, outputs}}, outputs, steps};
  nest.positions = outputs;
  if (steps)
    nest.axes.push_back({AxisKind::Reduce, 1, steps});
  for (const Transform &t : transforms)
    apply(nest, t);
  return nest;
}

std::string transforms_text(const std::vector<Transform> &transforms) {
  std::string result;
  for (const Transform &t : transforms)
    result += (result.empty() ? "" : "+") + text(t);
  return result;
}
