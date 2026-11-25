#ifndef INTELLECT_PLACEMENT_HPP
#define INTELLECT_PLACEMENT_HPP

#include "frontend/tensor.hpp"
#include <memory>
#include <utility>
#include <vector>

namespace placement_detail {
using Tensors = std::vector<std::shared_ptr<Tensor>>;

// Operations that run as one program on one device.
struct Part {
  Device device;
  // The part computes values[i], and whatever reads it outside the part reads
  // the ARRAY handoff[i] in its place.
  Tensors values, handoff;
};

struct Split {
  // In the order they run: a part reads only the handoffs of parts before it.
  std::vector<Part> parts;
  // The results, with each one that a part computes replaced by its handoff.
  Tensors results;
  // Whether any ARRAY in the graphs is placed on another device than own.
  bool placed_elsewhere = false;
};

// Splits the graphs of results by the devices their ARRAY tensors live on, as
// place() describes. own is the function's device, where an unplaced ARRAY
// the function captures lives. An unplaced ARRAY whose id is traced_from or
// later is an input of the function or a constant it made while it was
// traced, and lives on no device. No ARRAY placed on another device gives no
// parts and the results unchanged. Throws std::invalid_argument when one
// operation reads ARRAY tensors on two devices. A source that is null is left
// for lowering to reject. updates pairs each tensor a resident function keeps
// with the result that replaces it, so that the split can put a returned view
// of the tensor into the program that computes its replacement.
using Updates = std::vector<std::pair<const Tensor *, const Tensor *>>;
Split split_by_device(const Tensors &results, int traced_from, Device own, const Updates &updates = {});
}

#endif
