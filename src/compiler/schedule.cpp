#include "compiler/schedule.hpp"
#include "compiler/schedule_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {
bool is_leaf(const IOp &node) {
  return node.op == Op::ARRAY || node.op == Op::CONST;
}

// RESHAPE and PERMUTE are index remaps that fuse into their consumer.
bool needs_stage(const IOp &node) {
  return node.op == Op::MATMUL || has_axis(node.op) ||
         (node.op == Op::REDUCE && !node.reduction.axes.empty());
}

// A gather or scatter stage is always scalar and reads each operand element
// through Linearizer::read, so a broadcast constant operand needs no buffer.
// Matmul and reduction schedules address their operand buffers directly.
bool inline_operand(const IOp &compute, const IOp &operand) {
  return has_axis(compute.op) && broadcast_constant(operand);
}

// A chain of these is a strided view of its source (see strided_view).
bool is_movement(const IOp &node) {
  return node.op == Op::RESHAPE || node.op == Op::PERMUTE;
}

// Reads its source at another index, so the linearizer evaluates the source in
// a context of its own.
bool is_remap(const IOp &node) {
  return is_movement(node) || node.op == Op::SLICE || node.op == Op::PAD;
}

bool is_elementwise(const IOp &node) {
  switch (node.op) {
  case Op::EXP: case Op::LOG: case Op::SQRT: case Op::ABS: case Op::TANH: case Op::ERF:
  case Op::SIN: case Op::COS:
  case Op::ADD: case Op::SUB: case Op::MUL: case Op::DIV: case Op::MINIMUM:
  case Op::MAXIMUM: case Op::CMPLT: case Op::CMPEQ: case Op::POW: case Op::WHERE:
  case Op::RAND:
    return true;
  default:
    return false;
  }
}

// An unmeasured envelope around the prototype, which measured one block per
// row only at 256 and 512 columns. Below a warp most threads idle; the static
// shared row buffer stays at 16 KiB or less.
constexpr int cuda_row_min_columns = 32;
constexpr int cuda_row_max_columns = 4096;
// Each reduction's pass evaluates its operand again from the stage's inputs,
// so a group's work and source grow with the square of its reductions. Norm,
// softmax, log-softmax and logsumexp need 2.
constexpr size_t cuda_row_max_reductions = 4;

// A keepdims reduction over the last axis of a nonempty rank >= 2 operand.
bool row_reduction(const IOp &node) {
  if (node.op != Op::REDUCE || !node.reduction.keepdims)
    return false;
  const auto &shape = node.src[0]->shape;
  const int rank = static_cast<int>(shape.size());
  return rank >= 2 && node.reduction.axes == std::vector<int>{rank - 1} &&
         shape.back() >= cuda_row_min_columns && shape.back() <= cuda_row_max_columns &&
         element_count(shape) > 0;
}

// Reductions that CUDA row stages evaluate in place. Unlike other reductions,
// they do not materialize their operand, and they own a stage only when they
// are a root or shared between stages.
using RowReductions = std::unordered_set<const IOp *>;

struct GraphInfo {
  std::vector<IOpPtr> order;
  std::vector<IOpPtr> inputs;
  std::unordered_map<const IOp *, size_t> consumers;
};

void check_backend(genType backend) {
  if (backend != genType::C && backend != genType::LLVM &&
      backend != genType::ASM && backend != genType::CUDA && backend != genType::WGSL)
    throw std::invalid_argument("plan has an unsupported backend");
}

void validate_node(const IOp &node, const std::string &where) {
  if (node.dtype != Dtype::FLOAT)
    throw std::invalid_argument(where + " must have dtype float");
  element_count(node.shape);
  size_t arity = 2;
  switch (node.op) {
  case Op::CONST:
    if (!node.src.empty() || !node.shape.empty() ||
        !std::holds_alternative<float>(node.arg))
      throw std::invalid_argument(where +
                                  " must be a scalar float with no sources");
    return;
  case Op::ARRAY:
    if (!node.src.empty())
      throw std::invalid_argument(where + " must have no sources");
    checked_numel(node.shape);
    return;
  case Op::RAND:
    if (!std::holds_alternative<int>(node.arg))
      throw std::invalid_argument(where + " must have an int stream");
    arity = 1;
    break;
  case Op::REDUCE:
  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::SIN:
  case Op::COS:
  case Op::RESHAPE:
  case Op::PERMUTE:
  case Op::EXPAND:
  case Op::SLICE:
  case Op::PAD:
    arity = 1;
    break;
  case Op::WHERE:
  case Op::SCATTER:
  case Op::SCATTER_ADD:
    arity = 3;
    break;
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::POW:
  case Op::MATMUL:
  case Op::GATHER:
    break;
  default:
    throw std::invalid_argument("unsupported op in " + where +
                                "; kernels support ARRAY, CONST, ADD, SUB, "
                                "MUL, DIV, MINIMUM, MAXIMUM, CMPLT, CMPEQ, WHERE, "
                                "EXP, LOG, SQRT, ABS, TANH, ERF, POW, SIN, COS, "
                                "REDUCE, MATMUL, RESHAPE, PERMUTE, EXPAND, SLICE, "
                                "PAD, GATHER, SCATTER, SCATTER_ADD and RAND");
  }
  if (node.src.size() != arity)
    throw std::invalid_argument(where + " needs " + std::to_string(arity) +
                                " sources, has " +
                                std::to_string(node.src.size()));
  for (const auto &s : node.src)
    if (!s)
      throw std::invalid_argument(where + " has a null source");
}

void validate_result(const IOp &node, const std::string &where) {
  std::vector<int> expect;
  try {
    if (node.op == Op::REDUCE) {
      const auto &in = node.src[0]->shape;
      ReduceSpec spec = checked_reduce_spec(in, node.reduction);
      if (spec.axes != node.reduction.axes)
        throw std::invalid_argument("axes are not normalized");
      expect = reduction_shape(in, spec.axes, spec.keepdims);
    } else if (node.op == Op::MATMUL) {
      expect = matmul_shape(node.src[0]->shape, node.src[1]->shape);
    } else if (node.op == Op::GATHER) {
      expect = gather_shape(node.src[0]->shape, node.src[1]->shape, node.axis);
    } else if (node.op == Op::SCATTER || node.op == Op::SCATTER_ADD) {
      if (gather_shape(node.src[2]->shape, node.src[0]->shape, node.axis) !=
          node.src[1]->shape)
        throw std::invalid_argument("values do not have the shape gather gives for these ids");
      expect = node.src[2]->shape;
    } else if (node.op == Op::EXP || node.op == Op::LOG ||
               node.op == Op::SQRT || node.op == Op::ABS || node.op == Op::TANH ||
               node.op == Op::ERF || node.op == Op::SIN || node.op == Op::COS) {
      expect = node.src[0]->shape;
    } else if (node.op == Op::RESHAPE) {
      if (element_count(node.shape) != element_count(node.src[0]->shape))
        throw std::invalid_argument("reshape changes the element count");
      expect = node.shape;
    } else if (node.op == Op::PERMUTE) {
      expect = permuted_shape(node.src[0]->shape, node.permutation);
    } else if (node.op == Op::EXPAND) {
      expect = broadcast_shape(node.src[0]->shape, node.shape);
    } else if (node.op == Op::SLICE) {
      check_slice(node.src[0]->shape, node.starts, node.steps, node.shape);
      expect = node.shape;
    } else if (node.op == Op::PAD) {
      check_pad(node.src[0]->shape, node.starts, node.shape);
      if (!node.steps.empty() || !std::holds_alternative<float>(node.arg))
        throw std::invalid_argument("pad needs a float fill and no steps");
      expect = node.shape;
    } else if (node.op == Op::RAND) {
      if (!node.src[0]->shape.empty())
        throw std::invalid_argument("seed is not a scalar");
      expect = node.shape;
    } else if (node.op == Op::WHERE) {
      expect = broadcast_shape(node.src[0]->shape,
                               broadcast_shape(node.src[1]->shape,
                                               node.src[2]->shape));
    } else {
      expect = broadcast_shape(node.src[0]->shape, node.src[1]->shape);
    }
  } catch (const std::invalid_argument &e) {
    throw std::invalid_argument(where + ": " + e.what());
  }
  if (expect != node.shape)
    throw std::invalid_argument(where + " has shape " +
                                shape_to_str(node.shape) +
                                " that its operands do not produce");
}

GraphInfo validate_graph(std::span<const IOpPtr> roots) {
  GraphInfo info;
  std::unordered_map<const IOp *, bool> state;
  std::vector<std::pair<IOpPtr, bool>> stack;
  for (const auto &root : roots) {
    if (!root)
      throw std::invalid_argument("cannot plan a null IOp");
    stack.emplace_back(root, false);
    while (!stack.empty()) {
      auto [node, resolved] = std::move(stack.back());
      stack.pop_back();
      if (!node)
        throw std::invalid_argument("IOp graph contains a null node");
      std::string where = op_to_str(node->op) + " id " + std::to_string(node->id);
      if (resolved) {
        validate_result(*node, where);
        state[node.get()] = true;
        info.order.push_back(node);
        continue;
      }
      if (auto it = state.find(node.get()); it != state.end()) {
        if (!it->second)
          throw std::invalid_argument("IOp graph has a cycle through " + where);
        continue;
      }
      state[node.get()] = false;
      validate_node(*node, where);
      if (node->op == Op::ARRAY)
        info.inputs.push_back(node);
      for (const auto &s : node->src)
        info.consumers[s.get()]++;
      if (is_leaf(*node)) {
        state[node.get()] = true;
        info.order.push_back(node);
        continue;
      }
      stack.push_back({node, true});
      for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
        stack.push_back({*it, false});
    }
  }
  return info;
}

using Fusions = std::unordered_map<const IOp *, IOpPtr>;
using Prologues = std::unordered_set<const IOp *>;
// Matmul operand read in place -> the matmul that reads it.
using Views = std::unordered_map<const IOp *, IOpPtr>;
// Measured on an RTX 5070 (benchmarks/2026-11-12-cuda-strict-sums). A tree
// needs 32 terms; below that every layout runs at the cost of one launch.
constexpr std::uint64_t cuda_tree_min_terms = 32;
// Over other than trailing axes a tree's lanes read addresses a row apart.
// Past 1,024 outputs the scalar path, whose threads read neighbours, won:
// 4.6 against 10.0 us for 4,096 sums of 256 terms.
constexpr std::uint64_t cuda_strided_tree_output_limit = 1024;
// A 32-lane tree holds 8 outputs in a block, whose warps read neighbouring
// addresses. From 256 outputs it took 0.45 to 0.65 of a wider tree's time
// over other than trailing axes; at 128 outputs the wider tree won.
constexpr std::uint64_t cuda_strided_narrow_tree_outputs = 256;
// A sum the scalar path keeps runs in blocks of 32 threads up to this many
// outputs: 1.23 against 1.54 us for 1,024 and 4,096 sums of 16 terms, and
// 3.8 against 4.5 us for 2,048 sums of 256 terms over the leading axis. At
// 65,536 sums of 4 terms the 256-thread blocks won, 1.23 against 1.77 us.
constexpr std::uint64_t cuda_sum_block_output_limit = 4096;
constexpr int cuda_sum_block_threads = 32;
constexpr std::uint64_t cuda_scalar_prologue_output_cutoff = 4096;
constexpr std::uint64_t cuda_scalar_prologue_min_terms = 256;
constexpr std::uint64_t cuda_minmax_scalar_prologue_output_cutoff = 1024;

// Reshapes, permutes, slices and broadcasts of a leaf, a compute result or a
// value that partition stores: a shared pad or one of `reread`. Reading such a
// view costs index math and one load, so every consumer reads it in place. A
// pad also tests each padded coordinate, so a shared pad is stored once
// instead.
bool view_of_stored(const IOp &node,
                    const std::unordered_map<const IOp *, size_t> &consumers,
                    const std::unordered_set<const IOp *> &reread) {
  const IOp *source = &node;
  while (is_movement(*source) || source->op == Op::SLICE || source->op == Op::EXPAND)
    source = source->src[0].get();
  // find, not at: MSVC 14.44 crashes (C1001) compiling consumers.at here. A
  // source below node is an operand, so it has a count.
  return is_leaf(*source) || needs_stage(*source) ||
         (source != &node && (reread.count(source) ||
                              (source->op == Op::PAD && consumers.find(source)->second > 1)));
}

// `reread` are values stored in addition to what partition stores itself: the
// pads, elementwise values and permutes a reduction reads more than once per
// element.
std::vector<IOpPtr> partition(std::span<const IOpPtr> roots,
                             const std::vector<IOpPtr> &order,
                             const Fusions &fusions,
                             const Prologues &prologues = {},
                             const Views &views = {},
                             const RowReductions &rows = {},
                             const std::unordered_set<const IOp *> &reread = {}) {
  // A fused remap reads its source at another index, so a value below it with
  // another consumer would be evaluated once per path, exponentially often in
  // chains. Store such a value instead, unless it is a view of stored data.
  std::unordered_map<const IOp *, size_t> consumers;
  for (const auto &node : order)
    for (const auto &source : node->src)
      ++consumers[source.get()];
  for (const auto &root : roots)
    ++consumers[root.get()];
  std::unordered_set<const IOp *> stored = reread, seen;
  std::vector<const IOp *> pending;
  for (const auto &node : order)
    if (is_remap(*node))
      pending.push_back(node->src[0].get());
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (is_leaf(*node) || needs_stage(*node) || !seen.insert(node).second)
      continue;
    if (consumers[node] > 1 && !view_of_stored(*node, consumers, reread)) {
      stored.insert(node);
      continue;
    }
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  std::unordered_map<const IOp *, const IOp *> fused_owner;
  for (const auto &[value, compute] : fusions)
    fused_owner[compute.get()] = value;
  // Propagate ownership through each epilogue. Nothing outside a legal
  // epilogue reads its matmul or nodes before the endpoint, so this claims
  // exactly those nodes.
  for (const auto &node : order)
    for (const auto &source : node->src)
      if (auto fused = fused_owner.find(source.get());
          fused != fused_owner.end() && node.get() != fused->second)
        fused_owner[node.get()] = fused->second;
  // A prologue belongs to its reduction's final stage, including an epilogue.
  // Do this after forward propagation: its operands keep their own boundaries.
  for (const auto *reduce : prologues) {
    auto epilogue = fused_owner.find(reduce);
    fused_owner[reduce->src[0].get()] =
        epilogue == fused_owner.end() ? reduce : epilogue->second;
  }
  // Likewise a view joins its matmul's stage; the chain's source stays a
  // leaf or its own compute stage.
  for (const auto &[operand, matmul] : views) {
    auto epilogue = fused_owner.find(matmul.get());
    fused_owner[operand] = epilogue == fused_owner.end() ? matmul.get() : epilogue->second;
  }
  // Like a root, a stored value owns its stage and fuses its own operands.
  std::unordered_map<const IOp *, const IOp *> owner;
  for (const auto &root : roots)
    owner.emplace(root.get(), root.get());
  for (const auto *node : stored)
    owner.emplace(node, node);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const IOp *node = it->get();
    if (is_leaf(*node))
      continue;
    bool own = (needs_stage(*node) && !rows.count(node)) || fusions.count(node);
    if (auto fused = fused_owner.find(node); fused != fused_owner.end())
      owner[node] = fused->second;
    else if (own)
      owner[node] = node;
    // A matmul epilogue's endpoint, like any other node, evaluates the operands
    // no other stage reads. Computes and reduction epilogues store them.
    const bool stores = own && !(fusions.count(node) && fusions.at(node)->op == Op::MATMUL);
    const IOp *stage = owner.at(node);
    for (const auto &s : node->src) {
      if (is_leaf(*s))
        continue;
      if (auto fused = fused_owner.find(s.get());
          fused != fused_owner.end() && fused->second == stage) {
        owner[s.get()] = stage;
        continue;
      }
      // A value two stages evaluate owns a stage of its own, unless it is a
      // view of stored data, which each reads in place.
      const bool separate = stores && !inline_operand(*node, *s);
      auto [entry, fresh] = owner.try_emplace(s.get(), separate ? s.get() : stage);
      if (!fresh && (separate || (entry->second != stage &&
                                  !view_of_stored(*s, consumers, reread))))
        entry->second = s.get();
    }
  }
  std::vector<IOpPtr> stages;
  for (const auto &node : order) {
    auto it = owner.find(node.get());
    if (it != owner.end() && it->second == node.get())
      stages.push_back(node);
  }
  return stages;
}

std::unordered_set<const IOp *> boundary_set(const std::vector<IOpPtr> &baseline) {
  std::unordered_set<const IOp *> result;
  for (const auto &node : baseline)
    result.insert(node.get());
  return result;
}

// Reduction epilogues: single-consumer chains of elementwise operations of the
// reduction's shape whose side inputs are leaves or Baseline boundaries.
Fusions select_fusions(const GraphInfo &graph,
                        const std::vector<IOpPtr> &baseline,
                        bool include_prefixes = false) {
  const auto boundaries = boundary_set(baseline);
  Fusions result;
  for (const auto &node : graph.order) {
    const bool unary = node->op == Op::EXP || node->op == Op::LOG ||
                       node->op == Op::SQRT || node->op == Op::ABS ||
                       node->op == Op::TANH || node->op == Op::ERF ||
                       node->op == Op::SIN || node->op == Op::COS;
    const bool binary = node->op == Op::ADD || node->op == Op::SUB ||
                        node->op == Op::MUL || node->op == Op::DIV ||
                        node->op == Op::MINIMUM || node->op == Op::MAXIMUM ||
                        node->op == Op::CMPLT || node->op == Op::CMPEQ ||
                        node->op == Op::POW;
    if (!unary && !binary)
      continue;
    for (size_t side = 0; side < node->src.size(); ++side) {
      const auto &source = node->src[side];
      auto prefix = result.find(source.get());
      auto compute = prefix == result.end() ? source : prefix->second;
      if (compute->op != Op::REDUCE || compute->reduction.axes.empty() ||
          source->shape != node->shape || graph.consumers.at(source.get()) != 1)
        continue;
      if (binary) {
        const auto &other = node->src[1 - side];
        if (!is_leaf(*other) && !boundaries.count(other.get()))
          continue;
      }
      result.emplace(node.get(), compute);
      break;
    }
  }
  if (include_prefixes)
    return result;
  // Keep only the endpoint of each chain. Prefixes remain available above so
  // validation can also accept an explicitly chosen shorter epilogue.
  auto endpoints = result;
  for (const auto &[value, compute] : result)
    for (const auto &source : value->src)
      if (auto prefix = result.find(source.get());
          prefix != result.end() && prefix->second == compute)
        endpoints.erase(source.get());
  return endpoints;
}

// Every endpoint -> matmul at which the matmul's stage may end, for the
// matmuls in owners. The stage evaluates the matmul, its epilogue up to the
// endpoint and the inline values those read. An epilogue node is elementwise,
// has the matmul's shape and reads the matmul or a non-boundary epilogue node,
// so a Baseline boundary can only end an epilogue. An inline value is any other
// non-leaf, non-boundary operand, built from leaves, boundaries and inline
// values. Each node joins at most one matmul's stage, and RAND never joins. A
// matmul outside owners is stored, so a stage reads it as an operand. An
// endpoint is legal when nothing outside its stage, a returned program output
// included, reads the matmul or any other node of the stage.
Fusions legal_epilogues(const GraphInfo &graph, const std::vector<IOpPtr> &baseline,
                        const std::unordered_set<const IOp *> &owners) {
  const auto boundaries = boundary_set(baseline);
  auto uses = [&](const IOp *node) {
    auto it = graph.consumers.find(node);
    return it == graph.consumers.end() ? size_t(0) : it->second;
  };
  // A matmul or epilogue node -> its matmul, an inline value -> the matmul
  // whose stage reads it, and a matmul -> the reader edges into its stage that
  // come from nodes not seen yet.
  std::unordered_map<const IOp *, IOpPtr> region, inlined;
  std::unordered_map<const IOp *, size_t> unread;
  // The inline values node would add to matmul's stage, the reader edges into
  // the stage it consumes and the edges those values add, or nullopt when node
  // cannot join that stage.
  struct Join {
    std::vector<const IOp *> added;
    size_t inside = 0, added_uses = 0;
  };
  auto join = [&](const IOp &node, const IOpPtr &matmul) -> std::optional<Join> {
    // node's operands, then those of each inline value it adds; true marks node's.
    std::vector<std::pair<const IOp *, bool>> pending;
    for (const auto &s : node.src)
      pending.emplace_back(s.get(), true);
    Join result;
    for (size_t i = 0; i < pending.size(); i++) {
      // MSVC 14.44 crashes compiling a structured binding here.
      const IOp *s = pending[i].first;
      const bool direct = pending[i].second;
      const auto r = region.find(s);
      const auto in = inlined.find(s);
      if ((direct && r != region.end() && r->second == matmul &&
           (s == matmul.get() || !boundaries.count(s))) ||
          (in != inlined.end() && in->second == matmul) ||
          std::find(result.added.begin(), result.added.end(), s) != result.added.end()) {
        ++result.inside;
      } else if (s == matmul.get() ||
                 (r != region.end() && r->second.get() != s && !boundaries.count(s)) ||
                 in != inlined.end() || s->op == Op::RAND) {
        // An inline value that reads the matmul, or another stage's node.
        // Another matmul is stored: this stage reading it keeps it unfused.
        return std::nullopt;
      } else if (!is_leaf(*s) && !boundaries.count(s)) {
        result.added.push_back(s);
        result.added_uses += uses(s);
        ++result.inside;
        for (const auto &source : s->src)
          pending.emplace_back(source.get(), false);
      }
    }
    return result;
  };
  Fusions legal;
  for (const auto &node : graph.order) {
    if (node->op == Op::MATMUL) {
      if (!owners.count(node.get()))
        continue;
      region[node.get()] = node;
      unread[node.get()] = uses(node.get());
      continue;
    }
    if (!is_elementwise(*node) || node->op == Op::RAND)
      continue;
    // Of the stages node could join, prefer one it ends legally. In m1 + m2
    // where m1 has another reader, m1's stage never becomes legal but m2's
    // does.
    const size_t closed = uses(node.get());
    IOpPtr matmul;
    std::optional<Join> joined;
    size_t open = 0;
    for (const auto &s : node->src) {
      auto it = region.find(s.get());
      if (it == region.end() || (it->second != s && boundaries.count(s.get())) ||
          it->second->shape != node->shape)
        continue;
      auto candidate = join(*node, it->second);
      if (!candidate)
        continue;
      const size_t after =
          unread.at(it->second.get()) + closed + candidate->added_uses - candidate->inside;
      if (!matmul || after == closed) {
        matmul = it->second;
        joined = std::move(candidate);
        open = after;
      }
      if (after == closed)
        break;
    }
    if (!matmul)
      continue;
    region[node.get()] = matmul;
    for (const auto *value : joined->added)
      inlined[value] = matmul;
    unread.at(matmul.get()) = open;
    if (open == closed)
      legal.emplace(node.get(), matmul);
  }
  return legal;
}

// Each matmul's latest legal endpoint in graph order. Every later legal
// endpoint reads an earlier one, so this is the largest stage.
Fusions longest_epilogues(const GraphInfo &graph, const Fusions &legal) {
  std::unordered_map<const IOp *, const IOp *> latest;
  for (const auto &node : graph.order)
    if (auto it = legal.find(node.get()); it != legal.end())
      latest[it->second.get()] = node.get();
  Fusions result;
  for (const auto &[matmul, endpoint] : latest)
    result.emplace(endpoint, legal.at(endpoint));
  return result;
}

std::vector<const IOp *> fused_nodes(const IOp *value,
                                     const std::unordered_set<const IOp *> &stops) {
  std::vector<const IOp *> result, pending{value};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (is_leaf(*node) || (node != value && stops.count(node)) || !seen.insert(node).second)
      continue;
    result.push_back(node);
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  return result;
}

using BufferMap = std::unordered_map<const IOp *, size_t>;

BufferMap buffer_map(const KernelPlan &plan) {
  BufferMap result;
  for (size_t i = 0; i < plan.buffer_specs.size(); i++)
    result.emplace(plan.buffer_specs[i].source.get(), i);
  return result;
}

std::vector<size_t> stage_reads(const StagePlan &stage,
                                const BufferMap &bindings) {
  if (checked_numel(stage.value->shape) == 0)
    return {};
  std::unordered_set<const IOp *> seen;
  std::unordered_set<size_t> reads;
  std::vector<IOpPtr> stack{stage.value};
  while (!stack.empty()) {
    auto node = std::move(stack.back());
    stack.pop_back();
    if (!seen.insert(node.get()).second || node->op == Op::CONST)
      continue;
    auto bound = bindings.find(node.get());
    if (node->op == Op::ARRAY ||
        (node != stage.value && bound != bindings.end())) {
      if (bound == bindings.end())
        throw std::invalid_argument("stage reads an unbound value");
      reads.insert(bound->second);
      continue;
    }
    if ((node->op == Op::MATMUL && node->src[0]->shape.back() == 0) ||
        (node->op == Op::REDUCE &&
         reduction_size(node->src[0]->shape, node->reduction.axes) == 0) ||
        (node->op == Op::GATHER && node->src[0]->shape[node->axis] == 0) ||
        (node->op == Op::PAD && element_count(node->src[0]->shape) == 0))
      continue;
    // With no ids, a scatter reads only its table.
    if ((node->op == Op::SCATTER || node->op == Op::SCATTER_ADD) &&
        element_count(node->src[0]->shape) == 0) {
      stack.push_back(node->src[2]);
      continue;
    }
    for (const auto &s : node->src)
      stack.push_back(s);
  }
  std::vector<size_t> result(reads.begin(), reads.end());
  std::sort(result.begin(), result.end());
  return result;
}

// Group transformations on the reduce axis of an untransformed nest: axis 1,
// after the loop over outputs. Each later one groups the groups before it.
StageSchedule grouped(std::initializer_list<int> amounts) {
  StageSchedule schedule;
  for (int amount : amounts)
    schedule.transforms.push_back({TransformKind::Group, 1, amount});
  return schedule;
}

bool contiguous_reduction(const IOp &reduce) {
  const auto &shape = reduce.src[0]->shape;
  const auto &axes = reduce.reduction.axes;
  if (axes.empty()) return false;
  for (size_t q = 1; q < axes.size(); q++)
    if (axes[q] != axes[q - 1] + 1) return false;
  for (size_t d = axes.back() + 1; d < shape.size(); d++)
    if (shape[d] != 1) return false;
  return true;
}

// The scalar path with `threads` neighbouring outputs to a block.
StageSchedule thread_blocks(int threads) {
  StageSchedule schedule;
  schedule.transforms.push_back({TransformKind::Local, 0, threads});
  return schedule;
}

// A CUDA reduction outside Baseline: a tree where its lanes pay, else the
// scalar path, in 32-thread blocks for a small enough sum or mean.
StageSchedule select_reduction(const StagePlan &stage, std::string &reason) {
  const auto &reduce = *stage.compute;
  ReduceKind kind = reduce.reduction.kind;
  bool exact = kind == ReduceKind::Min || kind == ReduceKind::Max;
  const auto &shape = reduce.src[0]->shape;
  const auto &axes = reduce.reduction.axes;
  std::uint64_t outputs = checked_numel(stage.value->shape);
  std::uint64_t count = reduction_size(shape, axes);
  const bool contiguous = contiguous_reduction(reduce);
  const bool strided = !contiguous && outputs > cuda_strided_tree_output_limit;
  if (!outputs || count < cuda_tree_min_terms || strided) {
    reason = strided ? "strided reduction keeps coalesced scalar loads"
                     : "reduction below tree threshold";
    // Local needs whole blocks.
    if (exact || !outputs || !count || outputs > cuda_sum_block_output_limit ||
        outputs % cuda_sum_block_threads)
      return {};
    reason += ", in 32-thread blocks";
    return thread_blocks(cuda_sum_block_threads);
  }
  // Aim for about 64K threads in flight, with at least 8 terms per thread.
  int threads = 32, blocks = 1;
  const bool narrow = !contiguous && outputs >= cuda_strided_narrow_tree_outputs;
  while (!narrow && threads < 1024 && outputs * threads * 2 <= 65536 &&
         std::uint64_t(threads) * 16 <= count)
    threads *= 2;
  while (threads == 1024 && blocks < 32 && outputs * threads * blocks * 2 <= 65536 &&
         std::uint64_t(threads) * blocks * 16 <= count)
    blocks *= 2;
  reason = exact ? "exact tree min/max" : "reassociated tree sum";
  return tree_reduction_schedule(threads, blocks);
}

// When a C or LLVM matmul unrolls its outputs: when it reaches the minimum M,
// K and N of a row and that row's multiple divides N. The rows were calibrated
// for the handwritten block kernels that lanes replaced.
struct CpuMatmulBlockThreshold {
  int min_m, min_k, min_n, n_multiple;
};
constexpr CpuMatmulBlockThreshold c_matmul_block_thresholds[] = {
    {8, 64, 8, 1},
};
constexpr CpuMatmulBlockThreshold llvm_matmul_block_thresholds[] = {
    {8, 64, 8, 8},
    {8, 8, 16, 1},
};

// A batched or broadcast matmul blocks by the tables above for one of its
// matrices, from this K. In a 196-shape batched sweep on a Ryzen 7 7800X3D
// with clang 23.1.4, every LLVM block the tables chose ran 0.54-0.95x scalar's speed at K = 8 to 24 and
// 1.09-16x from 32; the C table starts at 64.
constexpr int cpu_batched_block_min_k = 32;

// The lanes of a C or LLVM matmul's output block (see unroll_flat), or 0 for
// a scalar stage: the widest of 32, 16 and 8 that divides N, so the lanes lie
// along a row and share its element of the left operand, else 4, whose groups
// cross rows. Against the handwritten block4 and block8 kernels, over the 110
// C and 143 LLVM shapes of a 220-shape sweep that the tables select (Ryzen 7
// 7800X3D, GCC 15.2 for C and clang 21.1 for LLVM, one thread, medians of
// four passes; benchmarks/2026-11-12-cpu-matmul-lanes):
//  - these lanes took 0.16 to 0.99 times the kernel's time on C, median 0.22,
//    and 0.23 to 1.06 times on LLVM, median 0.63. The two LLVM shapes above
//    1.05, 127x129x65 alone and in a batch of 16, take 4 lanes;
//  - lanes of the kernel's own width matched it on LLVM (0.91 to 1.07, median
//    1.00: clang compiles both to the same inner loop) but not on C, where
//    the kernel won by up to 1.19 at columns a 2 or 4 KiB stride apart
//    (512-column attention, 1024^3), because every load misses there and
//    wider lanes make fewer;
//  - 8 or more lanes that cross rows lost on LLVM by 1.07 to 1.18 on odd N.
int cpu_matmul_block_width(const IOp &compute, genType backend) {
  if ((backend != genType::C && backend != genType::LLVM) || compute.op != Op::MATMUL)
    return 0;
  const auto &a = compute.src[0]->shape, &b = compute.src[1]->shape;
  if (a.size() < 2 || b.size() < 2 || !checked_numel(compute.shape) || !a.back())
    return 0;
  const int m = a[a.size() - 2], k = a.back(), n = b.back();
  if ((a.size() > 2 || b.size() > 2) && k < cpu_batched_block_min_k)
    return 0;
  const std::span<const CpuMatmulBlockThreshold> thresholds =
      backend == genType::C ? std::span<const CpuMatmulBlockThreshold>(c_matmul_block_thresholds)
                            : std::span<const CpuMatmulBlockThreshold>(llvm_matmul_block_thresholds);
  for (const auto &threshold : thresholds)
    if (m >= threshold.min_m && k >= threshold.min_k && n >= threshold.min_n &&
        n % threshold.n_multiple == 0) {
      for (int lanes : {32, 16, 8})
        if (n % lanes == 0)
          return lanes;
      return 4;
    }
  return 0;
}

// On an Intel Core i7-12700, a row sum split into 8 lanes ran faster than one
// sequential sum from 24 terms with GCC 13.3 and clang 18, and no faster at 16.
constexpr int cpu_split_sum_min_terms = 32;

// Only a sum over trailing axes, whose terms are neighbors in memory, gained:
// a column sum ran no faster split, and a convolution's sum over channels and
// kernel taps ran 1.5 to 4 times slower, because its step stops folding into
// loop indices once term r goes to partial sum r % 8.
bool cpu_split_sum(const StagePlan &stage) {
  const auto &reduce = *stage.compute;
  const auto kind = reduce.reduction.kind;
  return (kind == ReduceKind::Sum || kind == ReduceKind::Mean) &&
         checked_numel(stage.value->shape) != 0 && contiguous_reduction(reduce) &&
         reduction_size(reduce.src[0]->shape, reduce.reduction.axes) >= cpu_split_sum_min_terms;
}

// Below this, lanes lost on one thread: a sum over 1 to 3 input channels, each
// term adding a 3x3 window's products, ran up to 1.1 times slower in lanes with
// C and 1.2 to 1.3 times with LLVM. Over 4 it ran as fast with C and 1.17 times
// slower with LLVM, and over 6 2.8 to 2.9 times as fast.
constexpr int cpu_output_lanes_min_terms = 4;

bool calls_math_library(const IOp &node) {
  switch (node.op) {
  case Op::EXP: case Op::LOG: case Op::TANH: case Op::ERF:
  case Op::POW: case Op::SIN: case Op::COS:
    return true;
  default:
    return false;
  }
}

// How well output lanes along operand dim `dim` of a reduction's operand fit
// it, worst first. The lanes share the part broadcast along dim; constants
// cost nothing, so lanes need some other shared part. The rest, the lane part,
// is evaluated per lane, down to the materialized values. A fused PAD there
// rules lanes out: each lane would test its own coordinates and load
// conditionally. A math library call there runs once per lane, so such an axis
// ranks below one without.
enum class LaneFit { None, MathCalls, Plain };

LaneFit lane_fit(const IOpPtr &operand, size_t dim,
                 const std::unordered_set<const IOp *> &materialized) {
  const size_t rank = operand->shape.size();
  // Below a view no dim of a node is the lane axis's, so all of it is lane part.
  struct Visit {
    const IOp *node;
    bool below_view;
  };
  std::vector<Visit> pending{{operand.get(), false}};
  std::unordered_set<const IOp *> seen[2];
  bool shares = false, math = false;
  while (!pending.empty()) {
    const auto [node, below_view] = pending.back();
    pending.pop_back();
    if (!seen[below_view].insert(node).second)
      continue;
    if (!below_view) {
      const size_t lead = rank - node->shape.size();
      if (dim < lead || node->shape[dim - lead] == 1) {
        shares |= node->op != Op::CONST && !broadcast_constant(*node);
        continue;
      }
    }
    if (is_leaf(*node) || materialized.count(node))
      continue;
    if (node->op == Op::PAD)
      return LaneFit::None;
    math |= calls_math_library(*node);
    const bool view = !is_elementwise(*node) && node->op != Op::EXPAND;
    for (const auto &source : node->src)
      pending.push_back({source.get(), below_view || view});
  }
  return !shares ? LaneFit::None : math ? LaneFit::MathCalls : LaneFit::Plain;
}

// The widest of 8, 4 and 2 lanes, at most `most`, that divides extent; 1 when
// none does.
int gpu_lanes(int extent, int most) {
  for (int lanes = most; lanes > 1; lanes /= 2)
    if (extent % lanes == 0)
      return lanes;
  return 1;
}

// On an RTX 5070 (Dawn on Vulkan), against one invocation per output, 8 lanes
// along the outer axis by 4 along the inner ran matmuls 2.8 to 4.8 times as
// fast (2048x1280x1280: 3.82 to 0.80 ms) and convolutions 3.3 to 5.1 times
// (3x3 over 320 channels at 64x64: 7.08 to 1.54 ms). 4 by 8 ran the 3x3
// convolutions of 16x16 to 64x64 outputs 10 to 14% faster than that, but 1x1
// convolutions and matmuls half as fast; 8 by 8 and 4 by 4 ran no faster. A
// workgroup-memory tile like CUDA's 64x64 ran matmuls 12 to 17% faster than 4
// by 4 lanes, slower than 8 by 4, and convolutions 1.4 to 1.9 times slower.
// With fewer invocations than 2^14 the GPU idles: a 3x3 convolution to
// [2,1280,8,8] took 1.48 ms in 5,120 invocations of 8 by 4 and 0.87 ms in
// 20,480 of 2 by 4, and a 128x1280x1280 matmul 0.19 ms against 0.13 ms.
// CUDA takes the same block for sums of products; see cuda_block_min_lanes.
constexpr int gpu_block_outer_lanes = 8;
constexpr int gpu_block_inner_lanes = 4;
constexpr std::uint64_t gpu_block_min_invocations = 1 << 14;

// The block of stage's output along its axes outer < inner: lanes along each;
// an axis of -1 takes none. Empty when no lanes are left.
std::optional<StageSchedule> gpu_block(StagePlan stage, int outer, int inner) {
  const auto &shape = stage.value->shape;
  int m = outer < 0 ? 1 : gpu_lanes(shape[static_cast<size_t>(outer)], gpu_block_outer_lanes);
  int n = inner < 0 ? 1 : gpu_lanes(shape[static_cast<size_t>(inner)], gpu_block_inner_lanes);
  const std::uint64_t outputs = checked_numel(shape);
  while (m * n > 1 && outputs / static_cast<std::uint64_t>(m * n) < gpu_block_min_invocations)
    (m >= n ? m : n) /= 2;
  if (m * n == 1)
    return std::nullopt;
  if (m > 1)
    stage.schedule = unroll_axis(stage, outer, m);
  if (n > 1)
    stage.schedule = unroll_axis(stage, inner, n);
  return stage.schedule;
}

// An output block for a sum of a product f * g: lanes along the innermost
// output axis only g varies over, which share each load of f, times lanes
// along the innermost axis only f varies over, which share each load of g. A
// convolution's window varies over output positions and its taps over output
// channels, so its block is output channels by output columns. lane_fit rules
// out an axis whose lanes would each test a fused pad.
std::optional<StageSchedule> gpu_reduction_block(
    const StagePlan &stage, const std::unordered_set<const IOp *> &materialized) {
  const auto &reduce = *stage.compute;
  const auto kind = reduce.reduction.kind;
  const auto &operand = reduce.src[0];
  const auto &out = stage.value->shape;
  if ((kind != ReduceKind::Sum && kind != ReduceKind::Mean) || checked_numel(out) == 0 ||
      reduction_size(operand->shape, reduce.reduction.axes) == 0 || operand->op != Op::MUL)
    return std::nullopt;
  const size_t rank = operand->shape.size();
  auto varies = [&](const IOpPtr &factor, size_t dim) {
    const size_t lead = rank - factor->shape.size();
    return dim >= lead && factor->shape[dim - lead] != 1;
  };
  std::vector<bool> reduced(rank, false);
  for (int a : reduce.reduction.axes)
    reduced[static_cast<size_t>(a)] = true;
  // The innermost output axis whose lanes share f, and the one for g; -1 if none.
  int shares[2] = {-1, -1};
  int axis = 0;
  for (size_t dim = 0; dim < rank; dim++) {
    if (reduced[dim]) {
      axis += reduce.reduction.keepdims;
      continue;
    }
    const bool f = varies(operand->src[0], dim), g = varies(operand->src[1], dim);
    if (f != g && out[static_cast<size_t>(axis)] % 2 == 0 &&
        lane_fit(operand, dim, materialized) != LaneFit::None)
      shares[f] = axis;
    axis++;
  }
  if (shares[0] < 0 || shares[1] < 0)
    return gpu_block(stage, std::max(shares[0], shares[1]), -1);
  return gpu_block(stage, std::min(shares[0], shares[1]), std::max(shares[0], shares[1]));
}

// A CUDA sum of a product that would keep one thread per output takes the
// output block WebGPU does, from this many lanes. On an RTX 5070, against the
// scalar stage and with the output of every call compared bit for bit
// (benchmarks/2026-11-12-cuda-lanes, two passes that agree within 1%), the
// block ran eleven convolutions and batched sums of 4 to 32 lanes in 0.13 to
// 0.93 of the time: 3x3 over 320 channels at 64x64 in 2.13 ms against 16.57,
// its 1x1 in 0.226 against 0.939, and 3x3 over 8 channels at 64x64 in 0.0085
// against 0.0114. The one block of 2 lanes, sum(a * b, {2}) of [8,64,64,1] and
// [8,1,64,64], ran 9% to 13% slower, 0.0035 ms against 0.0031 to 0.0032.
constexpr int cuda_block_min_lanes = 4;

// One invocation per output reads a contiguous row with a stride between
// neighbors, which defeats coalescing; a workgroup per output reads the row's
// terms side by side. Strided reductions keep one invocation per block of
// outputs or per output, whose neighbors already read neighboring addresses.
StageSchedule select_wgsl_reduction(const StagePlan &stage,
                                    const std::unordered_set<const IOp *> &materialized,
                                    std::string &reason) {
  const auto &reduce = *stage.compute;
  const std::uint64_t count = reduction_size(reduce.src[0]->shape, reduce.reduction.axes);
  if (!contiguous_reduction(reduce) && count) {
    if (auto block = gpu_reduction_block(stage, materialized)) {
      reason = "WGSL output block";
      return *block;
    }
    reason = "strided reduction keeps coalesced scalar loads";
    return {};
  }
  if (!checked_numel(stage.value->shape) || count < 64) {
    reason = "reduction below WGSL tree threshold";
    return {};
  }
  // At least 16 terms per invocation.
  int threads = 64;
  while (threads < 256 && std::uint64_t(threads) * 32 <= count)
    threads *= 2;
  reason = "WGSL workgroup tree reduction";
  return grouped({threads});
}

// On an AMD Ryzen 7 7800X3D with clang 23 and the library's 16 threads, lanes
// ran a convolution's sum over the window taps of 32 or 64 input channels 4.0
// to 4.5 times as fast as the C sums before them, a window-sum convolution over
// a stored padded input 1.1 to 4.7 times and batched and column sums of
// products 3.0 to 8.5 times. The innermost candidate reads neighbors in
// memory. Lanes along a batch axis, which shares nothing, ran 1.4 to 1.7 times
// slower, and a sum over trailing axes is left to split sums: lanes along its
// rows ran 6% to 19% slower at 16 terms. With a math library call in every
// candidate's lane part, lanes still ran 1.9 times as fast with LLVM and 7% to
// 10% faster with C, while 8 lanes over a fused PAD ran a padded window sum 1.1
// to 1.6 times slower than one sum with C. The rule does not model how often
// each lane re-reads its inputs: on one thread, a 1x1 convolution ran 1.2 to
// 1.4 times slower along columns, which it takes, than along output channels.
std::optional<StageSchedule> cpu_output_lanes(const StagePlan &stage,
                                              const std::unordered_set<const IOp *> &materialized) {
  const auto &reduce = *stage.compute;
  const auto kind = reduce.reduction.kind;
  const auto &operand = reduce.src[0];
  const auto &out = stage.value->shape;
  if ((kind != ReduceKind::Sum && kind != ReduceKind::Mean) || checked_numel(out) == 0 ||
      reduction_size(operand->shape, reduce.reduction.axes) < cpu_output_lanes_min_terms ||
      contiguous_reduction(reduce))
    return std::nullopt;
  std::vector<bool> reduced(operand->shape.size(), false);
  for (int a : reduce.reduction.axes)
    reduced[static_cast<size_t>(a)] = true;
  std::optional<StageSchedule> best;
  LaneFit best_fit = LaneFit::None;
  size_t axis = 0;
  for (size_t dim = 0; dim < operand->shape.size(); dim++) {
    if (reduced[dim]) {
      axis += reduce.reduction.keepdims;
      continue;
    }
    const int width = out[axis] % 8 == 0 ? 8 : out[axis] % 4 == 0 ? 4 : 0;
    const LaneFit fit = width ? lane_fit(operand, dim, materialized) : LaneFit::None;
    if (fit != LaneFit::None && fit >= best_fit) {
      best = unroll_axis(stage, static_cast<int>(axis), width);
      best_fit = fit;
    }
    axis++;
  }
  return best;
}

// Whether evaluating node, down to the materialized values, calls the C math
// library. Each call clobbers every vector register, so a split sum of such
// terms spills its lanes around every call: a sum of 512 exp terms per row ran
// 19% slower in C and 3% slower in LLVM split than sequential.
bool calls_math_library(const IOpPtr &node, const std::unordered_set<const IOp *> &materialized) {
  std::vector<const IOp *> pending{node.get()};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const IOp *n = pending.back();
    pending.pop_back();
    if (!seen.insert(n).second || is_leaf(*n) || materialized.count(n))
      continue;
    if (calls_math_library(*n))
      return true;
    for (const auto &source : n->src)
      pending.push_back(source.get());
  }
  return false;
}

// A matmul re-reads each operand element once per output row or column, so it
// reads a RESHAPE/PERMUTE chain in place only over stored data: an input or a
// compute result, never an expression it would recompute.
bool view_operand(const IOpPtr &operand, const GraphInfo &graph) {
  if (!is_movement(*operand))
    return false;
  IOpPtr node = operand;
  for (; is_movement(*node); node = node->src[0])
    if (graph.consumers.at(node.get()) != 1)
      return false;
  return (node->op == Op::ARRAY || needs_stage(*node)) && strided_view(operand);
}

// Every eligible view the stages leave unmaterialized; with no stages, the
// automatic choice.
Views select_views(const GraphInfo &graph, const std::vector<StagePlan> &stages = {}) {
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : stages)
    materialized.insert(stage.value.get());
  Views result;
  for (const auto &node : graph.order)
    if (node->op == Op::MATMUL)
      for (const auto &operand : node->src)
        if (view_operand(operand, graph) && !materialized.count(operand.get()))
          result.emplace(operand.get(), node);
  return result;
}

// An untiled CUDA reduction gives neighboring outputs to neighboring threads.
// True when a PERMUTE in its prologue, above the stored `pads`, spreads their
// loads further apart than reading the prologue's result would. A permute
// below a broadcast or another remap counts as spreading.
bool permute_spreads_loads(const IOp &reduce, const std::unordered_set<const IOp *> &pads) {
  const auto &shape = reduce.src[0]->shape;
  std::vector<bool> reduced(shape.size(), false);
  for (int axis : reduce.reduction.axes)
    reduced[axis] = true;
  int inner = -1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0 && inner < 0; d--)
    if (!reduced[d] && shape[d] != 1)
      inner = d;
  if (inner < 0)
    return false;
  const std::int64_t direct = contiguous_strides(shape)[inner];
  std::vector<std::pair<const IOp *, bool>> pending{{reduce.src[0].get(), false}};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    auto [node, remapped] = pending.back();
    pending.pop_back();
    if (is_leaf(*node) || needs_stage(*node) || pads.count(node) || !seen.insert(node).second)
      continue;
    if (node->op == Op::PERMUTE &&
        (remapped || node->shape != shape ||
         contiguous_strides(node->src[0]->shape)[node->permutation[inner]] > direct))
      return true;
    for (const auto &source : node->src)
      pending.push_back({source.get(), remapped || is_remap(*node)});
  }
  return false;
}

// True when a reduction's unstored operand expression, above the stored
// `pads`, draws random numbers.
bool draws_random(const IOp &reduce, const std::unordered_set<const IOp *> &pads) {
  std::vector<const IOp *> pending{reduce.src[0].get()};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const auto *node = pending.back();
    pending.pop_back();
    if (node->op == Op::RAND)
      return true;
    if (is_leaf(*node) || needs_stage(*node) || pads.count(node) || !seen.insert(node).second)
      continue;
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  return false;
}

class ReductionPrologue {
  static bool eligible(const IOp &node, const GraphInfo &graph) {
    if (node.op != Op::REDUCE || node.reduction.axes.empty())
      return false;
    const auto &source = node.src[0];
    // Compute boundaries remain materialized. The remaining validated
    // operations are elementwise or index remaps.
    return !is_leaf(*source) && !needs_stage(*source) &&
           graph.consumers.at(source.get()) == 1;
  }

  static bool profitable(const IOpPtr &node, genType backend, ScheduleMode mode,
                         const std::unordered_set<const IOp *> &pads) {
    if (backend != genType::CUDA)
      return true;
    // NVRTC 13.3 for compute_100 and compute_120 compiles a scalar loop that
    // evaluates the random hash, at trip counts such as 23, 39 and 41, into a
    // branch to itself, so every mode keeps random draws stored.
    if (draws_random(*node, pads))
      return false;
    StagePlan stage{};
    stage.value = stage.compute = node;
    std::string reason;
    const auto layout =
        mode == ScheduleMode::Baseline ? StageSchedule{} : select_reduction(stage, reason);
    // Measured on an RTX 5070: a fused sum(transpose(d*d),{0}), d=[256,16384],
    // took 1.49 ms against 0.30 ms copied first. Tree lanes walk the reduced
    // axis instead: fused permuted trees measured up to 13x faster than
    // copying, and no slower beyond run-to-run noise.
    if (!groups_steps(layout) && permute_spreads_loads(*node, pads))
      return false;
    const auto outputs = checked_numel(node->shape);
    const bool long_terms = reduction_size(node->src[0]->shape, node->reduction.axes) >=
                            cuda_scalar_prologue_min_terms;
    // Baseline gives each output one thread that adds all its terms, fused or
    // not, so fusion moves the producer from a parallel stage into those
    // loops: on an RTX 5070, mean((p-t)^2) over 4M elements took 57 ms fused
    // against 29 ms stored. A sum of 4,096 or fewer outputs over other axes
    // also lost fused, as sum(a*b,{0}) over [4096,64] took 0.094 against
    // 0.060 ms, but storing it would store a convolution's products, which no
    // schedule may.
    if (mode == ScheduleMode::Baseline)
      return !contiguous_reduction(*node) || !long_terms ||
             outputs > cuda_scalar_prologue_output_cutoff;
    // A long sum over trailing axes is a tree, whose lanes evaluate the
    // producer in parallel.
    if (node->reduction.kind == ReduceKind::Sum || node->reduction.kind == ReduceKind::Mean)
      return true;
    // The fusion sweep covered sums. Preserve the existing min/max policy.
    return groups_steps(layout) ||
           (layout.kind == ScheduleKind::Scalar &&
            outputs > cuda_minmax_scalar_prologue_output_cutoff);
  }

public:
  struct Selection {
    Fusions epilogues;
    Prologues prologues;
  };

  static Selection select(const GraphInfo &graph, const std::vector<IOpPtr> &baseline,
                          genType backend, ScheduleMode mode,
                          const std::unordered_set<const IOp *> &pads) {
    Selection result;
    if (mode != ScheduleMode::Baseline) {
      std::unordered_set<const IOp *> matmuls;
      for (const auto &node : graph.order)
        if (node->op == Op::MATMUL)
          matmuls.insert(node.get());
      result.epilogues = longest_epilogues(graph, legal_epilogues(graph, baseline, matmuls));
      // A reduction epilogue that would evaluate a node of a matmul epilogue
      // yields to it.
      const auto boundaries = boundary_set(baseline);
      std::unordered_set<const IOp *> taken;
      for (const auto &[value, compute] : result.epilogues)
        for (const auto *node : fused_nodes(value, boundaries))
          taken.insert(node);
      for (const auto &[value, compute] : select_fusions(graph, baseline)) {
        const auto nodes = fused_nodes(value, boundaries);
        if (std::none_of(nodes.begin(), nodes.end(),
                         [&](const IOp *node) { return taken.count(node) != 0; }))
          result.epilogues.emplace(value, compute);
      }
    }
    for (const auto &node : graph.order) {
      if (!eligible(*node, graph) || !profitable(node, backend, mode, pads))
        continue;
      auto epilogue = result.epilogues.find(node->src[0].get());
      if (epilogue != result.epilogues.end()) {
        // Retain a matmul epilogue. A reduction epilogue can move to this
        // loop, but its earlier reduction must become a boundary again.
        if (epilogue->second->op != Op::REDUCE)
          continue;
        result.epilogues.erase(epilogue);
      }
      result.prologues.insert(node.get());
    }
    return result;
  }

  static Prologues infer(const GraphInfo &graph, const std::vector<StagePlan> &stages) {
    // Legality is independent of automatic cost policy. Explicit plans may
    // retain any materialization or choose a shorter epilogue.
    std::unordered_set<const IOp *> materialized;
    for (const auto &stage : stages)
      materialized.insert(stage.value.get());
    Prologues result;
    for (const auto &node : graph.order)
      if (eligible(*node, graph) && !materialized.count(node->src[0].get()))
        result.insert(node.get());
    return result;
  }
};

// True when a view a matmul reads in place does not walk its source in
// row-major order, such as `k` in matmul(q, transpose(k)).
bool transposed_view(const IOpPtr &operand) {
  const auto strides = strided_view(operand)->strides;
  const auto dense = contiguous_strides(operand->shape);
  for (size_t d = 0; d < dense.size(); d++)
    if (operand->shape[d] != 1 && strides[d] != dense[d])
      return true;
  return false;
}

// On an RTX 5070, square attention at N = 32 to 256 with K = N ran no slower
// with QK^T tiled over K in place than with a copy of K^T and a scalar QK^T.
// Outputs with fewer rows or columns, and K beyond N, are unmeasured, so a
// matmul reading a transposed view below this extent keeps the size threshold.
constexpr std::uint64_t cuda_transposed_tile_min_extent = 32;

// On an RTX 5070 (48 SMs), the 64x64 register tile ran 0.82-0.89x the speed of
// the 16x16 tile with 6-16 of its blocks, 1.24-1.36x with 24-25, 1.4-1.8x with
// 32-49 and 2-3x with 100 or more. Fewer blocks leave SMs idle.
constexpr std::uint64_t cuda_register_tile_min_blocks = 32;

// In a 283-shape RTX 5070 sweep, batched matmuls from batches * M * N * K =
// 2^24 ran at least 5% faster tiled than scalar in every sample but one that
// other GPU work disturbed, and attention at T >= 512 1.7-5x. Below it, a tile
// could win in one run and lose in the next. Outputs of one row ran about 3x
// slower on either tile, hence the 16-row and 16-column floor.
constexpr std::uint64_t cuda_batched_tile_min_products = std::uint64_t(1) << 24;

// The tile of a stage's matmul, as transformations where they cover it:
// shared_tile needs M and N to be multiples of the tile. On an RTX 5070 (CUDA 12.8,
// benchmarks/2026-11-12-cuda-shared-tiles, two passes over 291 shapes within
// 2.4%, every call compared bit for bit with the scalar stage) the recipe of
// the 64x64 register tile took 0.76 to 0.97 of the handwritten tile's time
// over the 163 shapes it covers, median 0.83, and the recipe of the 16x16
// tile 0.86 to 1.03 over 231, median 1.00, and 0.97 to 0.99 on the four of
// them where this rule picks that tile. With an operand read in place
// through a transposed view, over 146 shapes, the 64x64 recipe took 0.66 to
// 0.92 of the tile's time for the right operand and 0.75 to 0.99 for the
// left, and the 16x16 recipe 0.95 to 1.03.
StageSchedule cuda_tile(const StagePlan &stage, std::uint64_t batches, std::uint64_t m,
                        std::uint64_t n, std::string &reason, const std::string &suffix) {
  const std::uint64_t blocks = batches * ((m + 63) / 64) * ((n + 63) / 64);
  const bool registers = blocks >= cuda_register_tile_min_blocks;
  const std::uint64_t tile = registers ? 64 : 16;
  // The tile pads M and N up to its multiples, and a nest's padded positions
  // are int indices like its outputs.
  auto padded = [&](std::uint64_t extent) { return (extent + tile - 1) / tile * tile; };
  if (batches * padded(m) * padded(n) > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    reason = "matmul whose padded tiles exceed the int index range";
    return {};
  }
  reason = (registers ? "strict 64x64x16 register-tiled matmul" : "strict 16x16x16 matmul") + suffix;
  return shared_tile(stage, static_cast<int>(tile / 16));
}

// Whether a schedule is one of those tiles, handwritten or as transformations.
bool cuda_tiled(const StageSchedule &schedule) {
  return schedule.kind == ScheduleKind::CudaMatmul || block_local(schedule);
}

// An unfused scatter with a nonempty result, lowered for a CPU backend.
bool is_cpu_scatter_stage(const StagePlan &stage, genType backend) {
  return (backend == genType::C || backend == genType::LLVM || backend == genType::ASM) &&
         stage.compute && stage.compute == stage.value &&
         (stage.compute->op == Op::SCATTER || stage.compute->op == Op::SCATTER_ADD) &&
         checked_numel(stage.value->shape) > 0;
}
// The same stage on CUDA, which renders it as warps over table row chunks.
bool is_cuda_scatter_stage(const StagePlan &stage, genType backend) {
  return backend == genType::CUDA && is_cpu_scatter_stage(stage, genType::C);
}

// Whether a CUDA scatter beats the per-element stage. Over 2^20-element
// tables with 16 to 1024 ids on an RTX 3060 Ti (benchmarks/2026-11-10-
// embedding-backward/scatter_sweep.cpp), it ran in 0.77x the time or less
// from rows of 8 elements up, and from width * ids of 256 on rows of 2 and 4.
// With 16 ids it was 2.8x slower on rows of 2 and 1.5x on rows of 4; rows of 2
// with 64 ids, which the rule also leaves scalar, ran in 0.89x, too close to
// call. On rows of 1 a warp compares as many ids as the per-element threads
// and copies less coalesced, so it lost 1.8x with 64 ids and 1.5x with 1024.
constexpr std::uint64_t cuda_scatter_min_width = 8;
constexpr std::uint64_t cuda_scatter_min_compares = 256;
bool cuda_scatter_wins(const IOp &scatter) {
  const auto &shape = scatter.shape;
  const auto width = static_cast<std::uint64_t>(
      element_count(std::vector<int>(shape.begin() + scatter.axis + 1, shape.end())));
  const auto ids = static_cast<std::uint64_t>(element_count(scatter.src[0]->shape));
  return width >= cuda_scatter_min_width ||
         (width >= 2 && width * ids >= cuda_scatter_min_compares);
}

// `transposed` says the stage's matmul reads a transposed view in place.
StageSchedule select_schedule(const StagePlan &stage, genType backend, ScheduleMode mode,
                               bool transposed,
                               const std::unordered_set<const IOp *> &materialized,
                               std::string &reason) {
  // Matches the scalar schedule bit for bit, so Baseline takes it too.
  if (is_cpu_scatter_stage(stage, backend)) {
    reason = "CPU scatter by id position";
    return {ScheduleKind::CpuScatter};
  }
  if (is_cuda_scatter_stage(stage, backend)) {
    if (cuda_scatter_wins(*stage.compute)) {
      reason = "CUDA scatter by table row";
      return {ScheduleKind::CudaScatter};
    }
    reason = "scalar scatter: rows below the CUDA scatter threshold";
    return {};
  }
  if (mode == ScheduleMode::Baseline) {
    reason = "baseline scalar schedule";
    return {};
  }
  if (stage.compute && stage.compute->op == Op::REDUCE && backend == genType::CUDA) {
    StageSchedule chosen = select_reduction(stage, reason);
    if (chosen == StageSchedule{} && !contiguous_reduction(*stage.compute))
      if (auto block = gpu_reduction_block(stage, materialized)) {
        StagePlan blocked = stage;
        blocked.schedule = *block;
        if (loop_nest(blocked).lanes() >= cuda_block_min_lanes) {
          reason = "CUDA output block";
          return *block;
        }
      }
    return chosen;
  }
  if (stage.compute && stage.compute->op == Op::REDUCE && backend == genType::WGSL)
    return select_wgsl_reduction(stage, materialized, reason);
  if (stage.compute && has_axis(stage.compute->op)) {
    reason = "scalar gather or scatter stage";
    return {};
  }
  if (stage.compute && stage.compute->op == Op::REDUCE &&
      (backend == genType::C || backend == genType::LLVM) &&
      sum_order(mode, backend) == SumOrder::Reordered && cpu_split_sum(stage)) {
    if (calls_math_library(stage.compute->src[0], materialized)) {
      reason = "sequential sum of math library calls";
      return {};
    }
    reason = "split CPU sum";
    return group_sum(stage);
  }
  if (stage.compute && stage.compute->op == Op::REDUCE &&
      (backend == genType::C || backend == genType::LLVM))
    if (auto lanes = cpu_output_lanes(stage, materialized)) {
      reason = "CPU output lanes";
      return *lanes;
    }
  if (backend == genType::WGSL) {
    if (stage.compute && stage.compute->op == Op::MATMUL &&
        stage.compute->src[0]->shape.size() >= 2 && stage.compute->src[1]->shape.size() >= 2 &&
        checked_numel(stage.value->shape) && stage.compute->src[0]->shape.back()) {
      // Rows share each load of the right operand and columns each of the left.
      const int rank = static_cast<int>(stage.value->shape.size());
      if (auto block = gpu_block(stage, rank - 2, rank - 1)) {
        reason = "WGSL output block";
        return *block;
      }
    }
    reason = "WGSL renders other stages as scalar loops";
    return {};
  }
  if (!stage.compute || stage.compute->op != Op::MATMUL) {
    reason = "scalar elementwise or reduction stage";
    return {};
  }
  if (backend == genType::ASM) {
    reason = "scalar backend";
    return {};
  }
  const auto &a = stage.compute->src[0]->shape;
  const auto &b = stage.compute->src[1]->shape;
  if (a.size() < 2 || b.size() < 2) {
    reason = "vector matmul uses scalar promotion";
    return {};
  }
  if (checked_numel(stage.value->shape) == 0 || a.back() == 0) {
    reason = "empty output or zero K";
    return {};
  }
  const std::uint64_t m = a[a.size() - 2], k = a.back(), n = b.back();
  if (backend == genType::C || backend == genType::LLVM) {
    if (int width = cpu_matmul_block_width(*stage.compute, backend)) {
      reason = "CPU matmul block threshold";
      return unroll_flat(width);
    }
    reason = "matmul below CPU block thresholds";
    return {};
  }
  if (a.size() != 2 || b.size() != 2) {
    const std::uint64_t outputs = checked_numel(stage.compute->shape);
    if (m < 16 || n < 16 || outputs * k < cuda_batched_tile_min_products) {
      reason = "batched matmul below measured tile threshold";
      return {};
    }
    return cuda_tile(stage, outputs / (m * n), m, n, reason, "");
  }
  if (transposed && m >= cuda_transposed_tile_min_extent && n >= cuda_transposed_tile_min_extent)
    return cuda_tile(stage, 1, m, n, reason, " reads a transposed operand in place");
  if (m < 16 || n < 16 || k < 128 || m * n * k < (std::uint64_t(1) << 27)) {
    reason = "matmul below measured conservative tile threshold";
    return {};
  }
  return cuda_tile(stage, 1, m, n, reason, "");
}

// Every schedule reads a contiguous reshape in place. Only a CUDA tile, which
// loads a transposed operand coalesced, reads a transposed view in place. A
// view stays in place only where select_schedule tiles its matmul: an ordinary
// 2D CUDA matmul of at least cuda_transposed_tile_min_extent output rows and
// columns, which saves the copy's launch, or a 2D or batched matmul above its
// size threshold. Batched in-place tiles and tiles over a copy are unmeasured
// below that threshold, so they keep it. An LLVM output-block matmul with a
// transposed left operand measured 26-42% slower than copying it first at
// n=512-1024.
// Baseline never tiles, so it copies every transposed view on every backend.
Views automatic_views(const GraphInfo &graph, genType backend, ScheduleMode mode) {
  auto views = select_views(graph);
  std::erase_if(views, [&](const auto &view) {
    const auto &[operand, matmul] = view;
    const auto &node = matmul->src[0].get() == operand ? matmul->src[0] : matmul->src[1];
    if (!transposed_view(node))
      return false;
    StagePlan stage{};
    stage.value = stage.compute = matmul;
    std::string reason;
    return !cuda_tiled(select_schedule(stage, backend, mode, true, {}, reason));
  });
  return views;
}

// Blocked schedules cover one compute with a nonempty recurrence, and an
// epilogue where the schedule allows one; empty outputs and domains keep the
// scalar schedule's constant lowering.
void validate_blocked(const StagePlan &stage, const std::string &what,
                       bool epilogue = false) {
  const auto &s = stage.schedule;
  if (s.tile_m || s.tile_n || s.tile_k)
    throw std::invalid_argument(what + " schedule must have zero tile dimensions");
  if (!stage.compute || (!epilogue && stage.compute != stage.value))
    throw std::invalid_argument(what + " schedule needs an unfused matmul or reduction");
  int count = stage.compute->op == Op::MATMUL
                  ? stage.compute->src[0]->shape.back()
                  : reduction_size(stage.compute->src[0]->shape,
                                   stage.compute->reduction.axes);
  if (checked_numel(stage.value->shape) == 0 || count == 0)
    throw std::invalid_argument(what + " schedule needs a nonempty output and domain");
}

// Where a backend keeps a reduction's partials decides the groups it takes.
void validate_groups(const StagePlan &stage, const LoopNest &nest, genType backend) {
  const std::vector<int> groups = nest.groups();
  if (backend == genType::C || backend == genType::LLVM) {
    const auto kind = stage.compute->reduction.kind;
    if (groups.size() != 1 || groups[0] > max_cpu_partial_sums ||
        (kind != ReduceKind::Sum && kind != ReduceKind::Mean))
      throw std::invalid_argument("C and LLVM take one group of up to " +
                                  std::to_string(max_cpu_partial_sums) +
                                  " partial sums of a sum or mean");
    return;
  }
  if (backend == genType::WGSL) {
    // The invocations of one workgroup.
    if (groups.size() != 1 || groups[0] < 64 || groups[0] > 256)
      throw std::invalid_argument("WGSL takes one group of 64 to 256 partials");
    return;
  }
  // The lanes of a warp, inside a block's warps, inside the blocks.
  const size_t n = groups.size();
  const int blocks = n > 2 ? groups[0] : 1;
  if (groups[n - 1] != 32 || (n > 1 && groups[n - 2] > 32) || blocks > 32)
    throw std::invalid_argument(
        "CUDA groups 32 partials, then up to 32 of those, then up to 32 of those");
  // Split partials live in module memory sized by the output count.
  if (blocks > 1 && nest.outputs > 65536 / blocks)
    throw std::invalid_argument("CUDA reduction split across blocks has too many outputs");
}

void validate_schedule(const StagePlan &stage, genType backend) {
  if (!stage.schedule.transforms.empty()) {
    if (stage.schedule.kind != ScheduleKind::Scalar)
      throw std::invalid_argument("only a scalar schedule takes loop transformations");
    const bool cpu = backend == genType::C || backend == genType::LLVM;
    if (backend == genType::ASM)
      throw std::invalid_argument("loop transformations need the C, LLVM, CUDA or WGSL backend");
    const LoopNest nest = loop_nest(stage);
    // Every GPU thread or invocation runs the same iteration of one nest.
    if (nest.tail && !cpu)
      throw std::invalid_argument("lanes that do not divide the output need the C or LLVM backend");
    if (nest.partials() > 1)
      validate_groups(stage, nest, backend);
    if ((nest.threads() || nest.shared_steps() || !nest.pads.empty()) && backend != genType::CUDA)
      throw std::invalid_argument(
          "block-local axes, shared chunks and padded axes need the CUDA backend");
    // A tree's threads are the partials of one output each.
    if (!nest.pads.empty() && nest.partials() > 1)
      throw std::invalid_argument("a grouped reduction takes no padded axis");
    // A grouped reduction's block is its partials' threads.
    if (nest.threads() && nest.partials() > 1)
      throw std::invalid_argument("a grouped reduction takes no block-local axes");
    // A chunk's tiles are shared by the threads of a block, and only a
    // matmul's operands are copied into them.
    if (nest.shared_steps() && (!nest.threads() || stage.compute->op != Op::MATMUL))
      throw std::invalid_argument("a shared chunk needs a matmul stage with block-local axes");
  }
  if (stage.schedule.kind == ScheduleKind::CpuScatter) {
    const auto &s = stage.schedule;
    if (backend != genType::C && backend != genType::LLVM && backend != genType::ASM)
      throw std::invalid_argument("CPU scatter needs the C, LLVM or assembly backend");
    if (s.tile_m || s.tile_n || s.tile_k || s.output_block || s.reduction_chunk)
      throw std::invalid_argument("CPU scatter schedule must have zero tile, block and chunk fields");
    if (!is_cpu_scatter_stage(stage, backend))
      throw std::invalid_argument("CPU scatter schedule needs a nonempty unfused scatter stage");
    return;
  }
  if (stage.schedule.kind == ScheduleKind::CudaScatter) {
    const auto &s = stage.schedule;
    if (backend != genType::CUDA)
      throw std::invalid_argument("CUDA scatter needs the CUDA backend");
    if (s.tile_m || s.tile_n || s.tile_k || s.output_block || s.reduction_chunk)
      throw std::invalid_argument("CUDA scatter schedule must have zero tile, block and chunk fields");
    if (!is_cuda_scatter_stage(stage, backend))
      throw std::invalid_argument("CUDA scatter schedule needs a nonempty unfused scatter stage");
    return;
  }
  const auto &s = stage.schedule;
  if (s.kind == ScheduleKind::CudaReduction) {
    if (backend != genType::CUDA)
      throw std::invalid_argument("CUDA reduction schedule needs the CUDA backend");
    const auto *layout = cuda_reduction_layout(s);
    if (!layout)
      throw std::invalid_argument("unsupported CUDA reduction block or chunk");
    validate_blocked(stage, "CUDA reduction", false);
    if (stage.compute->op != Op::REDUCE)
      throw std::invalid_argument("CUDA reduction schedule needs a reduction stage");
    if (contiguous_layout(*stage.compute).inner != 1)
      throw std::invalid_argument("tiled CUDA reduction needs contiguous suffix axes");
    return;
  }
  if (s.kind == ScheduleKind::CudaTreeRow) {
    if (backend != genType::CUDA)
      throw std::invalid_argument("CUDA row schedule needs the CUDA backend");
    const int t = s.reduction_chunk;
    if (s.tile_m || s.tile_n || s.tile_k || s.output_block || t < 32 || t > 256 ||
        (t & (t - 1)))
      throw std::invalid_argument("unsupported CUDA row threads or fields");
    if (stage.compute)
      throw std::invalid_argument("CUDA row stage evaluates its reductions without a compute");
    return;
  }
  if (s.output_block || s.reduction_chunk)
    throw std::invalid_argument("schedule must have zero block and chunk fields");
  if (s.kind == ScheduleKind::Scalar) {
    if (s.tile_m || s.tile_n || s.tile_k)
      throw std::invalid_argument("scalar schedule must have zero tile dimensions");
    return;
  }
  if (s.kind != ScheduleKind::CudaMatmul)
    throw std::invalid_argument("unknown stage schedule kind");
  if (backend != genType::CUDA || !stage.compute ||
      stage.compute->op != Op::MATMUL)
    throw std::invalid_argument("CUDA matmul schedule needs a CUDA matmul stage");
  const int t = cuda_matmul_tile(s);
  if (!t)
    throw std::invalid_argument("unsupported CUDA matmul tile");
  const auto &a = stage.compute->src[0]->shape;
  const auto &b = stage.compute->src[1]->shape;
  if (a.size() < 2 || b.size() < 2 || a.back() == 0 ||
      checked_numel(stage.value->shape) == 0)
    throw std::invalid_argument("CUDA matmul tile needs nonempty rank >= 2 operands");
  const auto &out = stage.compute->shape;
  std::uint64_t batches = 1;
  for (size_t i = 0; i + 2 < out.size(); i++)
    batches *= static_cast<std::uint64_t>(out[i]);
  std::uint64_t grid = batches * ((std::uint64_t(a[a.size() - 2]) + t - 1) / t) *
                       ((std::uint64_t(b.back()) + t - 1) / t);
  if (grid == 0 || grid > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("CUDA matmul grid exceeds uint32 range");
}

// The members of nodes that value's stage evaluates: those reached from value
// without crossing another materialized node.
std::vector<const IOp *> reached(const IOpPtr &value,
                                 const std::unordered_set<const IOp *> &materialized,
                                 const std::unordered_set<const IOp *> &nodes) {
  std::vector<const IOp *> result;
  std::unordered_set<const IOp *> seen;
  std::vector<const IOp *> pending{value.get()};
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (!seen.insert(node).second || is_leaf(*node) ||
        (node != value.get() && materialized.count(node)))
      continue;
    if (nodes.count(node))
      result.push_back(node);
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  return result;
}

// The pads a reduction reads more than once per element, which every plan
// stores: on each path from a reduction's operand through values that are
// neither leaves nor computes, the first pad, when it has fewer elements than
// the operand. A convolution reads each padded element once per kernel tap and
// output channel. Stored, the pad leaves the sum's terms no padding test, and
// CPU output lanes can go along its columns: at x [8,32,32,32], 3x3, a window
// sum took 1.93 ms over a stored padded input against 3.85 ms with lanes along
// output channels over the pad read in place (C, 16 threads, Ryzen 7 7800X3D),
// and at x [1,64,56,56] nn::conv2d took 0.140 ms against 0.357 ms on an RTX
// 5070. A pad read once stays fused: storing the two pads of
// sum(concat({a * b, a - b}, 1), {1}), a and b [4096,1024], made it 7.5 to 10.7
// times slower with C.
std::unordered_set<const IOp *> reread_pads(const GraphInfo &graph) {
  std::unordered_set<const IOp *> pads;
  for (const auto &reduce : graph.order) {
    if (reduce->op != Op::REDUCE || !needs_stage(*reduce))
      continue;
    const auto reads = element_count(reduce->src[0]->shape);
    std::unordered_set<const IOp *> seen;
    std::vector<const IOp *> pending{reduce->src[0].get()};
    while (!pending.empty()) {
      const IOp *node = pending.back();
      pending.pop_back();
      if (is_leaf(*node) || needs_stage(*node) || !seen.insert(node).second)
        continue;
      if (node->op == Op::PAD) {
        if (reads > element_count(node->shape))
          pads.insert(node);
        continue;
      }
      for (const auto &source : node->src)
        pending.push_back(source.get());
    }
  }
  return pads;
}

// The values a reduction evaluates more than once per element: on each path
// from a reduction's operand through values that are neither leaves, computes
// nor pads, the first elementwise value or permute with fewer elements than
// the operand. A convolution without padding reads each input element once per
// output channel and kernel tap, so a fused producer runs that often: a 1x1
// convolution of 320 channels over a group norm's result, [2,320,64,64], took
// 13.7 ms with the norm's division in every term and 0.98 ms over a stored
// input, one invocation per output. Read through a permute, neighboring
// invocations load addresses a stride apart: the same convolution over a
// stored [2,4096,320] permuted to channels first took 4.0 ms in output blocks
// against 0.62 ms with the permute stored, its copy included (WGSL, RTX 5070).
// WGSL plans store these values. C and CUDA plans keep their measured prologue
// rules, and any plan may store one.
std::unordered_set<const IOp *> reread_values(const GraphInfo &graph) {
  std::unordered_set<const IOp *> values;
  for (const auto &reduce : graph.order) {
    if (reduce->op != Op::REDUCE || !needs_stage(*reduce))
      continue;
    const auto reads = element_count(reduce->src[0]->shape);
    std::unordered_set<const IOp *> seen;
    std::vector<const IOp *> pending{reduce->src[0].get()};
    while (!pending.empty()) {
      const IOp *node = pending.back();
      pending.pop_back();
      if (is_leaf(*node) || needs_stage(*node) || node->op == Op::PAD ||
          !seen.insert(node).second)
        continue;
      if ((is_elementwise(*node) || node->op == Op::PERMUTE) &&
          reads > element_count(node->shape)) {
        values.insert(node);
        continue;
      }
      for (const auto &source : node->src)
        pending.push_back(source.get());
    }
  }
  return values;
}

struct Partition {
  std::vector<IOpPtr> stages;
  Fusions epilogues;
  Prologues prologues;
  RowReductions rows;
  Views views;
};

// Outside Baseline, every CUDA row reduction starts inline. A legal group above
// cuda_row_max_reductions stores its earliest reduction. A stage that
// evaluates some but is not a legal row group either stores a prologue's
// operand, when that operand alone is a row group of two or more reductions,
// or materializes the reductions whose operand shape differs from that of
// its latest reduction in graph order, or all of them when none differs. The
// graph is partitioned again until every stage passes; both sets only shrink.
Partition select_partition(std::span<const IOpPtr> roots, const GraphInfo &graph,
                           genType backend, ScheduleMode mode) {
  const auto views = automatic_views(graph, backend, mode);
  auto reread = reread_pads(graph);
  if (backend == genType::WGSL)
    reread.merge(reread_values(graph));
  Partition result{partition(roots, graph.order, {}, {}, views), {}, {}, {}, views};
  const auto fusions = ReductionPrologue::select(graph, result.stages, backend, mode, reread);
  auto prologues = fusions.prologues;
  std::unordered_map<const IOp *, size_t> position; // a row reduction's graph order
  if (backend == genType::CUDA && mode != ScheduleMode::Baseline)
    for (size_t i = 0; i < graph.order.size(); i++)
      if (row_reduction(*graph.order[i])) {
        result.rows.insert(graph.order[i].get());
        position.emplace(graph.order[i].get(), i);
      }
  auto inline_rows = [&](const RowGroup &group) {
    return std::all_of(group.reductions.begin(), group.reductions.end(),
                       [&](const IOpPtr &reduce) { return result.rows.count(reduce.get()) != 0; });
  };
  for (;;) {
    result.epilogues = fusions.epilogues;
    result.prologues = prologues;
    std::erase_if(result.epilogues, [&](const auto &fusion) {
      return result.rows.count(fusion.second.get()) != 0;
    });
    std::erase_if(result.prologues,
                  [&](const IOp *reduce) { return result.rows.count(reduce) != 0; });
    result.stages = partition(roots, graph.order, result.epilogues, result.prologues,
                              views, result.rows, reread);
    std::unordered_set<const IOp *> materialized;
    for (const auto &value : result.stages)
      materialized.insert(value.get());
    bool changed = false;
    for (const auto &value : result.stages) {
      const auto rows = reached(value, materialized, result.rows);
      if (rows.empty())
        continue;
      // A reduction outside rows is an epilogue or prologue compute here.
      const auto group = row_group(value, materialized);
      if (group && inline_rows(*group)) {
        if (group->reductions.size() > cuda_row_max_reductions) {
          result.rows.erase(group->reductions.front().get());
          changed = true;
        }
        continue;
      }
      // A prologue yields to a row group of two or more reductions in its
      // operand: storing those reductions costs more launches than the
      // prologue saves. With one, both cost the same and the prologue stores
      // only per-row values.
      bool yielded = false;
      for (const auto *reduce : reached(value, materialized, result.prologues)) {
        auto stored = materialized;
        stored.insert(reduce->src[0].get());
        const auto operand = row_group(reduce->src[0], stored);
        if (operand && operand->reductions.size() >= 2 && inline_rows(*operand)) {
          prologues.erase(reduce);
          yielded = true;
        }
      }
      if (!yielded) {
        const IOp *latest = *std::max_element(
            rows.begin(), rows.end(),
            [&](const IOp *a, const IOp *b) { return position.at(a) < position.at(b); });
        bool differs = false;
        for (const auto *reduce : rows)
          if (reduce->src[0]->shape != latest->src[0]->shape) {
            result.rows.erase(reduce);
            differs = true;
          }
        if (!differs)
          for (const auto *reduce : rows)
            result.rows.erase(reduce);
      }
      changed = true;
    }
    if (!changed)
      return result;
  }
}

StageSchedule row_schedule(int columns, std::string &reason) {
  int threads = 32;
  while (threads < 256 && threads < columns)
    threads *= 2;
  reason = "row group with tree sums";
  return {ScheduleKind::CudaTreeRow, 0, 0, 0, 0, threads};
}
} // namespace

SumOrder sum_order(ScheduleMode mode, genType backend) {
  // No assembly schedule reorders a sum.
  return mode == ScheduleMode::Default && backend != genType::ASM ? SumOrder::Reordered
                                                                 : SumOrder::Strict;
}

LoopNest loop_nest(const StagePlan &stage) {
  const IOp *compute = stage.compute.get();
  const bool matmul = compute && compute->op == Op::MATMUL;
  const bool reduce = compute && compute->op == Op::REDUCE;
  const int steps = matmul   ? compute->src[0]->shape.back()
                    : reduce ? reduction_size(compute->src[0]->shape, compute->reduction.axes)
                             : 0;
  LoopNest nest = loop_nest(checked_numel(stage.value->shape), steps, stage.schedule.transforms);
  const int partials = nest.partials();
  if (nest.lanes() == 1 && partials == 1 && !nest.shared_steps())
    return nest;
  if (!nest.outputs || !nest.steps)
    throw std::invalid_argument(
        "lanes and partial sums need a matmul or reduction with a nonempty output and domain");
  if (partials > 1 && (!reduce || nest.lanes() > 1))
    throw std::invalid_argument("partials need a reduction stage without lanes");
  return nest;
}

StageSchedule unroll_axis(const StagePlan &stage, int axis, int lanes) {
  const auto &shape = stage.value->shape;
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
    throw std::invalid_argument("unroll: the stage has no output axis " + std::to_string(axis));
  if (checked_numel(shape) == 0)
    throw std::invalid_argument("unroll: an empty output has no lanes");
  // A digit of the flat index may span two axes; lanes along one must not.
  if (lanes < 2 || shape[static_cast<size_t>(axis)] % lanes)
    throw std::invalid_argument("unroll: " + std::to_string(lanes) + " lanes do not divide output axis " +
                                std::to_string(axis));
  // The lanes are digit (index / stride) % lanes of the flat output index.
  long long stride = 1;
  for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); d++)
    stride *= shape[d];
  StageSchedule schedule = stage.schedule;
  const LoopNest nest = loop_nest(stage);
  for (size_t a = 0; a < nest.axes.size(); a++) {
    const Axis &loop = nest.axes[a];
    const long long end = static_cast<long long>(loop.stride) * loop.extent;
    if (loop.kind != AxisKind::Loop || stride < loop.stride || stride % loop.stride ||
        end % (stride * lanes))
      continue;
    if (stride > loop.stride)
      schedule.transforms.push_back(
          {TransformKind::Split, static_cast<int>(a), static_cast<int>(stride / loop.stride)});
    schedule.transforms.push_back({TransformKind::Unroll, static_cast<int>(a), lanes});
    return schedule;
  }
  throw std::invalid_argument("unroll: no loop axis holds " + std::to_string(lanes) +
                              " neighbors along output axis " + std::to_string(axis));
}

StageSchedule group_sum(const StagePlan &stage, int partials) {
  StageSchedule schedule = stage.schedule;
  const LoopNest nest = loop_nest(stage);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce) {
      schedule.transforms.push_back({TransformKind::Group, static_cast<int>(a), partials});
      return schedule;
    }
  throw std::invalid_argument("group: the stage has no reduce axis");
}

StageSchedule shared_tile(const StagePlan &stage, int lanes, int steps) {
  const auto &shape = stage.value->shape;
  const bool matmul = stage.compute && stage.compute->op == Op::MATMUL &&
                      stage.compute->src[0]->shape.size() >= 2 &&
                      stage.compute->src[1]->shape.size() >= 2;
  const int tile = 16 * lanes;
  // A matrix of one row or column has no axis along it to pad and block.
  if (!matmul || lanes < 1 || lanes > 8 || shape.size() < 2 || shape.back() < 2 ||
      shape[shape.size() - 2] < 2)
    throw std::invalid_argument(
        "shared tile: needs 1 to 8 lanes and a matmul of at least 2 rows and 2 columns");
  const int m = shape[shape.size() - 2], n = shape.back();
  StagePlan staged = stage;
  staged.schedule = {};
  // The Loop axis that runs the digit of this stride.
  auto loop_at = [&](long long stride) {
    const LoopNest nest = loop_nest(staged);
    for (size_t a = 0; a < nest.axes.size(); a++)
      if (nest.axes[a].kind == AxisKind::Loop && nest.axes[a].stride == stride)
        return static_cast<int>(a);
    throw std::logic_error("shared tile: the nest has no loop axis of that stride");
  };
  auto apply = [&](TransformKind kind, long long stride, int amount) {
    staged.schedule.transforms.push_back({kind, loop_at(stride), amount});
  };
  // Matrices, then rows, then columns.
  const long long matrix = static_cast<long long>(m) * n;
  if (checked_numel(shape) > matrix)
    apply(TransformKind::Split, 1, static_cast<int>(matrix));
  apply(TransformKind::Split, 1, n);
  // The tile divides the padded rows and columns. Padding the columns first
  // leaves the row axis at the stride of the padded columns.
  const long long columns = (n + tile - 1LL) / tile * tile;
  if (n % tile)
    apply(TransformKind::Pad, 1, tile);
  if (m % tile)
    apply(TransformKind::Pad, columns, tile);
  apply(TransformKind::Local, columns, 16);
  if (lanes > 1)
    apply(TransformKind::Unroll, 16 * columns, lanes);
  apply(TransformKind::Local, 1, 16);
  if (lanes > 1)
    apply(TransformKind::Unroll, 16, lanes);
  const LoopNest nest = loop_nest(staged);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce)
      staged.schedule.transforms.push_back({TransformKind::Share, static_cast<int>(a), steps});
  loop_nest(staged);
  return staged.schedule;
}

StageSchedule unroll_flat(int width) {
  StageSchedule schedule;
  schedule.transforms = {{TransformKind::Unroll, 0, width}};
  return schedule;
}

std::optional<CudaTree> cuda_tree(const StageSchedule &schedule) {
  std::vector<int> amounts;
  for (const Transform &t : schedule.transforms)
    if (t.kind == TransformKind::Group)
      amounts.push_back(t.amount);
  if (amounts.empty())
    return std::nullopt;
  return CudaTree{amounts[0] * (amounts.size() > 1 ? amounts[1] : 1),
                  amounts.size() > 2 ? amounts[2] : 1};
}

StageSchedule tree_reduction_schedule(int threads, int blocks) {
  auto power_of_two = [](int n, int low, int high) { return n >= low && n <= high && !(n & (n - 1)); };
  if (!power_of_two(threads, 32, 1024) || !power_of_two(blocks, 1, 32))
    throw std::invalid_argument(
        "a CUDA tree has a power of two from 32 to 1024 threads and from 1 to 32 blocks");
  if (threads == 32 && blocks > 1)
    throw std::invalid_argument("a CUDA tree of one warp does not split across blocks");
  if (threads == 32)
    return grouped({32});
  return blocks > 1 ? grouped({32, threads / 32, blocks}) : grouped({32, threads / 32});
}

ContiguousLayout contiguous_layout(const IOp &compute) {
  if (compute.op != Op::MATMUL && compute.op != Op::REDUCE)
    throw std::invalid_argument("contiguous layout needs a matmul or reduction");
  const std::string where = "contiguous layout " + op_to_str(compute.op);
  validate_node(compute, where);
  checked_numel(compute.shape);
  for (const auto &s : compute.src) {
    if (s->dtype != Dtype::FLOAT)
      throw std::invalid_argument(where + " source must have dtype float");
    checked_numel(s->shape);
  }
  validate_result(compute, where);
  if (compute.op == Op::MATMUL) {
    const auto &a = compute.src[0]->shape, &b = compute.src[1]->shape;
    if (a.size() < 2 || b.size() < 2)
      throw std::invalid_argument("contiguous layout needs matmul operands of rank 2 or more");
    return {a[a.size() - 2], a.back(), b.back()};
  }
  const auto &axes = compute.reduction.axes;
  if (axes.empty())
    throw std::invalid_argument("contiguous layout needs nonempty reduction axes");
  for (size_t q = 1; q < axes.size(); q++)
    if (axes[q] != axes[q - 1] + 1)
      throw std::invalid_argument("contiguous layout needs adjacent reduction axes");
  const auto &shape = compute.src[0]->shape;
  ContiguousLayout layout{1, 1, 1};
  for (int d = 0; d < static_cast<int>(shape.size()); d++)
    (d < axes.front() ? layout.outer
     : d <= axes.back() ? layout.extent
                        : layout.inner) *= shape[d];
  return layout;
}

std::optional<StridedView> strided_view(const IOpPtr &node) {
  std::vector<const IOp *> chain;
  IOpPtr source = node;
  for (; is_movement(*source); source = source->src[0])
    chain.push_back(source.get());
  auto strides = contiguous_strides(source->shape);
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    const IOp &movement = **it;
    if (movement.op == Op::PERMUTE) {
      std::vector<std::int64_t> permuted(movement.permutation.size());
      for (size_t d = 0; d < permuted.size(); d++)
        permuted[d] = strides[movement.permutation[d]];
      strides = std::move(permuted);
      continue;
    }
    const auto &from = movement.src[0]->shape;
    const auto dense = contiguous_strides(from);
    for (size_t d = 0; d < from.size(); d++)
      if (from[d] != 1 && strides[d] != dense[d])
        return std::nullopt;
    strides = contiguous_strides(movement.shape);
  }
  return StridedView{source, std::move(strides)};
}

std::optional<RowGroup> row_group(const IOpPtr &value,
                                  const std::unordered_set<const IOp *> &materialized) {
  RowGroup group{};
  std::unordered_set<const IOp *> seen;
  // Post-order, so each reduction follows the reductions in its operand.
  std::vector<std::pair<IOpPtr, bool>> pending{{value, false}};
  while (!pending.empty()) {
    auto [node, expanded] = std::move(pending.back());
    pending.pop_back();
    if (expanded) {
      if (node->op == Op::REDUCE)
        group.reductions.push_back(std::move(node));
      continue;
    }
    if (!seen.insert(node.get()).second)
      continue;
    if (node != value) {
      if (is_leaf(*node) || materialized.count(node.get()))
        continue;
      if (is_movement(*node)) {
        // A view reads its source buffer directly, so no remap inside it may
        // be a buffer the plan reads instead.
        for (auto link = node->src[0]; is_movement(*link); link = link->src[0])
          if (materialized.count(link.get()))
            return std::nullopt;
        const auto view = strided_view(node);
        if (!view || (view->source->op != Op::ARRAY &&
                      !materialized.count(view->source.get())))
          return std::nullopt;
        continue;
      }
    }
    if (!is_elementwise(*node) && !row_reduction(*node))
      return std::nullopt;
    pending.push_back({node, true});
    for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
      pending.push_back({*it, false});
  }
  if (group.reductions.empty())
    return std::nullopt;
  group.shape = group.reductions.front()->src[0]->shape;
  auto per_row = group.shape;
  per_row.back() = 1;
  for (const auto &reduce : group.reductions)
    if (reduce->src[0]->shape != group.shape)
      return std::nullopt;
  // Every operand of an elementwise node broadcasts into its result, and each
  // reduction keeps the per-row shape of its operand, so a result of shape or
  // per_row leaves every other node broadcastable into shape.
  if (value->shape != group.shape && (value->shape != per_row || group.reductions.size() < 2))
    return std::nullopt;
  group.columns = group.shape.back();
  group.rows = checked_numel(group.shape) / group.columns;
  return group;
}

std::vector<MatmulTerm> matmul_terms(const IOp &compute, int side,
                                     const std::vector<std::int64_t> &strides) {
  const auto &out = compute.shape, &shape = compute.src[side]->shape;
  const auto divisors = contiguous_strides(out);
  const size_t rank = shape.size(), lead = out.size() - rank;
  std::vector<MatmulTerm> terms;
  for (size_t d = 0; d < rank; d++) {
    // The lhs skips its last axis and the rhs its second to last: K.
    if (shape[d] == 1 || d == rank - 1 - side)
      continue;
    const size_t axis = side && d == rank - 1 ? out.size() - 1 : lead + d;
    const bool leading = std::all_of(out.begin(), out.begin() + axis, [](int e) { return e == 1; });
    terms.push_back({divisors[axis], leading ? 0 : out[axis], strides[d]});
  }
  return terms;
}

StridedView matmul_operand(const std::vector<BufferDescriptor> &buffers,
                           const IOpPtr &operand) {
  bool stored = operand->op == Op::CONST ||
                std::any_of(buffers.begin(), buffers.end(), [&](const BufferDescriptor &b) {
                  return b.source == operand;
                });
  if (stored)
    return {operand, contiguous_strides(operand->shape)};
  auto view = strided_view(operand);
  if (!view || view->source == operand)
    throw std::logic_error("matmul operand is neither stored nor a strided view");
  return *view;
}

bool broadcast_constant(const IOp &node) {
  return node.op == Op::EXPAND && node.src[0]->op == Op::CONST;
}

std::vector<IOpPtr> schedule_detail::validate_forest(std::span<const IOpPtr> roots) {
  return validate_graph(roots).order;
}

std::vector<IOpPtr> schedule_detail::partition_forest(
    std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
    genType backend, ScheduleMode mode) {
  check_backend(backend);
  if (mode != ScheduleMode::Baseline && mode != ScheduleMode::Default)
    throw std::invalid_argument("unknown schedule mode");
  GraphInfo graph;
  graph.order = order;
  for (const auto &node : order)
    for (const auto &source : node->src)
      ++graph.consumers[source.get()];
  // Returning a value is another consumer: fusion must not swallow a result
  // that the program exposes, even if it also feeds another output.
  for (const auto &root : roots)
    ++graph.consumers[root.get()];
  auto stages = select_partition(roots, graph, backend, mode).stages;
  std::erase_if(stages, [](const IOpPtr &node) { return node->op == Op::ARRAY; });
  return stages;
}

KernelPlan plan_stages(const IOpPtr &root, genType backend, ScheduleMode mode) {
  check_backend(backend);
  if (mode != ScheduleMode::Baseline && mode != ScheduleMode::Default)
    throw std::invalid_argument("unknown schedule mode");
  GraphInfo graph = validate_graph({&root, 1});
  const auto selected = select_partition({&root, 1}, graph, backend, mode);
  std::unordered_set<const IOp *> materialized;
  for (const auto &value : selected.stages)
    materialized.insert(value.get());
  KernelPlan plan;
  plan.root = root;
  for (const auto &input : graph.inputs)
    plan.buffer_specs.push_back({BufferRole::Input, input->shape, input});
  for (const auto &value : selected.stages) {
    if (const auto count = element_count(value->shape); count > std::numeric_limits<int>::max())
      throw std::overflow_error("plan stores " + op_to_str(value->op) + " id " +
                                std::to_string(value->id) + " of shape " +
                                shape_to_str(value->shape) + ", " + std::to_string(count) +
                                " elements; a buffer holds at most INT_MAX");
    StagePlan stage;
    stage.value = value;
    stage.destination_buffer = plan.buffer_specs.size();
    plan.buffer_specs.push_back({value == root ? BufferRole::Output
                                               : BufferRole::Scratch,
                                 value->shape, value});
    if (!selected.rows.empty() && !reached(value, materialized, selected.rows).empty()) {
      stage.schedule = row_schedule(row_group(value, materialized)->columns, stage.reason);
      plan.stages.push_back(std::move(stage));
      continue;
    }
    stage.compute = needs_stage(*value) ? value : nullptr;
    if (auto fused = selected.epilogues.find(value.get()); fused != selected.epilogues.end())
      stage.compute = fused->second;
    const bool transposed =
        stage.compute && std::any_of(stage.compute->src.begin(), stage.compute->src.end(),
                                     [&](const IOpPtr &s) {
                                       return selected.views.count(s.get()) && transposed_view(s);
                                     });
    stage.schedule = select_schedule(stage, backend, mode, transposed, materialized, stage.reason);
    if (selected.prologues.count(stage.compute.get()) && backend == genType::CUDA &&
        block_local(stage.schedule)) {
      // The 32-thread blocks were measured on stored operands only.
      stage.schedule = {};
      stage.reason = "scalar reduction of a fused producer";
    }
    if (stage.compute && stage.compute != stage.value)
      stage.reason += stage.compute->op == Op::REDUCE
                          ? "; fused reduction epilogue" : "; fused matmul epilogue";
    if (selected.prologues.count(stage.compute.get()))
      stage.reason += "; fused reduction prologue";
    plan.stages.push_back(std::move(stage));
  }
  auto bindings = buffer_map(plan);
  for (auto &stage : plan.stages)
    stage.read_buffers = stage_reads(stage, bindings);
  validate_plan(plan, backend, sum_order(mode, backend));
  return plan;
}

void validate_plan(const KernelPlan &plan, genType backend, SumOrder order) {
  check_backend(backend);
  GraphInfo graph = validate_graph({&plan.root, 1});
  std::unordered_set<const IOp *> members;
  for (const auto &node : graph.order)
    members.insert(node.get());
  const auto baseline = partition({&plan.root, 1}, graph.order, {});
  const auto candidates = select_fusions(graph, baseline, true);
  // Only the plan's fused matmuls start a stage; every other matmul is stored.
  std::unordered_set<const IOp *> owners;
  for (const auto &stage : plan.stages)
    if (stage.compute && stage.compute != stage.value && stage.compute->op == Op::MATMUL)
      owners.insert(stage.compute.get());
  const auto legal = legal_epilogues(graph, baseline, owners);
  Fusions fusions;
  std::unordered_set<const IOp *> fused_computes;
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  RowReductions rows;
  for (const auto &stage : plan.stages) {
    if (!stage.value || !members.count(stage.value.get()))
      throw std::invalid_argument("stage value is not in the root graph");
    if (stage.schedule.kind == ScheduleKind::CudaTreeRow) {
      const auto group = row_group(stage.value, materialized);
      if (!group)
        throw std::invalid_argument("CUDA row stage is not a legal row group");
      for (const auto &reduce : group->reductions)
        rows.insert(reduce.get());
      continue;
    }
    if (!stage.compute) {
      if (needs_stage(*stage.value))
        throw std::invalid_argument("stage is missing its compute operation");
      continue;
    }
    if (!members.count(stage.compute.get()) || !needs_stage(*stage.compute))
      throw std::invalid_argument("stage compute is not a graph compute node");
    if (stage.value == stage.compute)
      continue;
    if (!fused_computes.insert(stage.compute.get()).second)
      throw std::invalid_argument("duplicate fused compute");
    const auto &value = stage.value;
    const auto &compute = stage.compute;
    const auto &epilogues = compute->op == Op::REDUCE ? candidates : legal;
    auto epilogue = epilogues.find(value.get());
    if (epilogue == epilogues.end() || epilogue->second != compute)
      throw std::invalid_argument(compute->op == Op::REDUCE
                                      ? "invalid reduction epilogue"
                                      : "stage value is not a legal epilogue of its matmul");
    if (!fusions.emplace(value.get(), compute).second)
      throw std::invalid_argument("duplicate fused stage");
  }
  // A fused stage evaluates its compute and reads every other boundary from a
  // stage, so a reduction and a matmul epilogue never claim the same node.
  auto stops = boundary_set(baseline);
  stops.insert(materialized.begin(), materialized.end());
  for (const auto &stage : plan.stages) {
    if (!stage.compute || stage.compute == stage.value)
      continue;
    bool evaluates_compute = false;
    for (const auto *node : fused_nodes(stage.value.get(), stops))
      for (const auto &source : node->src) {
        evaluates_compute = evaluates_compute || source == stage.compute;
        if (source != stage.compute && !is_leaf(*source) && !materialized.count(source.get()) &&
            stops.count(source.get()))
          throw std::invalid_argument("fused stage reads a value no stage stores");
      }
    if (!evaluates_compute)
      throw std::invalid_argument("fused stage reads its compute through a stored value");
  }
  for (const auto &[value, compute] : fusions)
    if (rows.count(compute.get()))
      throw std::invalid_argument("a CUDA row reduction is also a fused compute");
  auto prologues = ReductionPrologue::infer(graph, plan.stages);
  std::erase_if(prologues, [&](const IOp *reduce) { return rows.count(reduce) != 0; });
  const auto views = select_views(graph, plan.stages);
  // Any pad may be stored, as plans store those a reduction re-reads, and any
  // other value a reduction re-reads.
  const auto values = reread_values(graph);
  std::unordered_set<const IOp *> reread;
  for (const auto &stage : plan.stages)
    if (stage.value->op == Op::PAD || values.count(stage.value.get()))
      reread.insert(stage.value.get());
  auto expected_stages =
      partition({&plan.root, 1}, graph.order, fusions, prologues, views, rows, reread);
  if (plan.stages.size() != expected_stages.size() ||
      plan.buffer_specs.size() != graph.inputs.size() + expected_stages.size() ||
      plan.buffer_specs.size() > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("plan has incorrect stage or buffer coverage");
  for (size_t i = 0; i < graph.inputs.size(); i++) {
    const auto &buffer = plan.buffer_specs[i];
    if (buffer.role != BufferRole::Input || buffer.source != graph.inputs[i] ||
        buffer.shape != graph.inputs[i]->shape)
      throw std::invalid_argument("plan inputs are not exact and first-use ordered");
  }
  for (size_t i = 0; i < plan.stages.size(); i++) {
    const auto &stage = plan.stages[i];
    size_t destination = graph.inputs.size() + i;
    const auto &buffer = plan.buffer_specs[destination];
    BufferRole role = i + 1 == plan.stages.size() ? BufferRole::Output
                                                 : BufferRole::Scratch;
    if (stage.value != expected_stages[i] ||
        stage.destination_buffer != destination || buffer.role != role ||
        buffer.source != stage.value || buffer.shape != stage.value->shape)
      throw std::invalid_argument("plan stage destination, order or buffer is incorrect");
    validate_schedule(stage, backend);
    if (order == SumOrder::Strict && reassociates(stage))
      throw std::invalid_argument("stage " + std::to_string(i) +
                                  " reorders a sum, which the strict sum order forbids");
  }
  auto bindings = buffer_map(plan);
  std::unordered_set<const IOp *> produced;
  for (const auto &stage : plan.stages) {
    if (stage.compute) {
      for (const auto &s : stage.compute->src) {
        if (!is_leaf(*s) && !produced.count(s.get()) &&
            !prologues.count(stage.compute.get()) && !views.count(s.get()) &&
            !inline_operand(*stage.compute, *s))
          throw std::invalid_argument("compute operand has no preceding materialization");
      }
      if (prologues.count(stage.compute.get()) && stage.schedule.kind != ScheduleKind::Scalar)
        throw std::invalid_argument("reduction prologue needs a scalar schedule");
    }
    const auto expected_reads = stage_reads(stage, bindings);
    if (stage.read_buffers != expected_reads)
      throw std::invalid_argument("plan read buffers are not exact and ordered");
    for (size_t b : expected_reads) {
      if (b >= stage.destination_buffer ||
          plan.buffer_specs[b].role == BufferRole::Output)
        throw std::invalid_argument("stage reads a buffer without a preceding producer");
    }
    produced.insert(stage.value.get());
  }
}

bool groups_steps(const StageSchedule &schedule) {
  return std::any_of(schedule.transforms.begin(), schedule.transforms.end(),
                     [](const Transform &t) { return t.kind == TransformKind::Group; });
}

bool block_local(const StageSchedule &schedule) {
  return std::any_of(schedule.transforms.begin(), schedule.transforms.end(),
                     [](const Transform &t) { return t.kind == TransformKind::Local; });
}

bool reassociates(const StagePlan &stage) {
  if (stage.schedule.kind == ScheduleKind::CudaTreeRow)
    return true;
  return groups_steps(stage.schedule) && stage.compute &&
         (stage.compute->reduction.kind == ReduceKind::Sum ||
          stage.compute->reduction.kind == ReduceKind::Mean);
}

std::uint64_t reordered_terms(const KernelPlan &plan, size_t index) {
  const StagePlan &stage = plan.stages.at(index);
  if (!reassociates(stage))
    return 0;
  if (stage.compute && stage.compute->op == Op::REDUCE)
    return reduction_size(stage.compute->src[0]->shape, stage.compute->reduction.axes);
  std::unordered_set<const IOp *> materialized;
  for (const auto &other : plan.stages)
    materialized.insert(other.value.get());
  const auto rows = row_group(stage.value, materialized);
  // A row group of only minima and maxima folds nothing in another order.
  const bool sums = rows && std::any_of(rows->reductions.begin(), rows->reductions.end(),
                                        [](const IOpPtr &r) {
                                          return r->reduction.kind == ReduceKind::Sum ||
                                                 r->reduction.kind == ReduceKind::Mean;
                                        });
  return sums ? static_cast<std::uint64_t>(rows->columns) : 0;
}

std::vector<StageSchedule> schedule_candidates(const KernelPlan &plan, size_t index,
                                               genType backend, SumOrder sums) {
  check_backend(backend);
  if (index >= plan.stages.size())
    throw std::out_of_range("schedule candidates: the plan has no stage " + std::to_string(index));
  const StagePlan &stage = plan.stages[index];
  std::vector<StageSchedule> result{stage.schedule};
  const bool strict = sums == SumOrder::Strict;
  if ((strict && reassociates(stage)) || backend == genType::WGSL)
    return result;
  const bool cpu = backend == genType::C || backend == genType::LLVM;
  const bool cuda = backend == genType::CUDA;
  std::vector<StageSchedule> menu;
  if (stage.schedule.kind == ScheduleKind::CudaTreeRow) {
    for (int threads : {32, 64, 128, 256})
      menu.push_back({ScheduleKind::CudaTreeRow, 0, 0, 0, 0, threads});
  } else if (stage.compute && stage.compute->op == Op::MATMUL) {
    menu.push_back({});
    if (cpu)
      for (int width : {4, 8, 16, 32})
        menu.push_back(unroll_flat(width));
    if (cuda)
      for (int tile : {16, 64})
        menu.push_back({ScheduleKind::CudaMatmul, tile, tile, 16});
  } else if (stage.compute && stage.compute->op == Op::REDUCE) {
    menu.push_back({});
    if (cpu) {
      StagePlan scalar = stage;
      scalar.schedule = {};
      for (int axis = 0; axis < static_cast<int>(stage.value->shape.size()); axis++)
        for (int lanes : {4, 8}) {
          try {
            menu.push_back(unroll_axis(scalar, axis, lanes));
          } catch (const std::invalid_argument &) {
          }
        }
      menu.push_back(grouped({cpu_split_sum_lanes}));
    }
    if (cuda) {
      for (const auto &layout : cuda_reduction_layouts)
        menu.push_back({ScheduleKind::CudaReduction, 0, 0, 0, layout.output_block,
                        layout.reduction_chunk});
      menu.push_back(thread_blocks(cuda_sum_block_threads));
      for (auto [threads, blocks] : {std::pair{32, 1}, {256, 1}, {1024, 1}, {1024, 8}, {1024, 32}})
        menu.push_back(tree_reduction_schedule(threads, blocks));
    }
  } else if (stage.compute && (stage.compute->op == Op::SCATTER ||
                               stage.compute->op == Op::SCATTER_ADD)) {
    menu.push_back({});
    menu.push_back({cuda ? ScheduleKind::CudaScatter : ScheduleKind::CpuScatter});
  }
  if (menu.empty())
    return result;
  KernelPlan trial = plan;
  for (const auto &schedule : menu) {
    if (schedule == stage.schedule)
      continue;
    trial.stages[index].schedule = schedule;
    // Only the candidate has to keep its sums' order: another stage of the
    // plan may reassociate and keeps its schedule.
    if (strict && reassociates(trial.stages[index]))
      continue;
    try {
      validate_plan(trial, backend);
    } catch (const std::invalid_argument &) {
      continue;
    }
    result.push_back(schedule);
  }
  return result;
}

CudaScatterChunks cuda_scatter_chunks(const IOp &scatter) {
  // At most 512 columns, 16 registers a lane. On an RTX 3060 Ti the gradient
  // of a [50257, 768] gather with 1024 ids took 0.42 ms as two chunks a row
  // and 0.75 ms as three of 256, and 2^20-element tables of rows from 1024 to
  // 262144 wide with 16 ids ran 16-26% slower in chunks of 1024 than of 256.
  constexpr std::uint64_t max_columns = 512;
  const auto &shape = scatter.shape;
  const auto axis = shape.begin() + scatter.axis + 1;
  CudaScatterChunks c{};
  c.rows = static_cast<std::uint64_t>(element_count(std::vector<int>(shape.begin(), axis)));
  c.width = static_cast<std::uint64_t>(element_count(std::vector<int>(axis, shape.end())));
  c.chunks = (c.width + max_columns - 1) / max_columns;
  c.per_lane = (c.width + c.chunks * 32 - 1) / (c.chunks * 32);
  return c;
}

std::string schedule_name(ScheduleKind kind) {
  switch (kind) {
  case ScheduleKind::Scalar:
    return "scalar";
  case ScheduleKind::CudaMatmul:
    return "cuda_matmul";
  case ScheduleKind::CudaReduction:
    return "cuda_reduction";
  case ScheduleKind::CudaTreeRow:
    return "cuda_tree_row";
  case ScheduleKind::CpuScatter:
    return "cpu_scatter";
  case ScheduleKind::CudaScatter:
    return "cuda_scatter";
  default:
    throw std::invalid_argument("unknown stage schedule kind");
  }
}

std::string schedule_text(const StageSchedule &schedule) {
  return schedule.transforms.empty() ? schedule_name(schedule.kind)
                                     : transforms_text(schedule.transforms);
}

std::string pretty_print_plan(const KernelPlan &plan) {
  std::ostringstream out;
  for (size_t i = 0; i < plan.stages.size(); i++) {
    const auto &stage = plan.stages[i];
    out << "stage " << i << " -> buffer " << stage.destination_buffer << " ";
    if (stage.value)
      out << op_to_str(stage.value->op) << " %" << stage.value->id << " "
          << shape_to_str(stage.value->shape);
    out << " schedule=" << schedule_text(stage.schedule);
    if (stage.schedule.kind == ScheduleKind::CudaMatmul)
      out << " tile=" << stage.schedule.tile_m << "x" << stage.schedule.tile_n
          << "x" << stage.schedule.tile_k;
    if (stage.schedule.output_block)
      out << " block=" << stage.schedule.output_block;
    if (stage.schedule.reduction_chunk)
      out << " chunk=" << stage.schedule.reduction_chunk;
    if (stage.compute && stage.compute != stage.value)
      out << " compute=%" << stage.compute->id;
    out << " reads=[";
    for (size_t j = 0; j < stage.read_buffers.size(); j++) {
      if (j)
        out << ",";
      out << stage.read_buffers[j];
    }
    out << "] " << stage.reason << "\n";
  }
  return out.str();
}
