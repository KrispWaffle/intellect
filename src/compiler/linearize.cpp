#include "compiler/linearize.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

static bool is_binary_op(Op op) {
  return op == Op::ADD || op == Op::SUB || op == Op::MUL || op == Op::DIV ||
         op == Op::MINIMUM || op == Op::MAXIMUM || op == Op::CMPLT ||
         op == Op::CMPEQ || op == Op::POW;
}

static bool is_unary_op(Op op) {
  return op == Op::EXP || op == Op::LOG || op == Op::SQRT || op == Op::ABS ||
         op == Op::TANH || op == Op::ERF || op == Op::SIN || op == Op::COS;
}

// Fused loads already broadcast.
static bool is_expand(const IOp &node) { return node.op == Op::EXPAND; }

static bool is_movement(const IOp &node) {
  return node.op == Op::RESHAPE || node.op == Op::PERMUTE || node.op == Op::SLICE;
}

// The gather output dim holding table dim d (d != axis): the ids' dims replace
// axis. A scatter's values relate to its table-shaped output the same way.
static int gathered_dim(int d, int axis, int ids_rank) {
  return d < axis ? d : d - 1 + ids_rank;
}

// A REDUCE over no axes is the identity and fuses like an elementwise op.
static bool is_identity_reduce(const IOp &node) {
  return node.op == Op::REDUCE && node.reduction.axes.empty();
}

IOpPtr Linearizer::emit(Op op, Dtype dt,
                        std::variant<float, std::string, int> arg) {
  auto node = std::make_shared<IOp>();
  node->op = op;
  node->dtype = dt;
  node->id = alloc_id();
  node->arg = std::move(arg);
  iops.push_back(node);
  return node;
}

IOpPtr Linearizer::iconst(int value) {
  for (auto it = int_scopes.rbegin(); it != int_scopes.rend(); ++it) {
    auto found = it->find(value);
    if (found != it->end())
      return found->second;
  }
  auto c = emit(Op::CONST, Dtype::INT, value);
  int_scopes.back()[value] = c;
  return c;
}

// Index arithmetic: operands are nonnegative and every result stays below the
// element count of the buffer it indexes, so nothing overflows an int.
IOpPtr Linearizer::ibinary(Op op, IOpPtr lhs, IOpPtr rhs) {
  if (!simplify_indices) {
    auto node = emit(op, Dtype::INT);
    node->src = {std::move(lhs), std::move(rhs)};
    return node;
  }
  bool lc = lhs->op == Op::CONST, rc = rhs->op == Op::CONST;
  int a = lc ? std::get<int>(lhs->arg) : -1;
  int b = rc ? std::get<int>(rhs->arg) : -1;
  if (lc && rc && a >= 0 && b >= 0) {
    long long value = -1;
    if (op == Op::IADD)
      value = static_cast<long long>(a) + b;
    else if (op == Op::IMUL)
      value = static_cast<long long>(a) * b;
    else if (b > 0 && op == Op::IDIV)
      value = a / b;
    else if (b > 0 && op == Op::IREM)
      value = a % b;
    if (value >= 0 && value <= std::numeric_limits<int>::max())
      return iconst(static_cast<int>(value));
  }
  if ((op == Op::IADD && b == 0) ||
      ((op == Op::IMUL || op == Op::IDIV) && b == 1))
    return lhs;
  if ((op == Op::IADD && a == 0) || (op == Op::IMUL && a == 1))
    return rhs;
  if ((op == Op::IMUL && (a == 0 || b == 0)) ||
      (op == Op::IREM && b == 1))
    return iconst(0);
  auto key = std::make_tuple(op, lhs->id, rhs->id);
  for (auto it = index_scopes.rbegin(); it != index_scopes.rend(); ++it) {
    if (auto found = it->find(key); found != it->end())
      return found->second;
  }
  auto node = emit(op, Dtype::INT);
  node->src = {std::move(lhs), std::move(rhs)};
  index_scopes.back()[key] = node;
  return node;
}

IOpPtr Linearizer::add_term(IOpPtr sum, IOpPtr term) {
  return sum ? ibinary(Op::IADD, std::move(sum), std::move(term)) : term;
}

IOpPtr Linearizer::scale(IOpPtr value, int factor) {
  return factor == 1 ? value : ibinary(Op::IMUL, std::move(value), iconst(factor));
}

IOpPtr Linearizer::open_loop(int start, int end) {
  auto bound = iconst(end);
  auto loop = emit(Op::LOOP, Dtype::INT, start);
  loop->src.push_back(bound);
  int_scopes.emplace_back();
  index_scopes.emplace_back();
  return loop;
}

void Linearizer::close_loop(const IOpPtr &loop) {
  int_scopes.pop_back();
  index_scopes.pop_back();
  auto end = emit(Op::ENDLOOP, Dtype::FLOAT);
  end->src.push_back(loop);
}

// Drops extent-1 pieces and joins neighbours that are one run of F.
std::vector<Linearizer::Piece> Linearizer::normalize(const std::vector<Piece> &pieces) {
  std::vector<Piece> result;
  for (Piece p : pieces) {
    if (p.extent == 1)
      continue;
    if (!result.empty() && result.back().stride == p.stride * p.extent)
      result.back() = {p.stride, result.back().extent * p.extent};
    else
      result.push_back(p);
  }
  return result;
}

// The pieces of coordinate dim when pieces, of total extent numel(shape), are
// the flat index into shape; nullopt where a dim boundary falls inside a piece
// at a stride that does not divide it.
std::optional<std::vector<Linearizer::Piece>>
Linearizer::split(std::vector<Piece> pieces, const std::vector<int> &shape, size_t dim) {
  for (size_t d = shape.size(); d-- > dim;) {
    std::vector<Piece> taken; // innermost first
    for (int need = shape[d]; need > 1;) {
      if (pieces.empty())
        return std::nullopt;
      Piece &p = pieces.back();
      if (need % p.extent == 0) {
        taken.push_back(p);
        need /= p.extent;
        pieces.pop_back();
      } else if (p.extent % need == 0) {
        taken.push_back({p.stride, need});
        p = {p.stride * need, p.extent / need};
        need = 1;
      } else {
        return std::nullopt;
      }
    }
    if (d == dim)
      return std::vector<Piece>(taken.rbegin(), taken.rend());
  }
  return std::nullopt;
}

// (F / stride) % extent from the loop nest: the loops between the nearest
// enclosing cuts, divided and reduced only where no cut bounds the piece.
// Without a nest, cuts is {1, numel} and this is F / stride % extent.
IOpPtr Linearizer::lower_piece(Piece p) {
  const int top = p.stride * p.extent;
  size_t lo = 0, hi = cuts.size() - 1;
  for (size_t k = 0; k < cuts.size() && cuts[k] <= p.stride; k++)
    if (p.stride % cuts[k] == 0)
      lo = k;
  for (size_t k = lo + 1; k < cuts.size(); k++)
    if (cuts[k] % top == 0) {
      hi = k;
      break;
    }
  if (probing) {
    if (p.stride != 1)
      stage_strides.back().push_back(p.stride);
    if (top != cuts[hi])
      stage_strides.back().push_back(top);
  }
  IOpPtr x;
  for (size_t k = hi; k-- > lo;)
    x = x ? add_term(scale(x, cuts[k + 1] / cuts[k]), nest[k]) : nest[k];
  if (p.stride != cuts[lo])
    x = ibinary(Op::IDIV, x, iconst(p.stride / cuts[lo]));
  // F < numel, so a piece that reaches the last cut needs no reduction.
  if (top != cuts[hi])
    x = ibinary(Op::IREM, x, iconst(p.extent));
  return x;
}

IOpPtr Linearizer::value(Index &index) {
  if (index.value)
    return index.value;
  for (Piece p : normalize(index.pieces))
    index.value = index.value ? add_term(scale(index.value, p.extent), lower_piece(p))
                              : lower_piece(p);
  if (!index.value)
    index.value = iconst(0);
  return index.value;
}

// The flat index into shape at the given coordinates.
Linearizer::Index Linearizer::compose(std::vector<Index> coordinates,
                                      const std::vector<int> &shape) {
  Index result{true, {}, nullptr};
  for (size_t d = 0; d < shape.size(); d++) {
    int extent = 1;
    for (Piece p : coordinates[d].pieces)
      extent *= p.extent;
    result.affine = result.affine && coordinates[d].affine && extent == shape[d];
  }
  if (result.affine) {
    for (const auto &c : coordinates)
      result.pieces.insert(result.pieces.end(), c.pieces.begin(), c.pieces.end());
    result.pieces = normalize(result.pieces);
    return result;
  }
  auto strides = contiguous_strides(shape);
  for (size_t d = 0; d < shape.size(); d++)
    if (shape[d] != 1)
      result.value = add_term(result.value, scale(value(coordinates[d]), strides[d]));
  if (!result.value)
    result.value = iconst(0);
  return result;
}

// Coordinate along dim of dest_shape at the current flat index.
Linearizer::Index &Linearizer::coordinate_index(size_t dim) {
  if (coords.size() != dest_shape.size())
    coords.assign(dest_shape.size(), std::nullopt);
  auto &c = coords[dim];
  if (c)
    return *c;
  if (dest_shape[dim] == 1)
    return c.emplace(Index{true, {}, nullptr});
  if (flat.affine)
    if (auto pieces = split(flat.pieces, dest_shape, dim))
      return c.emplace(Index{true, std::move(*pieces), nullptr});
  int inner = 1;
  for (size_t d = dim + 1; d < dest_shape.size(); d++)
    inner *= dest_shape[d];
  IOpPtr x = value(flat);
  if (inner != 1)
    x = ibinary(Op::IDIV, x, iconst(inner));
  // The leading coordinate is already below its extent.
  if (dim != 0)
    x = ibinary(Op::IREM, x, iconst(dest_shape[dim]));
  return c.emplace(Index{false, {}, x});
}

IOpPtr Linearizer::coordinate(size_t dim) { return value(coordinate_index(dim)); }

// Flat index into a buffer of the given shape that broadcasts (right-aligned)
// to dest_shape, at the current flat index.
Linearizer::Index &Linearizer::broadcast_index(const std::vector<int> &shape) {
  if (shape == dest_shape)
    return flat;
  if (auto it = index_cache.find(shape); it != index_cache.end())
    return it->second;
  if (shape.size() > dest_shape.size())
    throw std::logic_error("shape " + shape_to_str(shape) +
                           " does not broadcast to " +
                           shape_to_str(dest_shape));
  size_t lead = dest_shape.size() - shape.size();
  if (flat.affine) {
    std::vector<Index> coordinates;
    for (size_t j = 0; j < shape.size(); j++)
      coordinates.push_back(shape[j] == 1 ? Index{true, {}, nullptr}
                                          : coordinate_index(lead + j));
    return index_cache[shape] = compose(std::move(coordinates), shape);
  }

  // Without its leading 1s, a shape equal to the trailing destination dims is
  // indexed by the flat index modulo its size.
  size_t first = 0;
  while (first < shape.size() && shape[first] == 1)
    first++;
  IOpPtr index;
  if (std::equal(shape.begin() + first, shape.end(),
                 dest_shape.begin() + lead + first)) {
    int n = checked_numel(shape);
    index = n == checked_numel(dest_shape) ? value(flat)
            : n == 1 ? iconst(0)
                     : ibinary(Op::IREM, value(flat), iconst(n));
  } else {
    auto strides = contiguous_strides(shape);
    for (size_t j = first; j < shape.size(); j++) {
      if (shape[j] != 1)
        index = add_term(index, scale(coordinate(lead + j), strides[j]));
    }
    if (!index)
      index = iconst(0);
  }
  return index_cache[shape] = Index{false, {}, index};
}

IOpPtr Linearizer::index_of(const std::vector<int> &shape) {
  return value(broadcast_index(shape));
}

// Element of a leaf, of an already computed stage buffer or of an unstored
// broadcast constant.
IOpPtr Linearizer::read(const IOpPtr &node, const IOpPtr &index) {
  if (node->op == Op::CONST)
    return emit(Op::CONST, Dtype::FLOAT, node->arg);
  auto &globals = node->op == Op::ARRAY ? cache : stage_global;
  auto it = globals.find(node.get());
  if (it == globals.end() && broadcast_constant(*node))
    return read(node->src[0], index);
  if (it == globals.end())
    throw std::logic_error(op_to_str(node->op) + " id " +
                           std::to_string(node->id) + " has no DEFINE_GLOBAL");
  auto load = emit(Op::LOAD, Dtype::FLOAT);
  load->src = {it->second, index};
  return load;
}

void Linearizer::accumulate(Op op, const IOpPtr &acc, const IOpPtr &value) {
  auto current = emit(Op::READ_ACC, Dtype::FLOAT);
  current->src.push_back(acc);
  auto next = emit(op, Dtype::FLOAT);
  next->src = {current, value};
  auto write = emit(Op::WRITE_ACC, Dtype::FLOAT);
  write->src = {acc, next};
}

IOpPtr Linearizer::define_acc(IOpPtr initial) {
  auto acc = emit(Op::DEFINE_ACC, Dtype::FLOAT);
  acc->src.push_back(std::move(initial));
  return acc;
}

IOpPtr Linearizer::read_acc(const IOpPtr &acc) {
  auto value = emit(Op::READ_ACC, Dtype::FLOAT);
  value->src.push_back(acc);
  return value;
}

bool Linearizer::stored(const IOpPtr &node) const {
  return node->op == Op::ARRAY || node->op == Op::CONST ||
         stage_global.count(node.get());
}

void Linearizer::swap_context(IndexContext &context) noexcept {
  dest_shape.swap(context.shape);
  std::swap(flat, context.index);
  coords.swap(context.coords);
  index_cache.swap(context.indices);
  expr_cache.swap(context.exprs);
}

void Linearizer::enter(std::vector<int> shape, Index index) {
  IndexContext outer{std::move(shape), std::move(index), {}, {}, {}};
  swap_context(outer);
  outer_contexts.push_back(std::move(outer));
}

void Linearizer::leave() {
  swap_context(outer_contexts.back());
  outer_contexts.pop_back();
}

// Retargets the current context, which indexes node, through node's chain of
// unstored RESHAPE/PERMUTE/SLICE nodes. Returns the chain's source, which the
// context then indexes.
IOpPtr Linearizer::remap_source(IOpPtr node) {
  do {
    const IOpPtr x = node->src[0];
    Index index = flat; // a RESHAPE keeps the flat index
    if (node->op == Op::PERMUTE) {
      std::vector<Index> coordinates(x->shape.size());
      for (size_t d = 0; d < node->shape.size(); d++)
        coordinates[node->permutation[d]] = coordinate_index(d);
      index = compose(std::move(coordinates), x->shape);
    } else if (node->op == Op::SLICE) {
      auto strides = contiguous_strides(x->shape);
      int offset = 0;
      IOpPtr sum;
      for (size_t d = 0; d < node->shape.size(); d++) {
        offset += node->starts[d] * strides[d];
        if (node->shape[d] > 1)
          sum = add_term(sum, scale(coordinate(d), node->steps[d] * strides[d]));
      }
      if (offset || !sum)
        sum = add_term(sum, iconst(offset));
      index = Index{false, {}, sum};
    }
    dest_shape = x->shape;
    flat = std::move(index);
    coords.clear();
    index_cache.clear();
    expr_cache.clear();
    node = x;
  } while (is_movement(*node) && !stored(node));
  return node;
}

// In the context indexing a PAD: the source index its element reads, clamped
// into the source, and 1.0 where that element is the source's rather than the
// fill. Index arithmetic has no signed values, so each padded coordinate takes
// a float round trip: INDEX clamps c - start into the source, and the element
// is real when the clamped index converts back to c - start. A padded axis is
// at most 2^24 long, so every value involved is an exact float.
std::pair<IOpPtr, IOpPtr> Linearizer::pad_source(const IOp &node) {
  const auto &shape = node.src[0]->shape;
  const auto strides = contiguous_strides(shape);
  IOpPtr index, valid;
  for (size_t d = 0; d < shape.size(); d++) {
    IOpPtr c = coordinate(d);
    if (node.shape[d] != shape[d]) {
      IOpPtr position = emit(Op::ITOF, Dtype::FLOAT);
      position->src = {c};
      if (node.starts[d]) {
        auto start = emit(Op::CONST, Dtype::FLOAT, static_cast<float>(node.starts[d]));
        auto shifted = emit(Op::SUB, Dtype::FLOAT);
        shifted->src = {position, start};
        position = shifted;
      }
      c = emit(Op::INDEX, Dtype::INT, shape[d]);
      c->src = {position};
      auto back = emit(Op::ITOF, Dtype::FLOAT);
      back->src = {c};
      auto inside = emit(Op::CMPEQ, Dtype::FLOAT);
      inside->src = {back, position};
      if (valid) {
        auto both = emit(Op::MUL, Dtype::FLOAT);
        both->src = {valid, inside};
        inside = both;
      }
      valid = inside;
    }
    if (shape[d] != 1)
      index = add_term(index, scale(c, strides[d]));
  }
  return {index ? index : iconst(0), valid};
}

// value where valid, else the PAD's fill, bit for bit either way.
IOpPtr Linearizer::pad_value(const IOp &node, IOpPtr valid, IOpPtr value) {
  auto fill = emit(Op::CONST, Dtype::FLOAT, node.arg);
  auto result = emit(Op::WHERE, Dtype::FLOAT);
  result->src = {std::move(valid), std::move(value), fill};
  return result;
}

// Post-order with an explicit stack: operands are emitted left to right before
// their user, each node once per stage. A RESHAPE/PERMUTE/SLICE/PAD evaluates
// its source in a context of its own, opened by its frame, so chains of them
// use heap rather than native stack.
IOpPtr Linearizer::emit_expr(IOpPtr root) {
  struct Frame {
    IOp *node;
    size_t next;   // operands already visited
    IOpPtr source; // set for a remap whose source context is open
    IOpPtr valid;  // a PAD's validity, set with its source
  };
  std::vector<Frame> frames;
  std::vector<IOpPtr> values;
  auto visit = [&](const IOpPtr &node) {
    auto it = expr_cache.find(node.get());
    if (it != expr_cache.end()) {
      values.push_back(it->second);
      return;
    }
    IOpPtr result;
    if (node->op == Op::CONST) {
      result = emit(Op::CONST, Dtype::FLOAT, node->arg);
    } else if ((node != root && stage_global.count(node.get())) ||
               node->op == Op::ARRAY) {
      result = read(node, index_of(node->shape));
    } else if (is_movement(*node)) {
      enter(node->shape, broadcast_index(node->shape));
      auto source = remap_source(node);
      if (!stored(source)) {
        frames.push_back({node.get(), 0, std::move(source)});
        return;
      }
      result = read(source, value(flat));
      leave();
    } else if (node->op == Op::PAD) {
      const IOpPtr &source = node->src[0];
      if (checked_numel(source->shape) == 0) {
        result = emit(Op::CONST, Dtype::FLOAT, node->arg);
      } else {
        enter(node->shape, broadcast_index(node->shape));
        auto [index, valid] = pad_source(*node);
        leave();
        if (!stored(source)) {
          enter(source->shape, Index{false, {}, index});
          frames.push_back({node.get(), 0, source, valid});
          return;
        }
        result = pad_value(*node, valid, read(source, index));
      }
    } else if (is_binary_op(node->op) || is_unary_op(node->op) ||
               node->op == Op::WHERE || node->op == Op::RAND ||
               is_identity_reduce(*node) || is_expand(*node)) {
      frames.push_back({node.get(), 0, nullptr});
      return;
    } else if (auto row = row_reductions.find(node.get()); row != row_reductions.end()) {
      result = row->second;
    } else {
      throw std::logic_error("cannot fuse " + op_to_str(node->op) + " id " +
                             std::to_string(node->id));
    }
    expr_cache[node.get()] = result;
    values.push_back(result);
  };

  visit(root);
  while (!frames.empty()) {
    IOp *node = frames.back().node;
    if (frames.back().source) {
      if (frames.back().next == 0) {
        frames.back().next = 1;
        IOpPtr source = frames.back().source;
        visit(source);
        continue;
      }
      IOpPtr valid = std::move(frames.back().valid);
      frames.pop_back();
      IOpPtr result = std::move(values.back());
      values.pop_back();
      leave();
      if (valid)
        result = pad_value(*node, std::move(valid), std::move(result));
      expr_cache[node] = result;
      values.push_back(std::move(result));
      continue;
    }
    if (frames.back().next < node->src.size()) {
      visit(node->src[frames.back().next++]);
      continue;
    }
    frames.pop_back();
    IOpPtr result;
    if (node->op == Op::REDUCE || is_expand(*node)) {
      result = std::move(values.back());
      values.pop_back();
    } else if (is_unary_op(node->op)) {
      result = emit(node->op, Dtype::FLOAT);
      result->src = {std::move(values.back())};
      values.pop_back();
    } else if (node->op == Op::RAND) {
      // The flat index in RAND's own shape, wherever the stage reads it from.
      IOpPtr index = index_of(node->shape);
      result = emit(Op::RAND, Dtype::FLOAT, node->arg);
      result->src = {std::move(values.back()), std::move(index)};
      values.pop_back();
    } else if (node->op == Op::WHERE) {
      IOpPtr rhs = std::move(values.back());
      values.pop_back();
      IOpPtr lhs = std::move(values.back());
      values.pop_back();
      IOpPtr condition = std::move(values.back());
      values.pop_back();
      result = emit(node->op, Dtype::FLOAT);
      result->src = {condition, lhs, rhs};
    } else {
      IOpPtr rhs = std::move(values.back());
      values.pop_back();
      IOpPtr lhs = std::move(values.back());
      values.pop_back();
      result = emit(node->op, Dtype::FLOAT);
      result->src = {lhs, rhs};
    }
    expr_cache[node] = result;
    values.push_back(result);
  }
  return values.back();
}

// Evaluate a reduction prologue step in its input shape. Each step (including a
// min/max seed) has its own expression/index caches; the row epilogue retains
// the outer context. Materialized operands keep the original load lowering.
IOpPtr Linearizer::emit_expr_at(const IOpPtr &node, const IOpPtr &index) {
  if (stored(node))
    return read(node, index);
  enter(node->shape, Index{false, {}, index});
  IOpPtr result = emit_expr(node);
  leave();
  return result;
}

// One output element of a REDUCE, inside the outer loop over its result.
// Inputs are combined in row-major order of the reduced coordinates. With
// lanes > 1, a sum or mean adds term r into partial sum r % lanes, each from
// +0 in ascending r, then adds partial j + half into partial j for half =
// lanes / 2, lanes / 4, ..., 1. With 8 lanes the result is
// ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)).
IOpPtr Linearizer::emit_reduce(const IOpPtr &node, int lanes) {
  const IOpPtr &x = node->src[0];
  const auto &shape = x->shape;
  const auto &axes = node->reduction.axes;
  ReduceKind kind = node->reduction.kind;
  int count = reduction_size(shape, axes);
  auto strides = contiguous_strides(shape);

  std::vector<bool> reduced(shape.size(), false);
  for (int a : axes)
    reduced[a] = true;
  IOpPtr base;
  size_t out_dim = 0;
  for (size_t j = 0; j < shape.size(); j++) {
    if (reduced[j] && !node->reduction.keepdims)
      continue;
    if (!reduced[j] && shape[j] != 1)
      base = add_term(base, scale(coordinate(out_dim), strides[j]));
    out_dim++;
  }

  if (count == 0) {
    if (kind == ReduceKind::Sum)
      return emit(Op::CONST, Dtype::FLOAT, 0.0f);
    if (kind == ReduceKind::Mean)
      return emit(Op::CONST, Dtype::FLOAT,
                  std::numeric_limits<float>::quiet_NaN());
    throw std::logic_error(op_to_str(node->op) + " id " +
                           std::to_string(node->id) +
                           " has an empty domain and no identity");
  }

  bool contiguous = true;
  for (size_t q = 1; q < axes.size(); q++)
    contiguous = contiguous && axes[q] == axes[q - 1] + 1;
  // Index of reduction step r (an INT value) within the operand.
  auto index_at = [&](const IOpPtr &r) {
    IOpPtr offset;
    if (contiguous) {
      // A run of adjacent axes is one contiguous block per output element.
      offset = scale(r, strides[axes.back()]);
    } else {
      int inner = 1;
      for (size_t q = axes.size(); q-- > 0;) {
        int a = axes[q];
        if (shape[a] != 1) {
          IOpPtr c = r;
          if (inner != 1)
            c = ibinary(Op::IDIV, c, iconst(inner));
          if (q != 0)
            c = ibinary(Op::IREM, c, iconst(shape[a]));
          offset = add_term(offset, scale(c, strides[a]));
        }
        inner *= shape[a];
      }
      if (!offset)
        offset = iconst(0);
    }
    return base ? ibinary(Op::IADD, base, offset) : offset;
  };

  IOpPtr value;
  if ((kind == ReduceKind::Sum || kind == ReduceKind::Mean) && lanes > 1) {
    std::vector<IOpPtr> partial;
    for (int j = 0; j < lanes; j++)
      partial.push_back(define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f)));
    const int groups = count / lanes;
    if (groups > 0) {
      auto g = open_loop(0, groups);
      auto first = scale(g, lanes);
      for (int j = 0; j < lanes; j++)
        accumulate(Op::ADD, partial[j],
                   emit_expr_at(x, index_at(j ? ibinary(Op::IADD, first, iconst(j)) : first)));
      close_loop(g);
    }
    for (int j = 0; j < count % lanes; j++)
      accumulate(Op::ADD, partial[j], emit_expr_at(x, index_at(iconst(groups * lanes + j))));
    for (auto &acc : partial)
      acc = read_acc(acc);
    for (size_t half = partial.size() / 2; half > 0; half /= 2)
      for (size_t j = 0; j < half; j++) {
        auto sum = emit(Op::ADD, Dtype::FLOAT);
        sum->src = {partial[j], partial[j + half]};
        partial[j] = sum;
      }
    value = partial[0];
  } else if (kind == ReduceKind::Sum || kind == ReduceKind::Mean) {
    auto acc = define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f));
    auto r = open_loop(0, count);
    accumulate(Op::ADD, acc, emit_expr_at(x, index_at(r)));
    close_loop(r);
    value = read_acc(acc);
  } else {
    // Seeded with the first element, so NaN and ties follow MINIMUM/MAXIMUM.
    auto acc = define_acc(emit_expr_at(x, base ? base : iconst(0)));
    if (count > 1) {
      auto r = open_loop(1, count);
      accumulate(kind == ReduceKind::Min ? Op::MINIMUM : Op::MAXIMUM, acc,
                 emit_expr_at(x, index_at(r)));
      close_loop(r);
    }
    value = read_acc(acc);
  }
  if (kind == ReduceKind::Mean) {
    auto divisor = emit(Op::CONST, Dtype::FLOAT, static_cast<float>(count));
    auto mean = emit(Op::DIV, Dtype::FLOAT);
    mean->src = {value, divisor};
    value = mean;
  }
  return value;
}

// One output element of a MATMUL, inside the outer loop over its result:
// +0, then acc + a*b for k ascending, with separate multiply and add.
IOpPtr Linearizer::emit_matmul(const IOpPtr &node) {
  auto lhs = matmul_operand(buffer_specs, node->src[0]);
  auto rhs = matmul_operand(buffer_specs, node->src[1]);
  // NumPy promotion: vector lhs is [1,K], vector rhs is [K,1]. The added axis
  // has extent 1, so its stride is never read.
  std::vector<int> sa = node->src[0]->shape, sb = node->src[1]->shape;
  if (sa.size() == 1) {
    sa.insert(sa.begin(), 1);
    lhs.strides.insert(lhs.strides.begin(), 0);
  }
  if (sb.size() == 1) {
    sb.push_back(1);
    rhs.strides.push_back(0);
  }
  int m = sa[sa.size() - 2], k = sa.back(), n = sb.back();
  std::vector<int> batch_a(sa.begin(), sa.end() - 2);
  std::vector<int> batch_b(sb.begin(), sb.end() - 2);
  std::vector<int> batch = broadcast_shape(batch_a, batch_b);
  if (k == 0)
    return emit(Op::CONST, Dtype::FLOAT, 0.0f);

  // The dropped dimensions have extent 1, so the flat output index is the
  // same over the unsqueezed [batch..., M, N] shape.
  dest_shape = batch;
  dest_shape.push_back(m);
  dest_shape.push_back(n);
  coords.clear();

  auto batch_offset = [&](const std::vector<int> &dims,
                          const std::vector<int> &strides) {
    size_t lead = batch.size() - dims.size();
    IOpPtr offset;
    for (size_t j = 0; j < dims.size(); j++) {
      if (dims[j] != 1)
        offset = add_term(offset, scale(coordinate(lead + j), strides[j]));
    }
    return offset;
  };
  const size_t ra = sa.size(), rb = sb.size();
  IOpPtr base_a = batch_offset(batch_a, lhs.strides);
  if (m != 1)
    base_a = add_term(base_a, scale(coordinate(batch.size()), lhs.strides[ra - 2]));
  IOpPtr base_b = batch_offset(batch_b, rhs.strides);
  if (n != 1)
    base_b = add_term(base_b, scale(coordinate(batch.size() + 1), rhs.strides[rb - 1]));

  auto acc = define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f));
  auto r = open_loop(0, k);
  IOpPtr step_a = scale(r, lhs.strides[ra - 1]);
  IOpPtr index_a = base_a ? ibinary(Op::IADD, base_a, step_a) : step_a;
  IOpPtr step_b = scale(r, rhs.strides[rb - 2]);
  IOpPtr index_b = base_b ? ibinary(Op::IADD, base_b, step_b) : step_b;
  IOpPtr x = read(lhs.source, index_a);
  IOpPtr y = read(rhs.source, index_b);
  auto product = emit(Op::MUL, Dtype::FLOAT);
  product->src = {x, y};
  accumulate(Op::ADD, acc, product);
  close_loop(r);
  return read_acc(acc);
}

IOpPtr Linearizer::emit_gather(const IOpPtr &node) {
  const IOpPtr &table = node->src[0], &ids = node->src[1];
  const int axis = node->axis, rank = static_cast<int>(ids->shape.size());
  const int rows = table->shape[axis];
  const float nan = std::numeric_limits<float>::quiet_NaN();
  if (rows == 0)
    return emit(Op::CONST, Dtype::FLOAT, nan);
  auto id_strides = contiguous_strides(ids->shape);
  IOpPtr position;
  for (int j = 0; j < rank; j++)
    if (ids->shape[j] != 1)
      position = add_term(position, scale(coordinate(axis + j), id_strides[j]));
  IOpPtr id = read(ids, position ? position : iconst(0));
  auto row = emit(Op::INDEX, Dtype::INT, rows);
  row->src = {id};
  auto round_trip = emit(Op::ITOF, Dtype::FLOAT);
  round_trip->src = {row};
  auto valid = emit(Op::CMPEQ, Dtype::FLOAT);
  valid->src = {round_trip, id};
  auto strides = contiguous_strides(table->shape);
  IOpPtr index;
  for (int d = 0; d < static_cast<int>(table->shape.size()); d++) {
    if (d == axis)
      index = add_term(index, scale(row, strides[d]));
    else if (table->shape[d] != 1)
      index = add_term(index, scale(coordinate(gathered_dim(d, axis, rank)), strides[d]));
  }
  auto value = read(table, index);
  auto missing = emit(Op::CONST, Dtype::FLOAT, nan);
  auto result = emit(Op::WHERE, Dtype::FLOAT);
  result->src = {valid, value, missing};
  return result;
}

// One element of a SCATTER or SCATTER_ADD: it starts at the table element and,
// at every id position in ascending order, selects the update (the value, or
// acc + value) where the id names its row and acc itself elsewhere, so an
// element no id names keeps the table's bits.
IOpPtr Linearizer::emit_scatter(const IOpPtr &node) {
  const IOpPtr &ids = node->src[0], &values = node->src[1], &table = node->src[2];
  const int axis = node->axis, rank = static_cast<int>(ids->shape.size());
  const int count = checked_numel(ids->shape);
  if (count == 0)
    return read(table, index_of(table->shape));
  auto k = coordinate(axis);
  auto row = emit(Op::ITOF, Dtype::FLOAT);
  row->src = {k};
  auto strides = contiguous_strides(values->shape);
  IOpPtr base;
  for (int d = 0; d < static_cast<int>(node->shape.size()); d++)
    if (d != axis && node->shape[d] != 1)
      base = add_term(base, scale(coordinate(d), strides[gathered_dim(d, axis, rank)]));
  int inner = 1;
  for (int d = axis + rank; d < static_cast<int>(values->shape.size()); d++)
    inner *= values->shape[d];
  auto acc = define_acc(read(table, index_of(table->shape)));
  auto p = open_loop(0, count);
  auto id = read(ids, p);
  auto match = emit(Op::CMPEQ, Dtype::FLOAT);
  match->src = {id, row};
  IOpPtr step = scale(p, inner);
  auto value = read(values, base ? ibinary(Op::IADD, base, step) : step);
  auto current = read_acc(acc);
  IOpPtr update = value;
  if (node->op == Op::SCATTER_ADD) {
    update = emit(Op::ADD, Dtype::FLOAT);
    update->src = {current, value};
  }
  auto next = emit(Op::WHERE, Dtype::FLOAT);
  next->src = {match, update, current};
  auto write = emit(Op::WRITE_ACC, Dtype::FLOAT);
  write->src = {acc, next};
  close_loop(p);
  return read_acc(acc);
}

// Writes every element of node's result to global; nothing for empty results.
// stage_cuts are the strides of its flat index, ascending, where the loop
// nest splits; with none it is one LOOP over the flat index.
void Linearizer::emit_stage(const StagePlan &plan, const IOpPtr &global,
                            std::vector<int> stage_cuts) {
  const auto &node = plan.value;
  int numel = checked_numel(node->shape);
  if (numel == 0)
    return;
  simplify_indices = plan.compute != plan.value && plan.compute;
  simplify_indices = simplify_indices ||
                     plan.schedule.kind == ScheduleKind::CudaMatmul;
  expr_cache.clear();
  index_cache.clear();
  coords.clear();
  dest_shape = node->shape;
  cuts = {1};
  cuts.insert(cuts.end(), stage_cuts.begin(), stage_cuts.end());
  cuts.push_back(numel);
  nest.assign(cuts.size() - 1, nullptr);
  std::vector<IOpPtr> loops;
  size_t begin = 0;
  for (size_t k = nest.size(); k-- > 0;) {
    loops.push_back(nest[k] = open_loop(0, cuts[k + 1] / cuts[k]));
    if (loops.size() == 1)
      begin = iops.size() - 1;
  }
  IOpPtr position = loops[0];
  for (size_t k = 1; k < loops.size(); k++)
    position = add_term(scale(position, std::get<int>(loops[k]->src[0]->arg)), loops[k]);
  flat = Index{true, {{1, numel}}, position};

  row_reductions.clear();
  if (is_row_kind(plan.schedule.kind)) {
    // Every read in a row group stays in its own row, so each reduction has
    // one value for the whole element, including inside another reduction's
    // loop. Dependency order defines each before any use. The CUDA renderer
    // replaces this scalar form.
    std::unordered_set<const IOp *> materialized;
    for (const auto &entry : stage_global)
      materialized.insert(entry.first);
    const auto group = row_group(node, materialized);
    for (const auto &reduce : group->reductions) {
      enter(reduce->shape, broadcast_index(reduce->shape));
      IOpPtr result = emit_reduce(reduce);
      leave();
      row_reductions.emplace(reduce.get(), std::move(result));
    }
  }
  IOpPtr result;
  if (plan.compute) {
    switch (plan.compute->op) {
    case Op::MATMUL:
      result = emit_matmul(plan.compute);
      break;
    case Op::GATHER:
      result = emit_gather(plan.compute);
      break;
    case Op::SCATTER:
    case Op::SCATTER_ADD:
      result = emit_scatter(plan.compute);
      break;
    case Op::REDUCE:
      result = emit_reduce(plan.compute, plan.schedule.kind == ScheduleKind::CpuSplitSum
                                             ? cpu_split_sum_lanes : 1);
      break;
    default:
      throw std::logic_error(op_to_str(plan.compute->op) + " id " +
                             std::to_string(plan.compute->id) + " is not a compute node");
    }
    if (plan.compute != node) {
      // Vector promotion changes matmul's coordinates, not the epilogue's.
      dest_shape = node->shape;
      coords.clear();
      index_cache.clear();
      expr_cache[plan.compute.get()] = result;
      result = emit_expr(node);
    }
  } else {
    result = emit_expr(node);
  }
  auto store = emit(Op::STORE, Dtype::FLOAT);
  store->src = {global, position, result};
  for (const auto &loop : nest)
    close_loop(loop);
  StageDescriptor stage{loops, static_cast<size_t>(std::get<int>(global->arg)),
                        static_cast<size_t>(numel), begin, iops.size(), {}, {}};
  std::unordered_set<IOp *> dependencies;
  std::unordered_set<size_t> reads;
  // Every instruction is a root; external operands are program-scope leaves.
  for (size_t i = begin; i < iops.size(); i++) {
    for (const auto &s : iops[i]->src) {
      if (s->id < loops[0]->id && dependencies.insert(s.get()).second)
        stage.external_dependencies.push_back(s);
    }
    if (iops[i]->op == Op::LOAD)
      reads.insert(static_cast<size_t>(std::get<int>(iops[i]->src[0]->arg)));
  }
  std::sort(stage.external_dependencies.begin(), stage.external_dependencies.end(),
            [](const IOpPtr &a, const IOpPtr &b) { return a->id < b->id; });
  stage.read_buffers.assign(reads.begin(), reads.end());
  std::sort(stage.read_buffers.begin(), stage.read_buffers.end());
  stage_specs.push_back(std::move(stage));
  cuts.clear();
  nest.clear();
  flat = {};
}

void Linearizer::linearize(IOpPtr root) {
  linearize(plan_stages(root, genType::C));
}

void Linearizer::linearize(const KernelPlan &plan, bool loop_nests) {
  if (!loop_nests)
    return lower(plan, nullptr);
  // A flat probe finds the strides each stage divides its flat index by. Each
  // becomes a loop boundary where they nest. Split sums render as scalar
  // stages. CPU output blocks stay flat, as their renderers start the scalar
  // tail at a flat index, unless the output is shorter than one block and so
  // is all tail.
  Linearizer probe;
  probe.probing = true;
  probe.lower(plan, nullptr);
  std::vector<std::vector<int>> nest_cuts(plan.stages.size());
  for (size_t i = 0; i < plan.stages.size(); i++) {
    const auto &schedule = plan.stages[i].schedule;
    const int numel = checked_numel(plan.stages[i].value->shape);
    if (schedule.kind != ScheduleKind::Scalar && schedule.kind != ScheduleKind::CpuSplitSum &&
        !(schedule.kind == ScheduleKind::CpuOutputBlock && numel < schedule.output_block))
      continue;
    auto strides = probe.stage_strides[i];
    std::sort(strides.begin(), strides.end());
    int last = 1;
    for (int stride : strides)
      if (stride > last && stride < numel && stride % last == 0 && numel % stride == 0)
        nest_cuts[i].push_back(last = stride);
  }
  lower(plan, &nest_cuts);
}

void Linearizer::lower(const KernelPlan &plan,
                       const std::vector<std::vector<int>> *nest_cuts) {
  // CPU output blocks are legal for C and LLVM alike, so C stands for both.
  bool cuda = std::any_of(plan.stages.begin(), plan.stages.end(),
                          [](const StagePlan &stage) {
                            return stage.schedule.kind == ScheduleKind::CudaMatmul ||
                                   stage.schedule.kind == ScheduleKind::CudaReduction ||
                                   stage.schedule.kind == ScheduleKind::CudaTreeReduction ||
                                   is_row_kind(stage.schedule.kind);
                          });
  bool wgsl = std::any_of(plan.stages.begin(), plan.stages.end(), [](const StagePlan &stage) {
    return stage.schedule.kind == ScheduleKind::WgslTreeReduction;
  });
  validate_plan(plan, wgsl ? genType::WGSL : cuda ? genType::CUDA : genType::C);
  lowered_plan = {};
  lowered_iops.clear();
  lowered_sources.clear();
  iops.clear();
  buffers.clear();
  buffer_specs.clear();
  stage_specs.clear();
  cache.clear();
  stage_global.clear();
  expr_cache.clear();
  index_cache.clear();
  coords.clear();
  dest_shape.clear();
  flat = {};
  stage_strides.clear();
  int_scopes.assign(1, {});
  index_scopes.assign(1, {});
  outer_contexts.clear();
  simplify_indices = false;
  next_id = 0;

  buffer_specs = plan.buffer_specs;
  for (const auto &spec : buffer_specs)
    if (spec.role == BufferRole::Input)
      buffers.push_back(spec.source);

  for (size_t i = 0; i < buffer_specs.size(); i++) {
    auto g = emit(Op::DEFINE_GLOBAL, Dtype::FLOAT, static_cast<int>(i));
    auto &spec = buffer_specs[i];
    if (spec.role == BufferRole::Input)
      cache[spec.source.get()] = g;
    else
      stage_global[spec.source.get()] = g;
  }

  for (size_t i = 0; i < plan.stages.size(); i++) {
    stage_strides.emplace_back();
    emit_stage(plan.stages[i], stage_global.at(plan.stages[i].value.get()),
               nest_cuts ? (*nest_cuts)[i] : std::vector<int>{});
  }

  // IOp fields are public and mutable; pointer identity alone cannot detect staleness.
  std::vector<IOpPtr> stack{plan.root};
  std::unordered_set<const IOp *> seen;
  while (!stack.empty()) {
    auto node = std::move(stack.back());
    stack.pop_back();
    if (!seen.insert(node.get()).second)
      continue;
    lowered_sources.push_back({node, node->id, intern_key(node)});
    for (const auto &s : node->src)
      stack.push_back(s);
  }
  for (const auto &node : iops)
    lowered_sources.push_back({node, node->id, intern_key(node)});
  lowered_iops = iops;
  lowered_plan = plan;
}

StoreSteps store_steps(const Linearizer &lin, const StageDescriptor &stage) {
  if (stage.loops.size() != 1 || stage.instruction_end - stage.instruction_begin < 3)
    throw std::logic_error("store steps need a stage with one LOOP");
  StoreSteps result{stage.loops.front(), nullptr, {}};
  std::unordered_map<const IOp *, int> depth;
  int level = -1;
  for (size_t pos = stage.instruction_begin; pos < stage.instruction_end; pos++) {
    const IOp *u = lin.iops[pos].get();
    level -= u->op == Op::ENDLOOP;
    depth[u] = level;
    level += u->op == Op::LOOP;
  }
  const IOpPtr &store = lin.iops[stage.instruction_end - 2];
  if (store->op != Op::STORE || depth.at(store.get()) != 0)
    throw std::logic_error("store steps need the stage STORE last in its LOOP");
  std::unordered_set<const IOp *> seen;
  std::vector<IOpPtr> pending{store};
  while (!pending.empty()) {
    IOpPtr u = std::move(pending.back());
    pending.pop_back();
    if (u == result.loop || !depth.count(u.get()) || !seen.insert(u.get()).second)
      continue;
    if (depth.at(u.get()) != 0 || u->op == Op::LOOP || u->op == Op::ENDLOOP ||
        u->op == Op::DEFINE_ACC || u->op == Op::WRITE_ACC)
      throw std::logic_error("stage STORE reads its accumulation loop");
    if (u->op == Op::READ_ACC) {
      if (result.acc)
        throw std::logic_error("stage STORE reads more than one accumulator");
      result.acc = u;
      continue;
    }
    result.steps.push_back(u);
    for (const auto &s : u->src)
      pending.push_back(s);
  }
  if (!result.acc)
    throw std::logic_error("stage STORE reads no accumulator");
  std::sort(result.steps.begin(), result.steps.end(),
            [](const IOpPtr &a, const IOpPtr &b) { return a->id < b->id; });
  return result;
}

std::vector<const StagePlan *> lowered_stages(const KernelPlan &plan,
                                              const Linearizer &lin) {
  const auto &original = lin.lowered_plan;
  if (!original.root || plan.root != original.root ||
      plan.buffer_specs.size() != original.buffer_specs.size() ||
      lin.buffer_specs.size() != original.buffer_specs.size() ||
      plan.stages.size() != original.stages.size() || lin.iops != lin.lowered_iops)
    throw std::logic_error("scalar lowering has a different source plan or IR");
  size_t inputs = 0;
  for (size_t i = 0; i < original.buffer_specs.size(); i++) {
    const auto &expected = original.buffer_specs[i];
    for (const auto *actual : {&plan.buffer_specs[i], &lin.buffer_specs[i]})
      if (actual->role != expected.role || actual->shape != expected.shape ||
          actual->source != expected.source)
        throw std::logic_error("scalar lowering disagrees with plan buffer contract");
    if (expected.role == BufferRole::Input) {
      if (inputs >= lin.buffers.size() || lin.buffers[inputs] != expected.source)
        throw std::logic_error("scalar lowering has different input sources");
      inputs++;
    }
  }
  if (inputs != lin.buffers.size())
    throw std::logic_error("scalar lowering has different input coverage");
  for (const auto &[node, id, key] : lin.lowered_sources)
    if (node->id != id || intern_key(node) != key)
      throw std::logic_error("scalar lowering source or instruction was mutated");
  std::vector<const StagePlan *> result;
  for (size_t i = 0; i < plan.stages.size(); i++) {
    const auto &stage = plan.stages[i];
    const auto &expected = original.stages[i];
    const auto &s = stage.schedule, &e = expected.schedule;
    if (stage.value != expected.value || stage.compute != expected.compute ||
        stage.destination_buffer != expected.destination_buffer ||
        stage.read_buffers != expected.read_buffers || s.kind != e.kind ||
        s.tile_m != e.tile_m || s.tile_n != e.tile_n || s.tile_k != e.tile_k ||
        s.output_block != e.output_block || s.reduction_chunk != e.reduction_chunk ||
        s.reduction_blocks != e.reduction_blocks)
      throw std::logic_error("scalar lowering has a different stage source or schedule");
    auto count = static_cast<size_t>(checked_numel(stage.value->shape));
    if (!count)
      continue;
    if (result.size() == lin.stage_specs.size())
      throw std::logic_error("scalar lowering lost a stage");
    const auto &scalar = lin.stage_specs[result.size()];
    if (scalar.destination_buffer != stage.destination_buffer ||
        scalar.output_numel != count || scalar.read_buffers != stage.read_buffers)
      throw std::logic_error("scalar lowering disagrees with stage plan");
    result.push_back(&stage);
  }
  if (result.size() != lin.stage_specs.size())
    throw std::logic_error("scalar lowering has an unplanned stage");
  return result;
}

std::string Linearizer::pretty_print() const {
  std::ostringstream oss;
  int indent = 0;

  for (auto &u : iops) {
    if (u->op == Op::ENDLOOP) {
      indent = std::max(0, indent - 1);
    }

    std::string pad(indent * 2, ' ');
    oss << pad << "%" << u->id << " = " << op_to_str(u->op);

    if (std::holds_alternative<int>(u->arg)) {
      int v = std::get<int>(u->arg);
      if (v != 0 || u->op == Op::CONST || u->op == Op::DEFINE_GLOBAL ||
          u->op == Op::LOOP) {
        oss << " " << v;
      }
    } else if (std::holds_alternative<float>(u->arg)) {
      oss << " " << std::get<float>(u->arg);
    }

    if (!u->src.empty()) {
      oss << " (";
      for (size_t i = 0; i < u->src.size(); i++) {
        if (i > 0)
          oss << ", ";
        oss << "%" << u->src[i]->id;
      }
      oss << ")";
    }

    oss << "\n";

    if (u->op == Op::LOOP) {
      indent++;
    }
  }

  return oss.str();
}
