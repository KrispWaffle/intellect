#include "compiler/linearize.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>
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

void Linearizer::canonicalize(Index &index) {
  std::sort(index.terms.begin(), index.terms.end(), [](const Term &a, const Term &b) {
    return std::tie(a.var, a.stride, a.extent) < std::tie(b.var, b.stride, b.extent);
  });
  std::vector<Term> merged;
  for (const Term &t : index.terms) {
    if (t.coef == 0 || t.extent == 1)
      continue;
    Term *b = !merged.empty() && merged.back().var == t.var ? &merged.back() : nullptr;
    if (b && b->stride == t.stride && b->extent == t.extent)
      b->coef += t.coef;
    // (V / s) % e + e * ((V / (s * e)) % e2) == (V / s) % (e * e2)
    else if (b && t.stride == b->stride * b->extent && t.coef == b->coef * b->extent)
      b->extent *= t.extent;
    else
      merged.push_back(t);
  }
  index.terms = std::move(merged);
}

Linearizer::Index Linearizer::add(Index a, const Index &b) {
  a.terms.insert(a.terms.end(), b.terms.begin(), b.terms.end());
  a.offset += b.offset;
  canonicalize(a);
  return a;
}

Linearizer::Index Linearizer::times(Index index, long long factor) {
  if (factor == 0)
    return {};
  for (Term &t : index.terms)
    t.coef *= factor;
  index.offset *= factor;
  return index;
}

Linearizer::Index Linearizer::digit(int var, int stride, int extent) {
  Index index;
  if (extent != 1)
    index.terms.push_back({1, var, stride, extent});
  return index;
}

// Digits of one var are taken as independent, so this can exceed the true
// maximum, never fall below it.
long long Linearizer::max_value(const Index &index) {
  long long max = index.offset;
  for (const Term &t : index.terms)
    max += t.coef * (t.extent - 1);
  return max;
}

// index == q * divisor + rest, but rest can still reach divisor. A digit that
// crosses a multiple of divisor is cut there, so its rest part stays below it.
std::pair<Linearizer::Index, Linearizer::Index> Linearizer::split(const Index &index,
                                                                   long long divisor) {
  Index q, rest;
  q.offset = index.offset / divisor;
  rest.offset = index.offset % divisor;
  for (const Term &t : index.terms) {
    const long long cut = divisor % t.coef == 0 ? divisor / t.coef : 0;
    if (cut && cut < t.extent && t.extent % cut == 0) {
      const int low = static_cast<int>(cut);
      rest.terms.push_back({t.coef, t.var, t.stride, low});
      q.terms.push_back({1, t.var, t.stride * low, t.extent / low});
    } else {
      q.terms.push_back({t.coef / divisor, t.var, t.stride, t.extent});
      rest.terms.push_back({t.coef % divisor, t.var, t.stride, t.extent});
    }
  }
  canonicalize(q);
  canonicalize(rest);
  return {std::move(q), std::move(rest)};
}

Linearizer::Index Linearizer::div(const Index &index, long long divisor) {
  if (divisor == 1)
    return index;
  auto [q, rest] = split(index, divisor);
  const long long top = max_value(rest);
  if (top < divisor)
    return q;
  // rest reaches divisor, so lower(rest) throws before a divisor past INT_MAX
  // reaches generated code.
  IOpPtr quotient = ibinary(Op::IDIV, lower(rest), iconst(static_cast<int>(divisor)));
  return add(q, opaque(quotient, static_cast<int>(top / divisor + 1)));
}

Linearizer::Index Linearizer::mod(const Index &index, int divisor) {
  if (max_value(index) < divisor)
    return index;
  auto [q, rest] = split(index, divisor);
  if (max_value(rest) < divisor)
    return rest;
  return opaque(ibinary(Op::IREM, lower(rest), iconst(divisor)), divisor);
}

Linearizer::Index Linearizer::crop(const Index &at, const LoopNest &nest,
                                    std::vector<IOpPtr> &inside) {
  Index real;
  // The padded and the output stride of the next digit.
  long long below = 1, stride = 1;
  for (const PaddedDigit &pad : nest.pads) {
    const int between = static_cast<int>(pad.stride / below);
    real = add(real, times(mod(div(at, below), between), stride));
    stride *= between;
    const IOpPtr digit = lower(mod(div(at, pad.stride), pad.extent));
    auto &select = stage_selects[{digit->id, pad.real}];
    if (!select.first) {
      const IOpPtr zero = iconst(0);
      select.first = emit(Op::INDEX, Dtype::INT, pad.real);
      select.first->src = {digit, zero};
      select.second = opaque(select.first, pad.real);
    }
    inside.push_back(select.first);
    real = add(real, times(select.second, stride));
    stride *= pad.real;
    below = static_cast<long long>(pad.stride) * pad.extent;
  }
  return add(real, times(div(at, below), stride));
}

Linearizer::Index Linearizer::opaque(IOpPtr value, int bound) {
  vars.push_back({{1, bound}, {std::move(value)}, -1});
  return digit(static_cast<int>(vars.size()) - 1, 1, bound);
}

// Every nest loop starts at first, so only a loop from 0 can split at the cuts.
int Linearizer::open_nest(int extent, int first) {
  Var var{{1, extent}, {}, next_ordinal++};
  if (probing)
    probes.back().push_back({extent, {}});
  if (first == 0 && stage_cuts && static_cast<size_t>(var.ordinal) < stage_cuts->size())
    var.cuts = (*stage_cuts)[static_cast<size_t>(var.ordinal)];
  if (var.cuts.back() != extent)
    throw std::logic_error("loop nest cuts were probed for another extent");
  var.nest.resize(var.cuts.size() - 1);
  for (size_t k = var.nest.size(); k-- > 0;)
    var.nest[k] = open_loop(first, var.cuts[k + 1] / var.cuts[k]);
  vars.push_back(std::move(var));
  return static_cast<int>(vars.size()) - 1;
}

void Linearizer::close_nest(int var) {
  for (const auto &loop : vars[static_cast<size_t>(var)].nest)
    close_loop(loop);
}

IOpPtr Linearizer::lower_digit(const Term &t) {
  const Var &var = vars[static_cast<size_t>(t.var)];
  const auto &cuts = var.cuts;
  const int top = t.stride * t.extent;
  size_t lo = 0, hi = cuts.size() - 1;
  for (size_t k = 0; k < cuts.size() && cuts[k] <= t.stride; k++)
    if (t.stride % cuts[k] == 0)
      lo = k;
  for (size_t k = lo + 1; k < cuts.size(); k++)
    if (cuts[k] % top == 0) {
      hi = k;
      break;
    }
  if (probing && var.ordinal >= 0) {
    auto &strides = probes.back()[static_cast<size_t>(var.ordinal)].strides;
    if (t.stride != 1)
      strides.push_back(t.stride);
    if (top != cuts[hi])
      strides.push_back(top);
  }
  IOpPtr x;
  for (size_t k = hi; k-- > lo;)
    x = x ? add_term(scale(x, cuts[k + 1] / cuts[k]), var.nest[k]) : var.nest[k];
  if (t.stride != cuts[lo])
    x = ibinary(Op::IDIV, x, iconst(t.stride / cuts[lo]));
  // The entries below cuts[hi] compose a value below it, so a digit that
  // reaches a cut needs no reduction.
  if (top != cuts[hi])
    x = ibinary(Op::IREM, x, iconst(t.extent));
  return x;
}

// Terms and offset are nonnegative, so every coef and partial sum is at most
// max_value.
IOpPtr Linearizer::lower(const Index &index) {
  if (max_value(index) > std::numeric_limits<int>::max())
    throw std::logic_error("index reaches " + std::to_string(max_value(index)) +
                           ", beyond the int index range");
  IOpPtr sum;
  for (const Term &t : index.terms)
    sum = add_term(sum, scale(lower_digit(t), static_cast<int>(t.coef)));
  if (index.offset || !sum)
    sum = add_term(sum, iconst(static_cast<int>(index.offset)));
  return sum;
}

// The flat index into shape at the given coordinates.
Linearizer::Index Linearizer::compose(const std::vector<Index> &coordinates,
                                      const std::vector<int> &shape) {
  const auto strides = contiguous_strides(shape);
  Index index;
  for (size_t d = 0; d < shape.size(); d++)
    index = add(index, times(coordinates[d], strides[d]));
  return index;
}

// Coordinate along dim of dest_shape at the current flat index.
const Linearizer::Index &Linearizer::coordinate_index(size_t dim) {
  if (coords.size() != dest_shape.size())
    coords.assign(dest_shape.size(), std::nullopt);
  auto &c = coords[dim];
  if (c)
    return *c;
  if (dest_shape[dim] == 1)
    return c.emplace();
  long long inner = 1;
  for (size_t d = dim + 1; d < dest_shape.size(); d++)
    inner *= dest_shape[d];
  return c.emplace(mod(div(flat, inner), dest_shape[dim]));
}

// Flat index into a buffer of the given shape that broadcasts (right-aligned)
// to dest_shape, at the current flat index.
const Linearizer::Index &Linearizer::broadcast_index(const std::vector<int> &shape) {
  if (shape == dest_shape)
    return flat;
  if (auto it = index_cache.find(shape); it != index_cache.end())
    return it->second;
  if (shape.size() > dest_shape.size())
    throw std::logic_error("shape " + shape_to_str(shape) +
                           " does not broadcast to " +
                           shape_to_str(dest_shape));
  const size_t lead = dest_shape.size() - shape.size();
  std::vector<Index> coordinates(shape.size());
  for (size_t j = 0; j < shape.size(); j++)
    if (shape[j] != 1)
      coordinates[j] = coordinate_index(lead + j);
  return index_cache[shape] = compose(coordinates, shape);
}

IOpPtr Linearizer::index_of(const std::vector<int> &shape) {
  return lower(broadcast_index(shape));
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
      index = {};
      for (size_t d = 0; d < node->shape.size(); d++) {
        index.offset += static_cast<long long>(node->starts[d]) * strides[d];
        index = add(index, times(coordinate_index(d),
                                 static_cast<long long>(node->steps[d]) * strides[d]));
      }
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
// fill. Index arithmetic has no signed values, so INDEX clamps c - start
// without forming it, and the element is real when the clamped index plus
// start is c again.
std::pair<Linearizer::Index, IOpPtr> Linearizer::pad_source(const IOp &node) {
  const auto &shape = node.src[0]->shape;
  const auto strides = contiguous_strides(shape);
  Index index;
  IOpPtr valid;
  for (size_t d = 0; d < shape.size(); d++) {
    Index c = coordinate_index(d);
    if (node.shape[d] != shape[d]) {
      IOpPtr padded = lower(c), start = iconst(node.starts[d]);
      auto clamped = emit(Op::INDEX, Dtype::INT, shape[d]);
      clamped->src = {padded, start};
      IOpPtr back = ibinary(Op::IADD, clamped, start);
      auto inside = emit(Op::CMPEQ, Dtype::FLOAT);
      inside->src = {back, padded};
      // NVRTC folds a select of the compares back into integer tests, but not
      // a float product.
      if (valid) {
        auto zero = emit(Op::CONST, Dtype::FLOAT, 0.0f);
        auto both = emit(Op::WHERE, Dtype::FLOAT);
        both->src = {valid, inside, zero};
        inside = both;
      }
      valid = inside;
      c = opaque(clamped, shape[d]);
    }
    index = add(index, times(c, strides[d]));
  }
  return {index, valid};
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
      result = read(source, lower(flat));
      leave();
    } else if (node->op == Op::PAD) {
      const IOpPtr &source = node->src[0];
      if (element_count(source->shape) == 0) {
        result = emit(Op::CONST, Dtype::FLOAT, node->arg);
      } else {
        enter(node->shape, broadcast_index(node->shape));
        auto [index, valid] = pad_source(*node);
        leave();
        if (!stored(source)) {
          enter(source->shape, index);
          frames.push_back({node.get(), 0, source, valid});
          return;
        }
        result = pad_value(*node, valid, read(source, lower(index)));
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
IOpPtr Linearizer::emit_expr_at(const IOpPtr &node, const Index &index) {
  if (stored(node))
    return read(node, lower(index));
  enter(node->shape, index);
  IOpPtr result = emit_expr(node);
  leave();
  return result;
}

// The index into a REDUCE's operand of step 0 of the current output.
Linearizer::Index Linearizer::reduce_base(const IOp &node) {
  const auto &shape = node.src[0]->shape;
  const auto strides = contiguous_strides(shape);
  std::vector<bool> reduced(shape.size(), false);
  for (int a : node.reduction.axes)
    reduced[a] = true;
  Index base;
  size_t out_dim = 0;
  for (size_t j = 0; j < shape.size(); j++) {
    if (reduced[j] && !node.reduction.keepdims)
      continue;
    if (!reduced[j])
      base = add(base, times(coordinate_index(out_dim), strides[j]));
    out_dim++;
  }
  return base;
}

// Output elements of a REDUCE, one per base from reduce_base, inside the outer
// loop over its result. One step loop serves them all, each in its own
// accumulator, and each output combines its inputs in row-major order of the
// reduced coordinates. With partials > 1 (one base only), a sum or mean adds
// term r into partial sum r % partials, each from +0 in ascending r, then
// adds partial j + half into partial j for half = partials / 2, partials / 4,
// ..., 1. With 8 partials the result is
// ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7)).
std::vector<IOpPtr> Linearizer::emit_reduce(const IOpPtr &node, const std::vector<Index> &bases,
                                            int partials) {
  const IOpPtr &x = node->src[0];
  const auto &shape = x->shape;
  const auto &axes = node->reduction.axes;
  ReduceKind kind = node->reduction.kind;
  int count = reduction_size(shape, axes);
  auto strides = contiguous_strides(shape);

  if (count == 0) {
    if (kind == ReduceKind::Sum)
      return {bases.size(), emit(Op::CONST, Dtype::FLOAT, 0.0f)};
    if (kind == ReduceKind::Mean)
      return {bases.size(),
              emit(Op::CONST, Dtype::FLOAT, std::numeric_limits<float>::quiet_NaN())};
    throw std::logic_error(op_to_str(node->op) + " id " +
                           std::to_string(node->id) +
                           " has an empty domain and no identity");
  }

  // Emitted before the step loop opens, so every step reuses this prefix of its
  // index from the enclosing scope. A base past INT_MAX indexes an operand
  // nobody stores, and its steps lower only the indices of what they read.
  for (const Index &base : bases)
    if (max_value(base) <= std::numeric_limits<int>::max())
      lower(base);
  auto at = [&](const Index &step) {
    Index index;
    int inner = 1;
    for (size_t q = axes.size(); q-- > 0;) {
      index = add(index, times(mod(div(step, inner), shape[axes[q]]), strides[axes[q]]));
      inner *= shape[axes[q]];
    }
    return index;
  };

  std::vector<IOpPtr> values;
  if ((kind == ReduceKind::Sum || kind == ReduceKind::Mean) && partials > 1) {
    const Index &base = bases.front();
    std::vector<IOpPtr> partial;
    for (int j = 0; j < partials; j++)
      partial.push_back(define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f)));
    const int groups = count / partials;
    if (groups > 0) {
      const int g = open_nest(groups);
      const Index first = times(digit(g, 1, groups), partials);
      for (int j = 0; j < partials; j++)
        accumulate(Op::ADD, partial[j], emit_expr_at(x, add(base, at(add(first, Index{{}, j})))));
      close_nest(g);
    }
    for (int j = 0; j < count % partials; j++)
      accumulate(Op::ADD, partial[j],
                 emit_expr_at(x, add(base, at(Index{{}, groups * partials + j}))));
    for (auto &acc : partial)
      acc = read_acc(acc);
    for (size_t half = partial.size() / 2; half > 0; half /= 2)
      for (size_t j = 0; j < half; j++) {
        auto sum = emit(Op::ADD, Dtype::FLOAT);
        sum->src = {partial[j], partial[j + half]};
        partial[j] = sum;
      }
    values.push_back(partial[0]);
  } else if (kind == ReduceKind::Sum || kind == ReduceKind::Mean) {
    std::vector<IOpPtr> accs;
    for (size_t l = 0; l < bases.size(); l++)
      accs.push_back(define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f)));
    const int r = open_nest(count);
    const Index step = at(digit(r, 1, count));
    for (size_t l = 0; l < bases.size(); l++)
      accumulate(Op::ADD, accs[l], emit_expr_at(x, add(bases[l], step)));
    close_nest(r);
    for (const auto &acc : accs)
      values.push_back(read_acc(acc));
  } else {
    // Seeded with the first element, so NaN and ties follow MINIMUM/MAXIMUM.
    std::vector<IOpPtr> accs;
    for (const Index &base : bases)
      accs.push_back(define_acc(emit_expr_at(x, base)));
    if (count > 1) {
      const int r = open_nest(count, 1);
      const Index step = at(digit(r, 1, count));
      for (size_t l = 0; l < bases.size(); l++)
        accumulate(kind == ReduceKind::Min ? Op::MINIMUM : Op::MAXIMUM, accs[l],
                   emit_expr_at(x, add(bases[l], step)));
      close_nest(r);
    }
    for (const auto &acc : accs)
      values.push_back(read_acc(acc));
  }
  if (kind == ReduceKind::Mean)
    for (auto &value : values) {
      auto divisor = emit(Op::CONST, Dtype::FLOAT, static_cast<float>(count));
      auto mean = emit(Op::DIV, Dtype::FLOAT);
      mean->src = {value, divisor};
      value = mean;
    }
  return values;
}

// Output elements of a MATMUL, one per lane context, inside the outer loop
// over its result. One K loop serves them all: each starts from +0 and adds
// a*b for k ascending, with separate multiply and add. With share steps to a
// chunk, K runs in shared chunks (see emit_shared).
std::vector<IOpPtr> Linearizer::emit_matmul(const IOpPtr &node, std::vector<IndexContext> &lanes,
                                            int share, const std::vector<PaddedDigit> &pads) {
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
    return {lanes.size(), emit(Op::CONST, Dtype::FLOAT, 0.0f)};
  // The rows and columns the lanes' positions run: M and N, or what a padded
  // nest rounds them up to.
  int rows = m, columns = n;
  for (const PaddedDigit &pad : pads) {
    if (pad.stride == 1 && pad.real == n && columns == n)
      columns = pad.extent;
    else if (pad.stride == columns && pad.real == m && rows == m)
      rows = pad.extent;
    else
      throw std::invalid_argument("a shared matmul pads only its rows and its columns");
  }

  auto batch_offset = [&](const std::vector<int> &dims,
                          const std::vector<std::int64_t> &strides) {
    size_t lead = batch.size() - dims.size();
    Index offset;
    for (size_t j = 0; j < dims.size(); j++) {
      if (dims[j] != 1)
        offset = add(offset, times(coordinate_index(lead + j), strides[j]));
    }
    return offset;
  };
  const size_t ra = sa.size(), rb = sb.size();
  // Each lane's operand indices at step 0: the batch's offset, the same for
  // every lane of a block, plus the lane's row or column times its stride.
  SharedOperand a{lhs.source, lhs.strides[ra - 1], {}, {}, {}, lhs.strides[ra - 2], m, rows};
  SharedOperand b{rhs.source, rhs.strides[rb - 2], {}, {}, {}, rhs.strides[rb - 1], n, columns};
  for (auto &lane : lanes) {
    swap_context(lane);
    // The dropped dimensions have extent 1, so the flat output index is the
    // same over the unsqueezed [batch..., M, N] shape.
    dest_shape = batch;
    dest_shape.push_back(rows);
    dest_shape.push_back(columns);
    coords.clear();
    auto base = [&](SharedOperand &operand, const std::vector<int> &dims,
                    const std::vector<std::int64_t> &strides, size_t dim) {
      operand.rest = batch_offset(dims, strides);
      operand.digit.push_back(operand.padded != 1 ? coordinate_index(dim) : Index{});
      operand.at.push_back(add(operand.rest, times(operand.digit.back(), operand.unit)));
      // A padded tile's positions index no operand until a copy selects
      // them (see emit_shared's fill).
      if (pads.empty())
        lower(operand.at.back());
    };
    base(a, batch_a, lhs.strides, batch.size());
    base(b, batch_b, rhs.strides, batch.size() + 1);
    swap_context(lane);
  }

  std::vector<IOpPtr> accs;
  for (size_t l = 0; l < lanes.size(); l++)
    accs.push_back(define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f)));
  auto add_product = [&](size_t l, const IOpPtr &x, const IOpPtr &y) {
    auto product = emit(Op::MUL, Dtype::FLOAT);
    product->src = {x, y};
    accumulate(Op::ADD, accs[l], product);
  };
  if (!share) {
    const int r = open_nest(k);
    const Index step = digit(r, 1, k);
    for (size_t l = 0; l < lanes.size(); l++) {
      IOpPtr x = read(lhs.source, lower(add(a.at[l], times(step, a.step))));
      IOpPtr y = read(rhs.source, lower(add(b.at[l], times(step, b.step))));
      add_product(l, x, y);
    }
    close_nest(r);
  } else {
    emit_shared({a, b}, k, share, [&](size_t l, const std::vector<IOpPtr> &terms) {
      add_product(l, terms[0], terms[1]);
    });
  }
  for (auto &acc : accs)
    acc = read_acc(acc);
  return accs;
}

void Linearizer::emit_shared(const std::vector<SharedOperand> &operands, int steps, int share,
                             const std::function<void(size_t, const std::vector<IOpPtr> &)> &body) {
  // One coordinate of a tile: a Local digit of the block (var), the lanes
  // (lane_var) or the chunk's step (step_var). The operand moves by coef
  // elements per unit of it.
  constexpr int lane_var = -1, step_var = -2;
  struct Coordinate {
    long long coef;
    int extent, var, stride;
  };
  struct Tile {
    IOpPtr shared;
    Index invariant;               // what neither the block nor the chunk changes
    std::vector<Coordinate> layout; // in the operand's order, outermost first
    std::vector<int> lane;          // each lane's value of the lane coordinate
    // The coordinate the shared array keeps innermost instead of the
    // layout's last, turned by that last one's value; -1 to keep the
    // layout's order. The threads of a warp differ in the lowest Local digit,
    // so when its coordinate would lie an even number of floats apart, as
    // the columns of a transposed operand do, their reads would share banks
    // of shared memory and conflict. Innermost, they read neighbors; and
    // turned by the step, the copies, which neighbors make along the step,
    // land on different banks too. A 1024x1024x1024 matmul of a transposed
    // right operand took 0.358 ms in the operand's order and 0.235 ms so,
    // against 0.279 ms for a handwritten kernel of the tile
    // (benchmarks/2026-11-12-cuda-shared-tiles/ablation-transposed.csv).
    int inner = -1;
    // Set when the operand is read along a padded axis: an element's digit
    // along it is `digit` plus weight[k] times its value of layout[k], its
    // index in the operand `rest` plus `unit` times that digit, the step and
    // the coordinates of weight 0, and the digit is a position of the operand
    // below `real`.
    struct Crop {
      Index rest, digit;
      std::vector<long long> weight;
      long long unit;
      int real;
    };
    std::optional<Crop> crop;
  };
  // The shared array's index of the element with these coordinate values,
  // one per layout entry.
  auto slot = [&](const Tile &tile, const std::vector<Index> &values) {
    Index at;
    long long stride = 1;
    if (tile.inner >= 0) {
      const Coordinate &c = tile.layout[static_cast<size_t>(tile.inner)];
      at = mod(add(values[static_cast<size_t>(tile.inner)], values.back()), c.extent);
      stride = c.extent;
    }
    for (size_t k = tile.layout.size(); k-- > 0;) {
      if (static_cast<int>(k) == tile.inner)
        continue;
      at = add(at, times(values[k], stride));
      stride *= tile.layout[k].extent;
    }
    return at;
  };
  auto tile_of = [&](const SharedOperand &operand) {
    const std::vector<Index> &bases = operand.at;
    Tile tile;
    std::vector<long long> offsets;
    for (const Index &base : bases) {
      offsets.push_back(base.offset);
      const auto &a = base.terms, &b = bases[0].terms;
      if (a.size() != b.size() ||
          !std::equal(a.begin(), a.end(), b.begin(), [](const Term &x, const Term &y) {
            return x.coef == y.coef && x.var == y.var && x.stride == y.stride && x.extent == y.extent;
          }))
        throw std::invalid_argument("shared lanes must read one operand tile");
    }
    std::vector<long long> distinct = offsets;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    const long long spacing = distinct.size() > 1 ? distinct[1] - distinct[0] : 0;
    for (size_t u = 0; u < distinct.size(); u++)
      if (distinct[u] != distinct[0] + static_cast<long long>(u) * spacing)
        throw std::invalid_argument("shared lanes must step an operand evenly");
    for (long long offset : offsets)
      tile.lane.push_back(spacing ? static_cast<int>((offset - distinct[0]) / spacing) : 0);
    tile.invariant.offset = distinct[0];
    for (const Term &term : bases[0].terms) {
      // A digit the index algebra could not fold, as when a block's rows
      // cross from one matrix of a batch into the next, may change inside
      // the block without being one of its coordinates.
      if (vars[static_cast<size_t>(term.var)].ordinal < 0)
        throw std::invalid_argument(
            "a shared chunk's blocks must divide the operand axes they run along");
      if (block_vars.count(term.var))
        tile.layout.push_back({term.coef, term.extent, term.var, term.stride});
      else
        tile.invariant.terms.push_back(term);
    }
    if (distinct.size() > 1)
      tile.layout.push_back({spacing, static_cast<int>(distinct.size()), lane_var, 0});
    tile.layout.push_back({operand.step, share, step_var, 0});
    std::stable_sort(tile.layout.begin(), tile.layout.end(),
                     [](const Coordinate &x, const Coordinate &y) { return x.coef > y.coef; });
    long long size = 1, apart = 1;
    for (size_t k = tile.layout.size(); k-- > 0;) {
      const Coordinate &c = tile.layout[k];
      if (c.var == block_low_var && c.stride == 1 && k + 1 < tile.layout.size() && apart % 2 == 0)
        tile.inner = static_cast<int>(k);
      apart *= c.extent;
      size *= c.extent;
    }
    if (size > std::numeric_limits<int>::max())
      throw std::invalid_argument("shared tile exceeds the int index range");
    tile.shared = emit(Op::DEFINE_SHARED, Dtype::FLOAT, static_cast<int>(size));
    stage_shared += static_cast<size_t>(size);
    if (operand.padded == operand.real)
      return tile;
    Tile::Crop crop{{{}, operand.rest.offset}, {}, {}, operand.unit, operand.real};
    for (const Term &term : operand.rest.terms)
      if (!block_vars.count(term.var))
        crop.rest.terms.push_back(term);
    crop.digit.offset = operand.digit[0].offset;
    for (const Index &digit : operand.digit)
      crop.digit.offset = std::min(crop.digit.offset, digit.offset);
    for (const Term &term : operand.digit[0].terms)
      if (!block_vars.count(term.var))
        crop.digit.terms.push_back(term);
    for (const Coordinate &c : tile.layout) {
      long long weight = c.var == lane_var ? spacing / operand.unit : 0;
      for (const Term &term : operand.digit[0].terms)
        if (term.var == c.var && term.stride == c.stride && term.extent == c.extent)
          weight = term.coef;
      crop.weight.push_back(weight);
    }
    tile.crop = std::move(crop);
    return tile;
  };
  // An operand that is a constant has nothing to copy.
  auto stored = [&](const IOpPtr &source) {
    return (source->op == Op::ARRAY ? cache : stage_global).count(source.get()) != 0;
  };
  std::vector<std::optional<Tile>> tiles;
  for (const SharedOperand &operand : operands)
    tiles.push_back(stored(operand.source) ? std::optional<Tile>(tile_of(operand)) : std::nullopt);
  // Copies the tile of the `steps` steps from first_step on. The block's T
  // threads deal its elements among themselves, thread t taking elements t,
  // t + T, ...: when T divides their count, as the thread's own few copies,
  // else as a dealt loop. A 64x64 register tile at 1024^3 took 0.228 ms with
  // its own copies against 0.252 ms dealt in a loop
  // (benchmarks/2026-11-12-cuda-shared-tiles/ablation.csv).
  // A last chunk of fewer steps keeps the whole tile's deal where T divides
  // that, and a copy past its steps loads the chunk's first step instead:
  // nothing reads that element, and every thread loads next to its
  // neighbors as in a whole chunk. With the step's coordinate cut to `steps`
  // the few elements left fall to the first threads, one warp loading a
  // column of the left operand, 16 rows apart: a 64x65x80 matmul's 16x16
  // tile then took 0.00197 ms against 0.00137 for a handwritten kernel of
  // the tile, and 0.00136 with the whole tile's deal
  // (benchmarks/2026-11-13-cuda-ragged-tiles/short-chunks-before.csv and
  // ragged-pass1.csv).
  auto fill = [&](const Tile &tile, const IOpPtr &source, const Index &first_step,
                  long long step_coef, int steps) {
    long long count = 1, whole = 1;
    for (const Coordinate &c : tile.layout) {
      count *= c.var == step_var ? steps : c.extent;
      whole *= c.extent;
    }
    const bool uncut =
        count != whole && whole % block_threads == 0 && whole / block_threads <= max_thread_copies;
    if (uncut)
      count = whole;
    // Copies element `element`, an index below count.
    auto copy = [&](const Index &element) {
      Index from = add(tile.crop ? tile.crop->rest : tile.invariant, times(first_step, step_coef));
      Index digit = tile.crop ? tile.crop->digit : Index{};
      std::vector<Index> values(tile.layout.size());
      long long compact = 1;
      for (size_t k = tile.layout.size(); k-- > 0;) {
        const Coordinate &c = tile.layout[k];
        const int extent = c.var == step_var && !uncut ? steps : c.extent;
        values[k] = mod(div(element, compact), extent);
        if (tile.crop && tile.crop->weight[k]) {
          digit = add(digit, times(values[k], tile.crop->weight[k]));
        } else if (c.var == step_var && uncut) {
          const IOpPtr step = lower(values[k]), zero = iconst(0);
          auto select = emit(Op::INDEX, Dtype::INT, steps);
          select->src = {step, zero};
          from = add(from, times(opaque(select, steps), c.coef));
        } else {
          from = add(from, times(values[k], c.coef));
        }
        compact *= extent;
      }
      // Past the end of the operand's padded axis the copy takes its
      // position 0: only lanes that store nothing read that element.
      if (tile.crop) {
        const IOpPtr padded = lower(digit), zero = iconst(0);
        auto select = emit(Op::INDEX, Dtype::INT, tile.crop->real);
        select->src = {padded, zero};
        from = add(from, times(opaque(select, tile.crop->real), tile.crop->unit));
      }
      const Index to = count == whole && tile.inner < 0 ? element : slot(tile, values);
      const IOpPtr at = lower(to), value = read(source, lower(from));
      auto store = emit(Op::STORE, Dtype::FLOAT);
      store->src = {tile.shared, at, value};
    };
    if (count % block_threads == 0 && count / block_threads <= max_thread_copies) {
      for (long long first = 0; first < count; first += block_threads)
        copy(add(block_thread, Index{{}, first}));
      return;
    }
    const int f = open_nest(static_cast<int>(count));
    stage_dealt.push_back(vars[static_cast<size_t>(f)].nest[0]);
    copy(digit(f, 1, static_cast<int>(count)));
    close_nest(f);
  };
  auto chunk = [&](const Index &first_step, int steps) {
    for (size_t o = 0; o < operands.size(); o++)
      if (tiles[o])
        fill(*tiles[o], operands[o].source, first_step, operands[o].step, steps);
    emit(Op::BARRIER, Dtype::FLOAT);
    const int p = open_nest(steps);
    stage_shared_steps.push_back(vars[static_cast<size_t>(p)].nest[0]);
    const Index step = digit(p, 1, steps);
    // Lanes that read one element of a tile share its LOAD.
    std::vector<std::map<int, IOpPtr>> loaded(operands.size());
    auto term = [&](size_t o, size_t l) {
      const SharedOperand &operand = operands[o];
      if (!tiles[o])
        return read(operand.source,
                    lower(add(operand.at[l], times(add(first_step, step), operand.step))));
      const Tile &tile = *tiles[o];
      IOpPtr &load = loaded[o][tile.lane[l]];
      if (load)
        return load;
      std::vector<Index> values;
      for (const Coordinate &c : tile.layout)
        values.push_back(c.var == lane_var   ? Index{{}, tile.lane[l]}
                         : c.var == step_var ? step
                                             : digit(c.var, c.stride, c.extent));
      const IOpPtr index = lower(slot(tile, values));
      load = emit(Op::LOAD, Dtype::FLOAT);
      load->src = {tile.shared, index};
      return load;
    };
    for (size_t l = 0; l < operands[0].at.size(); l++) {
      std::vector<IOpPtr> terms;
      for (size_t o = 0; o < operands.size(); o++)
        terms.push_back(term(o, l));
      body(l, terms);
    }
    close_nest(p);
    // The next chunk's copy must not overtake a thread still reading this one.
    emit(Op::BARRIER, Dtype::FLOAT);
  };
  const int chunks = steps / share, rest = steps % share;
  if (chunks) {
    const int c = open_nest(chunks);
    chunk(times(digit(c, 1, chunks), share), share);
    close_nest(c);
  }
  if (rest)
    chunk(Index{{}, static_cast<long long>(chunks) * share}, rest);
}

// Every lane adds its terms in the order of emit_reduce's loop, so a sum or
// mean keeps its bits. A min or max is seeded with its first term, read from
// the operand, as emit_reduce seeds it, so a NaN keeps its bits; the first
// chunk then folds that term once more, which changes neither a NaN nor a tie.
// validate_plan admits the reductions whose operand holds each output's terms
// side by side, so a lane reads it at its output position times the terms,
// plus the step. It admits one padded digit of the position, with every lane
// inside it, so the lanes of a block differ in that digit alone.
std::vector<IOpPtr> Linearizer::emit_shared_reduce(const IOpPtr &node,
                                                   const std::vector<Index> &positions, int share,
                                                   const std::vector<PaddedDigit> &pads) {
  const ReduceKind kind = node->reduction.kind;
  const int count = reduction_size(node->src[0]->shape, node->reduction.axes);
  SharedOperand operand{node->src[0], 1, {}, {}, {}, count, 0, 0};
  if (!pads.empty()) {
    operand.unit = static_cast<long long>(count) * pads[0].stride;
    operand.real = pads[0].real;
    operand.padded = pads[0].extent;
  }
  for (const Index &position : positions) {
    Index digit = position, rest;
    if (!pads.empty()) {
      const PaddedDigit &pad = pads[0];
      // The output position keeps the digits below and above the padded one.
      const long long above = static_cast<long long>(pad.stride) * pad.extent;
      digit = mod(div(position, pad.stride), pad.extent);
      rest = times(add(mod(position, pad.stride),
                       times(div(position, above), static_cast<long long>(pad.stride) * pad.real)),
                   count);
    }
    operand.rest = rest;
    operand.at.push_back(add(rest, times(digit, operand.unit)));
    operand.digit.push_back(std::move(digit));
  }
  const bool sums = kind == ReduceKind::Sum || kind == ReduceKind::Mean;
  const Op op = sums ? Op::ADD : kind == ReduceKind::Min ? Op::MINIMUM : Op::MAXIMUM;
  std::vector<IOpPtr> accs;
  for (size_t l = 0; l < positions.size(); l++) {
    if (sums) {
      accs.push_back(define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f)));
      continue;
    }
    Index first = operand.at[l];
    if (!pads.empty()) {
      // A lane past the end reads position 0 of the padded digit, as its
      // copies do, and stores nothing.
      const IOpPtr padded = lower(operand.digit[l]), zero = iconst(0);
      auto select = emit(Op::INDEX, Dtype::INT, operand.real);
      select->src = {padded, zero};
      first = add(operand.rest, times(opaque(select, operand.real), operand.unit));
    }
    accs.push_back(define_acc(read(operand.source, lower(first))));
  }
  emit_shared({operand}, count, share, [&](size_t l, const std::vector<IOpPtr> &terms) {
    accumulate(op, accs[l], terms[0]);
  });
  for (auto &acc : accs) {
    acc = read_acc(acc);
    if (kind == ReduceKind::Mean) {
      auto divisor = emit(Op::CONST, Dtype::FLOAT, static_cast<float>(count));
      auto mean = emit(Op::DIV, Dtype::FLOAT);
      mean->src = {acc, divisor};
      acc = mean;
    }
  }
  return accs;
}

IOpPtr Linearizer::emit_gather(const IOpPtr &node) {
  const IOpPtr &table = node->src[0], &ids = node->src[1];
  const int axis = node->axis, rank = static_cast<int>(ids->shape.size());
  const int rows = table->shape[axis];
  const float nan = std::numeric_limits<float>::quiet_NaN();
  if (rows == 0)
    return emit(Op::CONST, Dtype::FLOAT, nan);
  auto id_strides = contiguous_strides(ids->shape);
  Index position;
  for (int j = 0; j < rank; j++)
    position = add(position, times(coordinate_index(axis + j), id_strides[j]));
  IOpPtr id = read(ids, lower(position));
  auto row = emit(Op::INDEX, Dtype::INT, rows);
  row->src = {id};
  auto round_trip = emit(Op::ITOF, Dtype::FLOAT);
  round_trip->src = {row};
  auto valid = emit(Op::CMPEQ, Dtype::FLOAT);
  valid->src = {round_trip, id};
  auto strides = contiguous_strides(table->shape);
  Index index;
  for (int d = 0; d < static_cast<int>(table->shape.size()); d++)
    index = add(index, times(d == axis ? opaque(row, rows)
                                       : coordinate_index(gathered_dim(d, axis, rank)),
                             strides[d]));
  auto value = read(table, lower(index));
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
  IOpPtr k = lower(coordinate_index(axis));
  auto row = emit(Op::ITOF, Dtype::FLOAT);
  row->src = {k};
  auto strides = contiguous_strides(values->shape);
  Index base;
  for (int d = 0; d < static_cast<int>(node->shape.size()); d++)
    if (d != axis)
      base = add(base, times(coordinate_index(d), strides[gathered_dim(d, axis, rank)]));
  int inner = 1;
  for (int d = axis + rank; d < static_cast<int>(values->shape.size()); d++)
    inner *= values->shape[d];
  auto acc = define_acc(read(table, index_of(table->shape)));
  lower(base);
  const int p = open_nest(count);
  const Index step = digit(p, 1, count);
  auto id = read(ids, lower(step));
  auto match = emit(Op::CMPEQ, Dtype::FLOAT);
  match->src = {id, row};
  auto value = read(values, lower(add(base, times(step, inner))));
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
  close_nest(p);
  return read_acc(acc);
}

// A CpuScatter stage: one LOOP over the table's slices along the axes before
// axis. Each iteration copies its slice of the table to global, then walks the
// id positions in ascending order and rewrites the row each id names with
// acc + value (SCATTER_ADD) or value (SCATTER), where acc is the element as
// global holds it. An id that names no row rewrites row 0 with its own bits.
// So each element gets emit_scatter's updates in emit_scatter's order, and
// only reads and writes its own iteration's slice.
void Linearizer::emit_scatter_stage(const StagePlan &plan, const IOpPtr &global) {
  const IOpPtr &node = plan.compute;
  const IOpPtr &ids = node->src[0], &values = node->src[1], &table = node->src[2];
  const int axis = node->axis, rows = node->shape[axis];
  const int numel = checked_numel(node->shape), count = checked_numel(ids->shape);
  int outer = 1;
  for (int d = 0; d < axis; d++)
    outer *= node->shape[d];
  const int slice = numel / outer, inner = slice / rows;
  size_t begin = iops.size();
  const int o = open_nest(outer);
  const IOpPtr loop = vars[o].nest[0];
  while (iops[begin] != loop)
    begin++;
  const Index slice_start = times(digit(o, 1, outer), slice);
  const int t = open_nest(slice);
  const IOpPtr copy_at = lower(add(slice_start, digit(t, 1, slice)));
  const IOpPtr element = read(table, copy_at);
  auto copy = emit(Op::STORE, Dtype::FLOAT);
  copy->src = {global, copy_at, element};
  close_nest(t);
  if (count > 0) {
    const int p = open_nest(count);
    const Index position = digit(p, 1, count);
    const IOpPtr id = read(ids, lower(position));
    auto row = emit(Op::INDEX, Dtype::INT, rows);
    row->src = {id};
    auto round_trip = emit(Op::ITOF, Dtype::FLOAT);
    round_trip->src = {row};
    auto valid = emit(Op::CMPEQ, Dtype::FLOAT);
    valid->src = {round_trip, id};
    const Index row_start = add(slice_start, times(opaque(row, rows), inner));
    const Index value_start =
        add(times(digit(o, 1, outer), static_cast<long long>(count) * inner),
            times(position, inner));
    const int i = open_nest(inner);
    const Index step = digit(i, 1, inner);
    const IOpPtr at = lower(add(row_start, step));
    auto current = emit(Op::LOAD, Dtype::FLOAT);
    current->src = {global, at};
    IOpPtr update = read(values, lower(add(value_start, step)));
    if (node->op == Op::SCATTER_ADD) {
      auto sum = emit(Op::ADD, Dtype::FLOAT);
      sum->src = {current, update};
      update = sum;
    }
    auto next = emit(Op::WHERE, Dtype::FLOAT);
    next->src = {valid, update, current};
    auto write = emit(Op::STORE, Dtype::FLOAT);
    write->src = {global, at, next};
    close_nest(i);
    close_nest(p);
  }
  close_nest(o);
  finish_stage({loop}, {}, global, numel, begin);
}

// Writes every element of node's result to global; nothing for empty results.
// Lowers the stage's loop nest: with Unroll axes, an iteration writes one
// output per lane, the lanes of each axis its stride apart. Each output has a
// context of its own, because an index that divides by an Unroll axis's
// stride is the lane's own.
void Linearizer::emit_stage(const StagePlan &plan, const IOpPtr &global) {
  const auto &node = plan.value;
  int numel = checked_numel(node->shape);
  if (numel == 0)
    return;
  vars.clear();
  next_ordinal = 0;
  const auto &schedule = plan.schedule;
  if (schedule.kind == ScheduleKind::CpuScatter)
    return emit_scatter_stage(plan, global);
  // The Unroll axes, outermost first: how many lanes each has and its stride.
  struct Level {
    int lanes, stride;
  };
  const LoopNest nest = loop_nest(plan);
  const bool padded = !nest.pads.empty();
  stage_selects.clear();
  std::vector<Level> unrolled;
  for (const Axis &axis : nest.axes)
    if (axis.kind == AxisKind::Unroll)
      unrolled.push_back({axis.extent, axis.stride});
  // Computes and stores the outputs of one iteration: lane l, in the order
  // of `levels`, writes position positions[l], which is first_lane plus the
  // lane's offset. In a padded nest those are positions of the padded index:
  // the lane computes at the output position crop() selects, and stores there
  // where its own position is one.
  auto emit_lanes = [&](const std::vector<Level> &levels, const Index &first_lane,
                        std::vector<IOpPtr> positions) {
    const int lanes = static_cast<int>(positions.size());
    std::vector<IndexContext> outputs, unselected;
    std::vector<std::vector<IOpPtr>> inside(static_cast<size_t>(lanes));
    for (int l = 0; l < lanes; l++) {
      long long offset = 0;
      int rest = l;
      for (size_t q = levels.size(); q-- > 0; rest /= levels[q].lanes)
        offset += static_cast<long long>(rest % levels[q].lanes) * levels[q].stride;
      Index at = add(first_lane, Index{{}, offset});
      if (padded) {
        unselected.push_back({node->shape, at, {}, {}, {}});
        at = crop(at, nest, inside[static_cast<size_t>(l)]);
        positions[static_cast<size_t>(l)] = lower(at);
      }
      outputs.push_back({node->shape, std::move(at), {}, {}, {}});
    }
    auto in_lane = [&](int l, const auto &work) {
      swap_context(outputs[static_cast<size_t>(l)]);
      work();
      swap_context(outputs[static_cast<size_t>(l)]);
    };

    row_reductions.clear();
    std::vector<IOpPtr> results(static_cast<size_t>(lanes));
    in_lane(0, [&] {
      if (schedule.kind == ScheduleKind::CudaTreeRow) {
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
          IOpPtr result = emit_reduce(reduce, {reduce_base(*reduce)}).front();
          leave();
          row_reductions.emplace(reduce.get(), std::move(result));
        }
      }
      if (!plan.compute)
        return;
      switch (plan.compute->op) {
      case Op::MATMUL:
        break;
      case Op::GATHER:
        results[0] = emit_gather(plan.compute);
        break;
      case Op::SCATTER:
      case Op::SCATTER_ADD:
        results[0] = emit_scatter(plan.compute);
        break;
      case Op::REDUCE:
        break;
      default:
        throw std::logic_error(op_to_str(plan.compute->op) + " id " +
                               std::to_string(plan.compute->id) + " is not a compute node");
      }
    });
    // A shared tile's coordinates are digits of the block's threads and
    // lanes, so its matmul takes the padded positions and selects in its
    // copies.
    if (plan.compute && plan.compute->op == Op::MATMUL)
      results = padded && nest.shared_steps()
                    ? emit_matmul(plan.compute, unselected, nest.shared_steps(), nest.pads)
                    : emit_matmul(plan.compute, outputs, nest.shared_steps());
    if (plan.compute && plan.compute->op == Op::REDUCE && nest.shared_steps()) {
      std::vector<Index> at;
      for (const IndexContext &lane : padded ? unselected : outputs)
        at.push_back(lane.index);
      results = emit_shared_reduce(plan.compute, at, nest.shared_steps(), nest.pads);
    } else if (plan.compute && plan.compute->op == Op::REDUCE) {
      std::vector<Index> bases(static_cast<size_t>(lanes));
      for (int l = 0; l < lanes; l++)
        in_lane(l, [&] { bases[static_cast<size_t>(l)] = reduce_base(*plan.compute); });
      results = emit_reduce(plan.compute, bases, deals_steps(plan) ? 1 : nest.partials());
    }
    for (int l = 0; l < lanes; l++)
      in_lane(l, [&] {
        IOpPtr result = results[static_cast<size_t>(l)];
        if (!plan.compute) {
          result = emit_expr(node);
        } else if (plan.compute != node) {
          // Vector promotion changes matmul's coordinates, not the epilogue's.
          dest_shape = node->shape;
          coords.clear();
          index_cache.clear();
          expr_cache[plan.compute.get()] = result;
          result = emit_expr(node);
        }
        auto store = emit(Op::STORE, Dtype::FLOAT);
        store->src = {global, positions[static_cast<size_t>(l)], result};
        const auto &selects = inside[static_cast<size_t>(l)];
        store->src.insert(store->src.end(), selects.begin(), selects.end());
      });
  };
  // Emits one nest that writes `count` outputs from position `base` on, in
  // lanes of `levels`, and returns its LOOPs, outermost first.
  auto emit_nest = [&](const std::vector<Level> &levels, int count, int base) {
    int lanes = 1;
    for (const Level &l : levels)
      lanes *= l.lanes;
    // The loop variables: one above each Unroll axis, over the Loop axes
    // between it and the Unroll axis before, and one below the last. With W
    // lanes a stride S apart, the variable above them counts groups of W * S
    // elements, so every position is a sum of loop indices and lane offsets.
    std::vector<int> extents;
    int span = count;
    for (const Level &l : levels) {
      extents.push_back(span / (l.lanes * l.stride));
      span = l.stride;
    }
    extents.push_back(span);
    std::vector<IOpPtr> loops;
    Index first_lane{{}, base};
    auto open = [&](int extent, int coef) {
      const int v = open_nest(extent);
      loops.insert(loops.end(), vars[v].nest.rbegin(), vars[v].nest.rend());
      first_lane = add(first_lane, times(digit(v, 1, extent), coef));
      return v;
    };
    auto position = [&](IOpPtr x, int v) {
      for (auto it = vars[v].nest.rbegin(); it != vars[v].nest.rend(); ++it)
        x = x ? add_term(scale(x, std::get<int>((*it)->src[0]->arg)), *it) : *it;
      return x;
    };
    // A variable of one position opens only when no other would.
    const bool trivial = std::all_of(extents.begin(), extents.end(), [](int e) { return e == 1; });
    // The positions so far, one per combination of the lanes above.
    std::vector<IOpPtr> positions{nullptr};
    std::vector<int> opened;
    for (size_t q = 0; q < extents.size(); q++) {
      const int coef = q < levels.size() ? levels[q].lanes * levels[q].stride : 1;
      const int v = extents[q] > 1 || (trivial && q == 0) ? open(extents[q], coef) : -1;
      if (v >= 0)
        opened.push_back(v);
      std::vector<IOpPtr> next;
      for (const IOpPtr &above : positions)
        for (int l = 0; l < (q ? levels[q - 1].lanes : 1); l++) {
          IOpPtr x = above;
          if (q)
            x = x ? add_term(scale(x, levels[q - 1].lanes), iconst(l)) : iconst(l);
          next.push_back(v < 0 ? x : position(x, v));
        }
      positions = std::move(next);
    }
    if (base)
      for (IOpPtr &x : positions)
        x = add_term(x, iconst(base));
    emit_lanes(levels, first_lane, positions);
    for (auto v = opened.rbegin(); v != opened.rend(); ++v)
      close_nest(*v);
    return loops;
  };
  size_t begin = iops.size();
  if (nest.threads() || padded) {
    // One loop variable per Loop axis, then one per Local axis: a thread's
    // block index gives the first their digits, its index in the block the
    // others'. A padded nest has them too, so that every padded digit is a
    // sum of loop indices and lane offsets.
    std::vector<IOpPtr> loops;
    std::vector<int> opened;
    Index first_lane;
    block_vars.clear();
    stage_dealt.clear();
    stage_shared_steps.clear();
    stage_shared = 0;
    block_thread = {};
    block_threads = nest.threads();
    size_t local = 0;
    for (AxisKind kind : {AxisKind::Loop, AxisKind::Local})
      for (const Axis &axis : nest.axes)
        if (axis.kind == kind) {
          const int v = open_nest(axis.extent);
          loops.push_back(vars[static_cast<size_t>(v)].nest[0]);
          first_lane = add(first_lane, times(digit(v, 1, axis.extent), axis.stride));
          opened.push_back(v);
          if (kind == AxisKind::Local) {
            block_vars.insert(v);
            block_low_var = v;
            block_thread = add(times(block_thread, axis.extent), digit(v, 1, axis.extent));
            local++;
          }
        }
    std::vector<IOpPtr> positions;
    for (int l = 0; l < nest.lanes(); l++) {
      long long offset = 0;
      int rest = l;
      for (size_t q = unrolled.size(); q-- > 0; rest /= unrolled[q].lanes)
        offset += static_cast<long long>(rest % unrolled[q].lanes) * unrolled[q].stride;
      positions.push_back(padded ? nullptr : lower(add(first_lane, Index{{}, offset})));
    }
    emit_lanes(unrolled, first_lane, positions);
    for (auto v = opened.rbegin(); v != opened.rend(); ++v)
      close_nest(*v);
    while (iops[begin] != loops[0])
      begin++;
    finish_stage(std::move(loops), {}, global, numel, begin);
    stage_specs.back().local = local;
    stage_specs.back().dealt = std::move(stage_dealt);
    stage_specs.back().shared_steps = std::move(stage_shared_steps);
    stage_specs.back().shared_floats = stage_shared;
    block_vars.clear();
    return;
  }
  std::vector<IOpPtr> loops = emit_nest(unrolled, numel - nest.tail, 0);
  while (iops[begin] != loops[0])
    begin++;
  // The outputs past the last whole group: one iteration, a lane each.
  std::vector<IOpPtr> tail;
  if (nest.tail)
    tail = emit_nest({{nest.tail, 1}}, nest.tail, numel - nest.tail);
  finish_stage(std::move(loops), std::move(tail), global, numel, begin);
}

// Records the stage that iops[begin, end) holds. Its own destination, which a
// CPU scatter reads back, is not one of the buffers it reads.
void Linearizer::finish_stage(std::vector<IOpPtr> loops, std::vector<IOpPtr> tail,
                              const IOpPtr &global, int numel, size_t begin) {
  auto trips = [](const std::vector<IOpPtr> &nest) {
    size_t count = nest.empty() ? 0 : 1;
    for (const IOpPtr &loop : nest)
      count *= static_cast<size_t>(std::get<int>(loop->src[0]->arg));
    return count;
  };
  StageDescriptor stage{loops,          tail, static_cast<size_t>(std::get<int>(global->arg)),
                        static_cast<size_t>(numel), trips(loops) + trips(tail),
                        begin,          iops.size(), {}, {}};
  std::unordered_set<IOp *> dependencies;
  std::unordered_set<size_t> reads;
  // Every instruction is a root; external operands are program-scope leaves.
  for (size_t i = begin; i < iops.size(); i++) {
    for (const auto &s : iops[i]->src) {
      if (s->id < loops[0]->id && dependencies.insert(s.get()).second)
        stage.external_dependencies.push_back(s);
    }
    if (iops[i]->op == Op::LOAD && iops[i]->src[0] != global &&
        iops[i]->src[0]->op == Op::DEFINE_GLOBAL)
      reads.insert(static_cast<size_t>(std::get<int>(iops[i]->src[0]->arg)));
  }
  std::sort(stage.external_dependencies.begin(), stage.external_dependencies.end(),
            [](const IOpPtr &a, const IOpPtr &b) { return a->id < b->id; });
  stage.read_buffers.assign(reads.begin(), reads.end());
  std::sort(stage.read_buffers.begin(), stage.read_buffers.end());
  StageReduction r;
  bool single = true;
  for (size_t i = begin; i < iops.size(); i++) {
    const IOpPtr &u = iops[i];
    if (u->op == Op::LOOP && std::find(stage.loops.begin(), stage.loops.end(), u) == stage.loops.end() &&
        std::find(stage.tail.begin(), stage.tail.end(), u) == stage.tail.end()) {
      single = single && !r.loop;
      r.loop = u;
    } else if (u->op == Op::DEFINE_ACC) {
      single = single && !r.acc;
      r.acc = u;
    } else if (u->op == Op::WRITE_ACC) {
      single = single && !r.update;
      r.update = u->src[1];
    }
  }
  const bool folds = r.update &&
                     (r.update->op == Op::ADD || r.update->op == Op::MINIMUM ||
                      r.update->op == Op::MAXIMUM) &&
                     r.update->src[0]->op == Op::READ_ACC && r.update->src[0]->src[0] == r.acc;
  if (single && r.acc && (r.loop ? folds : !r.update))
    stage.reduction = std::move(r);
  stage_specs.push_back(std::move(stage));
  vars.clear();
  flat = {};
}

void Linearizer::linearize(IOpPtr root) {
  linearize(plan_stages(root, genType::C, ScheduleMode::Baseline), genType::C);
}

void Linearizer::linearize(const KernelPlan &plan, genType target, bool loop_nests) {
  backend = target;
  if (!loop_nests)
    return lower(plan, nullptr);
  // The nested pass opens the same loop variables in the same order as this
  // flat probe, because folding never reads cuts. Only the linearizer's own
  // stages nest: a renderer's kernel maps the flat loop itself.
  Linearizer probe;
  probe.probing = true;
  probe.backend = backend;
  probe.lower(plan, nullptr);
  std::vector<StageCuts> cuts(plan.stages.size());
  for (size_t i = 0; i < plan.stages.size(); i++) {
    if (plan.stages[i].schedule.kind != ScheduleKind::Scalar || deals_steps(plan.stages[i]) ||
        block_local(plan.stages[i].schedule))
      continue;
    for (auto var : probe.probes[i]) {
      std::sort(var.strides.begin(), var.strides.end());
      std::vector<int> &nest = cuts[i].emplace_back(std::vector<int>{1});
      for (int stride : var.strides)
        if (stride > nest.back() && stride < var.extent && stride % nest.back() == 0 &&
            var.extent % stride == 0)
          nest.push_back(stride);
      nest.push_back(var.extent);
    }
  }
  lower(plan, &cuts);
}

void Linearizer::lower(const KernelPlan &plan, const std::vector<StageCuts> *cuts) {
  validate_plan(plan, backend);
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
  vars.clear();
  probes.clear();
  int_scopes.assign(1, {});
  index_scopes.assign(1, {});
  outer_contexts.clear();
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
    probes.emplace_back();
    stage_cuts = cuts ? &(*cuts)[i] : nullptr;
    emit_stage(plan.stages[i], stage_global.at(plan.stages[i].value.get()));
  }
  stage_cuts = nullptr;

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
    if (stage.value != expected.value || stage.compute != expected.compute ||
        stage.destination_buffer != expected.destination_buffer ||
        stage.read_buffers != expected.read_buffers || stage.schedule != expected.schedule)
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
