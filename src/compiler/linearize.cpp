#include "compiler/linearize.hpp"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <sstream>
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

static bool is_expand(const IOp &node) { return node.op == Op::EXPAND; }

static bool is_movement(const IOp &node) {
  return node.op == Op::RESHAPE || node.op == Op::PERMUTE || node.op == Op::SLICE;
}

static int gathered_dim(int d, int axis, int ids_rank) {
  return d < axis ? d : d - 1 + ids_rank;
}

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

long long Linearizer::max_value(const Index &index) {
  long long max = index.offset;
  for (const Term &t : index.terms)
    max += t.coef * (t.extent - 1);
  return max;
}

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
  if (top != cuts[hi])
    x = ibinary(Op::IREM, x, iconst(t.extent));
  return x;
}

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

Linearizer::Index Linearizer::compose(const std::vector<Index> &coordinates,
                                      const std::vector<int> &shape) {
  const auto strides = contiguous_strides(shape);
  Index index;
  for (size_t d = 0; d < shape.size(); d++)
    index = add(index, times(coordinates[d], strides[d]));
  return index;
}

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

IOpPtr Linearizer::remap_source(IOpPtr node) {
  do {
    const IOpPtr x = node->src[0];
    Index index = flat;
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

IOpPtr Linearizer::pad_value(const IOp &node, IOpPtr valid, IOpPtr value) {
  auto fill = emit(Op::CONST, Dtype::FLOAT, node.arg);
  auto result = emit(Op::WHERE, Dtype::FLOAT);
  result->src = {std::move(valid), std::move(value), fill};
  return result;
}

IOpPtr Linearizer::emit_expr(IOpPtr root) {
  struct Frame {
    IOp *node;
    size_t next;
    IOpPtr source;
    IOpPtr valid;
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
    } else if (node->op == Op::GATHER) {
      enter(node->shape, broadcast_index(node->shape));
      result = emit_gather(node);
      leave();
    } else if (is_binary_op(node->op) || is_unary_op(node->op) ||
               node->op == Op::WHERE || node->op == Op::RAND ||
               is_identity_reduce(*node) || is_expand(*node)) {
      frames.push_back({node.get(), 0, nullptr});
      return;
    } else if (auto row = row_reductions.find(node.get()); row != row_reductions.end()) {
      result = row->second;
    } else if (inline_matmuls.count(node.get())) {
      std::vector<IndexContext> here{{node->shape, broadcast_index(node->shape), {}, {}, {}}};
      result = emit_matmul(node, here).front();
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

IOpPtr Linearizer::emit_expr_at(const IOpPtr &node, const Index &index) {
  if (stored(node))
    return read(node, lower(index));
  enter(node->shape, index);
  IOpPtr result = emit_expr(node);
  leave();
  return result;
}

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

std::vector<IOpPtr> Linearizer::emit_matmul(const IOpPtr &node, std::vector<IndexContext> &lanes,
                                            int share, const std::vector<PaddedDigit> &pads) {
  auto operand = [&](const IOpPtr &x) -> StridedView {
    if (inline_matmuls.count(node.get()) && !stored(x) && !is_movement(*x))
      return {x, contiguous_strides(x->shape)};
    return matmul_operand(buffer_specs, x);
  };
  auto lhs = operand(node->src[0]);
  auto rhs = operand(node->src[1]);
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
  SharedOperand a{lhs.source, lhs.strides[ra - 1], {}, {}, {}, lhs.strides[ra - 2], m, rows};
  SharedOperand b{rhs.source, rhs.strides[rb - 2], {}, {}, {}, rhs.strides[rb - 1], n, columns};
  for (auto &lane : lanes) {
    swap_context(lane);
    dest_shape = batch;
    dest_shape.push_back(rows);
    dest_shape.push_back(columns);
    coords.clear();
    auto base = [&](SharedOperand &operand, const std::vector<int> &dims,
                    const std::vector<std::int64_t> &strides, size_t dim) {
      operand.rest.push_back(batch_offset(dims, strides));
      operand.digit.push_back(operand.padded != 1 ? coordinate_index(dim) : Index{});
      operand.at.push_back(add(operand.rest.back(), times(operand.digit.back(), operand.unit)));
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
      IOpPtr x = emit_expr_at(lhs.source, add(a.at[l], times(step, a.step)));
      IOpPtr y = emit_expr_at(rhs.source, add(b.at[l], times(step, b.step)));
      add_product(l, x, y);
    }
    close_nest(r);
  } else {
    emit_shared({a, b}, k, share, [&](size_t l, const std::vector<IOpPtr> &terms) {
      add_product(l, terms[0], terms[1]);
    }, true);
  }
  for (auto &acc : accs)
    acc = read_acc(acc);
  return accs;
}

void Linearizer::emit_shared(const std::vector<SharedOperand> &operands, int steps, int share,
                             const std::function<void(size_t, const std::vector<IOpPtr> &)> &body,
                             bool double_buffer) {
  constexpr int lane_var = -1, step_var = -2;
  struct Coordinate {
    long long coef;
    int extent, var, stride;
  };
  struct Tile {
    IOpPtr shared[2];
    int size = 0;
    Index invariant;
    std::vector<Coordinate> layout;
    std::vector<int> lane;
    // The threads of a warp differ in the lowest Local digit, so when its
    // coordinate would lie an even number of floats apart, as the columns of
    // a transposed operand do, their reads would share banks of shared memory
    // and conflict. Innermost, they read neighbors; and turned by the step,
    // the copies, which neighbors make along the step, land on different
    // banks too.
    int inner = -1;
    struct Crop {
      Index rest, digit;
      std::vector<long long> weight;
      long long unit;
      int real;
    };
    std::optional<Crop> crop;
  };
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
    tile.size = static_cast<int>(size);
    if (operand.padded == operand.real)
      return tile;
    const size_t first = static_cast<size_t>(std::find(tile.lane.begin(), tile.lane.end(), 0) -
                                             tile.lane.begin());
    auto same = [&](const std::vector<Index> &parts) {
      return std::all_of(parts.begin(), parts.end(), [&](const Index &part) {
        return part.offset == parts[first].offset;
      });
    };
    const bool along_digit = same(operand.rest);
    if (!along_digit && !same(operand.digit))
      throw std::invalid_argument(
          "shared lanes must step a padded operand along its padded axis or outside it, not both");
    const Index &rest = operand.rest[first], &coordinate = operand.digit[first];
    Tile::Crop crop{{{}, rest.offset}, {{}, coordinate.offset}, {}, operand.unit, operand.real};
    for (const Term &term : rest.terms)
      if (!block_vars.count(term.var))
        crop.rest.terms.push_back(term);
    for (const Term &term : coordinate.terms)
      if (!block_vars.count(term.var))
        crop.digit.terms.push_back(term);
    for (const Coordinate &c : tile.layout) {
      long long weight = c.var == lane_var && along_digit ? spacing / operand.unit : 0;
      for (const Term &term : coordinate.terms)
        if (term.var == c.var && term.stride == c.stride && term.extent == c.extent)
          weight = term.coef;
      crop.weight.push_back(weight);
    }
    tile.crop = std::move(crop);
    return tile;
  };
  auto stored = [&](const IOpPtr &source) {
    return (source->op == Op::ARRAY ? cache : stage_global).count(source.get()) != 0;
  };
  std::vector<std::optional<Tile>> tiles;
  size_t single_floats = 0;
  for (const SharedOperand &operand : operands) {
    if (stored(operand.source)) {
      Tile tile = tile_of(operand);
      single_floats += static_cast<size_t>(tile.size);
      tiles.push_back(std::move(tile));
    } else {
      tiles.push_back(std::nullopt);
    }
  }
  const int chunks = steps / share, rest = steps % share;
  const int total_chunks = chunks + (rest > 0 ? 1 : 0);
  const bool use_double = double_buffer && total_chunks >= 2 && single_floats > 0 &&
                          stage_shared + 2 * single_floats <= max_shared_floats;
  for (auto &tile : tiles) {
    if (!tile)
      continue;
    tile->shared[0] = emit(Op::DEFINE_SHARED, Dtype::FLOAT, tile->size);
    stage_shared += static_cast<size_t>(tile->size);
    if (use_double) {
      tile->shared[1] = emit(Op::DEFINE_SHARED, Dtype::FLOAT, tile->size);
      stage_shared += static_cast<size_t>(tile->size);
    } else {
      tile->shared[1] = tile->shared[0];
    }
  }
  auto fill = [&](const Tile &tile, int buf, const IOpPtr &source, const Index &first_step,
                  long long step_coef, int chunk_steps) {
    long long count = 1, whole = 1;
    for (const Coordinate &c : tile.layout) {
      count *= c.var == step_var ? chunk_steps : c.extent;
      whole *= c.extent;
    }
    const bool uncut =
        count != whole && whole % block_threads == 0 && whole / block_threads <= max_thread_copies;
    if (uncut)
      count = whole;
    auto copy = [&](const Index &element) {
      Index from = add(tile.crop ? tile.crop->rest : tile.invariant, times(first_step, step_coef));
      Index digit = tile.crop ? tile.crop->digit : Index{};
      std::vector<Index> values(tile.layout.size());
      long long compact = 1;
      for (size_t k = tile.layout.size(); k-- > 0;) {
        const Coordinate &c = tile.layout[k];
        const int extent = c.var == step_var && !uncut ? chunk_steps : c.extent;
        values[k] = mod(div(element, compact), extent);
        if (tile.crop && tile.crop->weight[k]) {
          digit = add(digit, times(values[k], tile.crop->weight[k]));
        } else if (c.var == step_var && uncut) {
          const IOpPtr step = lower(values[k]), zero = iconst(0);
          auto select = emit(Op::INDEX, Dtype::INT, chunk_steps);
          select->src = {step, zero};
          from = add(from, times(opaque(select, chunk_steps), c.coef));
        } else {
          from = add(from, times(values[k], c.coef));
        }
        compact *= extent;
      }
      if (tile.crop) {
        const IOpPtr padded = lower(digit), zero = iconst(0);
        auto select = emit(Op::INDEX, Dtype::INT, tile.crop->real);
        select->src = {padded, zero};
        from = add(from, times(opaque(select, tile.crop->real), tile.crop->unit));
      }
      const Index to = count == whole && tile.inner < 0 ? element : slot(tile, values);
      const IOpPtr at = lower(to), value = read(source, lower(from));
      auto store = emit(Op::STORE, Dtype::FLOAT);
      store->src = {tile.shared[buf], at, value};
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
  auto fill_all = [&](int buf, const Index &first_step, int chunk_steps) {
    for (size_t o = 0; o < operands.size(); o++)
      if (tiles[o])
        fill(*tiles[o], buf, operands[o].source, first_step, operands[o].step, chunk_steps);
  };
  auto compute = [&](int buf, const Index &first_step, int chunk_steps) {
    const int p = open_nest(chunk_steps);
    stage_shared_steps.push_back(vars[static_cast<size_t>(p)].nest[0]);
    const Index step = digit(p, 1, chunk_steps);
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
      load->src = {tile.shared[buf], index};
      return load;
    };
    for (size_t l = 0; l < operands[0].at.size(); l++) {
      std::vector<IOpPtr> terms;
      for (size_t o = 0; o < operands.size(); o++)
        terms.push_back(term(o, l));
      body(l, terms);
    }
    close_nest(p);
  };
  if (!use_double) {
    auto chunk = [&](const Index &first_step, int chunk_steps) {
      fill_all(0, first_step, chunk_steps);
      emit(Op::BARRIER, Dtype::FLOAT);
      compute(0, first_step, chunk_steps);
      emit(Op::BARRIER, Dtype::FLOAT);
    };
    if (chunks) {
      const int c = open_nest(chunks);
      chunk(times(digit(c, 1, chunks), share), share);
      close_nest(c);
    }
    if (rest)
      chunk(Index{{}, static_cast<long long>(chunks) * share}, rest);
    return;
  }
  // Double-buffered pipeline: prefetch chunk c+1 into the alternate buffer
  // while computing chunk c, reducing two barriers per chunk to one.
  fill_all(0, Index{{}, 0}, share);
  emit(Op::BARRIER, Dtype::FLOAT);
  const int full_pairs = (chunks - 1) / 2;
  if (full_pairs > 0) {
    const int p = open_nest(full_pairs);
    const Index base = times(digit(p, 1, full_pairs), 2 * share);
    fill_all(1, add(base, Index{{}, share}), share);
    compute(0, base, share);
    emit(Op::BARRIER, Dtype::FLOAT);
    fill_all(0, add(base, Index{{}, 2 * share}), share);
    compute(1, add(base, Index{{}, share}), share);
    emit(Op::BARRIER, Dtype::FLOAT);
    close_nest(p);
  }
  int cur = 0;
  if (chunks % 2 == 0) {
    const long long prev_step = static_cast<long long>(chunks - 2) * share;
    const long long last_step = static_cast<long long>(chunks - 1) * share;
    fill_all(1, Index{{}, last_step}, share);
    compute(0, Index{{}, prev_step}, share);
    emit(Op::BARRIER, Dtype::FLOAT);
    cur = 1;
  }
  const long long last_full = static_cast<long long>(chunks - 1) * share;
  if (rest > 0) {
    fill_all(1 - cur, Index{{}, static_cast<long long>(chunks) * share}, rest);
    compute(cur, Index{{}, last_full}, share);
    emit(Op::BARRIER, Dtype::FLOAT);
    compute(1 - cur, Index{{}, static_cast<long long>(chunks) * share}, rest);
  } else {
    compute(cur, Index{{}, last_full}, share);
  }
}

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
      const long long above = static_cast<long long>(pad.stride) * pad.extent;
      digit = mod(div(position, pad.stride), pad.extent);
      rest = times(add(mod(position, pad.stride),
                       times(div(position, above), static_cast<long long>(pad.stride) * pad.real)),
                   count);
    }
    operand.rest.push_back(rest);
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
      const IOpPtr padded = lower(operand.digit[l]), zero = iconst(0);
      auto select = emit(Op::INDEX, Dtype::INT, operand.real);
      select->src = {padded, zero};
      first = add(operand.rest[l], times(opaque(select, operand.real), operand.unit));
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

void Linearizer::emit_scatter_stage(const StagePlan &plan, const IOpPtr &global) {
  const IOpPtr &node = plan.compute;
  const IOpPtr &ids = node->src[0], &values = node->src[1], &table = node->src[2];
  const int axis = node->axis, rows = node->shape[axis];
  const int numel = checked_numel(node->shape), count = checked_numel(ids->shape);
  int outer = 1;
  for (int d = 0; d < axis; d++)
    outer *= node->shape[d];
  const int slice = numel / outer, inner = slice / rows;
  const bool in_place = plan.schedule.kind == ScheduleKind::ScatterInPlace;
  const bool thread_per_column = in_place && backend != genType::C && backend != genType::LLVM;
  const auto walk = plan.schedule.kind == ScheduleKind::CudaWalk
                        ? std::optional<CudaWalkColumns>(cuda_walk_columns(*node))
                        : std::nullopt;
  const int iterations = walk ? walk->threads() : outer, owned = numel / iterations;
  const int apart = walk ? walk->threads() : 1;
  size_t begin = iops.size();
  const int o = !thread_per_column || outer > 1 ? open_nest(iterations) : -1;
  const int c = thread_per_column ? open_nest(inner) : -1;
  std::vector<IOpPtr> loops;
  for (int var : {o, c})
    if (var >= 0)
      loops.push_back(vars[static_cast<size_t>(var)].nest[0]);
  while (iops[begin] != loops[0])
    begin++;
  const Index first = walk ? digit(o, 1, iterations)
                      : thread_per_column ? add(o < 0 ? Index{} : times(digit(o, 1, outer), slice), digit(c, 1, inner))
                                : times(digit(o, 1, outer), slice);
  if (!in_place) {
    const int t = open_nest(owned);
    const IOpPtr copy_at = lower(add(first, times(digit(t, 1, owned), apart)));
    const IOpPtr element = read(table, copy_at);
    auto copy = emit(Op::STORE, Dtype::FLOAT);
    copy->src = {global, copy_at, element};
    close_nest(t);
  }
  if (count > 0) {
    const int p = open_nest(count);
    const Index position = digit(p, 1, count);
    const IOpPtr id = read(ids, lower(position));
    auto row = emit(Op::INDEX, Dtype::INT, rows);
    row->src = {id};
    auto apply = [&](const IOpPtr &valid, const IOpPtr &at, const Index &value_at) {
      auto current = emit(Op::LOAD, Dtype::FLOAT);
      current->src = {global, at};
      IOpPtr update = read(values, lower(value_at));
      if (node->op == Op::SCATTER_ADD) {
        auto sum = emit(Op::ADD, Dtype::FLOAT);
        sum->src = {current, update};
        update = sum;
      }
      auto next = emit(Op::WHERE, Dtype::FLOAT);
      next->src = {valid, update, current};
      auto write = emit(Op::STORE, Dtype::FLOAT);
      write->src = {global, at, next};
    };
    auto names = [&](const IOpPtr &k) {
      auto round_trip = emit(Op::ITOF, Dtype::FLOAT);
      round_trip->src = {k};
      auto valid = emit(Op::CMPEQ, Dtype::FLOAT);
      valid->src = {round_trip, id};
      return valid;
    };
    if (walk) {
      const int groups = walk->groups;
      const Index lowest = digit(o, inner, groups), column = digit(o, 1, inner);
      const IOpPtr lowest_row = lower(lowest);
      auto from_lowest = emit(Op::INDEX, Dtype::INT, rows);
      from_lowest->src = {row, lowest_row};
      const Index distance = opaque(from_lowest, rows);
      const Index in_other_column = div(add(mod(distance, groups), Index{{}, groups - 1}), groups);
      const IOpPtr past_rows_if_other = lower(add(distance, times(in_other_column, rows)));
      const IOpPtr zero = iconst(0);
      auto own_distance = emit(Op::INDEX, Dtype::INT, rows);
      own_distance->src = {past_rows_if_other, zero};
      const Index own = div(opaque(own_distance, rows), groups);
      const IOpPtr valid = names(lower(add(lowest, times(own, groups))));
      const int s = outer > 1 ? open_nest(outer) : -1;
      const Index slice_index = s < 0 ? Index{} : digit(s, 1, outer);
      apply(valid, lower(add(first, times(add(own, times(slice_index, rows / groups)), apart))),
            add(add(times(slice_index, static_cast<long long>(count) * inner), times(position, inner)),
                column));
      if (s >= 0)
        close_nest(s);
    } else {
      const IOpPtr valid = names(row);
      const Index row_start = add(first, times(opaque(row, rows), inner));
      const Index value_start =
          add(o < 0 ? Index{} : times(digit(o, 1, outer), static_cast<long long>(count) * inner),
              times(position, inner));
      if (thread_per_column) {
        apply(valid, lower(row_start), add(value_start, digit(c, 1, inner)));
      } else {
        const int i = open_nest(inner);
        const Index step = digit(i, 1, inner);
        apply(valid, lower(add(row_start, step)), add(value_start, step));
        close_nest(i);
      }
    }
    close_nest(p);
  }
  if (c >= 0)
    close_nest(c);
  if (o >= 0)
    close_nest(o);
  finish_stage(loops, {}, global, numel, begin);
  if (in_place) {
    auto &owns = stage_specs.back().owned;
    if (o >= 0)
      owns.push_back(static_cast<size_t>(slice));
    if (thread_per_column)
      owns.push_back(1);
    owns.push_back(static_cast<size_t>(thread_per_column ? inner : 1));
  }
}

void Linearizer::emit_stage(const StagePlan &plan, const IOpPtr &global,
                            const std::vector<IOpPtr> &row_first) {
  const auto &node = plan.value;
  int numel = checked_numel(node->shape);
  if (numel == 0)
    return;
  vars.clear();
  next_ordinal = 0;
  const auto &schedule = plan.schedule;
  if (schedule.kind == ScheduleKind::CpuScatter || schedule.kind == ScheduleKind::CudaWalk ||
      schedule.kind == ScheduleKind::ScatterInPlace)
    return emit_scatter_stage(plan, global);
  if (schedule.kind == ScheduleKind::CudaOp) {
    StageDescriptor stage{};
    stage.destination_buffer = static_cast<size_t>(std::get<int>(global->arg));
    stage.output_numel = static_cast<size_t>(numel);
    stage.instruction_begin = stage.instruction_end = iops.size();
    stage.read_buffers = plan.read_buffers;
    stage.hand_written = true;
    stage_specs.push_back(std::move(stage));
    return;
  }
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
      for (const auto &reduce : row_first) {
        enter(reduce->shape, broadcast_index(reduce->shape));
        IOpPtr result = emit_reduce(reduce, {reduce_base(*reduce)}).front();
        leave();
        row_reductions.emplace(reduce.get(), std::move(result));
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
  auto emit_nest = [&](const std::vector<Level> &levels, int count, int base) {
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
    const bool trivial = std::all_of(extents.begin(), extents.end(), [](int e) { return e == 1; });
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
    if (opened.empty()) {
      opened.push_back(open_nest(1));
      loops.push_back(vars[static_cast<size_t>(opened[0])].nest[0]);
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
  std::vector<IOpPtr> tail;
  if (nest.tail)
    tail = emit_nest({{nest.tail, 1}}, nest.tail, numel - nest.tail);
  finish_stage(std::move(loops), std::move(tail), global, numel, begin);
}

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
  if (single && r.acc && r.loop && folds)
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
  validate_plan(plan, backend);
  if (!loop_nests)
    return lower(plan, nullptr);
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

static uint64_t fingerprint(const IOp &node) {
  const auto &[op, dtype, arg, id, src, shape, tensor, reduction, permutation, axis, starts,
               steps, cuda_op] = node;
  const auto &[kind, axes, keepdims] = reduction;
  uint64_t h = 0xcbf29ce484222325ull;
  auto mix = [&](uint64_t word) { h = (h ^ word) * 0x100000001b3ull; };
  auto ints = [&](const std::vector<int> &values) {
    mix(values.size());
    for (int v : values)
      mix(static_cast<uint32_t>(v));
  };
  mix(static_cast<uint64_t>(op));
  mix(static_cast<uint64_t>(dtype));
  mix(arg.index());
  if (const float *f = std::get_if<float>(&arg))
    mix(std::bit_cast<uint32_t>(*f));
  else if (const int *i = std::get_if<int>(&arg))
    mix(static_cast<uint32_t>(*i));
  else
    mix(std::hash<std::string>{}(std::get<std::string>(arg)));
  mix(static_cast<uint32_t>(id));
  mix(src.size());
  for (const auto &s : src)
    mix(reinterpret_cast<uintptr_t>(s.get()));
  ints(shape);
  mix(reinterpret_cast<uintptr_t>(tensor.get()));
  mix(static_cast<uint64_t>(kind));
  ints(axes);
  mix(keepdims);
  ints(permutation);
  mix(static_cast<uint32_t>(axis));
  ints(starts);
  ints(steps);
  mix(reinterpret_cast<uintptr_t>(cuda_op.get()));
  return h;
}

void Linearizer::lower(const KernelPlan &plan, const std::vector<StageCuts> *cuts) {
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

  const auto groups = row_groups(plan);
  const auto fused = attentions(plan);
  for (size_t i = 0; i < plan.stages.size(); i++) {
    probes.emplace_back();
    stage_cuts = cuts ? &(*cuts)[i] : nullptr;
    std::vector<IOpPtr> row_first;
    inline_matmuls.clear();
    if (groups[i])
      row_first = groups[i]->reductions;
    if (fused[i]) {
      row_first = {fused[i]->max, fused[i]->sum};
      inline_matmuls = {fused[i]->product.get(), fused[i]->value.get()};
    }
    emit_stage(plan.stages[i], stage_global.at(plan.stages[i].value.get()), row_first);
  }
  stage_cuts = nullptr;

  if (probing)
    return;
  std::vector<IOpPtr> stack{plan.root};
  std::unordered_set<const IOp *> seen;
  while (!stack.empty()) {
    auto node = std::move(stack.back());
    stack.pop_back();
    if (!seen.insert(node.get()).second)
      continue;
    lowered_sources.push_back({node, fingerprint(*node)});
    for (const auto &s : node->src)
      stack.push_back(s);
  }
  for (const auto &node : iops)
    lowered_sources.push_back({node, fingerprint(*node)});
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
  for (const auto &[node, print] : lin.lowered_sources)
    if (fingerprint(*node) != print)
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
        scalar.output_numel != count || scalar.read_buffers != stage.read_buffers ||
        scalar.owned.empty() != (stage.schedule.kind != ScheduleKind::ScatterInPlace))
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
