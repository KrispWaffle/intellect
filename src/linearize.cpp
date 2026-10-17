#include "linearize.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

static bool is_binary_op(Op op) {
  return op == Op::ADD || op == Op::SUB || op == Op::MUL || op == Op::DIV;
}

static bool is_leaf(const IOp &node) {
  return node.op == Op::ARRAY || node.op == Op::CONST;
}

// A REDUCE over no axes is the identity and fuses like an elementwise op.
static bool is_identity_reduce(const IOp &node) {
  return node.op == Op::REDUCE && node.reduction.axes.empty();
}

// Ops whose element reads other elements, so they get a stage of their own.
static bool needs_stage(const IOp &node) {
  return node.op == Op::MATMUL ||
         (node.op == Op::REDUCE && !node.reduction.axes.empty());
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

// Pre-order, sources left to right: buffers are numbered by first use.
void Linearizer::collect_buffers(IOpPtr root, std::vector<IOpPtr> &buffers,
                                 std::unordered_map<IOp *, bool> &visited) {
  std::vector<IOpPtr> stack{root};
  while (!stack.empty()) {
    IOpPtr node = std::move(stack.back());
    stack.pop_back();
    if (!node || visited.count(node.get()))
      continue;
    visited[node.get()] = true;

    if (node->op == Op::ARRAY) {
      buffers.push_back(node);
      continue;
    }
    for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
      stack.push_back(*it);
  }
}

void Linearizer::validate(const IOpPtr &root,
                          std::unordered_map<IOp *, bool> &state) {
  // Explicit DFS stack; second marks a node whose sources are checked.
  std::vector<std::pair<IOpPtr, bool>> stack{{root, false}};
  while (!stack.empty()) {
    auto [node, resolved] = std::move(stack.back());
    stack.pop_back();
    if (!node)
      throw std::invalid_argument("IOp graph contains a null node");
    std::string where =
        op_to_str(node->op) + " id " + std::to_string(node->id);
    if (resolved) {
      std::vector<int> expect;
      try {
        if (node->op == Op::REDUCE) {
          const auto &in = node->src[0]->shape;
          ReduceSpec spec = checked_reduce_spec(in, node->reduction);
          if (spec.axes != node->reduction.axes)
            throw std::invalid_argument("axes are not normalized");
          expect = reduction_shape(in, spec.axes, spec.keepdims);
        } else if (node->op == Op::MATMUL) {
          expect = matmul_shape(node->src[0]->shape, node->src[1]->shape);
        } else {
          expect = broadcast_shape(node->src[0]->shape, node->src[1]->shape);
        }
      } catch (const std::invalid_argument &e) {
        throw std::invalid_argument(where + ": " + e.what());
      }
      if (expect != node->shape)
        throw std::invalid_argument(where + " has shape " +
                                    shape_to_str(node->shape) +
                                    " that its operands do not produce");
      state[node.get()] = true;
      continue;
    }
    if (auto it = state.find(node.get()); it != state.end()) {
      if (!it->second)
        throw std::invalid_argument("IOp graph has a cycle through " + where);
      continue;
    }
    state[node.get()] = false;
    validate_node(node, where);
    if (is_leaf(*node)) {
      state[node.get()] = true;
      continue;
    }
    stack.push_back({node, true});
    for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
      stack.push_back({*it, false});
  }
}

// Checks that need nothing from the node's sources.
void Linearizer::validate_node(const IOpPtr &node, const std::string &where) {
  if (node->dtype != Dtype::FLOAT)
    throw std::invalid_argument(where + " must have dtype float");
  checked_numel(node->shape);

  size_t arity = 2;
  switch (node->op) {
  case Op::CONST:
    if (!node->src.empty() || !node->shape.empty() ||
        !std::holds_alternative<float>(node->arg))
      throw std::invalid_argument(where +
                                  " must be a scalar float with no sources");
    return;
  case Op::ARRAY:
    if (!node->src.empty())
      throw std::invalid_argument(where + " must have no sources");
    return;
  case Op::REDUCE:
    arity = 1;
    break;
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MATMUL:
    break;
  default:
    throw std::invalid_argument("unsupported op in " + where +
                                "; kernels support ARRAY, CONST, ADD, SUB, "
                                "MUL, DIV, REDUCE and MATMUL");
  }
  if (node->src.size() != arity)
    throw std::invalid_argument(where + " needs " + std::to_string(arity) +
                                " sources, has " +
                                std::to_string(node->src.size()));
}

// Returns the nodes that get a buffer of their own, producers before users
// and root last. Elementwise nodes fuse into the one stage that reads them;
// one read by two stages is materialized so neither recomputes its subgraph.
std::vector<IOpPtr> Linearizer::schedule(const IOpPtr &root) {
  std::vector<IOpPtr> order; // post-order: sources before users
  {
    std::unordered_set<IOp *> seen;
    std::vector<std::pair<IOpPtr, bool>> stack{{root, false}};
    while (!stack.empty()) {
      auto [node, resolved] = std::move(stack.back());
      stack.pop_back();
      if (resolved) {
        order.push_back(std::move(node));
        continue;
      }
      if (!seen.insert(node.get()).second)
        continue;
      stack.push_back({node, true});
      for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
        stack.push_back({*it, false});
    }
  }

  // Users come before their sources here, so a node's owner is final by the
  // time it is reached.
  std::unordered_map<IOp *, IOp *> owner{{root.get(), root.get()}};
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    IOp *node = it->get();
    if (is_leaf(*node))
      continue;
    bool own = needs_stage(*node);
    if (own)
      owner[node] = node;
    IOp *stage = owner.at(node);
    for (auto &s : node->src) {
      if (is_leaf(*s))
        continue;
      auto [entry, fresh] = owner.try_emplace(s.get(), own ? s.get() : stage);
      if (!fresh && (own || entry->second != stage))
        entry->second = s.get();
    }
  }

  std::vector<IOpPtr> stages;
  for (auto &node : order) {
    auto it = owner.find(node.get());
    if (it != owner.end() && it->second == node.get())
      stages.push_back(node);
  }
  return stages;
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
  auto node = emit(op, Dtype::INT);
  node->src = {std::move(lhs), std::move(rhs)};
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
  return loop;
}

void Linearizer::close_loop(const IOpPtr &loop) {
  int_scopes.pop_back();
  auto end = emit(Op::ENDLOOP, Dtype::FLOAT);
  end->src.push_back(loop);
}

// Coordinate along dim of dest_shape for the current outer loop index.
IOpPtr Linearizer::coordinate(size_t dim) {
  if (coords.size() != dest_shape.size())
    coords.assign(dest_shape.size(), nullptr);
  if (coords[dim])
    return coords[dim];
  if (dest_shape[dim] == 1)
    return coords[dim] = iconst(0);
  int inner = 1;
  for (size_t d = dim + 1; d < dest_shape.size(); d++)
    inner *= dest_shape[d];
  IOpPtr c = loop_var;
  if (inner != 1)
    c = ibinary(Op::IDIV, c, iconst(inner));
  // The leading coordinate is already below its extent.
  if (dim != 0)
    c = ibinary(Op::IREM, c, iconst(dest_shape[dim]));
  return coords[dim] = c;
}

// Flat index into a buffer of the given shape that broadcasts (right-aligned)
// to dest_shape, at the current outer loop index.
IOpPtr Linearizer::broadcast_index(const std::vector<int> &shape) {
  if (shape == dest_shape)
    return loop_var;
  if (auto it = index_cache.find(shape); it != index_cache.end())
    return it->second;
  if (shape.size() > dest_shape.size())
    throw std::logic_error("shape " + shape_to_str(shape) +
                           " does not broadcast to " +
                           shape_to_str(dest_shape));
  size_t lead = dest_shape.size() - shape.size();

  // Without its leading 1s, a shape equal to the trailing destination dims is
  // indexed by the flat index modulo its size.
  size_t first = 0;
  while (first < shape.size() && shape[first] == 1)
    first++;
  IOpPtr index;
  if (std::equal(shape.begin() + first, shape.end(),
                 dest_shape.begin() + lead + first)) {
    int n = checked_numel(shape);
    index = n == checked_numel(dest_shape) ? loop_var
            : n == 1 ? iconst(0)
                     : ibinary(Op::IREM, loop_var, iconst(n));
  } else {
    auto strides = contiguous_strides(shape);
    for (size_t j = first; j < shape.size(); j++) {
      if (shape[j] != 1)
        index = add_term(index, scale(coordinate(lead + j), strides[j]));
    }
    if (!index)
      index = iconst(0);
  }
  index_cache[shape] = index;
  return index;
}

// Element of a leaf or of an already computed stage buffer.
IOpPtr Linearizer::read(const IOpPtr &node, const IOpPtr &index) {
  if (node->op == Op::CONST)
    return emit(Op::CONST, Dtype::FLOAT, node->arg);
  auto &globals = node->op == Op::ARRAY ? cache : stage_global;
  auto it = globals.find(node.get());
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

// Post-order with an explicit stack: operands are emitted left to right before
// their user, each node once per stage.
IOpPtr Linearizer::emit_expr(IOpPtr root) {
  struct Frame {
    IOp *node;
    size_t next; // operands already visited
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
      result = read(node, broadcast_index(node->shape));
    } else if (is_binary_op(node->op) || is_identity_reduce(*node)) {
      frames.push_back({node.get(), 0});
      return;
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
    if (frames.back().next < node->src.size()) {
      visit(node->src[frames.back().next++]);
      continue;
    }
    frames.pop_back();
    IOpPtr result;
    if (node->op == Op::REDUCE) {
      result = std::move(values.back());
      values.pop_back();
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

// One output element of a REDUCE, inside the outer loop over its result.
// Inputs are combined in row-major order of the reduced coordinates.
IOpPtr Linearizer::emit_reduce(const IOpPtr &node) {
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

  IOpPtr acc;
  if (kind == ReduceKind::Sum || kind == ReduceKind::Mean) {
    acc = define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f));
    auto r = open_loop(0, count);
    accumulate(Op::ADD, acc, read(x, index_at(r)));
    close_loop(r);
  } else {
    // Seeded with the first element, so NaN and ties follow MINIMUM/MAXIMUM.
    acc = define_acc(read(x, base ? base : iconst(0)));
    if (count > 1) {
      auto r = open_loop(1, count);
      accumulate(kind == ReduceKind::Min ? Op::MINIMUM : Op::MAXIMUM, acc,
                 read(x, index_at(r)));
      close_loop(r);
    }
  }
  IOpPtr value = read_acc(acc);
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
  const IOpPtr &a = node->src[0];
  const IOpPtr &b = node->src[1];
  // NumPy promotion: vector lhs is [1,K], vector rhs is [K,1].
  std::vector<int> sa = a->shape, sb = b->shape;
  if (sa.size() == 1)
    sa.insert(sa.begin(), 1);
  if (sb.size() == 1)
    sb.push_back(1);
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
                          const std::vector<int> &full) {
    auto strides = contiguous_strides(full);
    size_t lead = batch.size() - dims.size();
    IOpPtr offset;
    for (size_t j = 0; j < dims.size(); j++) {
      if (dims[j] != 1)
        offset = add_term(offset, scale(coordinate(lead + j), strides[j]));
    }
    return offset;
  };
  IOpPtr base_a = batch_offset(batch_a, sa);
  if (m != 1)
    base_a = add_term(base_a, scale(coordinate(batch.size()), k));
  IOpPtr base_b = batch_offset(batch_b, sb);
  if (n != 1)
    base_b = add_term(base_b, coordinate(batch.size() + 1));

  auto acc = define_acc(emit(Op::CONST, Dtype::FLOAT, 0.0f));
  auto r = open_loop(0, k);
  IOpPtr index_a = base_a ? ibinary(Op::IADD, base_a, r) : r;
  IOpPtr step_b = scale(r, n);
  IOpPtr index_b = base_b ? ibinary(Op::IADD, base_b, step_b) : step_b;
  IOpPtr lhs = read(a, index_a);
  IOpPtr rhs = read(b, index_b);
  auto product = emit(Op::MUL, Dtype::FLOAT);
  product->src = {lhs, rhs};
  accumulate(Op::ADD, acc, product);
  close_loop(r);
  return read_acc(acc);
}

// Writes every element of node's result to global; nothing for empty results.
void Linearizer::emit_stage(const IOpPtr &node, const IOpPtr &global) {
  int numel = checked_numel(node->shape);
  if (numel == 0)
    return;
  expr_cache.clear();
  index_cache.clear();
  coords.clear();
  dest_shape = node->shape;
  loop_var = open_loop(0, numel);
  size_t begin = iops.size() - 1;

  IOpPtr value = node->op == Op::MATMUL   ? emit_matmul(node)
                 : needs_stage(*node)     ? emit_reduce(node)
                                          : emit_expr(node);
  auto store = emit(Op::STORE, Dtype::FLOAT);
  store->src = {global, loop_var, value};
  close_loop(loop_var);
  StageDescriptor stage{loop_var, static_cast<size_t>(std::get<int>(global->arg)),
                        static_cast<size_t>(numel), begin, iops.size(), {}, {}};
  std::unordered_set<IOp *> dependencies;
  std::unordered_set<size_t> reads;
  // Every instruction is a root; external operands are program-scope leaves.
  for (size_t i = begin; i < iops.size(); i++) {
    for (const auto &s : iops[i]->src) {
      if (s->id < loop_var->id && dependencies.insert(s.get()).second)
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
  loop_var = nullptr;
}

void Linearizer::linearize(IOpPtr root) {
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
  int_scopes.assign(1, {});
  loop_var = nullptr;
  next_id = 0;

  if (!root)
    throw std::invalid_argument("cannot linearize a null IOp");
  std::unordered_map<IOp *, bool> state;
  validate(root, state);

  std::unordered_map<IOp *, bool> visited;
  collect_buffers(root, buffers, visited);
  std::vector<IOpPtr> stages = schedule(root);

  for (auto &buf : buffers)
    buffer_specs.push_back({BufferRole::Input, buf->shape, buf});
  for (auto &stage : stages)
    buffer_specs.push_back({stage == root ? BufferRole::Output
                                          : BufferRole::Scratch,
                            stage->shape, stage});
  if (buffer_specs.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("kernel needs more buffers than an int indexes");

  for (size_t i = 0; i < buffer_specs.size(); i++) {
    auto g = emit(Op::DEFINE_GLOBAL, Dtype::FLOAT, static_cast<int>(i));
    auto &spec = buffer_specs[i];
    if (spec.role == BufferRole::Input)
      cache[spec.source.get()] = g;
    else
      stage_global[spec.source.get()] = g;
  }

  for (auto &stage : stages)
    emit_stage(stage, stage_global.at(stage.get()));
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
