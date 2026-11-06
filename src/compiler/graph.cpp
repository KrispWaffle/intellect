#include "compiler/graph.hpp"
#include <bit>
#include <cstdint>
#include <sstream>
#include <stdexcept>
int unique{};

std::string op_to_str(Op op) {
  switch (op) {
  case Op::ADD:
    return "ADD";
  case Op::SUB:
    return "SUB";
  case Op::MUL:
    return "MUL";
  case Op::DIV:
    return "DIV";
  case Op::CONST:
    return "CONST";
  case Op::STORE:
    return "STORE";
  case Op::BUFFER:
    return "BUFFER";
  case Op::ARRAY:
    return "ARRAY";
  case Op::DEFINE_GLOBAL:
    return "DEFINE_GLOBAL";
  case Op::LOAD:
    return "LOAD";
  case Op::LOOP:
    return "LOOP";
  case Op::ENDLOOP:
    return "ENDLOOP";
  case Op::DEFINE_ACC:
    return "DEFINE_ACC";
  case Op::REDUCE:
    return "REDUCE";
  case Op::MATMUL:
    return "MATMUL";
  case Op::IADD:
    return "IADD";
  case Op::IMUL:
    return "IMUL";
  case Op::IDIV:
    return "IDIV";
  case Op::IREM:
    return "IREM";
  case Op::READ_ACC:
    return "READ_ACC";
  case Op::WRITE_ACC:
    return "WRITE_ACC";
  case Op::MINIMUM:
    return "MINIMUM";
  case Op::MAXIMUM:
    return "MAXIMUM";
  case Op::EXP:
    return "EXP";
  case Op::LOG:
    return "LOG";
  case Op::SQRT:
    return "SQRT";
  case Op::CMPLT:
    return "CMPLT";
  case Op::CMPEQ:
    return "CMPEQ";
  case Op::RESHAPE:
    return "RESHAPE";
  case Op::PERMUTE:
    return "PERMUTE";
  case Op::EXPAND:
    return "EXPAND";
  case Op::WHERE:
    return "WHERE";
  case Op::DETACH:
    return "DETACH";
  case Op::INDEX:
    return "INDEX";
  case Op::ITOF:
    return "ITOF";
  case Op::GATHER:
    return "GATHER";
  case Op::SCATTER_ADD:
    return "SCATTER_ADD";
  case Op::ABS:
    return "ABS";
  case Op::TANH:
    return "TANH";
  case Op::ERF:
    return "ERF";
  case Op::POW:
    return "POW";
  case Op::SIN:
    return "SIN";
  case Op::COS:
    return "COS";
  case Op::SCATTER:
    return "SCATTER";
  case Op::SLICE:
    return "SLICE";
  case Op::PAD:
    return "PAD";
  case Op::RAND:
    return "RAND";
  default:
    return "UNK";
  }
}

std::string reduce_kind_to_str(ReduceKind kind) {
  switch (kind) {
  case ReduceKind::Sum:
    return "Sum";
  case ReduceKind::Mean:
    return "Mean";
  case ReduceKind::Min:
    return "Min";
  case ReduceKind::Max:
    return "Max";
  default:
    return "UNK";
  }
}

IOp::~IOp() {
  std::vector<IOpPtr> pending = std::move(src);
  while (!pending.empty()) {
    IOpPtr n = std::move(pending.back());
    pending.pop_back();
    // Last owner: take its sources so its destructor has nothing to recurse
    // into. Shared nodes are left to their remaining owners.
    if (n.use_count() == 1) {
      for (auto &s : n->src)
        pending.push_back(std::move(s));
      n->src.clear();
    }
  }
}

size_t ComputationGraph::size() const { return computation.size(); }

void ComputationGraph::clear() {
  computation.clear();
  lowered.clear();
  interned.clear();
}
int ComputationGraph::print(const std::shared_ptr<Tensor> &t, int depth) {

  std::cout << "\r";
  std::string indent(depth * 2, ' ');
  std::cout << indent << "Tensor op=" << static_cast<int>(t->op)
            << " id=" << t->id << "\n";
  for (auto &s : t->src) {
    print(s, depth + 1);
  }
  return 0;
}
std::string dtype_to_str(Dtype dt) {
  switch (dt) {
  case Dtype::FLOAT:
    return "float";
  case Dtype::INT:
    return "int";
  default:
    return "unk";
  }
}
std::string shape_to_str(const std::vector<int> &shape) {
  std::string ret{"["};
  for (size_t i = 0; i < shape.size(); i++) {
    if (i > 0)
      ret += ",";
    ret += std::to_string(shape[i]);
  }
  return ret + "]";
}
std::string hash_node(const IOpPtr &node) {
  std::ostringstream oss;
  oss << std::to_string(node->id) << "_";
  oss << op_to_str(node->op) << "_";
  oss << dtype_to_str(node->dtype) << "_";
  if (node->op == Op::CONST || node->op == Op::PAD) {
    if (std::holds_alternative<float>(node->arg)) {
      oss << "f" << std::get<float>(node->arg) << "_";
    } else if (std::holds_alternative<int>(node->arg)) {
      oss << "i" << std::get<int>(node->arg) << "_";
    } else if (std::holds_alternative<std::string>(node->arg)) {
      oss << "s" << std::get<std::string>(node->arg) << "_";
    }
  }
  if (node->op == Op::REDUCE)
    oss << reduce_kind_to_str(node->reduction.kind)
        << shape_to_str(node->reduction.axes)
        << (node->reduction.keepdims ? "k" : "") << "_";
  if (node->op == Op::PERMUTE)
    oss << shape_to_str(node->permutation) << "_";
  if (has_axis(node->op))
    oss << "axis" << node->axis << "_";
  if (node->op == Op::SLICE || node->op == Op::PAD)
    oss << shape_to_str(node->starts) << shape_to_str(node->steps) << "_";
  if (node->op == Op::RAND)
    oss << "stream" << std::get<int>(node->arg) << "_";
  for (auto &s : node->src) {
    oss << "[" << hash_node(s) << "]";
  }

  return oss.str();
}

void hash_test(IOpPtr n) {
  std::string res = hash_node(n);
  std::cout << res << std::endl;
}

bool is_constant_expr(const IOpPtr &root) {
  std::unordered_set<const IOp *> visited;
  std::vector<const IOp *> stack{root.get()};
  while (!stack.empty()) {
    const IOp *n = stack.back();
    stack.pop_back();
    if (!n || !visited.insert(n).second)
      continue;
    if (n->op == Op::ARRAY)
      return false;
    for (auto &s : n->src)
      stack.push_back(s.get());
  }
  return true;
}

bool is_constant_expr(const IOpPtr &root,
                      std::unordered_map<const IOp *, bool> &memo) {
  if (!root)
    return true;
  // Post-order; second marks a node whose sources are already resolved.
  std::vector<std::pair<const IOp *, bool>> stack{{root.get(), false}};
  while (!stack.empty()) {
    auto [n, resolved] = stack.back();
    stack.pop_back();
    if (resolved) {
      bool constant = true;
      for (auto &s : n->src)
        constant = constant && (!s || memo.at(s.get()));
      memo[n] = constant;
      continue;
    }
    if (!n || memo.count(n))
      continue;
    if (n->op == Op::ARRAY) {
      memo[n] = false;
      continue;
    }
    // Provisional entry, so a cycle terminates instead of looping.
    memo[n] = true;
    stack.push_back({n, true});
    for (auto &s : n->src)
      stack.push_back({s.get(), false});
  }
  return memo.at(root.get());
}

// Structural identity for CSE. Floats are keyed by bit pattern so +0 and -0
// stay distinct, each ARRAY by the Tensor it reads, so two inputs never merge
// even when their contents are equal, and each REDUCE by its full spec.
// Sources must already be interned.
std::string intern_key(const IOpPtr &node) {
  std::ostringstream oss;
  oss << static_cast<int>(node->op) << ':' << static_cast<int>(node->dtype)
      << ':' << shape_to_str(node->shape) << ':';
  if (std::holds_alternative<float>(node->arg))
    oss << 'f' << std::bit_cast<uint32_t>(std::get<float>(node->arg));
  else if (std::holds_alternative<int>(node->arg))
    oss << 'i' << std::get<int>(node->arg);
  else {
    const auto &s = std::get<std::string>(node->arg);
    oss << 's' << s.size() << ':' << s;
  }
  if (node->op == Op::ARRAY)
    oss << '@'
        << (node->tensor ? static_cast<const void *>(node->tensor.get())
                         : static_cast<const void *>(node.get()));
  if (node->op == Op::REDUCE)
    oss << 'r' << static_cast<int>(node->reduction.kind)
        << shape_to_str(node->reduction.axes)
        << (node->reduction.keepdims ? 'k' : 'd');
  if (node->op == Op::PERMUTE)
    oss << 'p' << shape_to_str(node->permutation);
  if (has_axis(node->op))
    oss << 'x' << node->axis;
  if (node->op == Op::SLICE || node->op == Op::PAD)
    oss << 'w' << shape_to_str(node->starts) << shape_to_str(node->steps);
  for (auto &s : node->src)
    oss << '(' << static_cast<const void *>(s.get()) << ')';
  return oss.str();
}

IOpPtr intern(IOpPtr node, std::unordered_map<std::string, IOpPtr> &table) {
  return table.emplace(intern_key(node), node).first->second;
}

// Sources a Tensor op is lowered from; 0 for leaves and unsupported ops,
// which lower_node checks itself.
static size_t source_count(const Tensor &t) {
  switch (t.op) {
  case Op::SCATTER_ADD:
    return t.src.size() == 2 ? 2 : 3;
  case Op::WHERE:
  case Op::SCATTER:
    return 3;
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MATMUL:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::POW:
  case Op::GATHER:
    return 2;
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
  case Op::DETACH:
  case Op::SLICE:
  case Op::PAD:
  case Op::RAND:
    return 1;
  default:
    return 0;
  }
}

// from tensor to IOp. Uses an explicit stack (sources lowered left to right
// before their user) so expression depth is not bounded by the call stack.
IOpPtr ComputationGraph::lower(const std::shared_ptr<Tensor> &root) {
  if (!root)
    throw std::invalid_argument("cannot lower a null Tensor");
  std::unordered_set<const Tensor *> visiting;
  // second marks a Tensor whose sources have been lowered.
  std::vector<std::pair<std::shared_ptr<Tensor>, bool>> stack{{root, false}};
  while (!stack.empty()) {
    auto [t, resolved] = std::move(stack.back());
    stack.pop_back();
    if (!resolved && lowered.count(t.get()))
      continue;
    std::string where =
        op_to_str(t->op) + " tensor id " + std::to_string(t->id);
    if (!resolved && !visiting.insert(t.get()).second)
      throw std::invalid_argument("Tensor graph has a cycle through " + where);
    if (size_t n = source_count(*t); !resolved && n > 0) {
      if (t->src.size() != n)
        throw std::invalid_argument(where + " needs " + std::to_string(n) +
                                    " sources, has " +
                                    std::to_string(t->src.size()));
      stack.push_back({t, true});
      for (auto it = t->src.rbegin(); it != t->src.rend(); ++it) {
        if (!*it)
          throw std::invalid_argument(where + " has a null source");
        stack.push_back({*it, false});
      }
      continue;
    }
    lowered[t.get()] = lower_node(t, where);
    computation.push_back(t);
    visiting.erase(t.get());
  }
  return lowered.at(root.get());
}

static void check_recorded_shape(const std::shared_ptr<Tensor> &t,
                                 const std::vector<int> &shape,
                                 const std::string &where) {
  if (shape != t->shape)
    throw std::invalid_argument(where + " records shape " +
                                shape_to_str(t->shape) +
                                " but its operands produce " +
                                shape_to_str(shape));
}

// Builds and interns the IOp for t; its sources must already be lowered.
// Every public field is re-checked here because Tensors are mutable.
IOpPtr ComputationGraph::lower_node(const std::shared_ptr<Tensor> &t,
                                    const std::string &where) {
  auto node = std::make_shared<IOp>();
  node->op = t->op;
  node->dtype = Dtype::FLOAT;
  node->id = t->id;
  switch (t->op) {
  case Op::CONST:
    if (!t->src.empty() || !t->shape.empty())
      throw std::invalid_argument(where + " must be a scalar with no sources");
    if (!std::holds_alternative<float>(t->data))
      throw std::invalid_argument(where + " must hold a float value");
    node->arg = std::get<float>(t->data);
    break;
  case Op::ARRAY: {
    if (!t->src.empty())
      throw std::invalid_argument(where + " must have no sources");
    if (!std::holds_alternative<float *>(t->data) ||
        !std::get<float *>(t->data))
      throw std::invalid_argument(where + " has no data buffer");
    if (checked_numel(t->shape) != t->numel ||
        t->strides != contiguous_strides(t->shape))
      throw std::invalid_argument(where + " is not a contiguous row-major " +
                                  shape_to_str(t->shape) + " array");
    node->shape = t->shape;
    node->tensor = t;
    break;
  }
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::POW: {
    auto lhs = lowered.at(t->src[0].get());
    auto rhs = lowered.at(t->src[1].get());
    node->shape = broadcast_shape(lhs->shape, rhs->shape);
    check_recorded_shape(t, node->shape, where);
    node->src = {lhs, rhs};
    break;
  }
  case Op::WHERE: {
    auto condition = lowered.at(t->src[0].get());
    auto lhs = lowered.at(t->src[1].get());
    auto rhs = lowered.at(t->src[2].get());
    node->shape = broadcast_shape(condition->shape,
                                  broadcast_shape(lhs->shape, rhs->shape));
    check_recorded_shape(t, node->shape, where);
    node->src = {condition, lhs, rhs};
    break;
  }
  case Op::MATMUL: {
    auto lhs = lowered.at(t->src[0].get());
    auto rhs = lowered.at(t->src[1].get());
    node->shape = matmul_shape(lhs->shape, rhs->shape);
    check_recorded_shape(t, node->shape, where);
    node->src = {lhs, rhs};
    break;
  }
  case Op::GATHER:
  case Op::SCATTER:
  case Op::SCATTER_ADD: {
    for (const auto &s : t->src)
      node->src.push_back(lowered.at(s.get()));
    const auto &first = node->src[0]->shape, &second = node->src[1]->shape;
    try {
      if (t->op == Op::GATHER) {
        node->shape = gather_shape(first, second, t->axis);
      } else {
        if (t->axis < 0 || t->axis >= static_cast<int>(t->shape.size()))
          throw std::invalid_argument("axis " + std::to_string(t->axis) +
                                      " is out of range for its shape");
        node->shape = scatter_add_shape(first, second, t->axis, t->shape[t->axis]);
        if (node->src.size() == 3 && node->src[2]->shape != node->shape)
          throw std::invalid_argument("table " + shape_to_str(node->src[2]->shape) +
                                      " does not have the result's shape");
      }
    } catch (const std::invalid_argument &e) {
      throw std::invalid_argument(where + ": " + e.what());
    }
    check_recorded_shape(t, node->shape, where);
    node->axis = t->axis;
    break;
  }
  case Op::REDUCE: {
    auto operand = lowered.at(t->src[0].get());
    try {
      node->reduction = checked_reduce_spec(operand->shape, t->reduction);
    } catch (const std::invalid_argument &e) {
      throw std::invalid_argument(where + ": " + e.what());
    }
    node->shape = reduction_shape(operand->shape, node->reduction.axes,
                                  node->reduction.keepdims);
    check_recorded_shape(t, node->shape, where);
    // Reducing no axes is the identity, so later stages only ever see
    // REDUCE nodes that combine something.
    if (node->reduction.axes.empty())
      return operand;
    node->src = {operand};
    break;
  }
  case Op::EXP:
  case Op::LOG:
  case Op::SQRT:
  case Op::ABS:
  case Op::TANH:
  case Op::ERF:
  case Op::SIN:
  case Op::COS: {
    auto operand = lowered.at(t->src[0].get());
    node->shape = operand->shape;
    check_recorded_shape(t, node->shape, where);
    node->src = {operand};
    break;
  }
  case Op::DETACH: {
    auto operand = lowered.at(t->src[0].get());
    check_recorded_shape(t, operand->shape, where);
    return operand;
  }
  case Op::RAND: {
    auto seed = lowered.at(t->src[0].get());
    if (!seed->shape.empty())
      throw std::invalid_argument(where + " needs a scalar seed, not " +
                                  shape_to_str(seed->shape));
    checked_numel(t->shape);
    node->shape = t->shape;
    node->arg = std::bit_cast<int>(t->stream);
    node->src = {seed};
    break;
  }
  case Op::RESHAPE: {
    auto operand = lowered.at(t->src[0].get());
    if (checked_numel(t->shape) != checked_numel(operand->shape))
      throw std::invalid_argument(where + " cannot reshape " +
                                  shape_to_str(operand->shape) + " to " +
                                  shape_to_str(t->shape));
    if (t->shape == operand->shape)
      return operand;
    node->shape = t->shape;
    node->src = {operand};
    break;
  }
  case Op::PERMUTE: {
    auto operand = lowered.at(t->src[0].get());
    try {
      node->shape = permuted_shape(operand->shape, t->permutation);
    } catch (const std::invalid_argument &e) {
      throw std::invalid_argument(where + ": " + e.what());
    }
    check_recorded_shape(t, node->shape, where);
    bool identity = true;
    for (size_t d = 0; d < t->permutation.size(); d++)
      identity = identity && t->permutation[d] == static_cast<int>(d);
    if (identity)
      return operand;
    node->permutation = t->permutation;
    node->src = {operand};
    break;
  }
  case Op::SLICE:
  case Op::PAD: {
    auto operand = lowered.at(t->src[0].get());
    try {
      if (t->op == Op::SLICE)
        check_slice(operand->shape, t->starts, t->steps, t->shape);
      else
        check_pad(operand->shape, t->starts, t->shape);
    } catch (const std::invalid_argument &e) {
      throw std::invalid_argument(where + ": " + e.what());
    }
    // A window as large as its operand is the operand.
    if (t->shape == operand->shape)
      return operand;
    node->shape = t->shape;
    node->starts = t->starts;
    if (t->op == Op::SLICE)
      node->steps = t->steps;
    else
      node->arg = t->const_value;
    node->src = {operand};
    break;
  }
  case Op::EXPAND: {
    auto operand = lowered.at(t->src[0].get());
    if (broadcast_shape(operand->shape, t->shape) != t->shape)
      throw std::invalid_argument(where + " cannot expand " +
                                  shape_to_str(operand->shape) + " to " +
                                  shape_to_str(t->shape));
    if (t->shape == operand->shape)
      return operand;
    node->shape = t->shape;
    node->src = {operand};
    break;
  }
  default:
    throw std::invalid_argument("unsupported op in " + where +
                                "; generation supports ARRAY, CONST, ADD, "
                                "SUB, MUL, DIV, MINIMUM, MAXIMUM, CMPLT, "
                                "CMPEQ, WHERE, EXP, LOG, SQRT, ABS, TANH, ERF, "
                                "POW, SIN, COS, MATMUL, REDUCE, RESHAPE, PERMUTE, "
                                "EXPAND, DETACH, SLICE, PAD, GATHER, SCATTER, "
                                "SCATTER_ADD and RAND");
  }
  return intern(node, interned);
}

// Rules rebuild nodes instead of mutating them, and run on each node until no
// precondition holds, so a match always means a real rewrite.
static std::vector<IOpPtr>
apply_optimizations_forest(const std::vector<IOpPtr> &roots,
                           const std::vector<OptimizationRule> &rules,
                           const RewriteObserver &observer) {
  std::unordered_map<IOp *, IOpPtr> cache;
  std::unordered_set<IOp *> visiting;
  std::unordered_map<std::string, IOpPtr> table;

  // Explicit post-order stack, sources left to right; second marks a node
  // whose sources are already rewritten.
  std::vector<std::pair<IOpPtr, bool>> stack;
  for (auto it = roots.rbegin(); it != roots.rend(); ++it)
    stack.push_back({*it, false});
  while (!stack.empty()) {
    auto [node, resolved] = std::move(stack.back());
    stack.pop_back();
    if (!resolved) {
      if (!node)
        throw std::invalid_argument("cannot optimize a null IOp");
      if (cache.count(node.get()))
        continue;
      if (!visiting.insert(node.get()).second)
        throw std::invalid_argument("IOp graph has a cycle through " +
                                    op_to_str(node->op) + " id " +
                                    std::to_string(node->id));
      stack.push_back({node, true});
      for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
        stack.push_back({*it, false});
      continue;
    }

    auto new_node = std::make_shared<IOp>(*node);
    for (auto &s : new_node->src)
      s = cache.at(s.get());

    IOpPtr result = intern(new_node, table);
    for (bool changed = true; changed;) {
      changed = false;
      for (const auto &rule : rules) {
        if (rule.match(result)) {
          IOpPtr rewritten = intern(rule.rewrite(result), table);
          if (observer)
            observer({rule, *node, result, rewritten});
          result = std::move(rewritten);
          changed = true;
          break;
        }
      }
    }
    // A shape change anywhere would silently corrupt a REDUCE or MATMUL user.
    if (result->shape != node->shape)
      throw std::logic_error("optimizer changed the shape of " +
                             op_to_str(node->op) + " id " +
                             std::to_string(node->id) + " from " +
                             shape_to_str(node->shape) + " to " +
                             shape_to_str(result->shape));

    visiting.erase(node.get());
    cache[node.get()] = result;
  }
  std::vector<IOpPtr> result;
  result.reserve(roots.size());
  for (const auto &root : roots)
    result.push_back(cache.at(root.get()));
  return result;
}

IOpPtr apply_optimizations(IOpPtr root,
                           const std::vector<OptimizationRule> &rules,
                           const RewriteObserver &observer) {
  return apply_optimizations_forest({std::move(root)}, rules, observer).front();
}

static bool is_binary(const IOpPtr &n, Op op) {
  return n->op == op && n->src.size() == 2 && n->src[0] && n->src[1];
}
static bool is_float_const(const IOpPtr &x) {
  return x->op == Op::CONST && std::holds_alternative<float>(x->arg);
}
// Bitwise, so -0.0f never matches 0.0f.
static bool is_float_const(const IOpPtr &x, float value) {
  return is_float_const(x) && std::bit_cast<uint32_t>(std::get<float>(x->arg)) ==
                                  std::bit_cast<uint32_t>(value);
}
// Replacing n by an operand is only valid if the output shape survives.
static bool same_shape(const IOpPtr &n, const IOpPtr &x) {
  return n->shape == x->shape;
}

// Every rule below is exact under IEEE-754 binary32 (round to nearest), for
// NaN, infinities and signed zero. x*0, x-x and x+(+0) are not, so they are
// deliberately absent.
OptimizationRule const_fold = {
    "const_fold",
    [](IOpPtr n) {
      return (is_binary(n, Op::ADD) || is_binary(n, Op::SUB) ||
              is_binary(n, Op::MUL) || is_binary(n, Op::DIV)) &&
             is_float_const(n->src[0]) && is_float_const(n->src[1]);
    },
    [](IOpPtr n) {
      float a = std::get<float>(n->src[0]->arg);
      float b = std::get<float>(n->src[1]->arg);
      float res;
      switch (n->op) {
      case Op::ADD:
        res = a + b;
        break;
      case Op::MUL:
        res = a * b;
        break;
      case Op::SUB:
        res = a - b;
        break;
      default:
        res = a / b;
        break;
      }
      auto folded = std::make_shared<IOp>();
      folded->op = Op::CONST;
      folded->dtype = Dtype::FLOAT;
      folded->arg = res;
      folded->id = n->id;
      folded->shape = n->shape;
      return folded;
    }};

OptimizationRule mul_one = {
    "mul_one",
    [](IOpPtr n) {
      return is_binary(n, Op::MUL) &&
             ((is_float_const(n->src[1], 1.0f) && same_shape(n, n->src[0])) ||
              (is_float_const(n->src[0], 1.0f) && same_shape(n, n->src[1])));
    },
    [](IOpPtr n) {
      bool rhs_one = is_float_const(n->src[1], 1.0f) && same_shape(n, n->src[0]);
      return rhs_one ? n->src[0] : n->src[1];
    }};

OptimizationRule div_one = {
    "div_one",
    [](IOpPtr n) {
      return is_binary(n, Op::DIV) && is_float_const(n->src[1], 1.0f) &&
             same_shape(n, n->src[0]);
    },
    [](IOpPtr n) { return n->src[0]; }};

// x + (-0) == x for every x; x + (+0) turns -0 into +0.
OptimizationRule add_zero = {
    "add_zero",
    [](IOpPtr n) {
      return is_binary(n, Op::ADD) &&
             ((is_float_const(n->src[1], -0.0f) && same_shape(n, n->src[0])) ||
              (is_float_const(n->src[0], -0.0f) && same_shape(n, n->src[1])));
    },
    [](IOpPtr n) {
      bool rhs_zero =
          is_float_const(n->src[1], -0.0f) && same_shape(n, n->src[0]);
      return rhs_zero ? n->src[0] : n->src[1];
    }};

// x - (+0) == x + (-0) == x.
OptimizationRule sub_zero = {
    "sub_zero",
    [](IOpPtr n) {
      return is_binary(n, Op::SUB) && is_float_const(n->src[1], 0.0f) &&
             same_shape(n, n->src[0]);
    },
    [](IOpPtr n) { return n->src[0]; }};

// 2*x and x+x round the same exact value, including overflow and -0.
OptimizationRule times_two = {
    "times_two",
    [](IOpPtr n) {
      return is_binary(n, Op::MUL) && (is_float_const(n->src[0], 2.0f) ||
                                       is_float_const(n->src[1], 2.0f));
    },
    [](IOpPtr n) {
      IOpPtr x = is_float_const(n->src[1], 2.0f) ? n->src[0] : n->src[1];
      auto sum = std::make_shared<IOp>(*n);
      sum->op = Op::ADD;
      sum->src = {x, x};
      return sum;
    }};

std::vector<OptimizationRule> optimization_rules = {
    const_fold, mul_one, div_one, add_zero, sub_zero, times_two,
};
void ComputationGraph::optimize(IOpPtr &root, const RewriteObserver &observer) {
  if (!root)
    throw std::invalid_argument("cannot optimize a null IOp");
  auto shape = root->shape;
  root = apply_optimizations(root, optimization_rules, observer);
  if (root->shape != shape)
    throw std::logic_error("optimizer changed output shape from " +
                           shape_to_str(shape) + " to " +
                           shape_to_str(root->shape));
}
void ComputationGraph::optimize_forest(std::vector<IOpPtr> &roots,
                                      const RewriteObserver &observer) {
  auto optimized = apply_optimizations_forest(roots, optimization_rules, observer);
  for (size_t i = 0; i < roots.size(); ++i)
    if (optimized[i]->shape != roots[i]->shape)
      throw std::logic_error("optimizer changed output shape from " +
                             shape_to_str(roots[i]->shape) + " to " +
                             shape_to_str(optimized[i]->shape));
  roots = std::move(optimized);
}
void ComputationGraph::analyze_graph(
    IOp *node, std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache) {
  if (cache.find(node) != cache.end())
    return;

  int id = (int)cache.size();
  cache[node] = {id, 0, false};

  for (auto &child : node->src) {
    analyze_graph(child.get(), cache);
    std::get<1>(cache[child.get()])++;
  }
}

std::string ComputationGraph::pretty_print(
    IOp *x, std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache,
    int d) {
  auto &entry = cache[x];
  int id = std::get<0>(entry);
  int refcount = std::get<1>(entry);
  bool &printed = std::get<2>(entry);

  if (printed)
    return std::string(d, ' ') + "x" + std::to_string(id);

  printed = true;

  std::string out(d, ' ');
  if (refcount > 1)
    out += "x" + std::to_string(id) + ":=";

  out += "IOp(" + op_to_str(x->op) + ", " + dtype_to_str(x->dtype) + ", " +
         shape_to_str(x->shape);
  if (x->op == Op::REDUCE)
    out += ", " + reduce_kind_to_str(x->reduction.kind) + " axes=" +
           shape_to_str(x->reduction.axes) +
           (x->reduction.keepdims ? " keepdims" : "");
  if (x->op == Op::PERMUTE)
    out += ", order=" + shape_to_str(x->permutation);
  if (has_axis(x->op))
    out += ", axis=" + std::to_string(x->axis);
  if (x->op == Op::SLICE || x->op == Op::PAD)
    out += ", starts=" + shape_to_str(x->starts);
  if (x->op == Op::SLICE)
    out += " steps=" + shape_to_str(x->steps);
  if (std::holds_alternative<float>(x->arg))
    out += ", arg=" + std::to_string(std::get<float>(x->arg));
  else if (std::holds_alternative<std::string>(x->arg))
    out += ", arg=" + std::get<std::string>(x->arg);
  else if (std::holds_alternative<int>(x->arg))
    out += ", arg=" + std::to_string(std::get<int>(x->arg));
  if (!x->src.empty()) {
    out += ", src=(";
    for (size_t i = 0; i < x->src.size(); i++) {
      if (i > 0)
        out += ",";
      out += "\n" + pretty_print(x->src[i].get(), cache, d + 2);
    }
    out += ")";
  }
  out += ")";
  return out;
}

std::string ComputationGraph::pretty_print(IOp *root) {
  // node -> (display id, reference count, already printed)
  std::unordered_map<IOp *, std::tuple<int, int, bool>> cache;
  analyze_graph(root, cache);
  return pretty_print(root, cache, 0);
}
