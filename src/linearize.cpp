#include "linearize.hpp"
#include <stdexcept>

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

void Linearizer::validate(const IOpPtr &root, const std::vector<int> &out_shape,
                          std::unordered_map<IOp *, bool> &state) {
  std::unordered_map<const IOp *, bool> constant;
  // Explicit DFS stack; second marks a binary node whose sources are checked.
  std::vector<std::pair<IOpPtr, bool>> stack{{root, false}};
  while (!stack.empty()) {
    auto [node, resolved] = std::move(stack.back());
    stack.pop_back();
    if (!node)
      throw std::invalid_argument("IOp graph contains a null node");
    std::string where =
        op_to_str(node->op) + " id " + std::to_string(node->id);
    if (resolved) {
      auto &lhs = node->src[0];
      auto &rhs = node->src[1];
      bool differ = lhs->shape != rhs->shape;
      if (elementwise_shape(lhs->shape,
                            differ && lhs->shape.empty() &&
                                is_constant_expr(lhs, constant),
                            rhs->shape,
                            differ && rhs->shape.empty() &&
                                is_constant_expr(rhs, constant)) !=
          node->shape)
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
    validate_node(node, where, out_shape);
    if (node->op == Op::ARRAY || node->op == Op::CONST) {
      state[node.get()] = true;
      continue;
    }
    stack.push_back({node, true});
    stack.push_back({node->src[1], false});
    stack.push_back({node->src[0], false});
  }
}

// Checks that need nothing from the node's sources.
void Linearizer::validate_node(const IOpPtr &node, const std::string &where,
                               const std::vector<int> &out_shape) {
  if (node->dtype != Dtype::FLOAT)
    throw std::invalid_argument(where + " must have dtype float");

  switch (node->op) {
  case Op::CONST:
    if (!node->src.empty() || !node->shape.empty() ||
        !std::holds_alternative<float>(node->arg))
      throw std::invalid_argument(where +
                                  " must be a scalar float with no sources");
    break;
  case Op::ARRAY:
    if (!node->src.empty())
      throw std::invalid_argument(where + " must have no sources");
    checked_numel(node->shape);
    // Every input is read with the output's flat index.
    if (node->shape != out_shape)
      throw std::invalid_argument(where + " has shape " +
                                  shape_to_str(node->shape) +
                                  " but the output has shape " +
                                  shape_to_str(out_shape));
    break;
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
    if (node->src.size() != 2)
      throw std::invalid_argument(where + " needs 2 sources, has " +
                                  std::to_string(node->src.size()));
    break;
  default:
    throw std::invalid_argument("unsupported op in " + where +
                                "; elementwise kernels support ARRAY, CONST, "
                                "ADD, SUB, MUL and DIV");
  }
}

// Post-order with an explicit stack: operands are emitted left to right before
// their user. Every ARRAY use gets its own LOAD; other nodes are emitted once.
IOpPtr Linearizer::emit_expr(IOpPtr root) {
  struct Frame {
    IOp *node;
    size_t next; // operands already visited
  };
  std::vector<Frame> frames;
  std::vector<IOpPtr> values;
  auto visit = [&](const IOpPtr &node) {
    if (node->op != Op::ARRAY) {
      auto it = expr_cache.find(node.get());
      if (it != expr_cache.end()) {
        values.push_back(it->second);
        return;
      }
    }
    IOpPtr result;
    switch (node->op) {
    case Op::CONST:
      result = emit(Op::CONST, Dtype::FLOAT, node->arg);
      break;
    case Op::ARRAY: {
      auto git = cache.find(node.get());
      if (git == cache.end())
        throw std::logic_error("ARRAY id " + std::to_string(node->id) +
                               " has no DEFINE_GLOBAL");
      result = emit(Op::LOAD, Dtype::FLOAT);
      result->src.push_back(git->second);
      result->src.push_back(loop_var);
      break;
    }
    case Op::ADD:
    case Op::SUB:
    case Op::MUL:
    case Op::DIV:
      frames.push_back({node.get(), 0});
      return;
    default:
      throw std::logic_error("cannot emit " + op_to_str(node->op));
    }
    expr_cache[node.get()] = result;
    values.push_back(result);
  };

  visit(root);
  while (!frames.empty()) {
    IOp *node = frames.back().node;
    if (frames.back().next < 2) {
      visit(node->src[frames.back().next++]);
      continue;
    }
    frames.pop_back();
    IOpPtr rhs = std::move(values.back());
    values.pop_back();
    IOpPtr lhs = std::move(values.back());
    values.pop_back();
    IOpPtr result = emit(node->op, Dtype::FLOAT);
    result->src.push_back(lhs);
    result->src.push_back(rhs);
    expr_cache[node] = result;
    values.push_back(result);
  }
  return values.back();
}

void Linearizer::linearize(IOpPtr root) {
  iops.clear();
  buffers.clear();
  cache.clear();
  expr_cache.clear();
  locals.clear();
  loop_var = nullptr;
  next_id = 0;

  if (!root)
    throw std::invalid_argument("cannot linearize a null IOp");
  int numel = checked_numel(root->shape);
  std::unordered_map<IOp *, bool> state;
  validate(root, root->shape, state);

  std::vector<IOpPtr> input_buffers;
  std::unordered_map<IOp *, bool> visited;
  collect_buffers(root, input_buffers, visited);

  // Store the input ordering so runtimes know what to pass
  buffers = input_buffers;

  int buf_idx = 0;
  for (auto &buf : input_buffers) {
    auto g = emit(Op::DEFINE_GLOBAL, Dtype::FLOAT, buf_idx);
    cache[buf.get()] = g;
    buf_idx++;
  }

  auto out_global = emit(Op::DEFINE_GLOBAL, Dtype::FLOAT, buf_idx);

  if (numel == 0)
    return;

  auto bound = emit(Op::CONST, Dtype::INT, numel);
  loop_var = emit(Op::LOOP, Dtype::INT, 0);
  loop_var->src.push_back(bound);

  auto value = emit_expr(root);

  auto store = emit(Op::STORE, Dtype::FLOAT);
  store->src.push_back(out_global);
  store->src.push_back(loop_var);
  store->src.push_back(value);

  emit(Op::ENDLOOP, Dtype::FLOAT);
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
