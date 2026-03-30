#include "linearize.hpp"
static std::string dtype_str(Dtype dt) {
  return (dt == Dtype::FLOAT) ? "float" : "unk";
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

void Linearizer::collect_buffers(IOpPtr node, std::vector<IOpPtr> &buffers,
                                 std::unordered_map<IOp *, bool> &visited) {
  if (!node || visited.count(node.get()))
    return;
  visited[node.get()] = true;

  if (node->op == Op::ARRAY) {
    buffers.push_back(node);
    return;
  }

  for (auto &child : node->src) {
    collect_buffers(child, buffers, visited);
  }
}

IOpPtr Linearizer::emit_expr(IOpPtr node) {
  if (!node)
    return nullptr;

  if (node->op != Op::ARRAY) {
    auto it = expr_cache.find(node.get());
    if (it != expr_cache.end())
      return it->second;
  }

  IOpPtr result = nullptr;

  switch (node->op) {
  case Op::CONST: {
    result = emit(Op::CONST, Dtype::FLOAT, node->arg);
    break;
  }
  case Op::ARRAY: {
    auto git = cache.find(node.get());
    if (git != cache.end()) {
      result = emit(Op::LOAD, Dtype::FLOAT);
      result->src.push_back(git->second);
      result->src.push_back(loop_var);
    } else {
      result = emit(Op::CONST, Dtype::FLOAT, 0.0f);
    }
    break;
  }
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV: {
    auto lhs = emit_expr(node->src[0]);
    auto rhs = emit_expr(node->src[1]);
    result = emit(node->op, Dtype::FLOAT);
    result->src.push_back(lhs);
    result->src.push_back(rhs);
    break;
  }
  default:
    result = emit(Op::CONST, Dtype::FLOAT, 0.0f);
    break;
  }

  expr_cache[node.get()] = result;
  return result;
}

void Linearizer::linearize(IOpPtr root) {
  iops.clear();
  cache.clear();
  expr_cache.clear();
  next_id = 0;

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

  int numel = 1;
  if (!root->shape.empty()) {
    for (int s : root->shape)
      numel *= s;
  } else if (!input_buffers.empty() && !input_buffers[0]->shape.empty()) {
    for (int s : input_buffers[0]->shape)
      numel *= s;
  }

  bool needs_loop = (numel > 1);

  if (needs_loop) {
    auto bound = emit(Op::CONST, Dtype::FLOAT, numel);
    loop_var = emit(Op::LOOP, Dtype::FLOAT, 0);
    loop_var->src.push_back(bound);
  } else {
    loop_var = emit(Op::CONST, Dtype::FLOAT, 0);
  }

  auto value = emit_expr(root);

  auto store = emit(Op::STORE, Dtype::FLOAT);
  store->src.push_back(out_global);
  store->src.push_back(loop_var);
  store->src.push_back(value);

  if (needs_loop) {
    emit(Op::ENDLOOP, Dtype::FLOAT);
  }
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
