#ifndef LINEARIZE_HPP
#define LINEARIZE_HPP

#include <cassert>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include "graph.hpp"

class Linearizer {
public:
  std::vector<IOpPtr> iops;
  std::vector<IOpPtr> buffers; // the order of input buffers (buf0, buf1...)

  // Flattens the expression at root into the IOps of one kernel. Throws on
  // graphs outside the float32 elementwise subset. Nonempty outputs get
  // exactly one INT loop over numel; empty outputs only DEFINE_GLOBALs.
  void linearize(IOpPtr root);

  std::string pretty_print() const;

private:
  int next_id = 0;
  std::unordered_map<IOp *, IOpPtr> cache; // ARRAY node → DEFINE_GLOBAL
  std::unordered_map<IOp *, IOpPtr> expr_cache;
  IOpPtr loop_var;

  IOpPtr emit(Op op, Dtype dt, std::variant<float, std::string, int> arg = 0);
  IOpPtr emit_expr(IOpPtr node);

  int alloc_id() { return next_id++; }

  void collect_buffers(IOpPtr root, std::vector<IOpPtr> &buffers,
                       std::unordered_map<IOp *, bool> &visited);
  // state: false while on the DFS stack (cycle), true once checked
  void validate(const IOpPtr &root, const std::vector<int> &out_shape,
                std::unordered_map<IOp *, bool> &state);
  void validate_node(const IOpPtr &node, const std::string &where,
                     const std::vector<int> &out_shape);
};

#endif
