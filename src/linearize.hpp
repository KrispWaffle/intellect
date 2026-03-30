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


// Linearizer: Converts IOp tree → flat IOp list

class Linearizer {
public:
  std::vector<IOpPtr> iops; // the linearized program
  std::vector<IOpPtr> buffers; // the order of input buffers (buf0, buf1...)

  // Linearize a computation: inputs are the leaf ARRAY nodes, root is the
  // expression The result is a flat list of IOps that form a kernel
  void linearize(IOpPtr root);

  std::string pretty_print() const;

private:
  int next_id = 0;
  std::unordered_map<IOp *, IOpPtr> cache; // ARRAY node → DEFINE_GLOBAL
  std::unordered_map<IOp *, IOpPtr>
      expr_cache;            
  std::vector<IOpPtr> locals; // track local iops for cleanup if needed
  IOpPtr loop_var;            // current loop index variable

  IOpPtr emit(Op op, Dtype dt, std::variant<float, std::string, int> arg = 0);
  IOpPtr emit_expr(IOpPtr node);

  int alloc_id() { return next_id++; }

  // Find all leaf buffers in the expression tree
  void collect_buffers(IOpPtr node, std::vector<IOpPtr> &buffers,
                       std::unordered_map<IOp *, bool> &visited);
};

#endif
