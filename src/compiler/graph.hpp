#ifndef GRAPH_HPP
#define GRAPH_HPP

#include "frontend/tensor.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <source_location>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

enum class Op;

enum class Dtype { FLOAT, INT };

struct Tensor;
struct IOp;
using IOpPtr = std::shared_ptr<IOp>;
using Args = std::variant<float, std::string, int>;
struct IOp {
  Op op;
  Dtype dtype;
  Args arg{"NONE"};
  int id{};
  std::vector<IOpPtr> src{};
  std::vector<int> shape{};
  std::shared_ptr<const Tensor> tensor{}; // ARRAY: the input it reads
  // REDUCE: axes normalized and nonempty (lower() turns an empty-axes REDUCE
  // into its source).
  ReduceSpec reduction{};
  std::vector<int> permutation{};
  int axis = 0; // GATHER, SCATTER and SCATTER_ADD: normalized table axis
  // SLICE and PAD windows, as on Tensor. PAD keeps its fill in arg.
  std::vector<int> starts{}, steps{};
  // Releases sole-owned sources iteratively so deep chains cannot overflow
  // the stack through nested shared_ptr destructors.
  ~IOp();
};
// rewrite returns the node that replaces its argument, or nullptr when the
// rule does not apply. It must not modify its argument, whose sources are
// already optimized. Only the returned node is offered to the rules again, so
// a rule must not build nodes beneath it that would need rewriting themselves.
struct OptimizationRule {
  std::string name;
  std::function<IOpPtr(const IOpPtr &)> rewrite;
  // For a reader: what the rule matches and what it puts there. The viz
  // viewer shows it, and where the rule is written, with each rewrite.
  std::string pattern = {};
  std::source_location where = std::source_location::current();
};
// One rule application during optimize(). original is the node of the input
// graph being rewritten; before and after belong to the graph being built.
struct RewriteEvent {
  const OptimizationRule &rule;
  const IOp &original;
  const IOpPtr &before;
  const IOpPtr &after;
};
using RewriteObserver = std::function<void(const RewriteEvent &)>;
IOpPtr apply_optimizations(IOpPtr root,
                           const std::vector<OptimizationRule> &rules,
                           const RewriteObserver &observer = {});
// Lowering caches belong to one graph instance; use a fresh graph (or clear())
// after mutating any Tensor that was already lowered.
class ComputationGraph {
public:
  // Every Tensor in lowered, retained so a key's address cannot be reused by
  // a new Tensor while its entry is cached.
  std::vector<std::shared_ptr<Tensor>> computation;
  std::unordered_map<const Tensor *, IOpPtr> lowered;
  std::unordered_map<std::string, IOpPtr> interned;
  size_t size() const;
  void clear();
  // print, pretty_print and analyze_graph are recursive debugging aids for
  // shallow graphs (a few thousand levels at most); generate() never calls
  // them. lower and optimize handle any depth.
  int print(const std::shared_ptr<Tensor> &t, int depth = 0);
  IOpPtr lower(const std::shared_ptr<Tensor> &t);
  std::string pretty_print(IOp *root);
  std::string
  pretty_print(IOp *x,
               std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache,
               int d);
  // observer, when set, sees every rule application in order.
  void optimize(IOpPtr &root, const RewriteObserver &observer = {});
  // Optimizes an ordered forest with one rewrite cache and interning table,
  // retaining shared nodes across roots. Visits roots and sources in order;
  // a shared node is rewritten once. Replaces roots only after all succeed,
  // without mutating the input graphs. An empty forest is a no-op.
  void optimize_forest(std::vector<IOpPtr> &roots,
                       const RewriteObserver &observer = {});
  void
  analyze_graph(IOp *node,
                std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache);

private:
  IOpPtr lower_node(const std::shared_ptr<Tensor> &t, const std::string &where);
};
void hash_test(IOpPtr n);
std::string op_to_str(Op op);
std::string reduce_kind_to_str(ReduceKind kind);
std::string dtype_to_str(Dtype dt);
std::string shape_to_str(const std::vector<int> &shape);
bool is_constant_expr(const IOpPtr &node);
// Same answer, memoized across calls that share memo so repeated checks over
// one DAG stay linear.
bool is_constant_expr(const IOpPtr &node,
                      std::unordered_map<const IOp *, bool> &memo);
std::string intern_key(const IOpPtr &node);
IOpPtr intern(IOpPtr node, std::unordered_map<std::string, IOpPtr> &table);
#endif
