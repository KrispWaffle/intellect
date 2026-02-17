#ifndef GRAPH_HPP
#define GRAPH_HPP

#include "tensor.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

enum class Op;

enum class Dtype { FLOAT };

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
};
using OptRule = std::function<IOpPtr(IOpPtr)>;
struct OptimizationRule {
  std::string name;
  std::function<bool(IOpPtr)> match;
  OptRule rewrite;
};
class ComputationGraph {
public:
  std::vector<std::shared_ptr<Tensor>> computation;
  std::unordered_map<int, IOpPtr> lowered;
  size_t size() const;
  void clear();
  int print(const std::shared_ptr<Tensor> &t, int depth = 0);
  IOpPtr lower(const std::shared_ptr<Tensor> &t);
  std::string pretty_print(IOp *root);
  std::string
  pretty_print(IOp *x,
               std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache,
               int d);
  void optimize(IOpPtr &root);
  void
  analyze_graph(IOp *node,
                std::unordered_map<IOp *, std::tuple<int, int, bool>> &cache);
};
void hash_test(IOpPtr n);
std::string op_to_str(Op op);
#endif