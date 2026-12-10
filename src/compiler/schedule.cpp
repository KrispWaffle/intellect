#include "compiler/schedule.hpp"
#include "compiler/recipe.hpp"
#include "compiler/schedule_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace schedule_detail {
bool is_leaf(const IOp &node) {
  return node.op == Op::ARRAY || node.op == Op::CONST;
}

bool is_elementwise(const IOp &node) {
  switch (node.op) {
  case Op::EXP: case Op::LOG: case Op::SQRT: case Op::ABS: case Op::TANH: case Op::ERF:
  case Op::SIN: case Op::COS:
  case Op::ADD: case Op::SUB: case Op::MUL: case Op::DIV: case Op::MINIMUM:
  case Op::MAXIMUM: case Op::CMPLT: case Op::CMPEQ: case Op::POW: case Op::WHERE:
  case Op::RAND:
    return true;
  default:
    return false;
  }
}

bool calls_math_function(const IOp &node) {
  switch (node.op) {
  case Op::EXP: case Op::LOG: case Op::TANH: case Op::ERF:
  case Op::POW: case Op::SIN: case Op::COS:
    return true;
  default:
    return false;
  }
}

bool calls_math_function(const IOp &value, const std::unordered_set<const IOp *> &stored) {
  std::vector<const IOp *> pending{&value};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const IOp *n = pending.back();
    pending.pop_back();
    if (!seen.insert(n).second || is_leaf(*n) || stored.count(n))
      continue;
    if (calls_math_function(*n))
      return true;
    for (const auto &source : n->src)
      pending.push_back(source.get());
  }
  return false;
}

bool contiguous_reduction(const IOp &reduce) {
  const auto &shape = reduce.src[0]->shape;
  const auto &axes = reduce.reduction.axes;
  if (axes.empty()) return false;
  for (size_t q = 1; q < axes.size(); q++)
    if (axes[q] != axes[q - 1] + 1) return false;
  for (size_t d = axes.back() + 1; d < shape.size(); d++)
    if (shape[d] != 1) return false;
  return true;
}

bool transposed_view(const IOpPtr &operand) {
  const auto view = strided_view(operand);
  if (!view)
    return false;
  const auto dense = contiguous_strides(operand->shape);
  for (size_t d = 0; d < dense.size(); d++)
    if (operand->shape[d] != 1 && view->strides[d] != dense[d])
      return true;
  return false;
}

bool is_scatter_stage(const StagePlan &stage) {
  return stage.compute && stage.compute == stage.value &&
         (stage.compute->op == Op::SCATTER || stage.compute->op == Op::SCATTER_ADD) &&
         checked_numel(stage.value->shape) > 0;
}

StageSchedule thread_blocks(int threads) {
  StageSchedule schedule;
  schedule.transforms.push_back({TransformKind::Local, 0, threads});
  return schedule;
}
}

namespace {
using namespace schedule_detail;

bool needs_stage(const IOp &node) {
  return node.op == Op::MATMUL || has_axis(node.op) || node.op == Op::CUDA_OP ||
         (node.op == Op::REDUCE && !node.reduction.axes.empty());
}

bool inline_operand(const IOp &compute, const IOp &operand) {
  return has_axis(compute.op) && broadcast_constant(operand);
}

bool is_movement(const IOp &node) {
  return node.op == Op::RESHAPE || node.op == Op::PERMUTE;
}

bool is_remap(const IOp &node) {
  return is_movement(node) || node.op == Op::SLICE || node.op == Op::PAD;
}

constexpr int cuda_row_min_columns = 32;
constexpr int cuda_row_max_columns = 4096;
constexpr size_t cuda_row_max_reductions = 4;

bool row_reduction(const IOp &node) {
  if (node.op != Op::REDUCE || !node.reduction.keepdims)
    return false;
  const auto &shape = node.src[0]->shape;
  const int rank = static_cast<int>(shape.size());
  return rank >= 2 && node.reduction.axes == std::vector<int>{rank - 1} &&
         shape.back() >= cuda_row_min_columns && shape.back() <= cuda_row_max_columns &&
         element_count(shape) > 0;
}

using RowReductions = std::unordered_set<const IOp *>;

struct GraphInfo {
  std::vector<IOpPtr> order;
  std::vector<IOpPtr> inputs;
  std::unordered_map<const IOp *, size_t> consumers;
};

std::vector<const IOp *> distinct_sources(const IOp &node) {
  std::vector<const IOp *> sources;
  for (const auto &s : node.src)
    if (std::find(sources.begin(), sources.end(), s.get()) == sources.end())
      sources.push_back(s.get());
  return sources;
}

std::unordered_map<const IOp *, size_t> count_consumers(std::span<const IOpPtr> roots,
                                                        const std::vector<IOpPtr> &order) {
  std::unordered_map<const IOp *, size_t> consumers;
  for (const auto &node : order)
    for (const auto *source : distinct_sources(*node))
      ++consumers[source];
  for (const auto &root : roots)
    ++consumers[root.get()];
  return consumers;
}

void check_backend(genType backend) {
  if (backend != genType::C && backend != genType::LLVM &&
      backend != genType::ASM && backend != genType::CUDA && backend != genType::WGSL)
    throw std::invalid_argument("plan has an unsupported backend");
}

void validate_node(const IOp &node, const std::string &where) {
  if (node.dtype != Dtype::FLOAT)
    throw std::invalid_argument(where + " must have dtype float");
  element_count(node.shape);
  size_t arity = 2;
  switch (node.op) {
  case Op::CONST:
    if (!node.src.empty() || !node.shape.empty() ||
        !std::holds_alternative<float>(node.arg))
      throw std::invalid_argument(where +
                                  " must be a scalar float with no sources");
    return;
  case Op::ARRAY:
    if (!node.src.empty())
      throw std::invalid_argument(where + " must have no sources");
    checked_numel(node.shape);
    return;
  case Op::RAND:
    if (!std::holds_alternative<int>(node.arg))
      throw std::invalid_argument(where + " must have an int stream");
    arity = 1;
    break;
  case Op::CUDA_OP:
    if (!node.cuda_op)
      throw std::invalid_argument(where + " has no CudaOp");
    arity = node.src.size();
    break;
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
  case Op::SLICE:
  case Op::PAD:
    arity = 1;
    break;
  case Op::WHERE:
  case Op::SCATTER:
  case Op::SCATTER_ADD:
    arity = 3;
    break;
  case Op::ADD:
  case Op::SUB:
  case Op::MUL:
  case Op::DIV:
  case Op::MINIMUM:
  case Op::MAXIMUM:
  case Op::CMPLT:
  case Op::CMPEQ:
  case Op::POW:
  case Op::MATMUL:
  case Op::GATHER:
    break;
  default:
    throw std::invalid_argument("unsupported op in " + where +
                                "; kernels support ARRAY, CONST, ADD, SUB, "
                                "MUL, DIV, MINIMUM, MAXIMUM, CMPLT, CMPEQ, WHERE, "
                                "EXP, LOG, SQRT, ABS, TANH, ERF, POW, SIN, COS, "
                                "REDUCE, MATMUL, RESHAPE, PERMUTE, EXPAND, SLICE, "
                                "PAD, GATHER, SCATTER, SCATTER_ADD, RAND and CUDA_OP");
  }
  if (node.src.size() != arity)
    throw std::invalid_argument(where + " needs " + std::to_string(arity) +
                                " sources, has " +
                                std::to_string(node.src.size()));
  for (const auto &s : node.src)
    if (!s)
      throw std::invalid_argument(where + " has a null source");
}

void validate_result(const IOp &node, const std::string &where) {
  std::vector<int> expect;
  try {
    if (node.op == Op::REDUCE) {
      const auto &in = node.src[0]->shape;
      ReduceSpec spec = checked_reduce_spec(in, node.reduction);
      if (spec.axes != node.reduction.axes)
        throw std::invalid_argument("axes are not normalized");
      expect = reduction_shape(in, spec.axes, spec.keepdims);
    } else if (node.op == Op::MATMUL) {
      expect = matmul_shape(node.src[0]->shape, node.src[1]->shape);
    } else if (node.op == Op::GATHER) {
      expect = gather_shape(node.src[0]->shape, node.src[1]->shape, node.axis);
    } else if (node.op == Op::SCATTER || node.op == Op::SCATTER_ADD) {
      if (gather_shape(node.src[2]->shape, node.src[0]->shape, node.axis) !=
          node.src[1]->shape)
        throw std::invalid_argument("values do not have the shape gather gives for these ids");
      expect = node.src[2]->shape;
    } else if (node.op == Op::EXP || node.op == Op::LOG ||
               node.op == Op::SQRT || node.op == Op::ABS || node.op == Op::TANH ||
               node.op == Op::ERF || node.op == Op::SIN || node.op == Op::COS) {
      expect = node.src[0]->shape;
    } else if (node.op == Op::RESHAPE) {
      if (element_count(node.shape) != element_count(node.src[0]->shape))
        throw std::invalid_argument("reshape changes the element count");
      expect = node.shape;
    } else if (node.op == Op::PERMUTE) {
      expect = permuted_shape(node.src[0]->shape, node.permutation);
    } else if (node.op == Op::EXPAND) {
      expect = broadcast_shape(node.src[0]->shape, node.shape);
    } else if (node.op == Op::SLICE) {
      check_slice(node.src[0]->shape, node.starts, node.steps, node.shape);
      expect = node.shape;
    } else if (node.op == Op::PAD) {
      check_pad(node.src[0]->shape, node.starts, node.shape);
      if (!node.steps.empty() || !std::holds_alternative<float>(node.arg))
        throw std::invalid_argument("pad needs a float fill and no steps");
      expect = node.shape;
    } else if (node.op == Op::RAND) {
      if (!node.src[0]->shape.empty())
        throw std::invalid_argument("seed is not a scalar");
      expect = node.shape;
    } else if (node.op == Op::CUDA_OP) {
      expect = node.shape;
    } else if (node.op == Op::WHERE) {
      expect = broadcast_shape(node.src[0]->shape,
                               broadcast_shape(node.src[1]->shape,
                                               node.src[2]->shape));
    } else {
      expect = broadcast_shape(node.src[0]->shape, node.src[1]->shape);
    }
  } catch (const std::invalid_argument &e) {
    throw std::invalid_argument(where + ": " + e.what());
  }
  if (expect != node.shape)
    throw std::invalid_argument(where + " has shape " +
                                shape_to_str(node.shape) +
                                " that its operands do not produce");
}

GraphInfo validate_graph(std::span<const IOpPtr> roots) {
  GraphInfo info;
  std::unordered_map<const IOp *, bool> state;
  std::vector<std::pair<IOpPtr, bool>> stack;
  for (const auto &root : roots) {
    if (!root)
      throw std::invalid_argument("cannot plan a null IOp");
    stack.emplace_back(root, false);
    while (!stack.empty()) {
      auto [node, resolved] = std::move(stack.back());
      stack.pop_back();
      if (!node)
        throw std::invalid_argument("IOp graph contains a null node");
      std::string where = op_to_str(node->op) + " id " + std::to_string(node->id);
      if (resolved) {
        validate_result(*node, where);
        state[node.get()] = true;
        info.order.push_back(node);
        continue;
      }
      if (auto it = state.find(node.get()); it != state.end()) {
        if (!it->second)
          throw std::invalid_argument("IOp graph has a cycle through " + where);
        continue;
      }
      state[node.get()] = false;
      validate_node(*node, where);
      if (node->op == Op::ARRAY)
        info.inputs.push_back(node);
      if (is_leaf(*node)) {
        state[node.get()] = true;
        info.order.push_back(node);
        continue;
      }
      stack.push_back({node, true});
      for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
        stack.push_back({*it, false});
    }
  }
  info.consumers = count_consumers(roots, info.order);
  return info;
}

using Fusions = std::unordered_map<const IOp *, IOpPtr>;
using Prologues = std::unordered_set<const IOp *>;
using Views = std::unordered_map<const IOp *, IOpPtr>;
constexpr int cuda_scalar_prologue_output_cutoff = 4096;
constexpr int cuda_scalar_prologue_min_terms = 256;
constexpr int cuda_minmax_scalar_prologue_output_cutoff = 1024;

// The costs and threshold come from the sweeps in
// benchmarks/studies/2026-11-19-store-or-recompute.md.
struct EvaluationCosts {
  int load, arithmetic, select, extreme, divide, math;
};
constexpr int unbounded_cost = 1 << 20;
constexpr EvaluationCosts evaluation_costs{1, 1, 2, 4, 2, unbounded_cost};
// A CUDA reduction evaluates the loads, arithmetic and math functions of a
// value it reads through a broadcast in time it spends waiting on memory, but
// its correctly rounded division and square root are long instruction
// sequences.
constexpr EvaluationCosts cuda_broadcast_read_costs{0, 0, 0, 0, unbounded_cost, 0};

class StoreCost {
public:
  static constexpr int store_saving = 4;
  static constexpr size_t max_evaluations = 1024;

  StoreCost(const std::vector<IOpPtr> &order, const std::unordered_map<const IOp *, size_t> &consumers,
            const std::unordered_set<const IOp *> &stored, const RowReductions &row_group_reductions,
            const EvaluationCosts &costs,
            const std::unordered_set<const IOp *> *evaluated_by_several_stages = nullptr)
      : consumers(consumers), stored_values(stored), row_group_reductions(row_group_reductions), costs(costs),
        evaluated_by_several_stages(evaluated_by_several_stages) {
    for (const auto &node : order)
      for (const auto *source : distinct_sources(*node))
        readers[source].push_back(node.get());
    if (evaluated_by_several_stages)
      for (const auto &node : order)
        if (!is_leaf(*node) && consumers.find(node.get())->second > 1)
          evaluation(*node);
  }

  bool stores(const IOp &value, double reads_per_element) {
    if (element_count(value.shape) > std::numeric_limits<int>::max())
      return false;
    const auto [cost, expands] = evaluation(value);
    if (reads_per_element <= 1)
      return expands;
    return cost >= unbounded_cost || (reads_per_element - 1) * cost >= store_saving;
  }

  bool recomputed(const IOp &value) {
    if (is_leaf(value) || needs_stage(value))
      return true;
    const auto [cost, expands] = evaluation(value);
    return (cost == 0 && !expands) || !stores(value, reads_per_element(value));
  }

private:
  using ViewChain = std::uint64_t;
  struct Evaluation {
    int cost;
    bool expands;
  };

  static ViewChain through(ViewChain chain, const IOp &view) {
    return (chain ^ reinterpret_cast<std::uintptr_t>(&view)) * 1099511628211ull;
  }

  int weight(const IOp &node) const {
    if (calls_math_function(node))
      return costs.math;
    switch (node.op) {
    case Op::ADD: case Op::SUB: case Op::MUL: case Op::ABS:
      return costs.arithmetic;
    case Op::CMPLT: case Op::CMPEQ: case Op::WHERE:
      return costs.select;
    case Op::MINIMUM: case Op::MAXIMUM:
      return costs.extreme;
    case Op::DIV: case Op::SQRT:
      return costs.divide;
    default:
      return unbounded_cost;
    }
  }

  double reads_per_element(const IOp &value) {
    std::unordered_map<const IOp *, double> known;
    std::vector<std::pair<const IOp *, bool>> pending{{&value, false}};
    while (!pending.empty()) {
      const auto [node, expanded] = pending.back();
      if (known.count(node)) {
        pending.pop_back();
        continue;
      }
      if (!expanded) {
        pending.back().second = true;
        if (evaluated_by_several_stages)
          for (const IOp *reader : readers[node])
            if (evaluated_by_several_stages->count(reader) && !known.count(reader))
              pending.push_back({reader, false});
        continue;
      }
      pending.pop_back();
      double total = 0;
      const double elements = std::max<double>(1, double(element_count(node->shape)));
      for (const IOp *reader : readers[node]) {
        double reads = reader->op == Op::REDUCE || reader->op == Op::PAD
                           ? 1.0
                           : double(element_count(reader->shape)) / elements;
        if (evaluated_by_several_stages && evaluated_by_several_stages->count(reader))
          reads *= std::max(1.0, known.at(reader));
        total += reads;
      }
      known[node] = total;
    }
    return known.at(&value);
  }

  bool stored(const IOp &node) {
    if (row_group_reductions.count(&node))
      return false;
    return node.op == Op::ARRAY || needs_stage(node) || stored_values.count(&node) ||
           (evaluated_by_several_stages && consumers.find(&node)->second > 1 &&
            (node.op == Op::PAD || stores(node, reads_per_element(node))));
  }

  Evaluation evaluation(const IOp &value) {
    if (auto known = memo.find(&value); known != memo.end())
      return known->second;
    using Site = std::pair<const IOp *, ViewChain>;
    std::set<Site> loads, seen;
    Evaluation result{0, false};
    std::vector<Site> pending{{&value, 0}};
    while (!result.expands && !pending.empty()) {
      const auto [node, chain] = pending.back();
      pending.pop_back();
      if (node->op == Op::CONST || broadcast_constant(*node) || !seen.insert({node, chain}).second)
        continue;
      if (seen.size() > max_evaluations) {
        result = {unbounded_cost, true};
      } else if (node != &value && stored(*node)) {
        loads.insert({node, chain});
      } else if (is_movement(*node) || node->op == Op::SLICE || node->op == Op::EXPAND) {
        pending.push_back({node->src[0].get(), through(chain, *node)});
      } else {
        result.cost = std::min(unbounded_cost, result.cost + weight(*node));
        for (const auto &source : node->src)
          pending.push_back({source.get(), chain});
      }
    }
    result.cost = std::min<int>(unbounded_cost,
                                result.cost + costs.load * std::max<int>(0, int(loads.size()) - 1));
    memo.emplace(&value, result);
    return result;
  }

  const std::unordered_map<const IOp *, size_t> &consumers;
  const std::unordered_set<const IOp *> &stored_values;
  const RowReductions &row_group_reductions;
  const EvaluationCosts costs;
  const std::unordered_set<const IOp *> *evaluated_by_several_stages;
  std::unordered_map<const IOp *, std::vector<const IOp *>> readers;
  std::unordered_map<const IOp *, Evaluation> memo;
};

struct Partition {
  std::vector<IOpPtr> stages;
  Fusions epilogues;
  Prologues prologues;
  Views views;
  std::unordered_map<const IOp *, RowGroup> row_groups;
  std::unordered_set<const IOp *> attention_values;
  std::unordered_set<const IOp *> copied_views;
};

std::unordered_map<const IOp *, const IOp *> epilogue_regions(const std::vector<IOpPtr> &order,
                                                              const Fusions &fusions) {
  std::unordered_map<const IOp *, const IOp *> region;
  for (const auto &[value, compute] : fusions)
    region[compute.get()] = value;
  for (const auto &node : order)
    for (const auto &source : node->src)
      if (auto fused = region.find(source.get());
          fused != region.end() && node.get() != fused->second)
        region[node.get()] = fused->second;
  return region;
}

void end_epilogues_at_stored(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
                             Fusions &fusions, const std::unordered_set<const IOp *> &stored);
void store_epilogue_reads(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
                          const Fusions &fusions, std::unordered_set<const IOp *> &stored);

// The gathers a fused reduction operand reads once. The reduction's loop looks
// each row up in the table itself, so no stage stores the gathered rows. A
// stage that evaluates a CUDA row reduction reads stored gathers only, and so
// does another stage's value the operand reads, such as a matmul's epilogue.
std::vector<const IOp *> gather_loads(const IOp &reduce,
                                      const std::unordered_map<const IOp *, size_t> &consumers,
                                      const std::unordered_set<const IOp *> &stored,
                                      const Fusions &fusions, const RowReductions &rows) {
  std::vector<const IOp *> result;
  std::unordered_set<const IOp *> seen;
  std::vector<std::pair<const IOp *, bool>> pending{{reduce.src[0].get(), true}};
  while (!pending.empty()) {
    auto [node, read_once] = pending.back();
    pending.pop_back();
    if (rows.count(node))
      return {};
    if (is_leaf(*node) || stored.count(node) || fusions.count(node) || !seen.insert(node).second)
      continue;
    read_once = read_once && consumers.at(node) == 1;
    if (node->op == Op::GATHER) {
      if (read_once)
        result.push_back(node);
    } else if (!needs_stage(*node))
      for (const auto &source : node->src)
        pending.push_back({source.get(), read_once});
  }
  return result;
}

Partition partition_once(std::span<const IOpPtr> roots,
                         const std::vector<IOpPtr> &order,
                         Fusions fusions,
                         Prologues prologues,
                         Views views,
                         const RowReductions &rows,
                         const std::unordered_set<const IOp *> &reread) {
  auto consumers = count_consumers(roots, order);
  std::unordered_set<const IOp *> evaluated_by_several;
  StoreCost cost(order, consumers, reread, rows, evaluation_costs, &evaluated_by_several);
  std::unordered_set<const IOp *> stored = reread, seen;
  std::vector<const IOp *> pending;
  for (const auto &node : order)
    if (is_remap(*node))
      pending.push_back(node->src[0].get());
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (is_leaf(*node) || needs_stage(*node) || !seen.insert(node).second)
      continue;
    if (consumers[node] > 1 && !cost.recomputed(*node)) {
      stored.insert(node);
      continue;
    }
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  store_epilogue_reads(roots, order, fusions, stored);
  end_epilogues_at_stored(roots, order, fusions, stored);
  std::erase_if(prologues, [&](const IOp *reduce) { return stored.count(reduce->src[0].get()) != 0; });
  std::erase_if(views, [&](const auto &view) { return stored.count(view.first) != 0; });
  auto fused_owner = epilogue_regions(order, fusions);
  for (const auto *reduce : prologues) {
    auto epilogue = fused_owner.find(reduce);
    const IOp *stage = epilogue == fused_owner.end() ? reduce : epilogue->second;
    fused_owner[reduce->src[0].get()] = stage;
    for (const auto *gather : gather_loads(*reduce, consumers, stored, fusions, rows))
      fused_owner[gather] = stage;
  }
  for (const auto &[operand, matmul] : views) {
    auto epilogue = fused_owner.find(matmul.get());
    fused_owner[operand] = epilogue == fused_owner.end() ? matmul.get() : epilogue->second;
  }
  std::unordered_map<const IOp *, const IOp *> owner;
  for (const auto &root : roots)
    owner.emplace(root.get(), root.get());
  for (const auto *node : stored)
    owner.emplace(node, node);
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const IOp *node = it->get();
    if (is_leaf(*node))
      continue;
    bool own = (needs_stage(*node) && !rows.count(node)) || fusions.count(node);
    if (auto fused = fused_owner.find(node); fused != fused_owner.end())
      owner[node] = fused->second;
    else if (own)
      owner[node] = node;
    const bool stores = own && !(fusions.count(node) && fusions.at(node)->op == Op::MATMUL);
    const IOp *stage = owner.at(node);
    const bool several = stage != node && evaluated_by_several.count(node);
    for (const auto &s : node->src) {
      if (is_leaf(*s))
        continue;
      if (auto fused = fused_owner.find(s.get());
          fused != fused_owner.end() && fused->second == stage) {
        owner[s.get()] = stage;
        continue;
      }
      const bool separate = stores && !inline_operand(*node, *s);
      auto [entry, fresh] = owner.try_emplace(s.get(), separate ? s.get() : stage);
      if (separate)
        entry->second = s.get();
      else if ((several || (!fresh && entry->second != stage)) && entry->second != s.get()) {
        if (cost.recomputed(*s))
          evaluated_by_several.insert(s.get());
        else
          entry->second = s.get();
      }
    }
  }
  Partition result{{}, std::move(fusions), std::move(prologues), std::move(views), {}};
  for (const auto &node : order) {
    auto it = owner.find(node.get());
    if (it != owner.end() && it->second == node.get())
      result.stages.push_back(node);
  }
  return result;
}

Partition partition(std::span<const IOpPtr> roots,
                    const std::vector<IOpPtr> &order,
                    const Fusions &fusions,
                    const Prologues &prologues = {},
                    const Views &views = {},
                    const RowReductions &rows = {},
                    std::unordered_set<const IOp *> reread = {},
                    const std::unordered_set<const IOp *> &rereadable = {}) {
  for (;;) {
    auto result = partition_once(roots, order, fusions, prologues, views, rows, reread);
    const size_t known = reread.size();
    for (const auto &value : result.stages)
      if (rereadable.count(value.get()))
        reread.insert(value.get());
    if (reread.size() == known)
      return result;
  }
}

std::unordered_set<const IOp *> boundary_set(const std::vector<IOpPtr> &baseline) {
  std::unordered_set<const IOp *> result;
  for (const auto &node : baseline)
    result.insert(node.get());
  return result;
}

Fusions select_fusions(const GraphInfo &graph,
                        const std::vector<IOpPtr> &baseline,
                        bool include_prefixes = false) {
  const auto boundaries = boundary_set(baseline);
  Fusions result;
  for (const auto &node : graph.order) {
    const bool unary = node->op == Op::EXP || node->op == Op::LOG ||
                       node->op == Op::SQRT || node->op == Op::ABS ||
                       node->op == Op::TANH || node->op == Op::ERF ||
                       node->op == Op::SIN || node->op == Op::COS;
    const bool binary = node->op == Op::ADD || node->op == Op::SUB ||
                        node->op == Op::MUL || node->op == Op::DIV ||
                        node->op == Op::MINIMUM || node->op == Op::MAXIMUM ||
                        node->op == Op::CMPLT || node->op == Op::CMPEQ ||
                        node->op == Op::POW;
    if (!unary && !binary)
      continue;
    for (size_t side = 0; side < node->src.size(); ++side) {
      const auto &source = node->src[side];
      auto prefix = result.find(source.get());
      auto compute = prefix == result.end() ? source : prefix->second;
      if (compute->op != Op::REDUCE || compute->reduction.axes.empty() ||
          source->shape != node->shape || graph.consumers.at(source.get()) != 1)
        continue;
      if (binary) {
        const auto &other = node->src[1 - side];
        if (!is_leaf(*other) && !boundaries.count(other.get()))
          continue;
      }
      result.emplace(node.get(), compute);
      break;
    }
  }
  if (include_prefixes)
    return result;
  auto endpoints = result;
  for (const auto &[value, compute] : result)
    for (const auto &source : value->src)
      if (auto prefix = result.find(source.get());
          prefix != result.end() && prefix->second == compute)
        endpoints.erase(source.get());
  return endpoints;
}

Fusions legal_epilogues(const GraphInfo &graph, const std::vector<IOpPtr> &baseline,
                        const std::unordered_set<const IOp *> &owners) {
  const auto boundaries = boundary_set(baseline);
  auto uses = [&](const IOp *node) {
    auto it = graph.consumers.find(node);
    return it == graph.consumers.end() ? size_t(0) : it->second;
  };
  std::unordered_map<const IOp *, IOpPtr> region, inlined;
  std::unordered_map<const IOp *, size_t> unread;
  struct Join {
    std::unordered_set<const IOp *> added;
    size_t inside = 0, added_uses = 0;
  };
  auto join = [&](const IOp &node, const IOpPtr &matmul) -> std::optional<Join> {
    std::vector<std::pair<const IOp *, bool>> pending;
    for (const auto *s : distinct_sources(node))
      pending.emplace_back(s, true);
    Join result;
    for (size_t i = 0; i < pending.size(); i++) {
      const IOp *s = pending[i].first;
      const bool direct = pending[i].second;
      const auto r = region.find(s);
      const auto in = inlined.find(s);
      if ((direct && r != region.end() && r->second == matmul &&
           (s == matmul.get() || !boundaries.count(s))) ||
          (in != inlined.end() && in->second == matmul) ||
          result.added.count(s)) {
        ++result.inside;
      } else if (s == matmul.get() ||
                 (r != region.end() && r->second.get() != s && !boundaries.count(s)) ||
                 in != inlined.end() || s->op == Op::RAND) {
        return std::nullopt;
      } else if (!is_leaf(*s) && !boundaries.count(s)) {
        result.added.insert(s);
        result.added_uses += uses(s);
        ++result.inside;
        for (const auto *source : distinct_sources(*s))
          pending.emplace_back(source, false);
      }
    }
    return result;
  };
  Fusions legal;
  for (const auto &node : graph.order) {
    if (node->op == Op::MATMUL) {
      if (!owners.count(node.get()))
        continue;
      region[node.get()] = node;
      unread[node.get()] = uses(node.get());
      continue;
    }
    if (!is_elementwise(*node) || node->op == Op::RAND)
      continue;
    const size_t closed = uses(node.get());
    IOpPtr matmul;
    std::optional<Join> joined;
    size_t open = 0;
    for (const auto &s : node->src) {
      auto it = region.find(s.get());
      if (it == region.end() || (it->second != s && boundaries.count(s.get())) ||
          it->second->shape != node->shape)
        continue;
      auto candidate = join(*node, it->second);
      if (!candidate)
        continue;
      const size_t after =
          unread.at(it->second.get()) + closed + candidate->added_uses - candidate->inside;
      if (!matmul || after == closed) {
        matmul = it->second;
        joined = std::move(candidate);
        open = after;
      }
      if (after == closed)
        break;
    }
    if (!matmul)
      continue;
    region[node.get()] = matmul;
    for (const auto *value : joined->added)
      inlined[value] = matmul;
    unread.at(matmul.get()) = open;
    if (open == closed)
      legal.emplace(node.get(), matmul);
  }
  return legal;
}

void end_epilogues_at_stored(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
                             Fusions &fusions, const std::unordered_set<const IOp *> &stored) {
  const auto region = epilogue_regions(order, fusions);
  std::unordered_map<const IOp *, const IOp *> first_stored;
  for (const auto &node : order)
    if (auto fused = region.find(node.get()); fused != region.end() && stored.count(node.get()))
      first_stored.try_emplace(fused->second, node.get());
  if (first_stored.empty())
    return;
  const GraphInfo graph{order, {}, count_consumers(roots, order)};
  const auto baseline = partition(roots, order, {}).stages;
  std::unordered_set<const IOp *> matmuls;
  for (const auto &node : order)
    if (node->op == Op::MATMUL)
      matmuls.insert(node.get());
  const auto prefixes = select_fusions(graph, baseline, true);
  const auto legal = legal_epilogues(graph, baseline, matmuls);
  for (const auto &[value, end] : first_stored) {
    const IOpPtr compute = fusions.at(value);
    fusions.erase(value);
    const auto &endpoints = compute->op == Op::REDUCE ? prefixes : legal;
    if (auto endpoint = endpoints.find(end); endpoint != endpoints.end() && endpoint->second == compute)
      fusions.emplace(end, compute);
  }
}

Fusions longest_epilogues(const GraphInfo &graph, const Fusions &legal) {
  std::unordered_map<const IOp *, const IOp *> latest;
  for (const auto &node : graph.order)
    if (auto it = legal.find(node.get()); it != legal.end())
      latest[it->second.get()] = node.get();
  Fusions result;
  for (const auto &[matmul, endpoint] : latest)
    result.emplace(endpoint, legal.at(endpoint));
  return result;
}

std::vector<const IOp *> fused_nodes(const IOp *value,
                                     const std::unordered_set<const IOp *> &stops) {
  std::vector<const IOp *> result, pending{value};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (is_leaf(*node) || (node != value && stops.count(node)) || !seen.insert(node).second)
      continue;
    result.push_back(node);
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  return result;
}

void store_epilogue_reads(std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
                          const Fusions &fusions, std::unordered_set<const IOp *> &stored) {
  if (fusions.empty())
    return;
  const auto boundaries = boundary_set(partition(roots, order, {}).stages);
  for (const auto &[value, compute] : fusions) {
    if (!is_elementwise(*value))
      continue;
    for (const auto *node : fused_nodes(value, boundaries))
      for (const auto &source : node->src)
        if (source != compute && !is_leaf(*source) && boundaries.count(source.get()))
          stored.insert(source.get());
  }
}

// The table of an in-place scatter stage, or null for any other stage. The
// stage's destination holds it, so its plan binds no buffer for it.
const IOp *held_table(const StagePlan &stage) {
  return stage.schedule.kind == ScheduleKind::ScatterInPlace && is_scatter_stage(stage)
             ? stage.compute->src[2].get()
             : nullptr;
}

// The ARRAYs a plan of these stages binds, in first-use order.
std::vector<IOpPtr> bound_inputs(std::vector<IOpPtr> inputs, std::span<const StagePlan> stages) {
  for (const auto &stage : stages)
    std::erase_if(inputs, [&](const IOpPtr &input) { return input.get() == held_table(stage); });
  return inputs;
}

using BufferMap = std::unordered_map<const IOp *, size_t>;

BufferMap buffer_map(const KernelPlan &plan) {
  BufferMap result;
  for (size_t i = 0; i < plan.buffer_specs.size(); i++)
    result.emplace(plan.buffer_specs[i].source.get(), i);
  return result;
}

std::vector<size_t> stage_reads(const StagePlan &stage,
                                const BufferMap &bindings) {
  if (checked_numel(stage.value->shape) == 0)
    return {};
  std::unordered_set<const IOp *> seen;
  std::unordered_set<size_t> reads;
  std::vector<IOpPtr> stack{stage.value};
  while (!stack.empty()) {
    auto node = std::move(stack.back());
    stack.pop_back();
    if (!seen.insert(node.get()).second || node->op == Op::CONST)
      continue;
    auto bound = bindings.find(node.get());
    if (node->op == Op::ARRAY ||
        (node != stage.value && bound != bindings.end())) {
      if (bound == bindings.end())
        throw std::invalid_argument("stage reads an unbound value");
      reads.insert(bound->second);
      continue;
    }
    if ((node->op == Op::MATMUL && node->src[0]->shape.back() == 0) ||
        (node->op == Op::REDUCE &&
         reduction_size(node->src[0]->shape, node->reduction.axes) == 0) ||
        (node->op == Op::GATHER && node->src[0]->shape[node->axis] == 0) ||
        (node->op == Op::PAD && element_count(node->src[0]->shape) == 0))
      continue;
    if ((node->op == Op::SCATTER || node->op == Op::SCATTER_ADD) &&
        element_count(node->src[0]->shape) == 0) {
      stack.push_back(node->src[2]);
      continue;
    }
    if (node == stage.compute && held_table(stage)) {
      stack.insert(stack.end(), {node->src[0], node->src[1]});
      continue;
    }
    for (const auto &s : node->src)
      stack.push_back(s);
  }
  std::vector<size_t> result(reads.begin(), reads.end());
  std::sort(result.begin(), result.end());
  return result;
}

StageSchedule grouped(std::initializer_list<int> amounts) {
  StageSchedule schedule;
  for (int amount : amounts)
    schedule.transforms.push_back({TransformKind::Group, 1, amount});
  return schedule;
}

bool view_operand(const IOpPtr &operand, const GraphInfo &graph) {
  if (!is_movement(*operand))
    return false;
  IOpPtr node = operand;
  for (; is_movement(*node); node = node->src[0])
    if (graph.consumers.at(node.get()) != 1)
      return false;
  return (node->op == Op::ARRAY || needs_stage(*node)) && strided_view(operand);
}

Views select_views(const GraphInfo &graph, const std::vector<StagePlan> &stages = {}) {
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : stages)
    materialized.insert(stage.value.get());
  Views result;
  for (const auto &node : graph.order)
    if (node->op == Op::MATMUL)
      for (const auto &operand : node->src)
        if (view_operand(operand, graph) && !materialized.count(operand.get()))
          result.emplace(operand.get(), node);
  return result;
}

bool permute_spreads_loads(const IOp &reduce, const std::unordered_set<const IOp *> &pads) {
  const auto &shape = reduce.src[0]->shape;
  std::vector<bool> reduced(shape.size(), false);
  for (int axis : reduce.reduction.axes)
    reduced[axis] = true;
  int inner = -1;
  for (int d = static_cast<int>(shape.size()) - 1; d >= 0 && inner < 0; d--)
    if (!reduced[d] && shape[d] != 1)
      inner = d;
  if (inner < 0)
    return false;
  const std::int64_t direct = contiguous_strides(shape)[inner];
  std::vector<std::pair<const IOp *, bool>> pending{{reduce.src[0].get(), false}};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    auto [node, remapped] = pending.back();
    pending.pop_back();
    if (is_leaf(*node) || needs_stage(*node) || pads.count(node) || !seen.insert(node).second)
      continue;
    if (node->op == Op::PERMUTE &&
        (remapped || node->shape != shape ||
         contiguous_strides(node->src[0]->shape)[node->permutation[inner]] > direct))
      return true;
    for (const auto &source : node->src)
      pending.push_back({source.get(), remapped || is_remap(*node)});
  }
  return false;
}

bool draws_random(const IOp &reduce, const std::unordered_set<const IOp *> &pads) {
  std::vector<const IOp *> pending{reduce.src[0].get()};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const auto *node = pending.back();
    pending.pop_back();
    if (pads.count(node))
      continue;
    if (node->op == Op::RAND)
      return true;
    if (is_leaf(*node) || needs_stage(*node) || !seen.insert(node).second)
      continue;
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  return false;
}

template <class Descend>
void walk_operands(const std::vector<const IOp *> &operands, Descend descend) {
  std::unordered_map<std::int64_t, std::vector<const IOp *>> by_size;
  for (const auto *operand : operands)
    by_size[element_count(operand->shape)].push_back(operand);
  for (auto &[reads, pending] : by_size) {
    std::unordered_set<const IOp *> seen;
    while (!pending.empty()) {
      const IOp *node = pending.back();
      pending.pop_back();
      if (is_leaf(*node) || needs_stage(*node) || !seen.insert(node).second)
        continue;
      if (descend(*node, reads))
        for (const auto &source : node->src)
          pending.push_back(source.get());
    }
  }
}

std::vector<const IOp *> stored_reduction_operands(const GraphInfo &graph) {
  std::vector<const IOp *> operands;
  for (const auto &node : graph.order)
    if (node->op == Op::REDUCE && needs_stage(*node))
      operands.push_back(node->src[0].get());
  return operands;
}

std::unordered_set<const IOp *> smaller_inputs(const std::vector<const IOp *> &operands,
                                               const std::unordered_set<const IOp *> &stops) {
  std::unordered_set<const IOp *> result;
  walk_operands(operands, [&](const IOp &node, std::int64_t reads) {
    if (stops.count(&node))
      return false;
    if ((is_elementwise(node) || node.op == Op::PERMUTE || node.op == Op::PAD) &&
        element_count(node.shape) < reads) {
      result.insert(&node);
      return false;
    }
    return true;
  });
  return result;
}

class ReductionPrologue {
  static bool eligible(const IOp &node, const GraphInfo &graph) {
    if (node.op != Op::REDUCE || node.reduction.axes.empty())
      return false;
    const auto &source = node.src[0];
    return !is_leaf(*source) && (!needs_stage(*source) || source->op == Op::GATHER) &&
           graph.consumers.at(source.get()) == 1;
  }

  static bool profitable(const IOpPtr &node, genType backend, ScheduleMode mode,
                         const std::unordered_set<const IOp *> &pads,
                         const std::unordered_set<const IOp *> &stored) {
    if (backend != genType::CUDA)
      return true;
    // NVRTC 13.3 for compute_100 and compute_120 compiles a scalar loop that
    // evaluates the random hash, at trip counts such as 23, 39 and 41, into a
    // branch to itself, so every mode keeps random draws stored.
    if (draws_random(*node, pads))
      return false;
    StagePlan stage{};
    stage.value = stage.compute = node;
    std::string reason;
    const auto layout = mode == ScheduleMode::Baseline
                            ? StageSchedule{}
                            : default_recipe(stage, backend, stored, reason);
    if (!groups_steps(layout) && permute_spreads_loads(*node, pads))
      return false;
    const auto outputs = checked_numel(node->shape);
    const bool long_terms = reduction_size(node->src[0]->shape, node->reduction.axes) >=
                            cuda_scalar_prologue_min_terms;
    if (mode == ScheduleMode::Baseline)
      return !contiguous_reduction(*node) || !long_terms ||
             outputs > cuda_scalar_prologue_output_cutoff;
    if (node->reduction.kind == ReduceKind::Sum || node->reduction.kind == ReduceKind::Mean)
      return true;
    return groups_steps(layout) || outputs > cuda_minmax_scalar_prologue_output_cutoff;
  }

public:
  struct Selection {
    Fusions epilogues;
    Prologues prologues;
    std::unordered_set<const IOp *> stored;
  };

  static Selection select(const GraphInfo &graph, const std::vector<IOpPtr> &baseline,
                          genType backend, ScheduleMode mode,
                          const std::unordered_set<const IOp *> &pads) {
    Selection result;
    const auto boundaries = boundary_set(baseline);
    if (mode != ScheduleMode::Baseline) {
      std::unordered_set<const IOp *> matmuls;
      for (const auto &node : graph.order)
        if (node->op == Op::MATMUL)
          matmuls.insert(node.get());
      result.epilogues = longest_epilogues(graph, legal_epilogues(graph, baseline, matmuls));
      std::unordered_set<const IOp *> taken;
      for (const auto &[value, compute] : result.epilogues)
        for (const auto *node : fused_nodes(value, boundaries))
          taken.insert(node);
      for (const auto &[value, compute] : select_fusions(graph, baseline)) {
        const auto nodes = fused_nodes(value, boundaries);
        if (std::none_of(nodes.begin(), nodes.end(),
                         [&](const IOp *node) { return taken.count(node) != 0; }))
          result.epilogues.emplace(value, compute);
      }
    }
    for (const auto &node : graph.order) {
      if (!eligible(*node, graph))
        continue;
      if (!profitable(node, backend, mode, pads, boundaries)) {
        // A guard that rejects the whole operand may accept it over stored
        // inputs, which cost less than storing the operand.
        const auto inputs = smaller_inputs({node->src[0].get()}, pads);
        auto stops = pads;
        stops.insert(inputs.begin(), inputs.end());
        if (inputs.empty() || !profitable(node, backend, mode, stops, boundaries))
          continue;
        result.stored.insert(inputs.begin(), inputs.end());
      }
      auto epilogue = result.epilogues.find(node->src[0].get());
      if (epilogue != result.epilogues.end()) {
        if (epilogue->second->op != Op::REDUCE)
          continue;
        result.epilogues.erase(epilogue);
      }
      result.prologues.insert(node.get());
    }
    return result;
  }

  static Prologues infer(const GraphInfo &graph, const std::vector<StagePlan> &stages) {
    std::unordered_set<const IOp *> materialized;
    for (const auto &stage : stages)
      materialized.insert(stage.value.get());
    Prologues result;
    for (const auto &node : graph.order)
      if (eligible(*node, graph) && !materialized.count(node->src[0].get()))
        result.insert(node.get());
    return result;
  }
};

Views automatic_views(const GraphInfo &graph, genType backend, ScheduleMode mode) {
  const auto candidates = select_views(graph);
  auto views = candidates;
  std::erase_if(views, [&](const auto &view) {
    const auto &[operand, matmul] = view;
    const auto &node = matmul->src[0].get() == operand ? matmul->src[0] : matmul->src[1];
    if (!transposed_view(node))
      return false;
    StagePlan stage{};
    stage.value = stage.compute = matmul;
    std::unordered_set<const IOp *> stored;
    for (const auto &source : matmul->src)
      if (!is_leaf(*source) && !candidates.count(source.get()))
        stored.insert(source.get());
    std::string reason;
    return mode == ScheduleMode::Baseline ||
           !block_local(default_recipe(stage, backend, stored, reason));
  });
  return views;
}

void validate_groups(const StagePlan &stage, const LoopNest &nest, genType backend) {
  const std::vector<int> groups = nest.groups();
  if (backend == genType::C || backend == genType::LLVM) {
    const auto kind = stage.compute->reduction.kind;
    if (groups.size() != 1 || groups[0] > max_cpu_partial_sums ||
        (kind != ReduceKind::Sum && kind != ReduceKind::Mean))
      throw std::invalid_argument("C and LLVM take one group of up to " +
                                  std::to_string(max_cpu_partial_sums) +
                                  " partial sums of a sum or mean");
    return;
  }
  if (backend == genType::WGSL) {
    if (groups.size() != 1 || groups[0] < 64 || groups[0] > 256)
      throw std::invalid_argument("WGSL takes one group of 64 to 256 partials");
    return;
  }
  const size_t n = groups.size();
  const int blocks = n > 2 ? groups[0] : 1;
  if (groups[n - 1] != 32 || (n > 1 && groups[n - 2] > 32) || blocks > 32)
    throw std::invalid_argument(
        "CUDA groups 32 partials, then up to 32 of those, then up to 32 of those");
  if (blocks > 1 && nest.outputs > 65536 / blocks)
    throw std::invalid_argument("CUDA reduction split across blocks has too many outputs");
}

void validate_cuda_op(const StagePlan &stage, genType backend) {
  const IOp &compute = *stage.compute;
  const std::string who = "cuda_op " + compute.cuda_op->entry;
  if (backend != genType::CUDA)
    throw std::invalid_argument(who + " needs the CUDA backend; " +
                                (backend == genType::C      ? "C"
                                 : backend == genType::LLVM ? "LLVM"
                                 : backend == genType::ASM  ? "assembly"
                                                            : "WGSL") +
                                " cannot run hand-written CUDA source");
  if (stage.value != stage.compute || stage.schedule != StageSchedule{ScheduleKind::CudaOp})
    throw std::invalid_argument(who + " takes no fusion, row threads or transformations");
  for (size_t i = 0; i < compute.src.size(); ++i) {
    const IOp &input = *compute.src[i];
    const std::string which = who + " input " + std::to_string(i);
    if (input.op == Op::CONST)
      throw std::invalid_argument(which + " is a constant, which has no buffer; pass a "
                                          "one-element tensor instead");
    if (input.op == Op::ARRAY && input.tensor && input.tensor->storage_type() != StorageType::F32)
      throw std::invalid_argument(which + " is stored as " +
                                  storage_name(input.tensor->storage_type()) +
                                  "; widen() it to float32 first");
  }
}

void validate_schedule(const StagePlan &stage, genType backend) {
  const bool hand_written = stage.compute && stage.compute->op == Op::CUDA_OP;
  if (hand_written != (stage.schedule.kind == ScheduleKind::CudaOp))
    throw std::invalid_argument(hand_written ? "a CUDA_OP stage takes the cuda_op schedule"
                                             : "the cuda_op schedule needs a CUDA_OP stage");
  if (hand_written)
    return validate_cuda_op(stage, backend);
  if (!stage.schedule.transforms.empty()) {
    if (stage.schedule.kind != ScheduleKind::Scalar)
      throw std::invalid_argument("only a scalar schedule takes loop transformations");
    const bool cpu = backend == genType::C || backend == genType::LLVM;
    if (backend == genType::ASM)
      throw std::invalid_argument("loop transformations need the C, LLVM, CUDA or WGSL backend");
    const LoopNest nest = loop_nest(stage);
    if (nest.tail && !cpu)
      throw std::invalid_argument("lanes that do not divide the output need the C or LLVM backend");
    if (nest.partials() > 1)
      validate_groups(stage, nest, backend);
    if ((nest.threads() || nest.shared_steps() || !nest.pads.empty()) && backend != genType::CUDA)
      throw std::invalid_argument(
          "block-local axes, shared chunks and padded axes need the CUDA backend");
    if (!nest.pads.empty() && nest.partials() > 1)
      throw std::invalid_argument("a grouped reduction takes no padded axis");
    if (nest.threads() && nest.partials() > 1)
      throw std::invalid_argument("a grouped reduction takes no block-local axes");
    if (nest.shared_steps()) {
      const IOp &compute = *stage.compute;
      const bool rows = compute.op == Op::REDUCE && stage.compute == stage.value &&
                        contiguous_reduction(compute) && nest.pads.size() <= 1;
      if (!nest.threads() || (compute.op != Op::MATMUL && !rows))
        throw std::invalid_argument(
            "a shared chunk needs block-local axes and a matmul, or an unfused reduction over "
            "trailing axes with at most one padded axis");
    }
  }
  if (stage.schedule.kind == ScheduleKind::CpuScatter) {
    const auto &s = stage.schedule;
    if (backend != genType::C && backend != genType::LLVM && backend != genType::ASM)
      throw std::invalid_argument("CPU scatter needs the C, LLVM or assembly backend");
    if (s.row_threads)
      throw std::invalid_argument("CPU scatter schedule must have zero row threads");
    if (!is_scatter_stage(stage))
      throw std::invalid_argument("CPU scatter schedule needs a nonempty unfused scatter stage");
    return;
  }
  if (stage.schedule.kind == ScheduleKind::CudaScatter) {
    const auto &s = stage.schedule;
    if (backend != genType::CUDA)
      throw std::invalid_argument("CUDA scatter needs the CUDA backend");
    if (s.row_threads)
      throw std::invalid_argument("CUDA scatter schedule must have zero row threads");
    if (!is_scatter_stage(stage))
      throw std::invalid_argument("CUDA scatter schedule needs a nonempty unfused scatter stage");
    return;
  }
  if (stage.schedule.kind == ScheduleKind::ScatterInPlace) {
    if (backend != genType::C && backend != genType::LLVM && backend != genType::CUDA && backend != genType::WGSL)
      throw std::invalid_argument("in-place scatter needs the C, LLVM, CUDA or WGSL backend");
    if (stage.schedule.row_threads)
      throw std::invalid_argument("in-place scatter schedule must have zero row threads");
    const IOp *table = held_table(stage);
    if (!table || element_count(stage.compute->src[0]->shape) == 0 || table->op != Op::ARRAY ||
        (table->tensor && table->tensor->storage_type() != StorageType::F32))
      throw std::invalid_argument(
          "in-place scatter schedule needs a nonempty unfused scatter of at least one id into a "
          "float32 ARRAY");
    return;
  }
  if (stage.schedule.kind == ScheduleKind::CudaWalk) {
    if (backend != genType::CUDA)
      throw std::invalid_argument("CUDA walk needs the CUDA backend");
    if (stage.schedule.row_threads)
      throw std::invalid_argument("CUDA walk schedule must have zero row threads");
    if (!is_scatter_stage(stage))
      throw std::invalid_argument("CUDA walk schedule needs a nonempty unfused scatter stage");
    return;
  }
  const auto &s = stage.schedule;
  if (s.kind == ScheduleKind::CudaTreeRow) {
    if (backend != genType::CUDA)
      throw std::invalid_argument("CUDA row schedule needs the CUDA backend");
    const int t = s.row_threads;
    if (t < 32 || t > 256 || (t & (t - 1)))
      throw std::invalid_argument("unsupported CUDA row threads");
    if (stage.compute)
      throw std::invalid_argument("CUDA row stage evaluates its reductions without a compute");
    return;
  }
  if (s.kind == ScheduleKind::WgslAttention) {
    if (backend != genType::WGSL)
      throw std::invalid_argument("WGSL attention needs the WGSL backend");
    if (s.row_threads || stage.compute)
      throw std::invalid_argument("WGSL attention evaluates its matmuls without a compute or row threads");
    return;
  }
  if (s.row_threads)
    throw std::invalid_argument("only a CUDA row schedule has row threads");
  if (s.kind != ScheduleKind::Scalar)
    throw std::invalid_argument("unknown stage schedule kind");
}

std::vector<const IOp *> reached(const IOpPtr &value,
                                 const std::unordered_set<const IOp *> &materialized,
                                 const std::unordered_set<const IOp *> &nodes) {
  std::vector<const IOp *> result;
  std::unordered_set<const IOp *> seen;
  std::vector<const IOp *> pending{value.get()};
  while (!pending.empty()) {
    const IOp *node = pending.back();
    pending.pop_back();
    if (!seen.insert(node).second || is_leaf(*node) ||
        (node != value.get() && materialized.count(node)))
      continue;
    if (nodes.count(node))
      result.push_back(node);
    for (const auto &source : node->src)
      pending.push_back(source.get());
  }
  return result;
}

std::unordered_set<const IOp *> reread_pads(const GraphInfo &graph) {
  std::unordered_set<const IOp *> pads;
  walk_operands(stored_reduction_operands(graph), [&](const IOp &node, std::int64_t reads) {
    if (node.op != Op::PAD)
      return true;
    if (reads > element_count(node.shape) &&
        element_count(node.shape) <= std::numeric_limits<int>::max())
      pads.insert(&node);
    return false;
  });
  return pads;
}

bool view_of(const IOp &node, const std::unordered_set<const IOp *> &pads) {
  const IOp *source = &node;
  while (is_movement(*source) || source->op == Op::SLICE || source->op == Op::EXPAND)
    source = source->src[0].get();
  return is_leaf(*source) || needs_stage(*source) || pads.count(source);
}

std::unordered_map<const IOp *, double> reads_per_element_of_reread_values(const GraphInfo &graph) {
  const auto pads = reread_pads(graph);
  std::unordered_map<const IOp *, double> values;
  walk_operands(stored_reduction_operands(graph), [&](const IOp &node, std::int64_t reads) {
    if (node.op == Op::PAD)
      return false;
    const auto elements = element_count(node.shape);
    const bool slice = node.op == Op::SLICE && reads <= element_count(node.src[0]->shape) &&
                       !view_of(node, pads);
    if ((is_elementwise(node) || node.op == Op::PERMUTE || slice) && reads > elements) {
      auto &most = values[&node];
      most = std::max(most, double(reads) / double(elements));
      return false;
    }
    return true;
  });
  return values;
}

// On WGSL a permute's loads a stride apart cost more than its copy (see
// docs/webgpu.md).
std::unordered_set<const IOp *> stored_reread_values(const GraphInfo &graph, genType backend) {
  const auto pads = reread_pads(graph);
  const RowReductions none;
  StoreCost cost(graph.order, graph.consumers, pads, none,
                 backend == genType::CUDA ? cuda_broadcast_read_costs : evaluation_costs);
  auto stored = pads;
  for (const auto &[value, reads] : reads_per_element_of_reread_values(graph))
    if ((backend == genType::WGSL && value->op == Op::PERMUTE &&
         element_count(value->shape) <= std::numeric_limits<int>::max()) ||
        cost.stores(*value, reads))
      stored.insert(value);
  return stored;
}

std::unordered_set<const IOp *> rereadable_values(const GraphInfo &graph) {
  std::unordered_set<const IOp *> values;
  for (const auto &[value, reads] : reads_per_element_of_reread_values(graph))
    values.insert(value);
  values.merge(smaller_inputs(stored_reduction_operands(graph), reread_pads(graph)));
  for (const auto &node : graph.order)
    if (node->op == Op::PAD)
      values.insert(node.get());
  return values;
}

using ReadSets = std::unordered_map<const IOp *, std::vector<const IOp *>>;

// Sorted, and capped at wgsl_max_stage_reads + 1 entries: a stage needs to know
// only whether its reads fit.
std::vector<const IOp *> source_reads(const IOp &node, const ReadSets &reads) {
  std::vector<const IOp *> result, merged;
  for (const auto &source : node.src) {
    const auto &more = reads.at(source.get());
    merged.clear();
    std::set_union(result.begin(), result.end(), more.begin(), more.end(), std::back_inserter(merged),
                   std::less<>{});
    merged.resize(std::min(merged.size(), wgsl_max_stage_reads + 1));
    result.swap(merged);
  }
  return result;
}

// The inputs and materialized values that value reads.
size_t value_reads(const IOp &value, const std::unordered_set<const IOp *> &materialized,
                   ReadSets &reads) {
  std::vector<std::pair<const IOp *, bool>> pending;
  for (const auto &source : value.src)
    pending.push_back({source.get(), false});
  while (!pending.empty()) {
    const auto [node, expanded] = pending.back();
    pending.pop_back();
    if (expanded) {
      reads[node] = source_reads(*node, reads);
      continue;
    }
    if (reads.count(node))
      continue;
    if (node->op == Op::CONST) {
      reads[node] = {};
      continue;
    }
    if (node->op == Op::ARRAY || materialized.count(node)) {
      reads[node] = {node};
      continue;
    }
    pending.push_back({node, true});
    for (const auto &source : node->src)
      pending.push_back({source.get(), false});
  }
  return source_reads(value, reads).size();
}

const IOp *widest_fitting_value(const std::vector<IOpPtr> &stages) {
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : stages)
    materialized.insert(stage.get());
  ReadSets reads_of;
  for (const auto &stage : stages) {
    if (element_count(stage->shape) == 0 ||
        value_reads(*stage, materialized, reads_of) <= wgsl_max_stage_reads)
      continue;
    const IOp *best = nullptr;
    size_t most = 1;
    std::unordered_set<const IOp *> seen;
    std::vector<const IOp *> pending{stage.get()};
    while (!pending.empty()) {
      const IOp *node = pending.back();
      pending.pop_back();
      if (!seen.insert(node).second || is_leaf(*node) ||
          (node != stage.get() && materialized.count(node)))
        continue;
      if (node != stage.get() && is_elementwise(*node)) {
        const size_t reads = value_reads(*node, materialized, reads_of);
        if (reads > most && reads <= wgsl_max_stage_reads) {
          best = node;
          most = reads;
        }
      }
      for (const auto &source : node->src)
        pending.push_back(source.get());
    }
    if (best)
      return best;
  }
  return nullptr;
}

bool same_fusions(const Partition &a, const Partition &b) {
  return a.epilogues == b.epilogues && a.prologues == b.prologues && a.views == b.views;
}

void cap_wgsl_reads(Partition &plan, std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
                    const std::unordered_set<const IOp *> &reread,
                    const std::unordered_set<const IOp *> &rereadable) {
  auto stored_rereadable = reread, stored = reread;
  while (const IOp *split = widest_fitting_value(plan.stages)) {
    if (rereadable.count(split)) {
      stored_rereadable.insert(split);
      stored = stored_rereadable;
    } else {
      stored.insert(split);
    }
    auto next = partition(roots, order, plan.epilogues, plan.prologues, plan.views, {}, stored,
                          rereadable);
    bool restart = !same_fusions(next, plan);
    for (const auto &value : next.stages)
      restart |= rereadable.count(value.get()) && stored_rereadable.insert(value.get()).second;
    if (restart) {
      stored = stored_rereadable;
      next = partition(roots, order, next.epilogues, next.prologues, next.views, {}, stored,
                       rereadable);
    }
    plan = std::move(next);
  }
}

bool reads_in_place(const IOpPtr &node, const std::unordered_set<const IOp *> &materialized) {
  if (node->op == Op::ARRAY || materialized.count(node.get()))
    return true;
  if (!is_movement(*node))
    return false;
  for (auto link = node->src[0]; is_movement(*link); link = link->src[0])
    if (materialized.count(link.get()))
      return false;
  const auto view = strided_view(node);
  return view && (view->source->op == Op::ARRAY || materialized.count(view->source.get()));
}

bool last_axis_reduce(const IOp &node, ReduceKind kind) {
  return node.op == Op::REDUCE && node.reduction.kind == kind && node.reduction.keepdims &&
         node.reduction.axes == std::vector<int>{static_cast<int>(node.shape.size()) - 1};
}

std::optional<Attention> match_attention(const IOpPtr &value,
                                         const std::unordered_map<const IOp *, size_t> &consumers) {
  auto readers = [&](const IOpPtr &node) {
    const auto it = consumers.find(node.get());
    return it == consumers.end() ? size_t(0) : it->second;
  };
  if (value->op != Op::MATMUL || value->src[0]->op != Op::DIV || readers(value->src[0]) != 1)
    return std::nullopt;
  const IOpPtr &e = value->src[0]->src[0], &sum = value->src[0]->src[1];
  if (e->op != Op::EXP || readers(e) != 2 || !last_axis_reduce(*sum, ReduceKind::Sum) ||
      sum->src[0] != e || readers(sum) != 1 || e->src[0]->op != Op::SUB || readers(e->src[0]) != 1)
    return std::nullopt;
  const IOpPtr &scores = e->src[0]->src[0], &max = e->src[0]->src[1];
  if (!last_axis_reduce(*max, ReduceKind::Max) || max->src[0] != scores || readers(max) != 1 ||
      readers(scores) != 2)
    return std::nullopt;
  auto scalar = [](const IOp &node) -> const IOp * {
    return node.op == Op::CONST ? &node : broadcast_constant(node) ? node.src[0].get() : nullptr;
  };
  auto scaled_product = [&](const IOpPtr &node) {
    return node->op == Op::MATMUL ||
           ((node->op == Op::MUL || node->op == Op::DIV) && node->src[0]->op == Op::MATMUL) ||
           (node->op == Op::MUL && node->src[1]->op == Op::MATMUL);
  };
  Attention a{value, scores, max, sum};
  if (scores->op == Op::ADD) {
    const int side = scaled_product(scores->src[0]) ? 0 : 1;
    a.mask = scores->src[1 - side];
    a.product = scores->src[side];
    if (readers(a.product) != 1 || scaled_product(a.mask) || scalar(*a.mask))
      return std::nullopt;
  }
  if (const IOpPtr scaled = a.product; scaled->op == Op::MUL || scaled->op == Op::DIV) {
    const int side = scaled->src[0]->op == Op::MATMUL ? 0 : 1;
    const IOp *constant = scalar(*scaled->src[1 - side]);
    if (!constant || (scaled->op == Op::DIV && side != 0) || readers(scaled->src[side]) != 1)
      return std::nullopt;
    a.product = scaled->src[side];
    a.scale = std::get<float>(constant->arg);
    a.divides = scaled->op == Op::DIV;
  }
  if (a.product->op != Op::MATMUL)
    return std::nullopt;
  if (a.q()->shape.size() < 2 || a.k()->shape.size() < 2 || a.v()->shape.size() < 2)
    return std::nullopt;
  const auto &shape = a.product->shape;
  const std::vector<int> rows(shape.begin(), shape.end() - 1);
  if (scores->shape != shape || value->src[0]->shape != shape ||
      std::vector<int>(value->shape.begin(), value->shape.end() - 1) != rows)
    return std::nullopt;
  const auto count = element_count(shape);
  if (a.head() < 1 || a.head() > wgsl_attention_max_head || a.value_head() < 1 ||
      a.value_head() > wgsl_attention_max_head || a.queries() < wgsl_attention_rows ||
      a.keys() < 1 || count < 1 || count > std::numeric_limits<int>::max())
    return std::nullopt;
  if (!strided_view(a.v()))
    return std::nullopt;
  return a;
}

std::vector<const IOp *> attention_region(const Attention &a) {
  const IOp *probs = a.value->src[0].get(), *e = probs->src[0].get(), *shifted = e->src[0].get();
  std::vector<const IOp *> region{probs, e, a.sum.get(), shifted, a.max.get()};
  for (const IOp *node = shifted->src[0].get(); node != a.product.get();) {
    region.push_back(node);
    node = node->src[0] == a.mask || node->src[0]->op == Op::CONST || broadcast_constant(*node->src[0])
               ? node->src[1].get()
               : node->src[0].get();
  }
  region.push_back(a.product.get());
  return region;
}

bool stays_one_stage(const Attention &a, const std::unordered_set<const IOp *> &materialized) {
  const auto region = attention_region(a);
  return materialized.count(a.value.get()) &&
         std::none_of(region.begin(), region.end(),
                      [&](const IOp *node) { return materialized.count(node) != 0; }) &&
         reads_in_place(a.q(), materialized) && reads_in_place(a.k(), materialized) &&
         reads_in_place(a.v(), materialized) && (!a.mask || reads_in_place(a.mask, materialized));
}

bool buffer_view(const IOpPtr &operand, const GraphInfo &graph, const Fusions &epilogues) {
  if (view_operand(operand, graph))
    return true;
  if (!is_movement(*operand))
    return false;
  IOpPtr node = operand;
  for (; is_movement(*node); node = node->src[0])
    if (graph.consumers.at(node.get()) != 1)
      return false;
  return epilogues.count(node.get()) && strided_view(operand);
}

void add_attention_views(const Attention &a, const GraphInfo &graph, const Fusions &epilogues, Views &views) {
  for (const IOpPtr &operand : {a.q(), a.k()})
    if (buffer_view(operand, graph, epilogues))
      views[operand.get()] = a.product;
  if (buffer_view(a.v(), graph, epilogues))
    views[a.v().get()] = a.value;
}

void join_attentions(const std::vector<Attention> &attentions, const GraphInfo &graph,
                     Fusions &epilogues, Prologues &prologues, Views &views) {
  std::unordered_set<const IOp *> region;
  for (const auto &a : attentions) {
    region.insert(a.value.get());
    for (const IOp *node : attention_region(a))
      region.insert(node);
  }
  std::erase_if(epilogues, [&](const auto &fusion) {
    return region.count(fusion.first) || region.count(fusion.second.get());
  });
  std::erase_if(prologues, [&](const IOp *reduce) { return region.count(reduce) != 0; });
  for (const auto &a : attentions) {
    epilogues[a.value.get()] = a.product;
    add_attention_views(a, graph, epilogues, views);
  }
}


Partition select_partition(std::span<const IOpPtr> roots, const GraphInfo &graph,
                           genType backend, ScheduleMode mode,
                           const PartitionObserver &observer = {}) {
  const auto views = automatic_views(graph, backend, mode);
  auto reread = stored_reread_values(graph, backend);
  const auto rereadable = rereadable_values(graph);
  std::unordered_set<const IOp *> copied_views;
  for (const auto &[operand, matmul] : select_views(graph))
    if (!views.count(operand))
      copied_views.insert(operand);
  auto result = partition(roots, graph.order, {}, {}, views);
  std::vector<Attention> attentions;
  if (backend == genType::WGSL && sum_order(mode, backend) == SumOrder::Reordered)
    for (const auto &node : graph.order)
      if (auto a = match_attention(node, graph.consumers))
        attentions.push_back(std::move(*a));
  RowReductions row_reductions;
  if (observer)
    observer(result.stages);
  const auto fusions = ReductionPrologue::select(graph, result.stages, backend, mode, reread);
  reread.insert(fusions.stored.begin(), fusions.stored.end());
  auto prologues = fusions.prologues;
  std::unordered_map<const IOp *, size_t> position;
  if (backend == genType::CUDA && mode != ScheduleMode::Baseline)
    for (size_t i = 0; i < graph.order.size(); i++)
      if (row_reduction(*graph.order[i])) {
        row_reductions.insert(graph.order[i].get());
        position.emplace(graph.order[i].get(), i);
      }
  auto inline_rows = [&](const RowGroup &group) {
    return std::all_of(group.reductions.begin(), group.reductions.end(),
                       [&](const IOpPtr &reduce) { return row_reductions.count(reduce.get()) != 0; });
  };
  for (;;) {
    result.epilogues = fusions.epilogues;
    result.prologues = prologues;
    std::erase_if(result.epilogues, [&](const auto &fusion) {
      return row_reductions.count(fusion.second.get()) != 0;
    });
    std::erase_if(result.prologues,
                  [&](const IOp *reduce) { return row_reductions.count(reduce) != 0; });
    auto joined_views = views;
    join_attentions(attentions, graph, result.epilogues, result.prologues, joined_views);
    const Fusions joined = result.epilogues;
    result = partition(roots, graph.order, result.epilogues, result.prologues, joined_views,
                       row_reductions, reread, rereadable);
    result.copied_views = copied_views;
    if (backend == genType::WGSL)
      cap_wgsl_reads(result, roots, graph.order, reread, rereadable);
    std::unordered_set<const IOp *> materialized;
    for (const auto &value : result.stages)
      materialized.insert(value.get());
    auto views_survive_partition = [&](const Attention &a) {
      for (const IOpPtr &x : {a.q(), a.k(), a.v()})
        if (buffer_view(x, graph, joined) != buffer_view(x, graph, result.epilogues))
          return false;
      return true;
    };
    bool changed = std::erase_if(attentions, [&](const Attention &a) {
                     return !stays_one_stage(a, materialized) || !views_survive_partition(a);
                   }) != 0;
    result.attention_values.clear();
    for (const auto &a : attentions)
      result.attention_values.insert(a.value.get());
    for (const auto &value : result.stages) {
      const auto rows = reached(value, materialized, row_reductions);
      if (rows.empty())
        continue;
      const auto group = row_group(value, materialized);
      if (group && inline_rows(*group)) {
        if (group->reductions.size() > cuda_row_max_reductions) {
          row_reductions.erase(group->reductions.front().get());
          changed = true;
        }
        result.row_groups.emplace(value.get(), *group);
        continue;
      }
      bool yielded = false;
      for (const auto *reduce : reached(value, materialized, result.prologues)) {
        auto stored = materialized;
        stored.insert(reduce->src[0].get());
        const auto operand = row_group(reduce->src[0], stored);
        if (operand && operand->reductions.size() >= 2 && inline_rows(*operand)) {
          prologues.erase(reduce);
          yielded = true;
        }
      }
      if (!yielded) {
        const IOp *latest = *std::max_element(
            rows.begin(), rows.end(),
            [&](const IOp *a, const IOp *b) { return position.at(a) < position.at(b); });
        bool differs = false;
        for (const auto *reduce : rows)
          if (reduce->src[0]->shape != latest->src[0]->shape) {
            row_reductions.erase(reduce);
            differs = true;
          }
        if (!differs)
          for (const auto *reduce : rows)
            row_reductions.erase(reduce);
      }
      changed = true;
    }
    if (!changed)
      return result;
  }
}

StagePlan selected_stage(const IOpPtr &value, const Partition &selected, genType backend,
                         ScheduleMode mode, const std::unordered_set<const IOp *> &materialized) {
  if (const auto count = element_count(value->shape); count > std::numeric_limits<int>::max())
    throw std::overflow_error("plan stores " + op_to_str(value->op) + " id " +
                              std::to_string(value->id) + " of shape " +
                              shape_to_str(value->shape) + ", " + std::to_string(count) +
                              " elements; a buffer holds at most INT_MAX");
  StagePlan stage{};
  stage.value = value;
  if (auto group = selected.row_groups.find(value.get()); group != selected.row_groups.end()) {
    stage.schedule = cuda_row_group(group->second.columns, stage.reason);
  } else if (selected.attention_values.count(value.get())) {
    stage.schedule = {ScheduleKind::WgslAttention};
    stage.reason = "attention with an online softmax over " +
                   std::to_string(value->src[0]->shape.back()) + " keys";
    if (value->src[0]->src[0]->src[0]->src[0]->op == Op::ADD)
      stage.reason = "masked " + stage.reason;
  } else {
    stage.compute = needs_stage(*value) ? value : nullptr;
    if (auto fused = selected.epilogues.find(value.get()); fused != selected.epilogues.end())
      stage.compute = fused->second;
    stage.schedule = mode == ScheduleMode::Baseline
                         ? baseline_recipe(stage, backend, stage.reason)
                         : default_recipe(stage, backend, materialized, stage.reason, selected.copied_views);
  }
  if (stage.compute && stage.compute != stage.value)
    stage.reason += stage.compute->op == Op::REDUCE
                        ? "; fused reduction epilogue" : "; fused matmul epilogue";
  if (selected.prologues.count(stage.compute.get()))
    stage.reason += "; fused reduction prologue";
  return stage;
}
}

SumOrder sum_order(ScheduleMode mode, genType backend) {
  return mode == ScheduleMode::Default && backend != genType::ASM ? SumOrder::Reordered
                                                                 : SumOrder::Strict;
}

LoopNest loop_nest(const StagePlan &stage) {
  const IOp *compute = stage.compute.get();
  const bool matmul = compute && compute->op == Op::MATMUL;
  const bool reduce = compute && compute->op == Op::REDUCE;
  const int steps = matmul   ? compute->src[0]->shape.back()
                    : reduce ? reduction_size(compute->src[0]->shape, compute->reduction.axes)
                             : 0;
  LoopNest nest = loop_nest(checked_numel(stage.value->shape), steps, stage.schedule.transforms);
  const int partials = nest.partials();
  if (nest.lanes() == 1 && partials == 1 && !nest.shared_steps())
    return nest;
  if (!nest.outputs || !nest.steps)
    throw std::invalid_argument(
        "lanes and partial sums need a matmul or reduction with a nonempty output and domain");
  if (partials > 1 && (!reduce || nest.lanes() > 1))
    throw std::invalid_argument("partials need a reduction stage without lanes");
  return nest;
}

StageSchedule unroll_axis(const StagePlan &stage, int axis, int lanes) {
  const auto &shape = stage.value->shape;
  if (axis < 0 || static_cast<size_t>(axis) >= shape.size())
    throw std::invalid_argument("unroll: the stage has no output axis " + std::to_string(axis));
  if (checked_numel(shape) == 0)
    throw std::invalid_argument("unroll: an empty output has no lanes");
  if (lanes < 2 || shape[static_cast<size_t>(axis)] % lanes)
    throw std::invalid_argument("unroll: " + std::to_string(lanes) + " lanes do not divide output axis " +
                                std::to_string(axis));
  long long stride = 1;
  for (size_t d = static_cast<size_t>(axis) + 1; d < shape.size(); d++)
    stride *= shape[d];
  StageSchedule schedule = stage.schedule;
  const LoopNest nest = loop_nest(stage);
  for (size_t a = 0; a < nest.axes.size(); a++) {
    const Axis &loop = nest.axes[a];
    const long long end = static_cast<long long>(loop.stride) * loop.extent;
    if (loop.kind != AxisKind::Loop || stride < loop.stride || stride % loop.stride ||
        end % (stride * lanes))
      continue;
    if (stride > loop.stride)
      schedule.transforms.push_back(
          {TransformKind::Split, static_cast<int>(a), static_cast<int>(stride / loop.stride)});
    schedule.transforms.push_back({TransformKind::Unroll, static_cast<int>(a), lanes});
    return schedule;
  }
  throw std::invalid_argument("unroll: no loop axis holds " + std::to_string(lanes) +
                              " neighbors along output axis " + std::to_string(axis));
}

StageSchedule group_sum(const StagePlan &stage, int partials) {
  StageSchedule schedule = stage.schedule;
  const LoopNest nest = loop_nest(stage);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce) {
      schedule.transforms.push_back({TransformKind::Group, static_cast<int>(a), partials});
      return schedule;
    }
  throw std::invalid_argument("group: the stage has no reduce axis");
}

StageSchedule shared_tile(const StagePlan &stage, int lanes, int steps) {
  const auto &shape = stage.value->shape;
  const bool matmul = stage.compute && stage.compute->op == Op::MATMUL &&
                      stage.compute->src[0]->shape.size() >= 2 &&
                      stage.compute->src[1]->shape.size() >= 2;
  const int tile = 16 * lanes;
  if (!matmul || lanes < 1 || lanes > 8 || shape.size() < 2 || shape.back() < 2 ||
      shape[shape.size() - 2] < 2 || checked_numel(shape) == 0 ||
      stage.compute->src[0]->shape.back() == 0)
    throw std::invalid_argument("shared tile: needs 1 to 8 lanes and a matmul with a nonempty "
                                "output of at least 2 rows and 2 columns and K of at least 1");
  const int m = shape[shape.size() - 2], n = shape.back();
  StagePlan staged = stage;
  staged.schedule = {};
  auto loop_at = [&](long long stride) {
    const LoopNest nest = loop_nest(staged);
    for (size_t a = 0; a < nest.axes.size(); a++)
      if (nest.axes[a].kind == AxisKind::Loop && nest.axes[a].stride == stride)
        return static_cast<int>(a);
    throw std::logic_error("shared tile: the nest has no loop axis of that stride");
  };
  auto apply = [&](TransformKind kind, long long stride, int amount) {
    staged.schedule.transforms.push_back({kind, loop_at(stride), amount});
  };
  const long long matrix = static_cast<long long>(m) * n;
  if (checked_numel(shape) > matrix)
    apply(TransformKind::Split, 1, static_cast<int>(matrix));
  apply(TransformKind::Split, 1, n);
  const long long columns = (n + tile - 1LL) / tile * tile;
  if (n % tile)
    apply(TransformKind::Pad, 1, tile);
  if (m % tile)
    apply(TransformKind::Pad, columns, tile);
  apply(TransformKind::Local, columns, 16);
  if (lanes > 1)
    apply(TransformKind::Unroll, 16 * columns, lanes);
  apply(TransformKind::Local, 1, 16);
  if (lanes > 1)
    apply(TransformKind::Unroll, 16, lanes);
  const LoopNest nest = loop_nest(staged);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce)
      staged.schedule.transforms.push_back({TransformKind::Share, static_cast<int>(a), steps});
  loop_nest(staged);
  return staged.schedule;
}

namespace schedule_detail {
StageSchedule rectangular_shared_tile(const StagePlan &stage, int block_m, int block_n, int steps) {
  const auto &shape = stage.value->shape;
  const bool matmul = stage.compute && stage.compute->op == Op::MATMUL &&
                      stage.compute->src[0]->shape.size() >= 2 &&
                      stage.compute->src[1]->shape.size() >= 2;
  if (!matmul || shape.size() < 2 || checked_numel(shape) == 0 ||
      stage.compute->src[0]->shape.back() == 0)
    throw std::invalid_argument("rectangular shared tile: needs a rank-2-or-more matmul with a "
                                "nonempty output and K of at least 1");
  const int m = shape[shape.size() - 2], n = shape.back();
  if ((m < 2 && n < 2) || block_m < 1 || block_n < 1 || (block_m == 1 && block_n == 1) ||
      block_m > max_local_threads / block_n || (m == 1 && block_m != 1) ||
      (n == 1 && block_n != 1) || steps < 2 || steps > max_shared_steps)
    throw std::invalid_argument("rectangular shared tile: invalid block dimensions or share steps");
  StagePlan staged = stage;
  staged.schedule = {};
  auto loop_at = [&](long long stride) {
    const LoopNest nest = loop_nest(staged);
    for (size_t a = 0; a < nest.axes.size(); a++)
      if (nest.axes[a].kind == AxisKind::Loop && nest.axes[a].stride == stride)
        return static_cast<int>(a);
    throw std::logic_error("rectangular shared tile: the nest has no loop axis of that stride");
  };
  auto apply = [&](TransformKind kind, long long stride, int amount) {
    staged.schedule.transforms.push_back({kind, loop_at(stride), amount});
  };
  const long long matrix = static_cast<long long>(m) * n;
  if (checked_numel(shape) > matrix)
    apply(TransformKind::Split, 1, static_cast<int>(matrix));
  if (m > 1 && n > 1)
    apply(TransformKind::Split, 1, n);
  const long long columns =
      block_n > 1 ? (n + block_n - 1LL) / block_n * block_n : static_cast<long long>(n);
  if (block_n > 1 && n % block_n)
    apply(TransformKind::Pad, 1, block_n);
  if (block_m > 1 && m % block_m)
    apply(TransformKind::Pad, columns, block_m);
  if (block_m > 1)
    apply(TransformKind::Local, columns, block_m);
  if (block_n > 1)
    apply(TransformKind::Local, 1, block_n);
  const LoopNest nest = loop_nest(staged);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce)
      staged.schedule.transforms.push_back({TransformKind::Share, static_cast<int>(a), steps});
  loop_nest(staged);
  return staged.schedule;
}
}

StageSchedule reduction_tile(const StagePlan &stage, int outputs, int steps) {
  const IOp *reduce = stage.compute.get();
  if (!reduce || stage.compute != stage.value || reduce->op != Op::REDUCE ||
      !contiguous_reduction(*reduce) || outputs < 2 || checked_numel(stage.value->shape) == 0 ||
      reduction_size(reduce->src[0]->shape, reduce->reduction.axes) == 0)
    throw std::invalid_argument("reduction tile: needs 2 or more outputs to a block and an unfused "
                                "reduction over trailing axes with a nonempty output and domain");
  StagePlan staged = stage;
  staged.schedule = {};
  if (checked_numel(stage.value->shape) % outputs)
    staged.schedule.transforms.push_back({TransformKind::Pad, 0, outputs});
  staged.schedule.transforms.push_back({TransformKind::Local, 0, outputs});
  const LoopNest nest = loop_nest(staged);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce)
      staged.schedule.transforms.push_back({TransformKind::Share, static_cast<int>(a), steps});
  loop_nest(staged);
  return staged.schedule;
}

StageSchedule unroll_flat(int width) {
  StageSchedule schedule;
  schedule.transforms = {{TransformKind::Unroll, 0, width}};
  return schedule;
}

std::optional<CudaTree> cuda_tree(const StageSchedule &schedule) {
  std::vector<int> amounts;
  for (const Transform &t : schedule.transforms)
    if (t.kind == TransformKind::Group)
      amounts.push_back(t.amount);
  if (amounts.empty())
    return std::nullopt;
  return CudaTree{amounts[0] * (amounts.size() > 1 ? amounts[1] : 1),
                  amounts.size() > 2 ? amounts[2] : 1};
}

StageSchedule tree_reduction_schedule(int threads, int blocks) {
  auto power_of_two = [](int n, int low, int high) { return n >= low && n <= high && !(n & (n - 1)); };
  if (!power_of_two(threads, 32, 1024) || !power_of_two(blocks, 1, 32))
    throw std::invalid_argument(
        "a CUDA tree has a power of two from 32 to 1024 threads and from 1 to 32 blocks");
  if (threads == 32 && blocks > 1)
    throw std::invalid_argument("a CUDA tree of one warp does not split across blocks");
  if (threads == 32)
    return grouped({32});
  return blocks > 1 ? grouped({32, threads / 32, blocks}) : grouped({32, threads / 32});
}

std::optional<StridedView> strided_view(const IOpPtr &node) {
  std::vector<const IOp *> chain;
  IOpPtr source = node;
  for (; is_movement(*source); source = source->src[0])
    chain.push_back(source.get());
  auto strides = contiguous_strides(source->shape);
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    const IOp &movement = **it;
    if (movement.op == Op::PERMUTE) {
      std::vector<std::int64_t> permuted(movement.permutation.size());
      for (size_t d = 0; d < permuted.size(); d++)
        permuted[d] = strides[movement.permutation[d]];
      strides = std::move(permuted);
      continue;
    }
    const auto &from = movement.src[0]->shape;
    const auto dense = contiguous_strides(from);
    for (size_t d = 0; d < from.size(); d++)
      if (from[d] != 1 && strides[d] != dense[d])
        return std::nullopt;
    strides = contiguous_strides(movement.shape);
  }
  return StridedView{source, std::move(strides)};
}

std::optional<RowGroup> schedule_detail::row_group(
    const IOpPtr &value, const std::unordered_set<const IOp *> &materialized) {
  RowGroup group{};
  std::unordered_set<const IOp *> seen;
  std::vector<std::pair<IOpPtr, bool>> pending{{value, false}};
  while (!pending.empty()) {
    auto [node, expanded] = std::move(pending.back());
    pending.pop_back();
    if (expanded) {
      if (node->op == Op::REDUCE)
        group.reductions.push_back(std::move(node));
      continue;
    }
    if (!seen.insert(node.get()).second)
      continue;
    if (node != value) {
      if (is_leaf(*node) || materialized.count(node.get()))
        continue;
      if (is_movement(*node)) {
        if (!reads_in_place(node, materialized))
          return std::nullopt;
        continue;
      }
    }
    if (!is_elementwise(*node) && !row_reduction(*node))
      return std::nullopt;
    pending.push_back({node, true});
    for (auto it = node->src.rbegin(); it != node->src.rend(); ++it)
      pending.push_back({*it, false});
  }
  if (group.reductions.empty())
    return std::nullopt;
  group.shape = group.reductions.front()->src[0]->shape;
  auto per_row = group.shape;
  per_row.back() = 1;
  for (const auto &reduce : group.reductions)
    if (reduce->src[0]->shape != group.shape)
      return std::nullopt;
  if (value->shape != group.shape && (value->shape != per_row || group.reductions.size() < 2))
    return std::nullopt;
  group.columns = group.shape.back();
  group.rows = checked_numel(group.shape) / group.columns;
  return group;
}

std::vector<MatmulTerm> matmul_terms(const IOp &compute, int side,
                                     const std::vector<std::int64_t> &strides) {
  const auto &out = compute.shape, &shape = compute.src[side]->shape;
  const auto divisors = contiguous_strides(out);
  const size_t rank = shape.size(), lead = out.size() - rank;
  std::vector<MatmulTerm> terms;
  for (size_t d = 0; d < rank; d++) {
    if (shape[d] == 1 || d == rank - 1 - side)
      continue;
    const size_t axis = side && d == rank - 1 ? out.size() - 1 : lead + d;
    const bool leading = std::all_of(out.begin(), out.begin() + axis, [](int e) { return e == 1; });
    terms.push_back({divisors[axis], leading ? 0 : out[axis], strides[d]});
  }
  return terms;
}

StridedView matmul_operand(const std::vector<BufferDescriptor> &buffers,
                           const IOpPtr &operand) {
  bool stored = operand->op == Op::CONST ||
                std::any_of(buffers.begin(), buffers.end(), [&](const BufferDescriptor &b) {
                  return b.source == operand;
                });
  if (stored)
    return {operand, contiguous_strides(operand->shape)};
  auto view = strided_view(operand);
  if (!view || view->source == operand)
    throw std::logic_error("matmul operand is neither stored nor a strided view");
  return *view;
}

bool broadcast_constant(const IOp &node) {
  return node.op == Op::EXPAND && node.src[0]->op == Op::CONST;
}

std::vector<IOpPtr> schedule_detail::validate_forest(std::span<const IOpPtr> roots) {
  return validate_graph(roots).order;
}

std::vector<StagePlan> schedule_detail::partition_forest(
    std::span<const IOpPtr> roots, const std::vector<IOpPtr> &order,
    genType backend, ScheduleMode mode, const PartitionObserver &observer) {
  check_backend(backend);
  if (mode != ScheduleMode::Baseline && mode != ScheduleMode::Default)
    throw std::invalid_argument("unknown schedule mode");
  GraphInfo graph{order, {}, count_consumers(roots, order)};
  const auto computed = [](std::vector<IOpPtr> stages) {
    std::erase_if(stages, [](const IOpPtr &node) { return node->op == Op::ARRAY; });
    return stages;
  };
  PartitionObserver unfused;
  if (observer)
    unfused = [&](const std::vector<IOpPtr> &stages) { observer(computed(stages)); };
  const auto selected = select_partition(roots, graph, backend, mode, unfused);
  std::unordered_set<const IOp *> materialized;
  for (const auto &value : selected.stages)
    materialized.insert(value.get());
  std::vector<StagePlan> stages;
  for (const auto &value : computed(selected.stages))
    stages.push_back(selected_stage(value, selected, backend, mode, materialized));
  return stages;
}

KernelPlan plan_stages(const IOpPtr &root, genType backend, ScheduleMode mode,
                       const PartitionObserver &observer) {
  check_backend(backend);
  if (mode != ScheduleMode::Baseline && mode != ScheduleMode::Default)
    throw std::invalid_argument("unknown schedule mode");
  GraphInfo graph = validate_graph({&root, 1});
  const auto selected = select_partition({&root, 1}, graph, backend, mode, observer);
  std::unordered_set<const IOp *> materialized;
  for (const auto &value : selected.stages)
    materialized.insert(value.get());
  KernelPlan plan;
  plan.root = root;
  for (const auto &input : graph.inputs)
    plan.buffer_specs.push_back({BufferRole::Input, input->shape, input});
  for (const auto &value : selected.stages) {
    StagePlan stage = selected_stage(value, selected, backend, mode, materialized);
    stage.destination_buffer = plan.buffer_specs.size();
    plan.buffer_specs.push_back({value == root ? BufferRole::Output
                                               : BufferRole::Scratch,
                                 value->shape, value});
    plan.stages.push_back(std::move(stage));
  }
  auto bindings = buffer_map(plan);
  for (auto &stage : plan.stages)
    stage.read_buffers = stage_reads(stage, bindings);
  validate_plan(plan, backend, sum_order(mode, backend));
  return plan;
}

KernelPlan schedule_detail::one_stage_plan(StagePlan stage, genType backend, SumOrder order) {
  KernelPlan plan;
  plan.root = stage.value;
  for (const auto &input : bound_inputs(validate_graph({&plan.root, 1}).inputs, {&stage, 1}))
    plan.buffer_specs.push_back({BufferRole::Input, input->shape, input});
  stage.destination_buffer = plan.buffer_specs.size();
  plan.buffer_specs.push_back({BufferRole::Output, stage.value->shape, stage.value});
  stage.read_buffers = stage_reads(stage, buffer_map(plan));
  plan.stages.push_back(std::move(stage));
  validate_plan(plan, backend, order);
  return plan;
}

void validate_plan(const KernelPlan &plan, genType backend, SumOrder order) {
  check_backend(backend);
  GraphInfo graph = validate_graph({&plan.root, 1});
  std::unordered_set<const IOp *> members;
  for (const auto &node : graph.order)
    members.insert(node.get());
  const auto baseline = partition({&plan.root, 1}, graph.order, {}).stages;
  const auto candidates = select_fusions(graph, baseline, true);
  std::unordered_set<const IOp *> owners;
  for (const auto &stage : plan.stages)
    if (stage.compute && stage.compute != stage.value && stage.compute->op == Op::MATMUL)
      owners.insert(stage.compute.get());
  const auto legal = legal_epilogues(graph, baseline, owners);
  Fusions fusions;
  std::unordered_set<const IOp *> fused_computes;
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  RowReductions rows;
  for (const auto &stage : plan.stages) {
    if (!stage.value || !members.count(stage.value.get()))
      throw std::invalid_argument("stage value is not in the root graph");
    if (stage.schedule.kind == ScheduleKind::CudaTreeRow) {
      const auto group = row_group(stage.value, materialized);
      if (!group)
        throw std::invalid_argument("CUDA row stage is not a legal row group");
      for (const auto &reduce : group->reductions)
        rows.insert(reduce.get());
      continue;
    }
    if (stage.schedule.kind == ScheduleKind::WgslAttention) {
      const auto a = match_attention(stage.value, graph.consumers);
      if (!a || !stays_one_stage(*a, materialized))
        throw std::invalid_argument("WGSL attention stage does not compute a legal attention");
      if (!fused_computes.insert(a->product.get()).second ||
          !fusions.emplace(stage.value.get(), a->product).second)
        throw std::invalid_argument("duplicate fused compute");
      continue;
    }
    if (!stage.compute) {
      if (needs_stage(*stage.value))
        throw std::invalid_argument("stage is missing its compute operation");
      continue;
    }
    if (!members.count(stage.compute.get()) || !needs_stage(*stage.compute))
      throw std::invalid_argument("stage compute is not a graph compute node");
    if (stage.value == stage.compute)
      continue;
    if (!fused_computes.insert(stage.compute.get()).second)
      throw std::invalid_argument("duplicate fused compute");
    const auto &value = stage.value;
    const auto &compute = stage.compute;
    const auto &epilogues = compute->op == Op::REDUCE ? candidates : legal;
    auto epilogue = epilogues.find(value.get());
    if (epilogue == epilogues.end() || epilogue->second != compute)
      throw std::invalid_argument(compute->op == Op::REDUCE
                                      ? "invalid reduction epilogue"
                                      : "stage value is not a legal epilogue of its matmul");
    if (!fusions.emplace(value.get(), compute).second)
      throw std::invalid_argument("duplicate fused stage");
  }
  auto stops = boundary_set(baseline);
  stops.insert(materialized.begin(), materialized.end());
  for (const auto &stage : plan.stages) {
    if (!stage.compute || stage.compute == stage.value)
      continue;
    bool evaluates_compute = false;
    for (const auto *node : fused_nodes(stage.value.get(), stops))
      for (const auto &source : node->src) {
        evaluates_compute = evaluates_compute || source == stage.compute;
        if (source != stage.compute && !is_leaf(*source) && !materialized.count(source.get()) &&
            stops.count(source.get()))
          throw std::invalid_argument("fused stage reads a value no stage stores");
      }
    if (!evaluates_compute)
      throw std::invalid_argument("fused stage reads its compute through a stored value");
  }
  for (const auto &[value, compute] : fusions)
    if (rows.count(compute.get()))
      throw std::invalid_argument("a CUDA row reduction is also a fused compute");
  auto prologues = ReductionPrologue::infer(graph, plan.stages);
  std::erase_if(prologues, [&](const IOp *reduce) { return rows.count(reduce) != 0; });
  auto views = select_views(graph, plan.stages);
  for (const auto &stage : plan.stages)
    if (stage.schedule.kind == ScheduleKind::WgslAttention)
      add_attention_views(*match_attention(stage.value, graph.consumers), graph, fusions, views);
  const auto rereadable = rereadable_values(graph);
  std::unordered_set<const IOp *> reread;
  for (const auto &stage : plan.stages)
    if (rereadable.count(stage.value.get()))
      reread.insert(stage.value.get());
  auto expected = partition({&plan.root, 1}, graph.order, fusions, prologues, views, rows, reread,
                            rereadable);
  if (backend == genType::WGSL)
    cap_wgsl_reads(expected, {&plan.root, 1}, graph.order, reread, rereadable);
  const auto &expected_stages = expected.stages;
  const auto inputs = bound_inputs(graph.inputs, plan.stages);
  if (plan.stages.size() != expected_stages.size() ||
      plan.buffer_specs.size() != inputs.size() + expected_stages.size() ||
      plan.buffer_specs.size() > size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("plan has incorrect stage or buffer coverage");
  for (size_t i = 0; i < inputs.size(); i++) {
    const auto &buffer = plan.buffer_specs[i];
    if (buffer.role != BufferRole::Input || buffer.source != inputs[i] ||
        buffer.shape != inputs[i]->shape)
      throw std::invalid_argument("plan inputs are not exact and first-use ordered");
  }
  for (size_t i = 0; i < plan.stages.size(); i++) {
    const auto &stage = plan.stages[i];
    size_t destination = inputs.size() + i;
    const auto &buffer = plan.buffer_specs[destination];
    BufferRole role = i + 1 == plan.stages.size() ? BufferRole::Output
                                                 : BufferRole::Scratch;
    if (stage.value != expected_stages[i] ||
        stage.destination_buffer != destination || buffer.role != role ||
        buffer.source != stage.value || buffer.shape != stage.value->shape)
      throw std::invalid_argument("plan stage destination, order or buffer is incorrect");
    validate_schedule(stage, backend);
    if (stage.schedule.kind == ScheduleKind::ScatterInPlace && plan.stages.size() != 1)
      throw std::invalid_argument("an in-place scatter is its plan's only stage");
    if (order == SumOrder::Strict && reassociates(stage))
      throw std::invalid_argument("stage " + std::to_string(i) +
                                  " reorders a sum, which the strict sum order forbids");
  }
  auto bindings = buffer_map(plan);
  std::unordered_set<const IOp *> produced;
  for (const auto &stage : plan.stages) {
    if (stage.compute) {
      for (const auto &s : stage.compute->src) {
        if (!is_leaf(*s) && !produced.count(s.get()) &&
            !prologues.count(stage.compute.get()) && !views.count(s.get()) &&
            !inline_operand(*stage.compute, *s))
          throw std::invalid_argument("compute operand has no preceding materialization");
      }
      if (prologues.count(stage.compute.get()) &&
          std::any_of(stage.schedule.transforms.begin(), stage.schedule.transforms.end(),
                      [](const Transform &t) { return t.kind == TransformKind::Share; }))
        throw std::invalid_argument("a shared chunk needs a stored reduction operand");
    }
    const auto expected_reads = stage_reads(stage, bindings);
    if (stage.read_buffers != expected_reads)
      throw std::invalid_argument("plan read buffers are not exact and ordered");
    for (size_t b : expected_reads) {
      if (b >= stage.destination_buffer ||
          plan.buffer_specs[b].role == BufferRole::Output)
        throw std::invalid_argument("stage reads a buffer without a preceding producer");
    }
    produced.insert(stage.value.get());
  }
}

bool groups_steps(const StageSchedule &schedule) {
  return std::any_of(schedule.transforms.begin(), schedule.transforms.end(),
                     [](const Transform &t) { return t.kind == TransformKind::Group; });
}

bool block_local(const StageSchedule &schedule) {
  return std::any_of(schedule.transforms.begin(), schedule.transforms.end(),
                     [](const Transform &t) { return t.kind == TransformKind::Local; });
}

bool reassociates(const StagePlan &stage) {
  if (stage.schedule.kind == ScheduleKind::CudaTreeRow ||
      stage.schedule.kind == ScheduleKind::WgslAttention)
    return true;
  return groups_steps(stage.schedule) && stage.compute &&
         (stage.compute->reduction.kind == ReduceKind::Sum ||
          stage.compute->reduction.kind == ReduceKind::Mean);
}

std::uint64_t reordered_terms(const KernelPlan &plan, size_t index) {
  const StagePlan &stage = plan.stages.at(index);
  if (!reassociates(stage))
    return 0;
  if (stage.compute && stage.compute->op == Op::REDUCE)
    return reduction_size(stage.compute->src[0]->shape, stage.compute->reduction.axes);
  if (stage.schedule.kind == ScheduleKind::WgslAttention) {
    const auto a = attentions(plan)[index];
    return a ? static_cast<std::uint64_t>(a->keys()) : 0;
  }
  const auto rows = row_groups(plan)[index];
  const bool sums = rows && std::any_of(rows->reductions.begin(), rows->reductions.end(),
                                        [](const IOpPtr &r) {
                                          return r->reduction.kind == ReduceKind::Sum ||
                                                 r->reduction.kind == ReduceKind::Mean;
                                        });
  return sums ? static_cast<std::uint64_t>(rows->columns) : 0;
}

double reordered_sum_bound(const KernelPlan &plan) {
  std::uint64_t terms = 0;
  for (size_t i = 0; i < plan.stages.size(); ++i)
    terms = std::max(terms, reordered_terms(plan, i));
  return 2.0 * double(terms) * 0x1p-24;
}

std::vector<std::optional<RowGroup>> row_groups(const KernelPlan &plan) {
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  std::vector<std::optional<RowGroup>> groups;
  for (const auto &stage : plan.stages)
    groups.push_back(stage.schedule.kind == ScheduleKind::CudaTreeRow
                         ? row_group(stage.value, materialized)
                         : std::nullopt);
  return groups;
}

std::vector<std::optional<Attention>> attentions(const KernelPlan &plan) {
  std::vector<std::optional<Attention>> result(plan.stages.size());
  if (std::none_of(plan.stages.begin(), plan.stages.end(), [](const StagePlan &stage) {
        return stage.schedule.kind == ScheduleKind::WgslAttention;
      }))
    return result;
  const GraphInfo graph = validate_graph({&plan.root, 1});
  std::unordered_set<const IOp *> materialized;
  for (const auto &stage : plan.stages)
    materialized.insert(stage.value.get());
  for (size_t i = 0; i < plan.stages.size(); i++) {
    if (plan.stages[i].schedule.kind != ScheduleKind::WgslAttention)
      continue;
    auto a = match_attention(plan.stages[i].value, graph.consumers);
    if (a && stays_one_stage(*a, materialized))
      result[i] = std::move(a);
  }
  return result;
}

CudaScatterChunks cuda_scatter_chunks(const IOp &scatter) {
  constexpr std::uint64_t max_columns = 512;
  const auto &shape = scatter.shape;
  const auto axis = shape.begin() + scatter.axis + 1;
  CudaScatterChunks c{};
  c.rows = static_cast<std::uint64_t>(element_count(std::vector<int>(shape.begin(), axis)));
  c.width = static_cast<std::uint64_t>(element_count(std::vector<int>(axis, shape.end())));
  c.chunks = (c.width + max_columns - 1) / max_columns;
  c.per_lane = (c.width + c.chunks * 32 - 1) / (c.chunks * 32);
  return c;
}

CudaWalkColumns cuda_walk_columns(const IOp &scatter) {
  const int rows = scatter.shape[scatter.axis];
  int slices = 1;
  for (int d = 0; d < scatter.axis; d++)
    slices *= scatter.shape[d];
  const int width = checked_numel(scatter.shape) / (slices * rows);
  int groups = std::clamp(cuda_walk_threads / width, 1, rows);
  while (rows % groups)
    groups--;
  return CudaWalkColumns{rows, width, groups};
}

std::string schedule_name(ScheduleKind kind) {
  switch (kind) {
  case ScheduleKind::Scalar:
    return "scalar";
  case ScheduleKind::CudaTreeRow:
    return "cuda_tree_row";
  case ScheduleKind::CpuScatter:
    return "cpu_scatter";
  case ScheduleKind::CudaScatter:
    return "cuda_scatter";
  case ScheduleKind::CudaWalk:
    return "cuda_walk";
  case ScheduleKind::WgslAttention:
    return "wgsl_attention";
  case ScheduleKind::CudaOp:
    return "cuda_op";
  case ScheduleKind::ScatterInPlace:
    return "scatter_in_place";
  default:
    throw std::invalid_argument("unknown stage schedule kind");
  }
}

std::string schedule_text(const StageSchedule &schedule) {
  return schedule.transforms.empty() ? schedule_name(schedule.kind)
                                     : transforms_text(schedule.transforms);
}

std::string pretty_print_plan(const KernelPlan &plan) {
  std::ostringstream out;
  for (size_t i = 0; i < plan.stages.size(); i++) {
    const auto &stage = plan.stages[i];
    out << "stage " << i << " -> buffer " << stage.destination_buffer << " ";
    if (stage.value)
      out << op_to_str(stage.value->op) << " %" << stage.value->id << " "
          << shape_to_str(stage.value->shape);
    out << " schedule=" << schedule_text(stage.schedule);
    if (stage.schedule.row_threads)
      out << " threads=" << stage.schedule.row_threads;
    if (stage.compute && stage.compute != stage.value)
      out << " compute=%" << stage.compute->id;
    out << " reads=[";
    for (size_t j = 0; j < stage.read_buffers.size(); j++) {
      if (j)
        out << ",";
      out << stage.read_buffers[j];
    }
    out << "] " << stage.reason << "\n";
  }
  return out.str();
}
