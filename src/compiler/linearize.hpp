#ifndef LINEARIZE_HPP
#define LINEARIZE_HPP

#include <cassert>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include "compiler/schedule.hpp"

struct StageDescriptor {
  IOpPtr outer_loop;
  size_t destination_buffer;
  size_t output_numel;
  size_t instruction_begin;
  size_t instruction_end;
  std::vector<IOpPtr> external_dependencies;
  std::vector<size_t> read_buffers;
};

class Linearizer {
public:
  std::vector<IOpPtr> iops;
  std::vector<IOpPtr> buffers; // the input ARRAYs, in global order (buf0...)
  // Every global: inputs, then one scratch per intermediate stage in
  // execution order, then the output.
  std::vector<BufferDescriptor> buffer_specs;
  std::vector<StageDescriptor> stage_specs;

  // Fuses elementwise chains and index remaps (reshape, permute, slice, pad); materializes
  // reductions, matmuls, gathers, scatters and shared stage inputs in
  // scratch buffers. Empty stages emit no code.
  // Throws on graphs outside the supported float32 subset.
  void linearize(IOpPtr root);
  void linearize(const KernelPlan &plan);

  std::string pretty_print() const;

private:
  friend std::vector<const StagePlan *> lowered_stages(const KernelPlan &,
                                                       const Linearizer &);
  KernelPlan lowered_plan;
  std::vector<IOpPtr> lowered_iops;
  std::vector<std::tuple<IOpPtr, int, std::string>> lowered_sources;
  int next_id = 0;
  std::unordered_map<IOp *, IOpPtr> cache;        // ARRAY → DEFINE_GLOBAL
  std::unordered_map<IOp *, IOpPtr> stage_global; // stage node → DEFINE_GLOBAL
  // Caches are local to a stage because index maps depend on its destination.
  std::unordered_map<IOp *, IOpPtr> expr_cache;
  // A CUDA row stage's reductions, computed once at the top of each element.
  std::unordered_map<const IOp *, IOpPtr> row_reductions;
  std::map<std::vector<int>, IOpPtr> index_cache; // source shape → flat index
  std::vector<IOpPtr> coords;                     // destination coordinates
  std::vector<int> dest_shape;
  IOpPtr loop_var;
  // CONST INT values visible in each open lexical scope, outermost first.
  std::vector<std::unordered_map<int, IOpPtr>> int_scopes;
  std::vector<std::map<std::tuple<Op, int, int>, IOpPtr>> index_scopes;
  bool simplify_indices = false;
  // The index context above, as saved while a remap or a reduction prologue
  // step indexes another shape. Outermost first.
  struct IndexContext {
    std::vector<int> shape;
    IOpPtr index;
    std::vector<IOpPtr> coords;
    std::map<std::vector<int>, IOpPtr> indices;
    std::unordered_map<IOp *, IOpPtr> exprs;
  };
  std::vector<IndexContext> outer_contexts;

  IOpPtr emit(Op op, Dtype dt, std::variant<float, std::string, int> arg = 0);
  IOpPtr emit_expr(IOpPtr node);
  IOpPtr emit_expr_at(const IOpPtr &node, const IOpPtr &index);

  int alloc_id() { return next_id++; }

  IOpPtr iconst(int value);
  IOpPtr ibinary(Op op, IOpPtr lhs, IOpPtr rhs);
  IOpPtr add_term(IOpPtr sum, IOpPtr term); // sum may be null
  IOpPtr scale(IOpPtr value, int factor);
  IOpPtr open_loop(int start, int end);
  void close_loop(const IOpPtr &loop);
  IOpPtr coordinate(size_t dim);
  IOpPtr broadcast_index(const std::vector<int> &shape);
  IOpPtr read(const IOpPtr &node, const IOpPtr &index);
  IOpPtr define_acc(IOpPtr initial);
  IOpPtr read_acc(const IOpPtr &acc);
  void accumulate(Op op, const IOpPtr &acc, const IOpPtr &value);
  void emit_stage(const StagePlan &stage, const IOpPtr &global);
  IOpPtr emit_reduce(const IOpPtr &node);
  IOpPtr emit_matmul(const IOpPtr &node);
  IOpPtr emit_gather(const IOpPtr &node);
  IOpPtr emit_scatter(const IOpPtr &node);
  bool stored(const IOpPtr &node) const;
  void swap_context(IndexContext &context) noexcept;
  void enter(std::vector<int> shape, IOpPtr index);
  void leave();
  IOpPtr remap_source(IOpPtr node);
  std::pair<IOpPtr, IOpPtr> pad_source(const IOp &node);
  IOpPtr pad_value(const IOp &node, IOpPtr valid, IOpPtr value);

};

// Maps stages only for an unchanged plan and its construction-coupled scalar IR.
// Source nodes, buffers and scalar instructions must still match the lowering;
// input tensor values and diagnostic reasons may change. Throws std::logic_error.
std::vector<const StagePlan *> lowered_stages(const KernelPlan &plan,
                                              const Linearizer &lin);

#endif
