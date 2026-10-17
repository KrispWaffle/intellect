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
#include "graph.hpp"

enum class BufferRole { Input, Scratch, Output };

// One kernel parameter, in DEFINE_GLOBAL order. Input source is the lowered
// ARRAY it reads; Scratch and Output source is the node the stage computes.
struct BufferDescriptor {
  BufferRole role;
  std::vector<int> shape;
  IOpPtr source;
};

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

  // Fuses elementwise chains; materializes reductions, matmuls, and shared
  // stage inputs in scratch buffers. Empty stages emit no code.
  // Throws on graphs outside the supported float32 subset.
  void linearize(IOpPtr root);

  std::string pretty_print() const;

private:
  int next_id = 0;
  std::unordered_map<IOp *, IOpPtr> cache;        // ARRAY → DEFINE_GLOBAL
  std::unordered_map<IOp *, IOpPtr> stage_global; // stage node → DEFINE_GLOBAL
  // Caches are local to a stage because index maps depend on its destination.
  std::unordered_map<IOp *, IOpPtr> expr_cache;
  std::map<std::vector<int>, IOpPtr> index_cache; // source shape → flat index
  std::vector<IOpPtr> coords;                     // destination coordinates
  std::vector<int> dest_shape;
  IOpPtr loop_var;
  // CONST INT values visible in each open lexical scope, outermost first.
  std::vector<std::unordered_map<int, IOpPtr>> int_scopes;

  IOpPtr emit(Op op, Dtype dt, std::variant<float, std::string, int> arg = 0);
  IOpPtr emit_expr(IOpPtr node);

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
  void emit_stage(const IOpPtr &node, const IOpPtr &global);
  IOpPtr emit_reduce(const IOpPtr &node);
  IOpPtr emit_matmul(const IOpPtr &node);

  void collect_buffers(IOpPtr root, std::vector<IOpPtr> &buffers,
                       std::unordered_map<IOp *, bool> &visited);
  // state: false while on the DFS stack (cycle), true once checked
  void validate(const IOpPtr &root, std::unordered_map<IOp *, bool> &state);
  void validate_node(const IOpPtr &node, const std::string &where);
  std::vector<IOpPtr> schedule(const IOpPtr &root);
};

#endif
