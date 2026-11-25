#ifndef LINEARIZE_HPP
#define LINEARIZE_HPP

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>
#include "compiler/schedule.hpp"

// The one reduction of a stage that keeps a single accumulator: its step
// loop, the accumulator, and the ADD, MINIMUM or MAXIMUM of the accumulator
// and a term that updates it. loop and update are null for a min or max over
// one term, which the accumulator's initial value already holds. On CUDA and
// WGSL, a stage whose nest has Group axes deals this loop's steps among the
// threads of a block, a partial each, and folds the partials after it.
struct StageReduction {
  IOpPtr loop, acc, update;
};

// Without cuFuncSetAttribute a CUDA block gets at most 48 KiB of dynamic
// shared memory, which bounds a stage's DEFINE_SHARED arrays.
inline constexpr size_t max_shared_floats = 48 * 1024 / sizeof(float);

struct StageDescriptor {
  // The stage's LOOP nest, outermost first, over iterations: the Loop axes
  // of its loop nest. Its innermost body holds one STORE per lane,
  // output_numel / iterations of them unless the nest is padded: at the row-major position p in the
  // nest when there is one lane, else lane l of an Unroll axis of stride S at
  // (p / S) * S * lanes + l * S + p % S. The lanes of an outer Unroll axis
  // are groups of an inner one's lanes placed the same way. A CpuScatter or
  // CudaWalk stage instead has one LOOP whose iteration o stores its own
  // elements from an inner loop: o * A + k * B for k below
  // output_numel / iterations, its slice (B = 1) or its column of rows
  // (A = 1), then reads and rewrites only those elements.
  // A nest with padded axes runs more iterations than it has outputs. Each
  // of its STOREs names, after its value, one INDEX per padded digit: the
  // digit where it is a position of the output, else 0. The STORE's index
  // reads the digits through those INDEXes, so it never leaves the buffer,
  // and the STORE runs only where none of them changed its digit.
  std::vector<IOpPtr> loops;
  // The stage's second LOOP nest, if its lanes do not divide its output (a
  // loop nest's tail): after `loops` has written the whole groups of lanes,
  // this nest's one iteration stores the outputs left over, a lane each, at
  // the positions that follow. Empty otherwise.
  std::vector<IOpPtr> tail;
  size_t destination_buffer;
  size_t output_numel;
  size_t iterations;
  size_t instruction_begin;
  size_t instruction_end;
  std::vector<IOpPtr> external_dependencies;
  std::vector<size_t> read_buffers;
  // Absent when the stage has no accumulator, several, or other loops inside
  // its nest than the one that updates it.
  std::optional<StageReduction> reduction;
  // A stage whose nest has Local axes is the program of one thread of a GPU
  // block. The last `local` entries of loops are those axes: the digits of
  // the thread's index in its block, the first of them the highest, while
  // the loops before them are the digits of the block's index. The threads of
  // a block share the iterations of each loop in `dealt`: of T threads,
  // thread t runs iterations t, t + T, t + 2T, ..., as a thread's own
  // instructions do with what the threads share otherwise. The stage's DEFINE_SHARED
  // arrays hold shared_floats floats in all, and each loop in shared_steps
  // runs the steps of one shared chunk, reading its terms from them.
  size_t local = 0;
  std::vector<IOpPtr> dealt;
  std::vector<IOpPtr> shared_steps;
  size_t shared_floats = 0;
  // A ScatterInPlace stage, whose destination holds values before the stage
  // runs, has no STORE in the body of its loop nest. Iteration (i_0, i_1, ...)
  // of `loops` reads and rewrites, from inner loops, only the elements
  // sum(i_l * owned[l]) + k * owned.back() for k below output_numel /
  // iterations: one slice of the table (one loop), or one column of one
  // slice's rows (a loop over slices, when there are several, and one over
  // columns). Empty for any other stage.
  std::vector<size_t> owned;
  // A CudaOp stage, which runs hand-written source and has no IR: no loops,
  // no iterations, no dependencies and an empty instruction range at the
  // point in the program where it runs. read_buffers are its plan's.
  bool hand_written = false;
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
  // Lowers a plan made for backend. The backend decides where a nest's Group
  // partials live: C and LLVM keep them in accumulators of one iteration, so
  // the stage's reduction is unrolled across them; CUDA and WGSL keep one in
  // each thread of a block, so the stage is the scalar reduction, which the
  // renderer deals among the threads (see StageReduction).
  // With loop_nests, a scalar stage whose index math divides its flat output
  // index, or a sum's step, runs one LOOP per stride it divides by instead, so
  // those indices become sums of loop indices. A stage that deals its steps
  // among threads keeps its one step loop.
  void linearize(const KernelPlan &plan, genType backend, bool loop_nests = false);

  std::string pretty_print() const;

private:
  friend std::vector<const StagePlan *> lowered_stages(const KernelPlan &,
                                                       const Linearizer &);
  struct Var {
    std::vector<int> cuts;
    std::vector<IOpPtr> nest;
    int ordinal;
  };
  struct Term {
    long long coef;
    int var, stride, extent;
  };
  struct Index {
    std::vector<Term> terms;
    long long offset = 0;
  };
  using StageCuts = std::vector<std::vector<int>>;
  struct VarProbe {
    int extent;
    std::vector<int> strides;
  };
  KernelPlan lowered_plan;
  std::vector<IOpPtr> lowered_iops;
  std::vector<std::pair<IOpPtr, uint64_t>> lowered_sources;
  int next_id = 0;
  std::unordered_map<IOp *, IOpPtr> cache;
  std::unordered_map<IOp *, IOpPtr> stage_global;
  std::unordered_map<IOp *, IOpPtr> expr_cache;
  std::unordered_map<const IOp *, IOpPtr> row_reductions;
  std::unordered_set<const IOp *> inline_matmuls;
  std::map<std::vector<int>, Index> index_cache;
  std::vector<std::optional<Index>> coords;
  std::vector<int> dest_shape;
  Index flat;
  std::vector<Var> vars;
  int next_ordinal = 0;
  const StageCuts *stage_cuts = nullptr;
  bool probing = false;
  genType backend = genType::C;
  bool deals_steps(const StagePlan &stage) const {
    return (backend == genType::CUDA || backend == genType::WGSL) &&
           groups_steps(stage.schedule);
  }
  std::vector<std::vector<VarProbe>> probes;
  std::vector<std::unordered_map<int, IOpPtr>> int_scopes;
  std::vector<std::map<std::tuple<Op, int, int>, IOpPtr>> index_scopes;
  struct IndexContext {
    std::vector<int> shape;
    Index index;
    std::vector<std::optional<Index>> coords;
    std::map<std::vector<int>, Index> indices;
    std::unordered_map<IOp *, IOpPtr> exprs;
  };
  std::vector<IndexContext> outer_contexts;

  void lower(const KernelPlan &plan, const std::vector<StageCuts> *cuts);
  IOpPtr emit(Op op, Dtype dt, std::variant<float, std::string, int> arg = 0);
  IOpPtr emit_expr(IOpPtr node);
  IOpPtr emit_expr_at(const IOpPtr &node, const Index &index);

  int alloc_id() { return next_id++; }

  IOpPtr iconst(int value);
  IOpPtr ibinary(Op op, IOpPtr lhs, IOpPtr rhs);
  IOpPtr add_term(IOpPtr sum, IOpPtr term);
  IOpPtr scale(IOpPtr value, int factor);
  IOpPtr open_loop(int start, int end);
  void close_loop(const IOpPtr &loop);
  static void canonicalize(Index &index);
  static Index add(Index a, const Index &b);
  static Index times(Index index, long long factor);
  static Index digit(int var, int stride, int extent);
  static long long max_value(const Index &index);
  static std::pair<Index, Index> split(const Index &index, long long divisor);
  Index div(const Index &index, long long divisor);
  Index mod(const Index &index, int divisor);
  Index opaque(IOpPtr value, int bound);
  int open_nest(int extent, int first = 0);
  void close_nest(int var);
  IOpPtr lower_digit(const Term &term);
  IOpPtr lower(const Index &index);
  static Index compose(const std::vector<Index> &coordinates, const std::vector<int> &shape);
  const Index &coordinate_index(size_t dim);
  const Index &broadcast_index(const std::vector<int> &shape);
  IOpPtr index_of(const std::vector<int> &shape);
  IOpPtr read(const IOpPtr &node, const IOpPtr &index);
  IOpPtr define_acc(IOpPtr initial);
  IOpPtr read_acc(const IOpPtr &acc);
  void accumulate(Op op, const IOpPtr &acc, const IOpPtr &value);
  void emit_stage(const StagePlan &stage, const IOpPtr &global,
                  const std::vector<IOpPtr> &row_first);
  void emit_scatter_stage(const StagePlan &stage, const IOpPtr &global);
  void finish_stage(std::vector<IOpPtr> loops, std::vector<IOpPtr> tail, const IOpPtr &global,
                    int numel, size_t begin);
  Index reduce_base(const IOp &node);
  std::vector<IOpPtr> emit_reduce(const IOpPtr &node, const std::vector<Index> &bases,
                                  int partials = 1);
  std::vector<IOpPtr> emit_matmul(const IOpPtr &node, std::vector<IndexContext> &lanes,
                                  int share = 0, const std::vector<PaddedDigit> &pads = {});
  std::vector<IOpPtr> emit_shared_reduce(const IOpPtr &node, const std::vector<Index> &positions,
                                         int share, const std::vector<PaddedDigit> &pads);
  struct SharedOperand {
    IOpPtr source;
    long long step;
    std::vector<Index> at, digit;
    Index rest;
    long long unit;
    int real, padded;
  };
  void emit_shared(const std::vector<SharedOperand> &operands, int steps, int share,
                   const std::function<void(size_t, const std::vector<IOpPtr> &)> &body);
  Index crop(const Index &at, const LoopNest &nest, std::vector<IOpPtr> &inside);
  std::map<std::pair<int, int>, std::pair<IOpPtr, Index>> stage_selects;
  std::unordered_set<int> block_vars;
  int block_low_var = -1;
  Index block_thread;
  long long block_threads = 0;
  static constexpr long long max_thread_copies = 64;
  std::vector<IOpPtr> stage_dealt, stage_shared_steps;
  size_t stage_shared = 0;
  IOpPtr emit_gather(const IOpPtr &node);
  IOpPtr emit_scatter(const IOpPtr &node);
  bool stored(const IOpPtr &node) const;
  void swap_context(IndexContext &context) noexcept;
  void enter(std::vector<int> shape, Index index);
  void leave();
  IOpPtr remap_source(IOpPtr node);
  std::pair<Index, IOpPtr> pad_source(const IOp &node);
  IOpPtr pad_value(const IOp &node, IOpPtr valid, IOpPtr value);

};

// Maps stages only for an unchanged plan and its construction-coupled scalar IR.
// Source nodes, buffers and scalar instructions must still match the lowering;
// input tensor values and diagnostic reasons may change. Throws std::logic_error.
std::vector<const StagePlan *> lowered_stages(const KernelPlan &plan,
                                              const Linearizer &lin);

#endif
