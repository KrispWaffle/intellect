#ifndef LINEARIZE_HPP
#define LINEARIZE_HPP

#include <cassert>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include "compiler/schedule.hpp"

// The one reduction of a stage that keeps a single accumulator: its step
// loop, the accumulator, and the ADD, MINIMUM or MAXIMUM of the accumulator
// and a term that updates it. loop and update are null for a min or max over
// one term, which the accumulator's initial value already holds. On CUDA and
// WGSL, a stage whose nest has Group axes deals this loop's steps among the
// threads of a block, a partial each, and folds the partials after it; a
// staged CUDA sum loads the loop's terms with one set of threads and folds
// them with another.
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
  // are groups of an inner one's lanes placed the same way. A CpuScatter
  // stage instead has one LOOP whose iteration o
  // stores its slice [o * S, (o + 1) * S), S = output_numel / iterations,
  // from an inner loop nest, then reads and rewrites elements of that slice.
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
  // An integer in [0, cuts.back()): a loop variable, or an opaque value with
  // cuts {1, bound}. nest[k] == (V / cuts[k]) % (cuts[k + 1] / cuts[k]),
  // innermost first: a LOOP, or the value itself if opaque. Each cut divides
  // the next.
  struct Var {
    std::vector<int> cuts;
    std::vector<IOpPtr> nest;
    int ordinal; // loop variables the stage opened before this one; -1 if opaque
  };
  // coef * ((vars[var] / stride) % extent); stride * extent divides the var's
  // last cut.
  struct Term {
    long long coef;
    int var, stride, extent;
    bool operator==(const Term &) const = default;
  };
  // offset + the sum of terms, sorted by var, so the part of an index that a
  // reduction step does not change lowers first.
  struct Index {
    std::vector<Term> terms;
    long long offset = 0;
    bool operator==(const Index &) const = default;
  };
  // Indexed by Var::ordinal.
  using StageCuts = std::vector<std::vector<int>>;
  struct VarProbe {
    int extent;
    std::vector<int> strides;
  };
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
  std::map<std::vector<int>, Index> index_cache; // source shape → flat index
  std::vector<std::optional<Index>> coords;      // destination coordinates
  std::vector<int> dest_shape;
  Index flat; // the flat index into dest_shape
  std::vector<Var> vars;
  int next_ordinal = 0;
  const StageCuts *stage_cuts = nullptr;
  bool probing = false;
  genType backend = genType::C;
  // Whether the stage's Group partials are threads, not accumulators.
  bool deals_steps(const StagePlan &stage) const {
    return (backend == genType::CUDA || backend == genType::WGSL) &&
           groups_steps(stage.schedule);
  }
  std::vector<std::vector<VarProbe>> probes; // by plan stage, then ordinal
  // CONST INT values visible in each open lexical scope, outermost first.
  std::vector<std::unordered_map<int, IOpPtr>> int_scopes;
  std::vector<std::map<std::tuple<Op, int, int>, IOpPtr>> index_scopes;
  // The index context above, as saved while a remap or a reduction prologue
  // step indexes another shape. Outermost first.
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
  IOpPtr add_term(IOpPtr sum, IOpPtr term); // sum may be null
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
  void emit_stage(const StagePlan &stage, const IOpPtr &global);
  void emit_scatter_stage(const StagePlan &stage, const IOpPtr &global);
  // Records the stage whose nests iops[begin, end) holds. It runs the
  // iterations of loops, then those of tail.
  void finish_stage(std::vector<IOpPtr> loops, std::vector<IOpPtr> tail, const IOpPtr &global,
                    int numel, size_t begin);
  Index reduce_base(const IOp &node);
  std::vector<IOpPtr> emit_reduce(const IOpPtr &node, const std::vector<Index> &bases,
                                  int partials = 1);
  // pads are the padded digits of the positions `lanes` index, when those
  // are positions of the padded nest: a shared matmul's.
  std::vector<IOpPtr> emit_matmul(const IOpPtr &node, std::vector<IndexContext> &lanes,
                                  int share = 0, const std::vector<PaddedDigit> &pads = {});
  // The outputs of an unfused REDUCE over trailing axes whose steps run in
  // chunks of `share` (see emit_shared), one per lane. positions are the
  // lanes' positions in the stage's nest, which pads may pad.
  std::vector<IOpPtr> emit_shared_reduce(const IOpPtr &node, const std::vector<Index> &positions,
                                         int share, const std::vector<PaddedDigit> &pads);
  // One operand of a stage whose steps run in shared chunks: lane l reads it
  // at at[l] plus `step` times the step. For an operand read along a padded
  // axis, padded is not real: at[l] is then rest plus unit times digit[l],
  // the lane's digit along that axis, whose values below `real` are
  // positions of the operand.
  struct SharedOperand {
    IOpPtr source;
    long long step;
    std::vector<Index> at, digit;
    Index rest;
    long long unit;
    int real, padded;
  };
  // Runs `steps` steps in chunks of `share` (see AxisKind::Shared), the last
  // of them short when share does not divide steps. For each operand, the
  // elements a block reads in a chunk are a tile: its coordinates are the
  // block's Local digits and lanes that the operand's index depends on, and
  // the chunk's step, ordered by falling stride in the operand, so the tile's
  // neighbors are the operand's. Before a chunk, a loop the block's threads
  // deal among themselves copies each tile into a DEFINE_SHARED array, and
  // after a BARRIER each step calls body(lane, terms) for every lane with
  // the operands' terms, which it reads there.
  void emit_shared(const std::vector<SharedOperand> &operands, int steps, int share,
                   const std::function<void(size_t, const std::vector<IOpPtr> &)> &body);
  // The output position of position `at` of a padded nest: each padded digit
  // goes through an INDEX that keeps it where it is a position of the output
  // and selects 0 elsewhere, so the result always is one. `inside` gets those
  // INDEXes: the result is at's own position where none changed its digit.
  Index crop(const Index &at, const LoopNest &nest, std::vector<IOpPtr> &inside);
  // The INDEX of each padded digit the stage has selected, by the digit's
  // instruction and real extent, so lanes in one row or column share it and
  // every read it leads to.
  std::map<std::pair<int, int>, std::pair<IOpPtr, Index>> stage_selects;
  // While a stage with Local axes is emitted: their loop variables, the
  // thread's index in its block (the Local digits, the first the highest)
  // and the block's thread count, the loops its threads deal among
  // themselves, and its shared floats so far.
  std::unordered_set<int> block_vars;
  int block_low_var = -1; // the last Local axis's: the thread index's lowest digit
  Index block_thread;
  long long block_threads = 0;
  // Above this many copies of a tile per thread, its threads loop.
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
