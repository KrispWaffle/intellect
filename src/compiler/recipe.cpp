#include "compiler/recipe.hpp"
#include "compiler/schedule_internal.hpp"
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

// The rules of ScheduleMode::Default, in the order default_recipe tries them.
// Each rule is a condition on the stage and the transformations it applies;
// a constant sits above its rule with the measurement that set it, and the
// section of docs/performance.md named beside it holds the tables.

namespace {
using namespace schedule_detail;
using Stored = std::unordered_set<const IOp *>;

StageSchedule scalar(std::string &reason, const char *why) {
  reason = why;
  return {};
}

// ---- Scatters, in every mode ("CPU scatters", "CUDA scatters") ----

// On an RTX 3060 Ti a warp per chunk of a table row ran in 0.77x the
// per-element stage's time or less from rows of 8 elements, and from
// width * ids of 256 on rows of 2 and 4; on rows of 1 it lost 1.5x to 1.8x.
constexpr std::uint64_t cuda_scatter_min_width = 8;
constexpr std::uint64_t cuda_scatter_min_compares = 256;

// The lowering of an unfused scatter with a nonempty result; nullopt for any
// other stage and on WebGPU, whose scatters stay per-element stages.
std::optional<StageSchedule> scatter_lowering(const StagePlan &stage, genType backend,
                                              std::string &reason) {
  if (backend == genType::WGSL || !is_scatter_stage(stage))
    return std::nullopt;
  if (backend != genType::CUDA) {
    reason = "CPU scatter by id position";
    return StageSchedule{ScheduleKind::CpuScatter};
  }
  const auto &shape = stage.compute->shape;
  const auto width = static_cast<std::uint64_t>(
      element_count(std::vector<int>(shape.begin() + stage.compute->axis + 1, shape.end())));
  const auto ids = static_cast<std::uint64_t>(element_count(stage.compute->src[0]->shape));
  if (width >= cuda_scatter_min_width || (width >= 2 && width * ids >= cuda_scatter_min_compares)) {
    reason = "CUDA scatter by table row";
    return StageSchedule{ScheduleKind::CudaScatter};
  }
  return scalar(reason, "scalar scatter: rows below the CUDA scatter threshold");
}

// ---- Output lanes of a sum of a product: C, LLVM, CUDA and WebGPU ----

bool calls_math_library(const IOp &node) {
  switch (node.op) {
  case Op::EXP: case Op::LOG: case Op::TANH: case Op::ERF:
  case Op::POW: case Op::SIN: case Op::COS:
    return true;
  default:
    return false;
  }
}

// Whether evaluating node, down to the stored values, calls the C math library.
bool calls_math_library(const IOpPtr &node, const Stored &stored) {
  std::vector<const IOp *> pending{node.get()};
  std::unordered_set<const IOp *> seen;
  while (!pending.empty()) {
    const IOp *n = pending.back();
    pending.pop_back();
    if (!seen.insert(n).second || is_leaf(*n) || stored.count(n))
      continue;
    if (calls_math_library(*n))
      return true;
    for (const auto &source : n->src)
      pending.push_back(source.get());
  }
  return false;
}

// How well output lanes along operand dim `dim` of a reduction's operand fit
// it, worst first. The lanes share the part broadcast along dim; constants
// cost nothing, so lanes need some other shared part. The rest, the lane part,
// is evaluated per lane, down to the stored values. A fused PAD there rules
// lanes out: each lane would test its own coordinates and load conditionally.
// A math library call there runs once per lane, so such an axis ranks below
// one without.
enum class LaneFit { None, MathCalls, Plain };

LaneFit lane_fit(const IOpPtr &operand, size_t dim, const Stored &stored) {
  const size_t rank = operand->shape.size();
  // Below a view no dim of a node is the lane axis's, so all of it is lane part.
  struct Visit {
    const IOp *node;
    bool below_view;
  };
  std::vector<Visit> pending{{operand.get(), false}};
  std::unordered_set<const IOp *> seen[2];
  bool shares = false, math = false;
  while (!pending.empty()) {
    const auto [node, below_view] = pending.back();
    pending.pop_back();
    if (!seen[below_view].insert(node).second)
      continue;
    if (!below_view) {
      const size_t lead = rank - node->shape.size();
      if (dim < lead || node->shape[dim - lead] == 1) {
        shares |= node->op != Op::CONST && !broadcast_constant(*node);
        continue;
      }
    }
    if (is_leaf(*node) || stored.count(node))
      continue;
    if (node->op == Op::PAD)
      return LaneFit::None;
    math |= calls_math_library(*node);
    const bool view = !is_elementwise(*node) && node->op != Op::EXPAND;
    for (const auto &source : node->src)
      pending.push_back({source.get(), below_view || view});
  }
  return !shares ? LaneFit::None : math ? LaneFit::MathCalls : LaneFit::Plain;
}

// What the reduction rules read off a stage.
struct Reduction {
  const IOp &node;
  bool sums; // a sum or mean, whose order a Group changes
  std::uint64_t outputs, terms;
  // Over adjacent axes followed only by dimensions of 1: an output's terms
  // are neighbors in memory.
  bool trailing;
  explicit Reduction(const StagePlan &stage)
      : node(*stage.compute),
        sums(node.reduction.kind == ReduceKind::Sum || node.reduction.kind == ReduceKind::Mean),
        outputs(checked_numel(stage.value->shape)),
        terms(reduction_size(node.src[0]->shape, node.reduction.axes)),
        trailing(contiguous_reduction(node)) {}
};

// ---- GPU output blocks ("Output blocks" in docs/webgpu.md, "CUDA output blocks") ----

// On an RTX 5070 (Dawn on Vulkan) 8 lanes along the outer axis by 4 along the
// inner ran matmuls 2.8 to 4.8 times as fast as one invocation per output
// and convolutions 3.3 to 5.1 times; with fewer than 2^14 invocations the GPU
// idles (a 128x1280x1280 matmul: 0.19 ms in 8 by 4 against 0.13 ms).
constexpr int gpu_block_outer_lanes = 8;
constexpr int gpu_block_inner_lanes = 4;
constexpr std::uint64_t gpu_block_min_invocations = 1 << 14;

// The widest of 8, 4 and 2 lanes, at most `most`, that divides extent; 1 when
// none does.
int gpu_lanes(int extent, int most) {
  for (int lanes = most; lanes > 1; lanes /= 2)
    if (extent % lanes == 0)
      return lanes;
  return 1;
}

// The block of stage's output along its axes outer < inner: lanes along each;
// an axis of -1 takes none. Empty when no lanes are left.
std::optional<StageSchedule> gpu_block(StagePlan stage, int outer, int inner) {
  const auto &shape = stage.value->shape;
  int m = outer < 0 ? 1 : gpu_lanes(shape[static_cast<size_t>(outer)], gpu_block_outer_lanes);
  int n = inner < 0 ? 1 : gpu_lanes(shape[static_cast<size_t>(inner)], gpu_block_inner_lanes);
  const std::uint64_t outputs = checked_numel(shape);
  while (m * n > 1 && outputs / static_cast<std::uint64_t>(m * n) < gpu_block_min_invocations)
    (m >= n ? m : n) /= 2;
  if (m * n == 1)
    return std::nullopt;
  if (m > 1)
    stage.schedule = unroll_axis(stage, outer, m);
  if (n > 1)
    stage.schedule = unroll_axis(stage, inner, n);
  return stage.schedule;
}

// An output block for a sum of a product f * g: lanes along the innermost
// output axis only g varies over, which share each load of f, times lanes
// along the innermost axis only f varies over, which share each load of g. A
// convolution's window varies over output positions and its taps over output
// channels, so its block is output channels by output columns. lane_fit rules
// out an axis whose lanes would each test a fused pad.
std::optional<StageSchedule> gpu_reduction_block(const StagePlan &stage, const Reduction &r,
                                                 const Stored &stored) {
  const auto &operand = r.node.src[0];
  const auto &out = stage.value->shape;
  if (!r.sums || !r.outputs || !r.terms || operand->op != Op::MUL)
    return std::nullopt;
  const size_t rank = operand->shape.size();
  auto varies = [&](const IOpPtr &factor, size_t dim) {
    const size_t lead = rank - factor->shape.size();
    return dim >= lead && factor->shape[dim - lead] != 1;
  };
  std::vector<bool> reduced(rank, false);
  for (int a : r.node.reduction.axes)
    reduced[static_cast<size_t>(a)] = true;
  // The innermost output axis whose lanes share f, and the one for g; -1 if none.
  int shares[2] = {-1, -1};
  int axis = 0;
  for (size_t dim = 0; dim < rank; dim++) {
    if (reduced[dim]) {
      axis += r.node.reduction.keepdims;
      continue;
    }
    const bool f = varies(operand->src[0], dim), g = varies(operand->src[1], dim);
    if (f != g && out[static_cast<size_t>(axis)] % 2 == 0 &&
        lane_fit(operand, dim, stored) != LaneFit::None)
      shares[f] = axis;
    axis++;
  }
  if (shares[0] < 0 || shares[1] < 0)
    return gpu_block(stage, std::max(shares[0], shares[1]), -1);
  return gpu_block(stage, std::min(shares[0], shares[1]), std::max(shares[0], shares[1]));
}

// ---- CUDA ("CUDA reduction launch selection", "Strict tiled matmul") ----

// The smallest power of two of threads, from 32 to 256, that covers a row.
StageSchedule cuda_row_group(int columns, std::string &reason) {
  int threads = 32;
  while (threads < 256 && threads < columns)
    threads *= 2;
  reason = "row group with tree sums";
  return {ScheduleKind::CudaTreeRow, 0, threads};
}

// All measured on an RTX 5070. Below 32 terms every layout ran at the cost of
// one launch.
constexpr std::uint64_t cuda_tree_min_terms = 32;
// Over other than trailing axes a tree's lanes read addresses a row apart:
// past 1,024 outputs the scalar path, whose threads read neighbours, won, 4.6
// against 10.0 us for 4,096 sums of 256 terms.
constexpr std::uint64_t cuda_strided_tree_output_limit = 1024;
// There a 32-lane tree, whose block holds 8 outputs, took 0.45 to 0.65 of a
// wider tree's time from 256 outputs; at 128 the wider tree won.
constexpr std::uint64_t cuda_strided_narrow_tree_outputs = 256;
// 32-thread blocks took 0.71 to 0.98 of the 256-thread blocks' time up to
// 4,096 outputs, and lost at 65,536 sums of 4 terms, 1.77 against 1.21 us.
constexpr std::uint64_t cuda_sum_block_output_limit = 4096;
// The one output block of 2 lanes ran 9% to 13% slower than the scalar stage;
// eleven of 4 to 32 lanes took 0.13 to 0.93 of its time.
constexpr int cuda_block_min_lanes = 4;

// Whether the stage's reduction evaluates its operand's producer in its own
// loop: a reduction prologue.
bool fused_producer(const StagePlan &stage, const Stored &stored) {
  const auto &operand = stage.compute->src[0];
  return !is_leaf(*operand) && !stored.count(operand.get());
}

StageSchedule cuda_reduction(const StagePlan &stage, const Stored &stored, std::string &reason) {
  const Reduction r(stage);
  // 1. A tree: 32 or more terms, over trailing axes or with few outputs.
  const bool strided = !r.trailing && r.outputs > cuda_strided_tree_output_limit;
  if (r.outputs && r.terms >= cuda_tree_min_terms && !strided) {
    // Aim for about 64K threads in flight, with at least 8 terms per thread.
    int threads = 32, blocks = 1;
    const bool narrow = !r.trailing && r.outputs >= cuda_strided_narrow_tree_outputs;
    while (!narrow && threads < 1024 && r.outputs * threads * 2 <= 65536 &&
           std::uint64_t(threads) * 16 <= r.terms)
      threads *= 2;
    while (threads == 1024 && blocks < 32 && r.outputs * threads * blocks * 2 <= 65536 &&
           std::uint64_t(threads) * blocks * 16 <= r.terms)
      blocks *= 2;
    reason = r.sums ? "reassociated tree sum" : "exact tree min/max";
    return tree_reduction_schedule(threads, blocks);
  }
  reason = strided ? "strided reduction keeps coalesced scalar loads"
                   : "reduction below tree threshold";
  // 2. 32-thread blocks: a sum or mean of few outputs. Local needs whole
  // blocks, and the blocks were measured on stored operands only.
  if (r.sums && r.outputs && r.terms && r.outputs <= cuda_sum_block_output_limit &&
      r.outputs % cuda_sum_block_threads == 0) {
    if (fused_producer(stage, stored))
      return scalar(reason, "scalar reduction of a fused producer");
    reason += ", in 32-thread blocks";
    return thread_blocks(cuda_sum_block_threads);
  }
  // 3. An output block: a sum of a product over other than trailing axes.
  if (!r.trailing)
    if (auto block = gpu_reduction_block(stage, r, stored)) {
      StagePlan blocked = stage;
      blocked.schedule = *block;
      if (loop_nest(blocked).lanes() >= cuda_block_min_lanes) {
        reason = "CUDA output block";
        return *block;
      }
    }
  // 4. One thread per output, in blocks of 256.
  return {};
}

// What the matmul rules read off a stage whose operands are matrices,
// [batch..., M, K] by [batch..., K, N].
struct Matmul {
  bool batched; // an operand of rank above 2
  std::uint64_t batches, m, k, n;
  explicit Matmul(const IOp &node) {
    const auto &a = node.src[0]->shape, &b = node.src[1]->shape;
    batched = a.size() != 2 || b.size() != 2;
    m = a[a.size() - 2], k = a.back(), n = b.back();
    batches = checked_numel(node.shape) / (m * n);
  }
};

// Why a matmul keeps the scalar stage whatever its size, or nullptr.
const char *no_matmul_nest(const StagePlan &stage) {
  const auto &a = stage.compute->src[0]->shape, &b = stage.compute->src[1]->shape;
  if (a.size() < 2 || b.size() < 2)
    return "vector matmul uses scalar promotion";
  if (checked_numel(stage.value->shape) == 0 || a.back() == 0)
    return "empty output or zero K";
  return nullptr;
}

// Whether the stage's matmul reads an operand in place through a view that
// does not walk its source in row-major order, such as `k` in
// matmul(q, transpose(k)).
bool reads_transposed_view(const IOp &matmul, const Stored &stored) {
  for (const auto &operand : matmul.src)
    if (!is_leaf(*operand) && !stored.count(operand.get()) && transposed_view(operand))
      return true;
  return false;
}

// All measured on an RTX 5070. In a 283-shape sweep, batched matmuls from
// batches * M * N * K = 2^24 ran at least 5% faster tiled than scalar, and
// the 17 2D matmuls from there in the tile sweeps took 0.19 to 0.86 of the
// scalar stage's time. Below it a 16x16 tile ran from 0.49 to 1.14 of it.
constexpr std::uint64_t cuda_tile_min_products = std::uint64_t(1) << 24;
// Outputs of one row ran about 3x slower on either tile.
constexpr std::uint64_t cuda_tile_min_extent = 16;
// Square attention at N = 32 to 256 with K = N ran no slower with QK^T tiled
// over K in place than with a copy of K^T and a scalar QK^T; smaller outputs
// are unmeasured.
constexpr std::uint64_t cuda_transposed_tile_min_extent = 32;
// The 64x64 register tile ran 0.82-0.89x the speed of the 16x16 tile with
// 6-16 of its blocks, 1.24-1.36x with 24-25 and 1.4-1.8x with 32-49 (48 SMs).
constexpr std::uint64_t cuda_register_tile_min_blocks = 32;

StageSchedule cuda_matmul(const StagePlan &stage, const Stored &stored, std::string &reason) {
  if (const char *why = no_matmul_nest(stage))
    return scalar(reason, why);
  const Matmul mm(*stage.compute);
  const char *suffix = "";
  // 1. Which matmuls tile: a 2D one that reads a transposed view in place,
  // whose tile loads the view coalesced and saves the launch of its copy,
  // and any of enough work.
  if (!mm.batched && reads_transposed_view(*stage.compute, stored) &&
      mm.m >= cuda_transposed_tile_min_extent && mm.n >= cuda_transposed_tile_min_extent)
    suffix = " reads a transposed operand in place";
  else if (mm.m < cuda_tile_min_extent || mm.n < cuda_tile_min_extent ||
           mm.batches * mm.m * mm.n * mm.k < cuda_tile_min_products)
    return scalar(reason, "matmul below measured tile threshold");
  // 2. Which tile: 4 lanes a thread where the 64x64 tiles fill the GPU.
  const std::uint64_t blocks = mm.batches * ((mm.m + 63) / 64) * ((mm.n + 63) / 64);
  // A tile pads M and N up to its multiples, and a nest's padded positions
  // are int indices like its outputs. Many small matrices can fit the 16x16
  // tile's padding where the 64x64 tile's is too large.
  auto fits = [&](std::uint64_t tile) {
    auto padded = [&](std::uint64_t extent) { return (extent + tile - 1) / tile * tile; };
    return mm.batches * padded(mm.m) * padded(mm.n) <=
           static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  };
  const std::uint64_t tile = blocks >= cuda_register_tile_min_blocks && fits(64) ? 64 : 16;
  if (!fits(tile))
    return scalar(reason, "matmul whose padded tiles exceed the int index range");
  reason = (tile == 64 ? "strict 64x64x16 register-tiled matmul" : "strict 16x16x16 matmul") +
           std::string(suffix);
  return shared_tile(stage, static_cast<int>(tile / 16));
}

// ---- WebGPU ("Selection" in docs/webgpu.md) ----

// One invocation per output reads a contiguous row with a stride between
// neighbors, which defeats coalescing; a workgroup per output reads the row's
// terms side by side. Strided reductions keep one invocation per block of
// outputs or per output, whose neighbors already read neighboring addresses.
StageSchedule wgsl_reduction(const StagePlan &stage, const Stored &stored, std::string &reason) {
  const Reduction r(stage);
  if (!r.trailing && r.terms) {
    // 1. An output block: a sum of a product over other than trailing axes.
    if (auto block = gpu_reduction_block(stage, r, stored)) {
      reason = "WGSL output block";
      return *block;
    }
    return scalar(reason, "strided reduction keeps coalesced scalar loads");
  }
  // 2. A workgroup of partials: 64 or more terms over trailing axes.
  if (!r.outputs || r.terms < 64)
    return scalar(reason, "reduction below WGSL tree threshold");
  // At least 16 terms per invocation.
  int threads = 64;
  while (threads < 256 && std::uint64_t(threads) * 32 <= r.terms)
    threads *= 2;
  reason = "WGSL workgroup tree reduction";
  return group_sum(stage, threads);
}

// ---- C and LLVM ("CPU split sums", "CPU output lanes", "CPU matmul selection") ----

// On an Intel Core i7-12700, a row sum split into 8 partials ran faster than
// one sequential sum from 24 terms with GCC 13.3 and clang 18, and no faster
// at 16.
constexpr int cpu_split_sum_min_terms = 32;
// A sum over 1 to 3 input channels of 3x3 windows ran up to 1.3 times slower
// in lanes on one thread, and over 6 2.8 to 2.9 times as fast.
constexpr int cpu_output_lanes_min_terms = 4;

// 8 lanes, else 4, along the innermost output axis that part of the operand
// is broadcast along, preferring one whose lanes call no math library. On a
// Ryzen 7 7800X3D lanes ran convolutions and batched and column sums of
// products 1.1 to 8.5 times as fast; lanes along an axis that shares nothing
// ran 1.4 to 1.7 times slower.
std::optional<StageSchedule> cpu_output_lanes(const StagePlan &stage, const Reduction &r,
                                              const Stored &stored) {
  const auto &operand = r.node.src[0];
  const auto &out = stage.value->shape;
  std::vector<bool> reduced(operand->shape.size(), false);
  for (int a : r.node.reduction.axes)
    reduced[static_cast<size_t>(a)] = true;
  std::optional<StageSchedule> best;
  LaneFit best_fit = LaneFit::None;
  size_t axis = 0;
  for (size_t dim = 0; dim < operand->shape.size(); dim++) {
    if (reduced[dim]) {
      axis += r.node.reduction.keepdims;
      continue;
    }
    const int width = out[axis] % 8 == 0 ? 8 : out[axis] % 4 == 0 ? 4 : 0;
    const LaneFit fit = width ? lane_fit(operand, dim, stored) : LaneFit::None;
    if (fit != LaneFit::None && fit >= best_fit) {
      best = unroll_axis(stage, static_cast<int>(axis), width);
      best_fit = fit;
    }
    axis++;
  }
  return best;
}

StageSchedule cpu_reduction(const StagePlan &stage, const Stored &stored, std::string &reason) {
  const Reduction r(stage);
  if (r.sums && r.outputs) {
    // 1. A split sum: 32 or more terms over trailing axes, which are
    // neighbors in memory. A column sum ran no faster split and a
    // convolution's sum 1.5 to 4 times slower.
    if (r.trailing && r.terms >= cpu_split_sum_min_terms) {
      // Each math library call clobbers every vector register: a sum of 512
      // exp terms per row ran 19% slower split in C and 3% in LLVM.
      if (calls_math_library(r.node.src[0], stored))
        return scalar(reason, "sequential sum of math library calls");
      reason = "split CPU sum";
      return group_sum(stage);
    }
    // 2. Output lanes: 4 or more terms over other axes. Along the rows of a
    // sum over trailing axes they ran 6% to 19% slower at 16 terms.
    if (!r.trailing && r.terms >= cpu_output_lanes_min_terms)
      if (auto lanes = cpu_output_lanes(stage, r, stored)) {
        reason = "CPU output lanes";
        return *lanes;
      }
  }
  return scalar(reason, "scalar elementwise or reduction stage");
}

// 4 lanes took 0.28 to 0.82 of the scalar stage's time from K = 47 up. At
// K = 13 to 21 they ran 300x17x300 1.41 times slower on LLVM and batches of
// 7x13x11 1.38 to 1.54 times slower on both (Ryzen 7 7800X3D, GCC 15.2 and
// clang 21.1, one thread).
constexpr std::uint64_t cpu_narrow_lanes_min_k = 32;

StageSchedule cpu_matmul(const StagePlan &stage, std::string &reason) {
  if (const char *why = no_matmul_nest(stage))
    return scalar(reason, why);
  const Matmul mm(*stage.compute);
  // The widest of 32, 16 and 8 lanes that divides N: the lanes lie along a
  // row and share its element of the left operand. Over 366 such shapes they
  // took 0.02 to 0.95 of the scalar stage's time. Where none divides N, 4
  // lanes, whose groups may cross rows: 8 or more that cross lost on LLVM.
  const int lanes = mm.n % 32 == 0 ? 32 : mm.n % 16 == 0 ? 16 : mm.n % 8 == 0 ? 8 : 4;
  // An unroll takes at most the outputs it has.
  if (lanes == 4 && (mm.k < cpu_narrow_lanes_min_k || mm.batches * mm.m * mm.n < 4))
    return scalar(reason, "matmul too small for 4 CPU lanes");
  reason = "CPU matmul output block";
  return unroll_flat(lanes);
}

// Rows share each load of the right operand and columns each of the left.
std::optional<StageSchedule> wgsl_matmul(const StagePlan &stage) {
  if (no_matmul_nest(stage))
    return std::nullopt;
  const int rank = static_cast<int>(stage.value->shape.size());
  return gpu_block(stage, rank - 2, rank - 1);
}
} // namespace

StageSchedule baseline_recipe(const StagePlan &stage, genType backend, std::string &reason) {
  if (auto scatter = scatter_lowering(stage, backend, reason))
    return *scatter;
  return scalar(reason, "baseline scalar schedule");
}

StageSchedule default_recipe(const StagePlan &stage, genType backend, const Stored &stored,
                             std::string &reason) {
  const IOp *compute = stage.compute.get();
  const bool cpu = backend == genType::C || backend == genType::LLVM;
  // 1. A CUDA row group, which evaluates its reductions without a compute.
  if (!compute && backend == genType::CUDA)
    if (const auto rows = row_group(stage.value, stored))
      return cuda_row_group(rows->columns, reason);
  // 2. A scatter's lowering.
  if (auto scatter = scatter_lowering(stage, backend, reason))
    return *scatter;
  // 3. Gathers and the scatters without one.
  if (compute && has_axis(compute->op))
    return scalar(reason, "scalar gather or scatter stage");
  // Then the rules of the stage's operation on its backend.
  if (compute && compute->op == Op::REDUCE) {
    if (backend == genType::CUDA)
      return cuda_reduction(stage, stored, reason);
    if (backend == genType::WGSL)
      return wgsl_reduction(stage, stored, reason);
    if (cpu)
      return cpu_reduction(stage, stored, reason);
  }
  if (compute && compute->op == Op::MATMUL) {
    if (backend == genType::CUDA)
      return cuda_matmul(stage, stored, reason);
    if (cpu)
      return cpu_matmul(stage, reason);
    if (backend == genType::ASM)
      return scalar(reason, "scalar backend");
    if (auto block = wgsl_matmul(stage)) {
      reason = "WGSL output block";
      return *block;
    }
  }
  // Elementwise stages, and every stage the rules above leave to assembly
  // and WebGPU.
  return scalar(reason, backend == genType::WGSL ? "WGSL renders other stages as scalar loops"
                                                 : "scalar elementwise or reduction stage");
}
