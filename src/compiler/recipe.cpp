#include "compiler/recipe.hpp"
#include "compiler/linearize.hpp"
#include "compiler/schedule_internal.hpp"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace {
using namespace schedule_detail;
using Stored = std::unordered_set<const IOp *>;

StageSchedule scalar(std::string &reason, const char *why) {
  reason = why;
  return {};
}

constexpr std::uint64_t cuda_scatter_min_width = 8;
constexpr std::uint64_t cuda_scatter_min_compares = 256;
constexpr std::uint64_t never = std::numeric_limits<std::uint64_t>::max();
constexpr std::uint64_t cuda_walk_max_elements = std::uint64_t{1} << 23;
constexpr std::uint64_t cuda_walk_max_slices = 128;
constexpr int cuda_walk_min_threads = 1733;

// The fewest rows from which the walk ran under 0.9 of today's kernel on every
// timed table of that width and id count with at least cuda_walk_min_threads
// threads, on an RTX 3060 Ti and an RTX 5070 in every pass:
// bench-archive-2026-11:benchmarks/2026-11-19-cuda-walk-rule/rule.py prints
// this table (summarized in benchmarks/studies/2026-11-19-cuda-walk-rule.md).
struct CudaWalkRows {
  std::uint64_t width;
  std::uint64_t min_rows[8];
};
constexpr std::uint64_t one_slice_ids[] = {4, 8, 16, 64, 256, 1024, 2048, 4096};
constexpr CudaWalkRows one_slice_rows[] = {
    {1, {never, 524288, 262144, 128256, 128256, 128256, 128256, 128256}},
    {2, {never, 262144, 262144, 50257, 128256, 128256, 128256, 128256}},
    {3, {never, 1048576, 65536, 65536, 128256, 128256, 128256, 128256}},
    {4, {never, 128256, 65536, 65536, 128256, 128256, 128256, 128256}},
    {5, {never, never, 65536, 128256, 128256, 128256, 128256, 128256}},
    {6, {never, 524288, 32000, 128256, 131072, 128256, 128256, 128256}},
    {7, {never, 131072, 32000, 128256, 131072, 128256, 128256, 128256}},
    {8, {8192, 16384, 32000, 128256, 131072, 128256, 128256, 128256}},
    {12, {32000, 65536, 128256, 262144, 262144, 128256, 128256, 128256}},
    {16, {262144, 262144, 262144, 524288, 262144, 128256, 128256, 128256}}};
constexpr std::uint64_t slices_ids[] = {16, 256, 1024};
constexpr CudaWalkRows slices_rows[] = {{1, {262144, 32000, 32000}},
                                        {2, {65536, 65536, 65536}},
                                        {4, {65536, 262144, 65536}},
                                        {8, {16384, 262144, 65536}},
                                        {16, {65536, 262144, 65536}}};

template <size_t N, size_t W>
std::uint64_t cuda_walk_min_rows(const std::uint64_t (&timed_ids)[N], const CudaWalkRows (&table)[W],
                                 std::uint64_t width, std::uint64_t ids) {
  const auto row = std::find_if(std::begin(table), std::end(table),
                                [&](const CudaWalkRows &r) { return r.width == width; });
  const auto at = std::lower_bound(std::begin(timed_ids), std::end(timed_ids), ids);
  if (row == std::end(table) || at == std::end(timed_ids) || (at == std::begin(timed_ids) && *at != ids))
    return never;
  const auto i = static_cast<size_t>(at - std::begin(timed_ids));
  return *at == ids ? row->min_rows[i] : std::max(row->min_rows[i - 1], row->min_rows[i]);
}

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
  const auto walk = cuda_walk_columns(*stage.compute);
  const auto rows = static_cast<std::uint64_t>(walk.rows);
  const auto slices = static_cast<std::uint64_t>(
      element_count(std::vector<int>(shape.begin(), shape.begin() + stage.compute->axis)));
  const auto min_rows = slices == 1 ? cuda_walk_min_rows(one_slice_ids, one_slice_rows, width, ids)
                        : slices <= cuda_walk_max_slices ? cuda_walk_min_rows(slices_ids, slices_rows, width, ids)
                                                         : never;
  if (rows >= min_rows && slices * rows * width <= cuda_walk_max_elements &&
      walk.threads() >= cuda_walk_min_threads) {
    reason = "CUDA walk by id position";
    return StageSchedule{ScheduleKind::CudaWalk};
  }
  if (width >= cuda_scatter_min_width || (width >= 2 && width * ids >= cuda_scatter_min_compares)) {
    reason = "CUDA scatter by table row";
    return StageSchedule{ScheduleKind::CudaScatter};
  }
  return scalar(reason, "scalar scatter: rows below the CUDA scatter threshold");
}

enum class LaneFit { None, MathCalls, Plain };

LaneFit lane_fit(const IOpPtr &operand, size_t dim, const Stored &stored) {
  const size_t rank = operand->shape.size();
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
        shares |= node->op != Op::CONST && (stored.count(node) || !broadcast_constant(*node));
        continue;
      }
    }
    if (is_leaf(*node) || stored.count(node))
      continue;
    if (node->op == Op::PAD)
      return LaneFit::None;
    math |= calls_math_function(*node);
    const bool view = !is_elementwise(*node) && node->op != Op::EXPAND;
    for (const auto &source : node->src)
      pending.push_back({source.get(), below_view || view});
  }
  return !shares ? LaneFit::None : math ? LaneFit::MathCalls : LaneFit::Plain;
}

struct Reduction {
  const IOp &node;
  bool sums;
  std::uint64_t outputs, terms;
  bool trailing;
  explicit Reduction(const StagePlan &stage)
      : node(*stage.compute),
        sums(node.reduction.kind == ReduceKind::Sum || node.reduction.kind == ReduceKind::Mean),
        outputs(checked_numel(stage.value->shape)),
        terms(reduction_size(node.src[0]->shape, node.reduction.axes)),
        trailing(contiguous_reduction(node)) {}
};

constexpr int gpu_block_outer_lanes = 8;
constexpr int gpu_block_inner_lanes = 4;
constexpr std::uint64_t gpu_block_min_invocations = 1 << 14;

int gpu_lanes(int extent, int most) {
  for (int lanes = most; lanes > 1; lanes /= 2)
    if (extent % lanes == 0)
      return lanes;
  return 1;
}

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

constexpr std::uint64_t cuda_tree_min_terms = 32;
constexpr std::uint64_t cuda_strided_tree_output_limit = 1024;
constexpr std::uint64_t cuda_strided_narrow_tree_outputs = 256;
constexpr std::uint64_t cuda_strided_tree_min_terms = 128;
constexpr std::uint64_t cuda_sum_block_output_limit = 4096;
constexpr int cuda_block_min_lanes = 4;
constexpr std::uint64_t cuda_reduction_tile_max_terms = 256;
constexpr std::uint64_t cuda_reduction_tile_outputs_per_term = 128;
constexpr int cuda_reduction_tile_row_terms = 16;
constexpr std::uint64_t cuda_reduction_tile_row_min_outputs = 8192;
constexpr std::uint64_t cuda_tree_threads = 65536;
constexpr std::uint64_t cuda_few_output_tree_threads = 32768;
constexpr std::uint64_t cuda_tree_few_outputs = 64;

bool fused_producer(const StagePlan &stage, const Stored &stored) {
  const auto &operand = stage.compute->src[0];
  return !is_leaf(*operand) && !stored.count(operand.get());
}

// Whole blocks and whole chunks only: on an RTX 3060 Ti a padded block or a
// short last chunk ran a sum slower than the tree. At 16 terms only sums and
// means take the tile, from 8,192 outputs: below that it tied on an RTX 5070,
// and min and max were not timed.
int reduction_tile_chunk(const StagePlan &stage, const Reduction &r, const Stored &stored) {
  if (!r.trailing || stage.value != stage.compute || fused_producer(stage, stored) ||
      r.outputs % reduction_tile_outputs || r.outputs < cuda_reduction_tile_outputs_per_term * r.terms)
    return 0;
  if (r.terms && r.terms <= cuda_reduction_tile_max_terms && r.terms % reduction_tile_steps == 0)
    return reduction_tile_steps;
  return r.sums && r.terms == cuda_reduction_tile_row_terms && r.outputs >= cuda_reduction_tile_row_min_outputs
             ? cuda_reduction_tile_row_terms
             : 0;
}

StageSchedule cuda_reduction(const StagePlan &stage, const Stored &stored, std::string &reason) {
  const Reduction r(stage);
  if (const int chunk = reduction_tile_chunk(stage, r, stored)) {
    reason = "CUDA reduction tile";
    return reduction_tile(stage, reduction_tile_outputs, chunk);
  }
  const bool sum_blocks = r.sums && r.outputs && r.terms &&
                          r.outputs <= cuda_sum_block_output_limit &&
                          r.outputs % cuda_sum_block_threads == 0;
  const bool fused = fused_producer(stage, stored);
  const bool strided = !r.trailing && (r.outputs > cuda_strided_tree_output_limit ||
                                       (sum_blocks && !fused && r.terms < cuda_strided_tree_min_terms));
  if (r.outputs && r.terms >= cuda_tree_min_terms && !strided) {
    int threads = 32, blocks = 1;
    const bool narrow = !r.trailing && r.outputs >= cuda_strided_narrow_tree_outputs;
    // Sums of a stored input over few outputs ran faster with half the threads
    // on an RTX 3060 Ti and an RTX 5070; min, max and fused producers were not
    // timed.
    const std::uint64_t cap = r.sums && !fused && r.outputs <= cuda_tree_few_outputs
                                  ? cuda_few_output_tree_threads
                                  : cuda_tree_threads;
    while (!narrow && threads < 1024 && r.outputs * threads * 2 <= cap &&
           std::uint64_t(threads) * 16 <= r.terms)
      threads *= 2;
    while (threads == 1024 && blocks < 32 && r.outputs * threads * blocks * 2 <= cap &&
           std::uint64_t(threads) * blocks * 16 <= r.terms)
      blocks *= 2;
    reason = r.sums ? "reassociated tree sum" : "exact tree min/max";
    return tree_reduction_schedule(threads, blocks);
  }
  reason = strided ? "strided reduction keeps coalesced scalar loads"
                   : "reduction below tree threshold";
  if (sum_blocks) {
    if (fused)
      return scalar(reason, "scalar reduction of a fused producer");
    reason += ", in 32-thread blocks";
    return thread_blocks(cuda_sum_block_threads);
  }
  if (!r.trailing)
    if (auto block = gpu_reduction_block(stage, r, stored)) {
      StagePlan blocked = stage;
      blocked.schedule = *block;
      if (loop_nest(blocked).lanes() >= cuda_block_min_lanes) {
        reason = "CUDA output block";
        return *block;
      }
    }
  return {};
}

struct Matmul {
  bool batched;
  std::uint64_t batches, m, k, n;
  explicit Matmul(const IOp &node) {
    const auto &a = node.src[0]->shape, &b = node.src[1]->shape;
    batched = a.size() != 2 || b.size() != 2;
    m = a[a.size() - 2], k = a.back(), n = b.back();
    batches = checked_numel(node.shape) / (m * n);
  }
};

const char *no_matmul_nest(const StagePlan &stage) {
  const auto &a = stage.compute->src[0]->shape, &b = stage.compute->src[1]->shape;
  if (a.size() < 2 || b.size() < 2)
    return "vector matmul uses scalar promotion";
  if (checked_numel(stage.value->shape) == 0 || a.back() == 0)
    return "empty output or zero K";
  return nullptr;
}

bool reads_transposed_view(const IOpPtr &operand, const Stored &stored) {
  return !is_leaf(*operand) && !stored.count(operand.get()) && transposed_view(operand);
}

constexpr std::uint64_t cuda_tile_min_products = std::uint64_t(1) << 24;
constexpr std::uint64_t cuda_skinny_tile_min_products = std::uint64_t(1) << 18;
constexpr std::uint64_t cuda_tile_min_extent = 16;
constexpr std::uint64_t cuda_aligned_tile_min_k = 128;
constexpr std::uint64_t cuda_aligned_tile_min_blocks = 64;
constexpr std::uint64_t cuda_transposed_tile_min_extent = 32;
constexpr std::uint64_t cuda_register_tile_min_blocks = 24;
constexpr std::uint64_t cuda_wide_tile_min_extent = 32;
constexpr std::uint64_t cuda_wide_tile_min_blocks = 17;
constexpr std::uint64_t cuda_left_copy_max_m = 64;
constexpr std::uint64_t cuda_left_copy_max_elements = std::uint64_t(1) << 21;
constexpr std::uint64_t cuda_left_copy_min_k = 1024;
constexpr std::uint64_t cuda_left_copy_aligned_min_m = 32;

StageSchedule cuda_matmul(const StagePlan &stage, const Stored &stored, const Stored &copied_views,
                          std::string &reason) {
  if (const char *why = no_matmul_nest(stage))
    return scalar(reason, why);
  const Matmul mm(*stage.compute);
  const std::uint64_t blocks = mm.batches * ((mm.m + 63) / 64) * ((mm.n + 63) / 64);
  auto fits = [&](std::uint64_t tile) {
    auto padded = [&](std::uint64_t extent) { return (extent + tile - 1) / tile * tile; };
    return mm.batches * padded(mm.m) * padded(mm.n) <=
           static_cast<std::uint64_t>(std::numeric_limits<int>::max());
  };
  const bool register_tile = blocks >= cuda_register_tile_min_blocks && fits(64);
  const bool sized = mm.m >= cuda_tile_min_extent && mm.n >= cuda_tile_min_extent &&
                     (mm.batches * mm.m * mm.n * mm.k >= cuda_tile_min_products || register_tile);
  const bool left_view = reads_transposed_view(stage.compute->src[0], stored);
  const bool right_view = reads_transposed_view(stage.compute->src[1], stored);
  const bool in_place = left_view || right_view;
  const bool skinny_m = mm.m < cuda_tile_min_extent && mm.n >= cuda_tile_min_extent;
  const bool skinny_n = mm.n < cuda_tile_min_extent && mm.m >= cuda_tile_min_extent;
  if (skinny_m || skinny_n) {
    const bool skinny_in_place = (!mm.batched || right_view) && in_place;
    const std::uint64_t outputs = mm.batches * mm.m * mm.n;
    const bool skinny_sized = mm.k >= (cuda_skinny_tile_min_products + outputs - 1) / outputs;
    if (!skinny_in_place && !skinny_sized)
      return scalar(reason, "matmul below measured tile threshold");
    auto fits_rect = [&](std::uint64_t bm, std::uint64_t bn) {
      auto padded = [](std::uint64_t extent, std::uint64_t tile) {
        return tile > 1 ? (extent + tile - 1) / tile * tile : extent;
      };
      const std::uint64_t pm = padded(mm.m, bm), pn = padded(mm.n, bn);
      const std::uint64_t limit = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
      return pm <= limit && pn <= limit && mm.batches <= limit / pm &&
             mm.batches * pm <= limit / pn;
    };
    const std::uint64_t wide = skinny_m ? mm.n : mm.m;
    const std::uint64_t narrow = skinny_m ? mm.m : mm.n;
    const std::uint64_t candidates[2] = {wide >= 64 ? std::uint64_t{64} : std::uint64_t{32}, 32};
    bool overflowed = false;
    for (size_t i = 0; i < (candidates[0] == candidates[1] ? 1u : 2u); ++i) {
      const std::uint64_t w = candidates[i];
      const std::uint64_t bm = skinny_m ? narrow : w;
      const std::uint64_t bn = skinny_m ? w : narrow;
      if (bm * bn > static_cast<std::uint64_t>(max_local_threads) ||
          (bm + bn) * 16 > static_cast<std::uint64_t>(max_shared_floats))
        continue;
      if (!fits_rect(bm, bn)) {
        overflowed = true;
        continue;
      }
      reason = "strict " + std::to_string(bm) + "x" + std::to_string(bn) +
               "x16 rectangular matmul" +
               std::string(skinny_in_place ? " reads a transposed operand in place" : "");
      return rectangular_shared_tile(stage, static_cast<int>(bm), static_cast<int>(bn));
    }
    return scalar(reason, overflowed ? "matmul whose padded tiles exceed the int index range"
                                     : "matmul below measured tile threshold");
  }
  // With fewer than 64 blocks of the 16x16 tile, the RTX 5070 ran the scalar
  // stage about as fast.
  const bool aligned = !mm.batched && !in_place && mm.m % 16 == 0 && mm.n % 16 == 0 && mm.k % 16 == 0 &&
                       mm.k >= cuda_aligned_tile_min_k && (mm.m / 16) * (mm.n / 16) >= cuda_aligned_tile_min_blocks;
  // Where M is larger than both 64 and N, or K is small, the tile in place was
  // faster; at M of 64 and K of 65,536 the copy gained no more than the
  // timings' spread on the RTX 3060 Ti.
  const auto &left = stage.compute->src[0];
  const bool copy_tiles = sized || (mm.m % 16 == 0 && mm.n % 16 == 0 && mm.k % 16 == 0 &&
                                    mm.m >= cuda_left_copy_aligned_min_m && mm.k >= cuda_left_copy_min_k);
  const bool copy_shape = !mm.batched && !right_view && !is_leaf(*left) && transposed_view(left) && copy_tiles &&
                          (mm.m <= cuda_left_copy_max_m ? mm.m * mm.k <= cuda_left_copy_max_elements
                                                         : mm.k >= cuda_left_copy_min_k && mm.n >= mm.m);
  if (copy_shape && left_view)
    return scalar(reason, "matmul tiles a copy of its transposed left operand");
  const bool tiles_copy = copy_shape && copied_views.count(left.get()) &&
                          !copied_views.count(stage.compute->src[1].get());
  const char *suffix = "";
  // Below the size threshold, a batched matmul whose only view is its left
  // operand stays scalar: that copy and its scalar matmul were as fast as the
  // tile in place.
  if ((!mm.batched || right_view) && in_place &&
      mm.m >= cuda_transposed_tile_min_extent && mm.n >= cuda_transposed_tile_min_extent)
    suffix = " reads a transposed operand in place";
  else if (!sized && !aligned && !tiles_copy)
    return scalar(reason, "matmul below measured tile threshold");
  else if (!sized)
    suffix = tiles_copy ? " of a copied transposed left operand" : " under the size threshold, 16 dividing M, N and K";
  const std::uint64_t wide_blocks = mm.batches * ((mm.m + 31) / 32) * ((mm.n + 31) / 32);
  // Over a right view read in place alone, the 32x32 tile was slower than the
  // 16x16 tile on some shapes; over a left view it was faster.
  const bool wide_tile = (!in_place || left_view) && mm.m >= cuda_wide_tile_min_extent &&
                         mm.n >= cuda_wide_tile_min_extent &&
                         wide_blocks >= cuda_wide_tile_min_blocks && fits(32);
  const std::uint64_t tile = register_tile ? 64 : wide_tile ? 32 : 16;
  if (!fits(tile))
    return scalar(reason, "matmul whose padded tiles exceed the int index range");
  reason = (tile == 64   ? "strict 64x64x16 register-tiled matmul"
            : tile == 32 ? "strict 32x32x16 register-tiled matmul"
                         : "strict 16x16x16 matmul") +
           std::string(suffix);
  return shared_tile(stage, static_cast<int>(tile / 16));
}

StageSchedule wgsl_reduction(const StagePlan &stage, const Stored &stored, std::string &reason) {
  const Reduction r(stage);
  if (!r.trailing && r.terms) {
    if (auto block = gpu_reduction_block(stage, r, stored)) {
      reason = "WGSL output block";
      return *block;
    }
    return scalar(reason, "strided reduction keeps coalesced scalar loads");
  }
  if (!r.outputs || r.terms < 64)
    return scalar(reason, "reduction below WGSL tree threshold");
  int threads = 64;
  while (threads < 256 && std::uint64_t(threads) * 32 <= r.terms)
    threads *= 2;
  reason = "WGSL workgroup tree reduction";
  return group_sum(stage, threads);
}

constexpr int cpu_split_sum_min_terms = 16;
constexpr std::uint64_t cpu_split_sum_16_min_terms = 128;
constexpr int cpu_math_sum_partials = 8;

int cpu_split_sum_partials(std::uint64_t terms) {
  return terms >= cpu_split_sum_16_min_terms ? 16 : cpu_split_sum_lanes;
}
constexpr int cpu_output_lanes_min_terms = 4;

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
    if (r.trailing && r.terms >= cpu_split_sum_min_terms) {
      reason = "split CPU sum";
      return group_sum(stage, calls_math_function(*r.node.src[0], stored) ? cpu_math_sum_partials
                                                                          : cpu_split_sum_partials(r.terms));
    }
    if (!r.trailing && r.terms >= cpu_output_lanes_min_terms)
      if (auto lanes = cpu_output_lanes(stage, r, stored)) {
        reason = "CPU output lanes";
        return *lanes;
      }
  }
  return scalar(reason, "scalar elementwise or reduction stage");
}

StageSchedule cpu_matmul(const StagePlan &stage, genType backend, std::string &reason) {
  if (const char *why = no_matmul_nest(stage))
    return scalar(reason, why);
  const Matmul mm(*stage.compute);
  const int lanes = mm.n % 32 == 0 ? 32 : mm.n % 16 == 0 ? 16 : mm.n % 8 == 0 ? 8 : 4;
  if (lanes == 4 && mm.batches * mm.m * mm.n < 4)
    return scalar(reason, "matmul too small for 4 CPU lanes");
  reason = "CPU matmul output block";
  StagePlan laned = stage;
  laned.schedule = unroll_flat(lanes);
  // Two rows share each load of the right operand. clang with -march=native
  // ran them faster on every C shape measured with AVX-512 (32 vector
  // registers), and slower on most LLVM ones, which stay on the base ISA. With
  // AVX2's 16 registers (an i7-12700, clang 18), two rows ran 1.44 to 1.90
  // times as long where K x N is below 16,384, 0.76 to 1.48 from there to
  // 262,143 (the same size flipping with the batch), and 0.73 and 0.64 at
  // 512^3 and 1024^3, the largest timed. From 65,536 they ran the 105 shapes
  // in 1.04 of the faster plan's total time, against 1.25 with one row
  // everywhere and 1.10 with two. Larger K x N keeps two rows. Where the
  // lanes span the whole row, two rows also ran faster alone, but they made a
  // transformer's training step 42% more C and its cache hit 35% slower for
  // no gain in its run time (benchmarks/studies/2026-11-22-clang-defaults.md).
  if (backend == genType::C && lanes >= 8 && std::uint64_t(lanes) < mm.n && mm.m % 2 == 0 &&
      cpu_two_matmul_rows(mm.k, mm.n, cpu_32_vector_registers()))
    return unroll_axis(laned, static_cast<int>(stage.value->shape.size()) - 2, 2);
  return laned.schedule;
}

std::optional<StageSchedule> wgsl_matmul(const StagePlan &stage) {
  if (no_matmul_nest(stage))
    return std::nullopt;
  const int rank = static_cast<int>(stage.value->shape.size());
  return gpu_block(stage, rank - 2, rank - 1);
}

std::optional<StageSchedule> hand_written(const StagePlan &stage, std::string &reason) {
  if (!stage.compute || stage.compute->op != Op::CUDA_OP)
    return std::nullopt;
  reason = "hand-written CUDA " + stage.compute->cuda_op->entry;
  return StageSchedule{ScheduleKind::CudaOp};
}
}

StageSchedule cuda_row_group(int columns, std::string &reason) {
  int threads = 32;
  while (threads < 256 && threads < columns)
    threads *= 2;
  reason = "row group with tree sums";
  return {ScheduleKind::CudaTreeRow, threads};
}

StageSchedule baseline_recipe(const StagePlan &stage, genType backend, std::string &reason) {
  if (auto op = hand_written(stage, reason))
    return *op;
  if (auto scatter = scatter_lowering(stage, backend, reason))
    return *scatter;
  return scalar(reason, "baseline scalar schedule");
}

StageSchedule default_recipe(const StagePlan &stage, genType backend, const Stored &stored,
                             std::string &reason, const Stored &copied_views) {
  const IOp *compute = stage.compute.get();
  const bool cpu = backend == genType::C || backend == genType::LLVM;
  if (auto op = hand_written(stage, reason))
    return *op;
  if (auto scatter = scatter_lowering(stage, backend, reason))
    return *scatter;
  if (compute && has_axis(compute->op))
    return scalar(reason, "scalar gather or scatter stage");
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
      return cuda_matmul(stage, stored, copied_views, reason);
    if (cpu)
      return cpu_matmul(stage, backend, reason);
    if (backend == genType::ASM)
      return scalar(reason, "scalar backend");
    if (auto block = wgsl_matmul(stage)) {
      reason = "WGSL output block";
      return *block;
    }
  }
  return scalar(reason, backend == genType::WGSL ? "WGSL renders other stages as scalar loops"
                                                 : "scalar elementwise or reduction stage");
}

bool cpu_32_vector_registers() {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
  static const bool wide = [] {
    int regs[4];
    __cpuidex(regs, 1, 0);
    if (!(regs[2] & (1 << 27)))
      return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 16)) && (_xgetbv(0) & 0xE6) == 0xE6;
  }();
#else
  static const bool wide = (__builtin_cpu_init(), __builtin_cpu_supports("avx512f"));
#endif
  return wide;
#else
  return true;
#endif
}
