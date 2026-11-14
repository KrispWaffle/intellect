// Schedule moves and the search over them. Without arguments: the move lists,
// their legality and the beam search against scripted costs, with no compiler.
// --native and --cuda compile and run: every move of the strict sum order
// keeps the requested plan's bits, a move that adds a Default kernel's sum in
// another order stays within the search's tolerance, a bad plan is rejected,
// and the search and its cache work end to end.
#include "support/check.hpp"
#include "support/cuda_poison.hpp"
#include "support/schedule_cases.hpp"
#include "cli/source_capture.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/moves.hpp"
#include "runtime/module_cache.hpp"
#include "runtime/schedule_search_internal.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <tuple>

namespace fs = std::filesystem;
using schedule_search_detail::beam_search;
using schedule_search_detail::Bench;
using schedule_search_detail::search_rounds;

namespace {
GenerateOptions options(Backend backend, ScheduleMode mode) {
  GenerateOptions o{backend};
  o.schedule = mode;
  return o;
}

std::shared_ptr<Tensor> random(HostRandom &rng, std::vector<int> shape) {
  auto host = host_random(rng, std::move(shape));
  return tensor(host.shape, host.values);
}

GeneratedKernel with_schedule(const GeneratedKernel &kernel, size_t stage, StageSchedule schedule) {
  KernelPlan plan = kernel.plan;
  plan.stages[stage].schedule = schedule;
  GenerateOptions o{kernel.backend};
  o.kernel_name = kernel.kernel_name;
  o.x86_abi = kernel.x86_abi;
  o.schedule = kernel.schedule;
  return kernel_detail::render_plan(std::move(plan), o);
}

size_t stage_of(const KernelPlan &plan, Op op) {
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if (plan.stages[i].compute && plan.stages[i].compute->op == op)
      return i;
  throw std::runtime_error("no " + op_to_str(op) + " stage");
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Graphs whose stages cover each kind of move: matmuls, sums and maxima over
// each axis, a convolution, fused epilogues, a scatter and a CUDA row group.
struct Graph {
  std::string name;
  std::shared_ptr<Tensor> root;
  bool calls_math_library = false; // which the assembly backend rejects
};
std::vector<Graph> graphs() {
  HostRandom rng(20261112);
  std::vector<Graph> result;
  auto a = random(rng, {24, 40}), b = random(rng, {40, 16}), bias = random(rng, {16});
  result.push_back({"matmul bias relu", relu(matmul(a, b) + bias)});
  result.push_back({"batched matmul", matmul(random(rng, {3, 8, 40}), random(rng, {3, 40, 16}))});
  result.push_back({"transposed operand", matmul(a, transpose(random(rng, {16, 40}), 0, 1))});
  auto x = random(rng, {8, 48, 64});
  result.push_back({"sum of products last axis", sum(x * x, {2})});
  result.push_back({"sum first axis", sum(x, {0})});
  result.push_back({"mean middle axis kept", mean(x, {1}, true) + tensor(0.5f)});
  result.push_back({"max last axis", max(x, {2})});
  result.push_back({"min all axes", min(x * tensor(2.0f), {0, 1, 2})});
  result.push_back({"full sum", sum(x, {0, 1, 2})});
  auto rows = random(rng, {16, 64});
  result.push_back({"softmax rows", nn::softmax(rows, 1), true});
  std::vector<float> ids(40);
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<float>((i * 7) % 24);
  result.push_back({"embedding gradient", scatter_add(zeros({24, 16}), tensor({40}, ids),
                                                      random(rng, {40, 16}), 0)});
  result.push_back({"convolution", nn::conv2d(random(rng, {2, 4, 10, 10}), random(rng, {8, 4, 3, 3}))});
  // 100 outputs, which no block of threads divides.
  result.push_back({"max of 100 rows", max(random(rng, {100, 70}), {1})});
  return result;
}

// The width of a schedule's output block, or 0 for any other schedule.
int block_width(const StageSchedule &s) { return is_cpu_block(s) ? s.transforms[0].amount : 0; }

using List = std::vector<StageSchedule>;
StageSchedule recipe(std::vector<Transform> transforms) {
  return {ScheduleKind::Scalar, 0, std::move(transforms)};
}
// a's transformations, then b's.
StageSchedule operator+(StageSchedule a, const StageSchedule &b) {
  a.transforms.insert(a.transforms.end(), b.transforms.begin(), b.transforms.end());
  return a;
}
std::string text(const List &list) {
  std::string result;
  for (const auto &s : list)
    result += "\n  " + schedule_text(s) + (s.reduction_chunk ? " " + std::to_string(s.reduction_chunk) : "");
  return result;
}
void same_moves(const List &found, const List &expected, const std::string &what) {
  check(found == expected, what + ": moves are" + text(found) + "\nnot" + text(expected));
}

// The move lists of hand-written stages, each written out here rather than
// derived as schedule_moves derives them.
void moves() {
  using T = TransformKind;
  auto split = [](int axis, int n) { return recipe({{T::Split, axis, n}}); };
  auto unroll = [](int axis, int n) { return recipe({{T::Unroll, axis, n}}); };
  auto group = [](int axis, int n) { return recipe({{T::Group, axis, n}}); };
  auto local = [](int axis, int n) { return recipe({{T::Local, axis, n}}); };
  auto share = [](int axis, int n) { return recipe({{T::Share, axis, n}}); };
  auto pad = [](int axis, int n) { return recipe({{T::Pad, axis, n}}); };
  const auto strict = SumOrder::Strict, reordered = SumOrder::Reordered;
  HostRandom rng(7);
  auto a = random(rng, {64, 64}), b = random(rng, {64, 64});

  // A C or LLVM matmul: the recipe's 32 lanes and the other blocks, then
  // lanes along a row and, after a split at the rows, along a column.
  const auto c = generate(matmul(a, b), options(Backend::C, ScheduleMode::Baseline));
  const auto rows = split(0, 64);
  const List cpu_matmul{unroll(0, 32),        unroll(0, 16),         unroll(0, 8),         unroll(0, 4),
                        unroll(0, 2),         rows + unroll(0, 8),   rows + unroll(0, 4),  rows + unroll(0, 16),
                        rows + unroll(0, 2),  rows + unroll(0, 32)};
  for (auto backend : {Backend::C, Backend::LLVM})
    for (auto sums : {strict, reordered})
      same_moves(schedule_moves(c.plan, 0, backend, sums), cpu_matmul, "a scalar CPU matmul");
  check(schedule_moves(c.plan, 0, Backend::ASM).empty(), "an assembly matmul has no move");
  const auto wgsl = generate(matmul(a, b), options(Backend::WGSL, ScheduleMode::Default));
  check(schedule_moves(wgsl.plan, 0, Backend::WGSL, reordered).empty(), "a WGSL stage has no move");
  rejects<std::out_of_range>([&] { schedule_moves(c.plan, 1, Backend::C); }, "a stage past the plan");
  // From 8 lanes along a row: lanes along a column while 64 lanes hold them,
  // and back. No seed, and no second unroll along the row.
  const auto block8 = with_schedule(c, 0, unroll(0, 8));
  const auto columns = unroll(0, 8) + split(0, 8);
  same_moves(schedule_moves(block8.plan, 0, Backend::C),
             {columns + unroll(0, 8), columns + unroll(0, 4), columns + unroll(0, 2), {}},
             "a CPU matmul in 8 lanes");
  // A vector matmul's 64 outputs are one dimension.
  const auto vector = generate(matmul(random(rng, {64}), b), options(Backend::C, ScheduleMode::Baseline));
  same_moves(schedule_moves(vector.plan, 0, Backend::C),
             {unroll(0, 32), unroll(0, 16), unroll(0, 8), unroll(0, 4), unroll(0, 2)}, "a vector matmul");
  const auto elementwise = generate(a + b, options(Backend::C, ScheduleMode::Baseline));
  check(schedule_moves(elementwise.plan, 0, Backend::C).empty(), "an elementwise stage has no move");
  const auto no_k = generate(matmul(random(rng, {8, 0}), random(rng, {0, 8})),
                             options(Backend::C, ScheduleMode::Baseline));
  check(schedule_moves(no_k.plan, 0, Backend::C).empty(), "a matmul without steps has no move");

  // A CUDA matmul: the tiles of 4, 1, 2, 8, 3, 6, 5 and 7 lanes, padded where
  // 16 times the lanes does not divide 64, then single lanes and blocks.
  const auto cuda = generate(matmul(a, b), options(Backend::CUDA, ScheduleMode::Baseline));
  auto tile = [&](int lanes, int padded, bool whole) {
    StageSchedule s = rows;
    if (padded)
      s = s + pad(1, padded) + pad(0, padded);
    if (lanes == 1)
      return s + local(0, 16) + local(2, 16) + share(4, 16);
    // An unroll of a whole axis leaves no loop above it.
    const int columns_at = whole ? 2 : 3;
    return s + local(0, 16) + unroll(0, lanes) + local(columns_at, 16) + unroll(columns_at, lanes) +
           share(columns_at + (whole ? 2 : 3), 16);
  };
  const StageSchedule tile16 = tile(1, 0, false);
  const List cuda_matmul{
      tile(4, 0, true),      tile16,                tile(2, 0, false),     tile(8, 128, true),
      tile(3, 48, false),    tile(6, 96, true),     tile(5, 80, true),     tile(7, 112, true),
      unroll(0, 8),          unroll(0, 4),          unroll(0, 16),         unroll(0, 2),
      unroll(0, 32),         rows + unroll(0, 8),   rows + unroll(0, 4),   rows + unroll(0, 16),
      rows + unroll(0, 2),   rows + unroll(0, 32),  local(0, 32),          local(0, 64),
      local(0, 16),          rows + local(0, 32),   rows + local(0, 64),   rows + local(0, 16)};
  for (auto sums : {strict, reordered})
    same_moves(schedule_moves(cuda.plan, 0, Backend::CUDA, sums), cuda_matmul, "a scalar CUDA matmul");
  // From the 16x16 tile: lanes a tile apart along the columns or the rows,
  // and back. A second share and a wider block are no steps.
  const auto tiled = with_schedule(cuda, 0, tile16);
  same_moves(schedule_moves(tiled.plan, 0, Backend::CUDA),
             {tile16 + unroll(2, 4), tile16 + unroll(2, 2), tile16 + unroll(0, 4), tile16 + unroll(0, 2),
              rows + local(0, 16) + local(2, 16), {}},
             "a CUDA matmul in 16x16 tiles");
  // validate_plan accepts shared chunks that lowering then rejects; those
  // are no moves. Blocks of the flat output of a 15x15 matmul, padded to 32,
  // have no operand tiles.
  auto has = [](const List &list, const StageSchedule &s) {
    return std::find(list.begin(), list.end(), s) != list.end();
  };
  const auto small = generate(matmul(random(rng, {15, 15}), random(rng, {15, 15})),
                              options(Backend::CUDA, ScheduleMode::Baseline));
  const auto flat = pad(0, 32) + local(0, 32);
  const auto flat_blocks = with_schedule(small, 0, flat);
  const auto from_flat = schedule_moves(flat_blocks.plan, 0, Backend::CUDA);
  check(has(schedule_moves(small.plan, 0, Backend::CUDA), flat) && !from_flat.empty(),
        "flat blocks are a move, and have moves");
  for (int steps : {16, 32, 64}) {
    KernelPlan chunked = flat_blocks.plan;
    chunked.stages[0].schedule = flat + share(2, steps);
    validate_plan(chunked, Backend::CUDA);
    const auto why = rejects<std::invalid_argument>(
        [&] { with_schedule(small, 0, chunked.stages[0].schedule); }, "a chunk without tiles");
    check(why == "a shared matmul pads only its rows and its columns" &&
              !has(from_flat, chunked.stages[0].schedule),
          "a chunk the linearizer cannot lower is no move");
  }
  // And a block's tiles must fit 48 KiB: 64 threads of 8 lanes along a row
  // of 512 columns share chunks of 16 steps, 8,192 floats of the right
  // operand, but not of 32.
  const auto long_rows = generate(matmul(random(rng, {4, 64}), random(rng, {64, 512})),
                                  options(Backend::CUDA, ScheduleMode::Baseline));
  const auto row_block = local(0, 64) + unroll(0, 8);
  const auto in_row_blocks = with_schedule(long_rows, 0, row_block);
  const auto from_row_blocks = schedule_moves(in_row_blocks.plan, 0, Backend::CUDA);
  check(has(from_row_blocks, row_block + share(3, 16)), "chunks of 16 steps fit");
  for (int steps : {32, 64}) {
    KernelPlan chunked = in_row_blocks.plan;
    chunked.stages[0].schedule = row_block + share(3, steps);
    validate_plan(chunked, Backend::CUDA);
    const auto why = rejects([&] { with_schedule(long_rows, 0, chunked.stages[0].schedule); },
                             "tiles past 48 KiB");
    check(why.find("past 48 KiB") != std::string::npos && !has(from_row_blocks, chunked.stages[0].schedule),
          "a chunk whose tiles exceed shared memory is no move");
  }
  const auto one_row = generate(matmul(random(rng, {1, 9}), random(rng, {9, 32})),
                                options(Backend::CUDA, ScheduleMode::Baseline));
  same_moves(schedule_moves(one_row.plan, 0, Backend::CUDA),
             {unroll(0, 8), unroll(0, 4), unroll(0, 16), unroll(0, 2), unroll(0, 32), local(0, 32),
              local(0, 16), pad(0, 64) + local(0, 64)},
             "a CUDA matmul of one row takes no tile");

  // C and LLVM sums of 8 rows of 64 terms: lanes along the 8 outputs, and
  // under the reordered order the recipe's split first, then other splits.
  auto x = random(rng, {8, 64});
  const auto cpu_sum = generate(sum(x, {1}), options(Backend::C, ScheduleMode::Baseline));
  const List lanes{unroll(0, 8), unroll(0, 4), unroll(0, 2)};
  const List splits{group(1, 8), group(1, 4), group(1, 16), group(1, 2), group(1, 32),
                    unroll(0, 8), unroll(0, 4), unroll(0, 2)};
  for (auto backend : {Backend::C, Backend::LLVM}) {
    same_moves(schedule_moves(cpu_sum.plan, 0, backend, strict), lanes, "a strict CPU sum");
    same_moves(schedule_moves(cpu_sum.plan, 0, backend, reordered), splits, "a reordered CPU sum");
  }
  const auto split_sum = generate(sum(x, {1}), options(Backend::C, ScheduleMode::Default));
  check(split_sum.plan.stages[0].schedule == group(1, 8) && reassociates(split_sum.plan.stages[0]),
        "Default splits this sum");
  check(schedule_moves(split_sum.plan, 0, Backend::C, strict).empty(),
        "under the strict order a split sum has no move");
  same_moves(schedule_moves(split_sum.plan, 0, Backend::C, reordered), {{}},
             "under the reordered order a split sum may go back to the scalar order");
  // A split sum elsewhere in the plan leaves another stage its moves.
  const auto mixed = generate(sum(matmul(a, b), {1}), options(Backend::C, ScheduleMode::Default));
  check(mixed.plan.stages.size() == 2 && mixed.plan.stages[0].schedule == unroll(0, 32) &&
            reassociates(mixed.plan.stages[1]),
        "Default gives the matmul 32 lanes and splits the sum");
  const auto wide = unroll(0, 32) + split(0, 2);
  same_moves(schedule_moves(mixed.plan, 0, Backend::C, strict), {wide + unroll(0, 2), {}},
             "a matmul beside a split sum");
  check(schedule_moves(mixed.plan, 1, Backend::C, strict).empty(), "the split sum beside it has no move");

  // CUDA reductions of 8 rows of 64 terms: the tiles, padded to their
  // blocks; lanes; blocks, padded too. A tree keeps a minimum or maximum and
  // reorders a sum, so only the reordered order gives a sum the recipe's tree
  // and the other trees.
  auto tile_of = [&](int outputs, int steps) { return pad(0, outputs) + local(0, outputs) + share(1, steps); };
  const List exact{tile_of(64, 32), tile_of(64, 64), tile_of(128, 32), tile_of(32, 32),
                   unroll(0, 8),    unroll(0, 4),    unroll(0, 2),     pad(0, 32) + local(0, 32),
                   pad(0, 64) + local(0, 64),        pad(0, 16) + local(0, 16)};
  const StageSchedule warp = group(1, 32);
  List trees{warp};
  trees.insert(trees.end(), exact.begin(), exact.begin() + 4);
  for (const auto &more : {group(1, 8), group(1, 32), group(1, 32) + group(1, 8), group(1, 32) + group(1, 32)})
    trees.push_back(warp + more);
  trees.insert(trees.end(), exact.begin() + 4, exact.end());
  const auto cuda_sum = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Baseline));
  const auto cuda_max = generate(max(x, {1}), options(Backend::CUDA, ScheduleMode::Baseline));
  same_moves(schedule_moves(cuda_sum.plan, 0, Backend::CUDA, strict), exact, "a strict CUDA sum");
  same_moves(schedule_moves(cuda_sum.plan, 0, Backend::CUDA, reordered), trees, "a reordered CUDA sum");
  for (auto sums : {strict, reordered})
    same_moves(schedule_moves(cuda_max.plan, 0, Backend::CUDA, sums), trees, "a CUDA max");
  // From a tree of one warp: the block's warps, and back.
  const auto tree_sum = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Default));
  check(tree_sum.plan.stages[0].schedule == warp && reassociates(tree_sum.plan.stages[0]),
        "Default folds this sum as a tree of one warp");
  check(schedule_moves(tree_sum.plan, 0, Backend::CUDA, strict).empty(),
        "under the strict order a tree sum has no move");
  same_moves(schedule_moves(tree_sum.plan, 0, Backend::CUDA, reordered),
             {warp + group(1, 8), warp + group(1, 4), warp + group(1, 16), warp + group(1, 2),
              warp + group(1, 32), {}},
             "a tree sum of one warp");
  // 64 sums of 16 terms in Default's 32-thread blocks: chunks of shared
  // steps, 2 lanes a block apart, and back.
  const auto short_sum = generate(sum(random(rng, {64, 16}), {1}), options(Backend::CUDA, ScheduleMode::Default));
  const StageSchedule blocks32 = local(0, 32);
  check(short_sum.plan.stages[0].schedule == blocks32, "Default runs this sum in 32-thread blocks");
  for (auto sums : {strict, reordered})
    same_moves(schedule_moves(short_sum.plan, 0, Backend::CUDA, sums),
               {blocks32 + share(2, 16), blocks32 + share(2, 32), blocks32 + share(2, 64),
                blocks32 + unroll(0, 2), {}},
               "a CUDA sum in 32-thread blocks");

  // A row group adds its sums across the block at every thread count.
  const auto softmax = generate(nn::softmax(random(rng, {16, 64}), 1), options(Backend::CUDA, ScheduleMode::Default));
  auto row = [](int threads) { return StageSchedule{ScheduleKind::CudaTreeRow, threads}; };
  check(softmax.plan.stages.size() == 1 && softmax.plan.stages[0].schedule == row(64), "a row group of 64 threads");
  check(schedule_moves(softmax.plan, 0, Backend::CUDA, strict).empty(),
        "under the strict order a row group has no move");
  same_moves(schedule_moves(softmax.plan, 0, Backend::CUDA, reordered), {row(32), row(128), row(256)},
             "a row group's other thread counts");

  // A scatter moves between its lowering and the scalar stage, on assembly too.
  std::vector<float> ids(40);
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<float>((i * 7) % 24);
  auto scattered = scatter_add(zeros({24, 16}), tensor({40}, ids), random(rng, {40, 16}), 0);
  for (auto backend : {Backend::C, Backend::LLVM, Backend::ASM, Backend::CUDA}) {
    const StageSchedule lowering{backend == Backend::CUDA ? ScheduleKind::CudaScatter : ScheduleKind::CpuScatter};
    const auto scatter = generate(scattered, options(backend, ScheduleMode::Baseline));
    check(scatter.plan.stages.size() == 1 && scatter.plan.stages[0].schedule == lowering,
          "Baseline lowers the scatter");
    same_moves(schedule_moves(scatter.plan, 0, backend), {{}}, "a lowered scatter");
    same_moves(schedule_moves(with_schedule(scatter, 0, {}).plan, 0, backend), {lowering}, "a scalar scatter");
  }
}

bool starts(const StageSchedule &prefix, const StageSchedule &whole) {
  return prefix.kind == whole.kind && prefix.transforms.size() < whole.transforms.size() &&
         std::equal(prefix.transforms.begin(), prefix.transforms.end(), whole.transforms.begin());
}

// A step: the schedule plus one Share, Group, Unroll or Local, after the
// Splits and Pads that give it its axis.
bool one_step(const StageSchedule &from, const StageSchedule &to) {
  if (!starts(from, to))
    return false;
  for (size_t i = from.transforms.size(); i + 1 < to.transforms.size(); ++i)
    if (to.transforms[i].kind != TransformKind::Split && to.transforms[i].kind != TransformKind::Pad)
      return false;
  const auto last = to.transforms.back().kind;
  return last != TransformKind::Split && last != TransformKind::Pad;
}

// Every move of every stage is a plan validate_plan accepts and the renderer
// emits, differs from the stage's schedule and from the moves before it, and
// under the strict sum order reorders no sum; the strict order's moves are
// the reordered order's that reorder none, in their order. From a schedule
// with transformations a move is one step or leads back, so a seed, which is
// neither, starts from the schedule without transformations only.
// `deeper` repeats the check from each move. Returns the strict moves and
// those the reordered order adds.
std::set<std::string> rendered;
// What decides how a stage renders: its operations, their shapes and the
// shapes of the buffers it reads.
std::string signature(const KernelPlan &plan, size_t index) {
  const StagePlan &stage = plan.stages[index];
  std::string text = " " + op_to_str(stage.value->op) + shape_to_str(stage.value->shape);
  if (stage.compute) {
    text += " " + op_to_str(stage.compute->op) + shape_to_str(stage.compute->shape);
    for (const auto &source : stage.compute->src)
      text += shape_to_str(source->shape);
  }
  for (size_t buffer : stage.read_buffers)
    text += " " + shape_to_str(plan.buffer_specs[buffer].shape);
  return text;
}
std::pair<size_t, size_t> legal(const GeneratedKernel &kernel, const std::string &name, int deeper) {
  const Backend backend = kernel.backend;
  size_t strict_moves = 0, reordering = 0;
  for (size_t stage = 0; stage < kernel.plan.stages.size(); ++stage) {
    const StageSchedule &own = kernel.plan.stages[stage].schedule;
    const auto strict = schedule_moves(kernel.plan, stage, backend);
    const auto reordered = schedule_moves(kernel.plan, stage, backend, SumOrder::Reordered);
    List keeps_order;
    for (size_t i = 0; i < reordered.size(); ++i) {
      const StageSchedule &move = reordered[i];
      const std::string what = ": " + schedule_text(own) + " to " + schedule_text(move) +
                               (move.reduction_chunk ? " " + std::to_string(move.reduction_chunk) : "");
      check(!(move == own), name + what + ": a move changes the schedule");
      check(std::find(reordered.begin(), reordered.begin() + i, move) == reordered.begin() + i,
            name + what + ": moves are distinct");
      check(own.transforms.empty() || one_step(own, move) || starts(move, own),
            name + what + ": a move from a transformed schedule is one step or leads back");
      KernelPlan moved = kernel.plan;
      moved.stages[stage].schedule = move;
      validate_plan(moved, backend);
      if (!reassociates(moved.stages[stage]))
        keeps_order.push_back(move);
      // with_schedule renders the plan, once for each stage and schedule: a
      // stage renders the same way whatever its kernel's other stages are
      // and its inputs hold.
      if (deeper || rendered.insert(std::to_string(static_cast<int>(backend)) + what + signature(moved, stage)).second) {
        const auto generated = with_schedule(kernel, stage, move);
        check(!generated.source.empty(), name + what + ": the move renders");
        if (deeper)
          legal(generated, name, deeper - 1);
      }
    }
    // A stage that reorders a sum already has no strict move: every other
    // schedule would change its bits.
    if (reassociates(kernel.plan.stages[stage]))
      check(strict.empty(), name + ": a reordered sum has no move under the strict order");
    else
      same_moves(strict, keeps_order, name + ": the strict order's moves");
    strict_moves += strict.size();
    reordering += reordered.size() - strict.size();
  }
  return {strict_moves, reordering};
}

void legality() {
  std::map<Backend, size_t> strict_moves, reordering;
  std::map<Backend, std::set<std::string>> seen;
  auto count = [&](Backend backend, std::pair<size_t, size_t> found) {
    strict_moves[backend] += found.first;
    reordering[backend] += found.second;
  };
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (auto backend : {Backend::C, Backend::LLVM, Backend::ASM, Backend::CUDA, Backend::WGSL}) {
      // From Baseline's scalar stages the moves of these graphs' moves too:
      // the plans a search reaches in its second round.
      for (const auto &g : graphs())
        if (backend != Backend::ASM || !g.calls_math_library)
          count(backend, legal(generate(g.root, options(backend, mode)), g.name,
                               mode == ScheduleMode::Baseline));
      for (const auto &c : schedule_cases()) {
        Tensors inputs;
        for (const auto &h : c.numeric.inputs)
          inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
        const auto kernel = generate(c.numeric.build(inputs), options(backend, mode));
        // Many cases differ only in their input values, and small ones get
        // one plan from both modes: the same source has the same moves.
        if (seen[backend].insert(kernel.source).second)
          count(backend, legal(kernel, c.numeric.name, 0));
      }
    }
  check(strict_moves[Backend::C] > 400 && strict_moves[Backend::LLVM] == strict_moves[Backend::C],
        "C and LLVM stages have moves");
  check(strict_moves[Backend::CUDA] > 1000, "CUDA stages have moves");
  check(strict_moves[Backend::ASM] > 0, "an assembly scatter has a move");
  check(strict_moves[Backend::WGSL] == 0, "WGSL has none");
  check(reordering[Backend::C] > 0 && reordering[Backend::LLVM] == reordering[Backend::C] &&
            reordering[Backend::CUDA] > 0,
        "the reordered sum order adds C, LLVM and CUDA moves");
  check(reordering[Backend::ASM] == 0 && reordering[Backend::WGSL] == 0,
        "no assembly or WGSL move reorders a sum");
}

// The sum order decides what a search measures and selects: a plan that adds
// a sum in another order costs 1 here and any other 10.
void sum_orders() {
  HostRandom rng(13);
  bool offered = false;
  auto measure = [&](const std::vector<KernelPlan> &plans) {
    std::vector<std::optional<double>> times;
    for (const auto &plan : plans) {
      const bool reorders = std::any_of(plan.stages.begin(), plan.stages.end(), reassociates);
      offered = offered || reorders;
      times.push_back(reorders ? 1.0 : 10.0);
    }
    return times;
  };
  auto never = [] { return false; };
  // 64 sums of 16 terms: no mode's own plan reorders them on C or CUDA.
  auto x = random(rng, {64, 16});
  for (auto backend : {Backend::C, Backend::LLVM, Backend::CUDA}) {
    const std::string name = backend == Backend::C ? "C" : backend == Backend::LLVM ? "LLVM" : "CUDA";
    const auto baseline = generate(sum(x, {1}), options(backend, ScheduleMode::Baseline));
    const auto selected = generate(sum(x, {1}), options(backend, ScheduleMode::Default));
    check(baseline.schedule == ScheduleMode::Baseline && selected.schedule == ScheduleMode::Default &&
              !reassociates(baseline.plan.stages.at(0)) && !reassociates(selected.plan.stages.at(0)),
          name + ": neither requested plan reorders its sum");
    offered = false;
    const auto strict = beam_search(baseline.plan, backend, 2, measure, never, sum_order(baseline.schedule, backend));
    check(!offered && strict.complete && strict.rounds > 0 && !reassociates(strict.plan.stages[0]),
          name + ": a Baseline search measures and selects no reordered sum");
    // CUDA's requested 32-thread blocks take no group; the first round also
    // starts from the scalar stage, where the trees are.
    const auto reordered = beam_search(selected.plan, backend, 2, measure, never, sum_order(selected.schedule, backend));
    check(offered && reordered.complete && reassociates(reordered.plan.stages[0]) && reordered.selected_ms == 1,
          name + ": a Default search may select a reordered sum");
  }
  // No assembly search reorders a sum in either mode.
  offered = false;
  const auto assembly = generate(sum(x, {1}), options(Backend::ASM, ScheduleMode::Default));
  beam_search(assembly.plan, Backend::ASM, 2, measure, never, sum_order(assembly.schedule, Backend::ASM));
  check(!offered, "an assembly search measures no reordered sum");
}

// Two matmuls of different work, so the search visits stage 0 first.
GeneratedKernel two_matmuls() {
  HostRandom rng(11);
  auto first = matmul(random(rng, {32, 64}), random(rng, {64, 48}));
  return generate(matmul(first, random(rng, {48, 8})), options(Backend::C, ScheduleMode::Baseline));
}

// The schedules of a plan's stages, as a plan prints them.
std::string text(const KernelPlan &plan) {
  std::string result;
  for (const auto &stage : plan.stages)
    result += (result.empty() ? "" : " | ") + schedule_text(stage.schedule);
  return result;
}

// A scripted bench: each plan's time comes from `cost`, and the batch
// numbered `stop_at` finds the budget spent. It checks what every search
// owes its bench: the requested plan first, no plan twice in a batch, and no
// plan again after a batch without it, which a real bench would compile again.
struct Script {
  const KernelPlan *requested;
  std::function<std::optional<double>(const KernelPlan &)> cost;
  size_t stop_at = 0;
  size_t batches = 0;
  std::map<std::string, size_t> last_batch;
  // Each plan the search measured, once.
  std::set<std::string> measured;

  schedule_search_detail::Measure measure() {
    return [this](const std::vector<KernelPlan> &plans) {
      ++batches;
      if (batches == stop_at)
        return std::vector<std::optional<double>>{};
      check(!plans.empty() && text(plans[0]) == text(*requested), "every batch starts with the requested plan");
      std::vector<std::optional<double>> times;
      std::set<std::string> batch;
      for (const auto &plan : plans) {
        const std::string name = text(plan);
        check(batch.insert(name).second, "a batch measures each plan once: " + name);
        const auto seen = last_batch.find(name);
        check(seen == last_batch.end() || seen->second + 1 == batches,
              "a plan that left the batches is not measured again: " + name);
        last_batch[name] = batches;
        measured.insert(name);
        times.push_back(cost(plan));
      }
      return times;
    };
  }
};

Script by_text(const KernelPlan &requested, std::map<std::string, double> costs, double otherwise) {
  return {&requested, [costs = std::move(costs), otherwise](const KernelPlan &plan) -> std::optional<double> {
            const auto known = costs.find(text(plan));
            return known == costs.end() ? otherwise : known->second;
          }};
}

void search() {
  const auto kernel = two_matmuls();
  const auto &requested = kernel.plan;
  check(requested.stages.size() == 2, "two matmul stages");
  using Cost = std::function<std::optional<double>(int, int)>;
  auto script = [&](Cost cost, size_t stop_at = 0) {
    return Script{&requested,
                  [cost](const KernelPlan &plan) {
                    return cost(block_width(plan.stages[0].schedule), block_width(plan.stages[1].schedule));
                  },
                  stop_at};
  };
  auto never = [] { return false; };
  auto widths = [](const KernelPlan &plan) {
    return std::pair(block_width(plan.stages[0].schedule), block_width(plan.stages[1].schedule));
  };

  // Independent stages: each takes its own fastest schedule. The second round
  // finds nothing faster and ends the search.
  Cost additive = [](int x, int y) {
    return (x == 8 ? 2.0 : x == 4 ? 5.0 : 9.0) + (y == 4 ? 1.0 : y == 8 ? 2.0 : 3.0);
  };
  auto bench = script(additive);
  auto found = beam_search(requested, Backend::C, 1, bench.measure(), never);
  check(widths(found.plan) == std::pair(8, 4) && found.complete && found.rounds == 2,
        "independent stages take their own best schedule");
  check(found.requested_ms == 12 && found.selected_ms == 3, "times come from the last batch");
  check(found.plan.stages[0].reason == "schedule search" && found.plan.root == requested.root,
        "a changed stage says why");

  // An observer is told of every batch as the search measured and ranked it.
  bench = script(additive);
  struct Batch {
    int round;
    size_t stage;
    std::vector<KernelPlan> plans;
    std::vector<std::optional<double>> times;
    std::vector<size_t> kept;
  };
  std::vector<Batch> seen;
  found = beam_search(requested, Backend::C, 1, bench.measure(), never, SumOrder::Strict,
                      [&](int round, size_t stage, const std::vector<KernelPlan> &plans,
                          const std::vector<std::optional<double>> &times, const std::vector<size_t> &kept) {
                        seen.push_back({round, stage, plans, times, kept});
                      });
  check(!seen.empty() && seen.front().round == 1 && seen.back().round == found.rounds,
        "batches are numbered by round, from 1");
  bool consistent = true;
  for (const Batch &batch : seen) {
    consistent = consistent && batch.plans.size() == batch.times.size() && batch.kept.size() == 1 &&
                 widths(batch.plans[0]) == widths(requested) && batch.stage < 2;
    // The one plan kept is the fastest of the batch.
    for (const auto &time : batch.times)
      consistent = consistent && time && *batch.times[batch.kept[0]] <= *time;
  }
  check(consistent, "each batch starts with the requested plan and keeps its fastest");
  check(!seen.empty() && widths(seen.back().plans[seen.back().kept[0]]) == widths(found.plan) &&
            *seen.back().times[seen.back().kept[0]] == found.selected_ms,
        "the last batch's kept plan is the search's selection");

  // Stage 0's best schedule alone is not the best plan's: width 8 pays off
  // only with width 8 in stage 1.
  Cost coupled = [](int x, int y) {
    return x == 4 ? 9.0 : x == 8 ? (y == 8 ? 5.0 : 10.0) : 12.0;
  };
  bench = script(coupled);
  found = beam_search(requested, Backend::C, 1, bench.measure(), never);
  check(widths(found.plan) == std::pair(4, 0) && found.selected_ms == 9, "a beam of 1 is greedy");
  bench = script(coupled);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(widths(found.plan) == std::pair(8, 8) && found.selected_ms == 5, "a beam of 2 keeps the runner-up");

  // A rejected plan has no time and is never kept.
  Cost rejecting = [](int x, int y) -> std::optional<double> {
    if (x == 8 || y)
      return std::nullopt;
    return x == 4 ? 4.0 : 6.0;
  };
  bench = script(rejecting);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(widths(found.plan) == std::pair(4, 0), "rejected plans are not selected");
  Cost all_rejected = [](int x, int y) -> std::optional<double> {
    return x || y ? std::nullopt : std::optional(6.0);
  };
  bench = script(all_rejected);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(text(found.plan) == "scalar | scalar" && found.complete && found.selected_ms == 6,
        "with every other plan rejected the requested plan stays");

  // Less than 2% faster is noise.
  Cost marginal = [](int x, int) { return x == 8 ? 9.9 : 10.0; };
  bench = script(marginal);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(text(found.plan) == "scalar | scalar" && found.selected_ms == 10 && found.requested_ms == 10,
        "a plan under 2% faster does not replace the requested one");
  Cost enough = [](int x, int) { return x == 8 ? 9.8 : 10.0; };
  bench = script(enough);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(widths(found.plan) == std::pair(8, 0), "a plan 2% faster does");

  // The budget. Stage 0 has ten moves, measured four to a batch, and the
  // first batch holds the 8 lanes: when the second finds the budget spent it
  // is dropped, and the first one's selection stands.
  bench = script(additive, 2);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(!found.complete && bench.batches == 2 && widths(found.plan) == std::pair(8, 0) &&
            found.selected_ms == 5 && found.rounds == 1,
        "an unfinished batch keeps the selection of the batches before it");
  check(bench.measured.size() == 5 && !bench.measured.count("split(0,48)+unroll(0,8) | scalar"),
        "the moves after the budget are not measured");
  bench = script(additive);
  found = beam_search(requested, Backend::C, 2, bench.measure(), [] { return true; });
  check(!found.complete && bench.batches == 0 && text(found.plan) == "scalar | scalar" &&
            found.selected_ms == 0 && found.rounds == 0,
        "an expired budget measures nothing");
  // No moves: nothing is measured.
  HostRandom rng(3);
  const auto plain = generate(random(rng, {8}) + random(rng, {8}), options(Backend::C, ScheduleMode::Baseline));
  auto idle = Script{&plain.plan, [](const KernelPlan &) { return std::optional(1.0); }};
  found = beam_search(plain.plan, Backend::C, 2, idle.measure(), never);
  check(found.complete && idle.batches == 0 && found.rounds == 0, "a plan without moves is complete unmeasured");
}

// Plans several moves from the requested one, which no list names: the
// search reaches them one round at a time.
void steps() {
  auto never = [] { return false; };
  HostRandom rng(17);
  // A CUDA maximum of 8 rows of 64 terms, whose trees keep every bit.
  const auto kernel = generate(max(random(rng, {8, 64}), {1}), options(Backend::CUDA, ScheduleMode::Baseline));
  const auto &requested = kernel.plan;
  check(requested.stages.size() == 1 && text(requested) == "scalar", "one scalar stage");
  const std::string warp = "group(1,32)", two = warp + "+group(1,4)", three = two + "+group(1,2)";
  const auto first = schedule_moves(requested, 0, Backend::CUDA);
  auto among = [](const std::vector<StageSchedule> &list, const std::string &name) {
    return std::any_of(list.begin(), list.end(), [&](const StageSchedule &s) { return schedule_text(s) == name; });
  };
  check(among(first, warp) && !among(first, two) && !among(first, three),
        "the trees of 128 threads are no move from the scalar stage");

  // Two steps, then three: each round takes the step that gained.
  auto bench = by_text(requested, {{warp, 6}, {two, 4}}, 10);
  auto found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == two && found.selected_ms == 4 && found.requested_ms == 10 && found.complete &&
            found.rounds == 3,
        "a plan two steps away is found, and a third round without a gain ends the search");
  bench = by_text(requested, {{warp, 6}, {two, 4}, {three, 2}}, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == three && found.selected_ms == 2 && found.complete, "a plan three steps away is found");

  // A round that gains under 2% ends the search: the tree of two blocks,
  // which would be much the fastest, is a step past it and is never measured.
  bench = by_text(requested, {{warp, 6}, {two, 5.9}, {three, 1}}, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == two && found.selected_ms == 5.9 && found.complete && found.rounds == 2 &&
            !bench.measured.count(three),
        "the search stops after a round that gained less than 2%");
  bench = by_text(requested, {{warp, 6}, {two, 5.88}, {three, 1}}, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == three && bench.measured.count(three), "and goes on after one that gained 2%");

  // The best plan lies behind a first step that is not the fastest: blocks
  // of 32 threads, slower than the tree, then their shared chunks. A beam of
  // 2 keeps the blocks beside the tree and finds it. A beam of 1 keeps only
  // the tree and misses it, as a greedy search must.
  const std::string blocks = "pad(0,32)+local(0,32)", chunks = blocks + "+share(1,16)";
  check(among(first, blocks) && !among(first, chunks), "the blocks' chunks of 16 steps are two steps away");
  const std::map<std::string, double> detour{{warp, 6}, {blocks, 8}, {chunks, 3}};
  bench = by_text(requested, detour, 10);
  found = beam_search(requested, Backend::CUDA, 2, bench.measure(), never);
  check(text(found.plan) == chunks && found.selected_ms == 3, "a beam of 2 follows the slower first step");
  bench = by_text(requested, detour, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == warp && found.selected_ms == 6 && !bench.measured.count(chunks),
        "a beam of 1 does not");

  // The budget in the second round: the batch it ends is dropped, and the
  // first round's tree stands, unfinished.
  bench = by_text(requested, {{warp, 6}, {two, 4}}, 10);
  size_t first_round = 0;
  {
    auto count = by_text(requested, {}, 10);
    beam_search(requested, Backend::CUDA, 1, count.measure(), never);
    first_round = count.batches; // nothing gains, so one round
  }
  bench.stop_at = first_round + 1;
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(!found.complete && text(found.plan) == warp && found.selected_ms == 6 && found.rounds == 1 &&
            !bench.measured.count(two),
        "a budget that runs out in the second round returns the first round's plan");

  // The depth cap. A C sum whose output has five dimensions of 4 can take
  // 2 lanes along each, and here every unroll takes a tenth off: the search
  // adds one a round and stops at search_rounds of them.
  const auto deep = generate(sum(random(rng, {4, 4, 4, 4, 4, 6}), {5}), options(Backend::C, ScheduleMode::Baseline));
  auto unrolls = [](const KernelPlan &plan) {
    const auto &t = plan.stages[0].schedule.transforms;
    return std::count_if(t.begin(), t.end(), [](const Transform &x) { return x.kind == TransformKind::Unroll; });
  };
  int deepest = 0;
  Script falling{&deep.plan, [&](const KernelPlan &plan) {
                   const auto &t = plan.stages[0].schedule.transforms;
                   const bool twos = std::all_of(t.begin(), t.end(), [](const Transform &x) {
                     return x.kind == TransformKind::Split || x.amount == 2;
                   });
                   const int depth = twos ? static_cast<int>(unrolls(plan)) : 0;
                   deepest = std::max(deepest, depth);
                   return std::optional(100.0 * std::pow(0.9, depth));
                 }};
  found = beam_search(deep.plan, Backend::C, 1, falling.measure(), never);
  check(search_rounds == 4 && found.complete && found.rounds == search_rounds &&
            unrolls(found.plan) == search_rounds && deepest == search_rounds,
        "the search stops after search_rounds rounds, though a fifth step would gain");
  KernelPlan fifth = found.plan;
  const auto onward = schedule_moves(found.plan, 0, Backend::C);
  check(std::any_of(onward.begin(), onward.end(),
                    [&](const StageSchedule &s) {
                      fifth.stages[0].schedule = s;
                      return unrolls(fifth) == search_rounds + 1 && *falling.cost(fifth) < found.selected_ms;
                    }),
        "a fifth step exists and would be faster");

  // The first round also starts a stage from the schedule without
  // transformations: Default's tree of one warp is left for the reduction
  // tile, a seed, though the scalar stage between them is the slowest plan.
  const auto treed = generate(max(random(rng, {8, 64}), {1}), options(Backend::CUDA, ScheduleMode::Default));
  check(text(treed.plan) == warp, "Default folds the maximum as a tree of one warp");
  const std::string tile = "pad(0,64)+local(0,64)+share(1,32)";
  bench = by_text(treed.plan, {{warp, 6}, {"scalar", 50}, {tile, 3}}, 10);
  found = beam_search(treed.plan, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == tile && found.selected_ms == 3 && found.requested_ms == 6,
        "a requested recipe is left for a seed in the first round");
}

void rejected_options() {
  const auto kernel = two_matmuls();
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  search.beam = 0;
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, {}, search); }, "beam 0",
                                         "schedule search: beam");
  search.beam = 2;
  search.budget = std::chrono::milliseconds(-1);
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, {}, search); }, "negative budget",
                                         "schedule search: budget");
  search.budget = std::chrono::milliseconds(0);
  CompileOptions graph;
  graph.graph = GraphCompileOptions{};
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, graph, search); }, "graph options",
                                         "schedule search: options.graph");
  CompileOptions tune;
  tune.cuda.tune.enabled = true;
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, tune, search); }, "CUDA tuning",
                                         "schedule search: options.cuda.tune.enabled");
  // A zero budget compiles nothing, so this needs no compiler.
  const auto none = search_schedule(kernel, {}, search);
  check(!none.complete && !none.cache_hit && none.measured == 0 && none.kernel.source == kernel.source,
        "a zero budget returns the requested kernel");
  HostRandom rng(5);
  const auto empty = generate(matmul(random(rng, {0, 8}), random(rng, {8, 8})),
                              options(Backend::C, ScheduleMode::Baseline));
  check(search_schedule(empty, {}, search).complete, "an empty output has nothing to search");
}

std::string replaced(std::string text, const std::string &from, const std::string &to) {
  size_t count = 0;
  for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
    ++count;
  }
  if (!count)
    throw std::runtime_error("mutation found no '" + from + "'");
  return text;
}

// The plans the bench must reject, as edits of a correct kernel.
struct Mutant {
  std::string name, from, to;
};
std::vector<Mutant> mutants(Backend backend) {
  if (backend == Backend::LLVM)
    return {{"a kernel with another result", "fadd float", "fsub float"},
            {"a kernel that does not compile", "store float", "stare float"}};
  return {{"a kernel that writes nothing", "output[", "if (0) output["},
          backend == Backend::CUDA ? Mutant{"a kernel with another result", "__fadd_rn(", "__fmul_rn("}
                                   : Mutant{"a kernel with another result", "= 0.0f;", "= 1.0f;"},
          {"a kernel that does not compile", "output[", "output{"}};
}

// The bench rejects each mutant and still times the requested plan, and a
// requested kernel that writes nothing is an error.
void bench_rejections(const GeneratedKernel &kernel, const CompileOptions &compile, const std::string &tag) {
  const size_t stage = stage_of(kernel.plan, Op::MATMUL);
  const auto list = schedule_moves(kernel.plan, stage, kernel.backend);
  check(!list.empty(), tag + ": the matmul has a move");
  KernelPlan candidate = kernel.plan;
  candidate.stages[stage].schedule = list[0];
  auto never = [] { return false; };
  {
    Bench bench(kernel, compile, never);
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && times[1] && *times[0] > 0 && *times[1] > 0 &&
              bench.measured() == 2 && bench.rejected() == 0,
          tag + ": a correct plan is measured");
  }
  for (const auto &mutant : mutants(kernel.backend)) {
    Bench bench(kernel, compile, never);
    const auto render = bench.render;
    bench.render = [&, render](KernelPlan plan) {
      auto rendered = render(std::move(plan));
      rendered.source = replaced(rendered.source, mutant.from, mutant.to);
      return rendered;
    };
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && !times[1] && bench.measured() == 1 && bench.rejected() == 1,
          tag + ": rejects " + mutant.name);
  }
  if (kernel.backend != Backend::LLVM) {
    auto silent = kernel;
    silent.source = replaced(silent.source, "output[", "if (0) output[");
    Bench bench(silent, compile, never);
    rejects<std::runtime_error>([&] { bench.measure({kernel.plan}); },
                                tag + ": a requested kernel that writes nothing");
  }
  Bench expired(kernel, compile, [] { return true; });
  check(expired.measure({kernel.plan, candidate}).empty() && expired.measured() == 0,
        tag + ": an expired budget compiles nothing");
}

// source with every `output[...] = value;` storing before + value + after.
std::string stored(std::string source, const std::string &before, const std::string &after) {
  size_t count = 0;
  for (size_t at = source.find("output["); at != std::string::npos; at = source.find("output[", at)) {
    const size_t value = source.find("] = ", at), end = source.find(';', at);
    if (value == std::string::npos || end == std::string::npos || value > end) {
      at += 7;
      continue;
    }
    source.insert(end, after);
    source.insert(value + 4, before);
    at = end + before.size() + after.size();
    ++count;
  }
  if (!count)
    throw std::runtime_error("mutation found no output statement");
  return source;
}

// A Default kernel's moves may add its sum in another order. The bench
// measures such a plan while it stays within 2 n u of the requested kernel
// (see search_schedule) and rejects it beyond; a plan that leaves the sum's
// schedule alone must still match in every bit. run gives a kernel's output.
template <class Run>
void reordering_bench(Backend backend, const CompileOptions &compile, const std::string &tag, Run run) {
  HostRandom rng(20261113);
  // Positive terms: two orders of such a sum round within 2 n u of it.
  auto positive = [&](std::vector<int> shape) {
    auto host = host_random(rng, std::move(shape));
    for (float &v : host.values) v = std::fabs(v) + 0.25f;
    return tensor(host.shape, host.values);
  };
  const auto kernel = generate(sum(matmul(positive({64, 64}), positive({64, 64})), {1}),
                               options(backend, ScheduleMode::Default));
  const size_t product = stage_of(kernel.plan, Op::MATMUL), total = stage_of(kernel.plan, Op::REDUCE);
  check(kernel.schedule == ScheduleMode::Default && kernel.plan.stages.size() == 2 &&
            reassociates(kernel.plan.stages[total]) && reordered_terms(kernel.plan, total) == 64 &&
            !reassociates(kernel.plan.stages[product]),
        tag + ": Default reorders the sum of 64 terms and not the matmul");
  const auto orders = schedule_moves(kernel.plan, total, backend, SumOrder::Reordered);
  check(std::find(orders.begin(), orders.end(), StageSchedule{}) != orders.end() &&
            schedule_moves(kernel.plan, total, backend).empty(),
        tag + ": the scalar order of the sum is a move under the reordered order only");
  const auto others = schedule_moves(kernel.plan, product, backend, SumOrder::Reordered);
  check(!others.empty(), tag + ": the matmul has a move");
  // reordered adds the sum in index order; same_sums changes the matmul only.
  KernelPlan reordered = kernel.plan, same_sums = kernel.plan;
  reordered.stages[total].schedule = {};
  same_sums.stages[product].schedule = others[0];
  const auto reference = run(kernel);
  check(!same_bits(run(with_schedule(kernel, total, {})), reference),
        tag + ": the scalar order rounds this sum differently");
  check(same_bits(run(with_schedule(kernel, product, others[0])), reference),
        tag + ": the matmul's move keeps every bit");
  auto never = [] { return false; };
  {
    Bench bench(kernel, compile, never);
    const auto times = bench.measure({kernel.plan, reordered, same_sums});
    check(times.size() == 3 && times[0] && times[1] && times[2] && bench.measured() == 3 && bench.rejected() == 0,
          tag + ": a plan that reorders the sum and one that does not are measured");
  }
  struct Edit {
    std::string name;
    std::function<std::string(std::string)> apply;
    bool within; // of the reordering tolerance, 2 * 64 * 2^-24 = 7.6e-6
  };
  std::vector<Edit> edits;
  if (backend == Backend::LLVM) {
    // Products that add their factors. Subtracting every term instead would
    // negate the matmul and the sum of it, and give the same result.
    edits.push_back({"another result", [](std::string s) { return replaced(std::move(s), "fmul float", "fadd float"); },
                     false});
  } else {
    // The next float up is one part in 2^23 away at most.
    const std::string next = backend == Backend::CUDA ? "nextafterf(" : "__builtin_nextafterf(";
    edits.push_back({"a result one bit off", [=](std::string s) { return stored(std::move(s), next, ", 3.0e38f)"); },
                     true});
    edits.push_back({"a result a thousandth off", [](std::string s) { return stored(std::move(s), "(", ") * 1.001f"); },
                     false});
    edits.push_back({"a kernel that writes nothing",
                     [](std::string s) { return replaced(std::move(s), "output[", "if (0) output["); }, false});
  }
  for (const auto &edit : edits) {
    Bench bench(kernel, compile, never);
    const auto render = bench.render;
    bench.render = [&, render](KernelPlan plan) {
      auto rendered = render(std::move(plan));
      rendered.source = edit.apply(rendered.source);
      return rendered;
    };
    const auto times = bench.measure({kernel.plan, reordered, same_sums});
    check(times.size() == 3 && times[0] && bool(times[1]) == edit.within,
          tag + ": a plan that reorders the sum " + (edit.within ? "passes with " : "is rejected for ") + edit.name);
    check(!times[2], tag + ": a plan that reorders nothing is rejected for " + edit.name);
    check(bench.measured() == (edit.within ? 2u : 1u) && bench.rejected() == (edit.within ? 1u : 2u),
          tag + ": counts for " + edit.name);
  }
  if (backend == Backend::C) {
    // A split of the output loop beside a split sum's groups changes no
    // sum's order, so the plan without it must keep every bit.
    const auto split_sum = generate(sum(positive({16, 64}), {1}), options(backend, ScheduleMode::Default));
    const StageSchedule groups = split_sum.plan.stages.at(0).schedule;
    check(groups.transforms == std::vector<Transform>{{TransformKind::Group, 1, 8}},
          tag + ": Default splits the sum into 8 partials");
    StageSchedule looped = groups;
    looped.transforms.push_back({TransformKind::Split, 0, 8});
    const auto asked = with_schedule(split_sum, 0, looped);
    KernelPlan plain = asked.plan;
    plain.stages[0].schedule = groups;
    check(same_bits(run(asked), run(split_sum)), tag + ": the split of the output loop keeps the sums' bits");
    {
      Bench bench(asked, compile, never);
      const auto times = bench.measure({asked.plan, plain});
      check(times.size() == 2 && times[0] && times[1] && bench.rejected() == 0,
            tag + ": the split sum without the loop split is measured");
    }
    Bench bench(asked, compile, never);
    const auto render = bench.render;
    bench.render = [render](KernelPlan plan) {
      auto rendered = render(std::move(plan));
      rendered.source = stored(std::move(rendered.source), "__builtin_nextafterf(", ", 3.0e38f)");
      return rendered;
    };
    const auto times = bench.measure({asked.plan, plain});
    check(times.size() == 2 && times[0] && !times[1] && bench.rejected() == 1,
          tag + ": a plan that adds in the requested order is rejected for a result one bit off");
  }
  if (backend != Backend::CUDA)
    return;
  // A row group of maxima alone adds no sum, so another thread count must
  // keep every bit.
  auto x = positive({4, 64});
  const auto rows = generate(x + max(x, {1}, true), options(backend, ScheduleMode::Default));
  check(rows.plan.stages.size() == 1 && rows.plan.stages[0].schedule.kind == ScheduleKind::CudaTreeRow &&
            rows.plan.stages[0].schedule.reduction_chunk == 64 && reordered_terms(rows.plan, 0) == 0,
        tag + ": a row group of maxima reorders nothing");
  KernelPlan narrow = rows.plan;
  narrow.stages[0].schedule.reduction_chunk = 32;
  {
    Bench bench(rows, compile, never);
    const auto times = bench.measure({rows.plan, narrow});
    check(times.size() == 2 && times[0] && times[1] && bench.rejected() == 0,
          tag + ": a row group of maxima on 32 threads is measured");
  }
  Bench bench(rows, compile, never);
  const auto render = bench.render;
  bench.render = [render](KernelPlan plan) {
    auto rendered = render(std::move(plan));
    rendered.source = stored(std::move(rendered.source), "nextafterf(", ", 3.0e38f)");
    return rendered;
  };
  const auto times = bench.measure({rows.plan, narrow});
  check(times.size() == 2 && times[0] && !times[1] && bench.rejected() == 1,
        tag + ": a row group of maxima is rejected for a result one bit off");
}

size_t kernel_runs = 0;
void count_run(source_capture::Token &token, const void *kernel, source_capture::Run run,
               std::span<float> output) {
  ++kernel_runs;
  token.sampled = true; // the nested call runs the kernel
  run(kernel, output);
  token.sampled = false;
}

// A budget that runs out while the last plan compiles stops the batch before
// any timing run: each plan has only its two checked runs.
void budget_before_timing(const GeneratedKernel &kernel, const CompileOptions &compile) {
  KernelPlan candidate = kernel.plan;
  candidate.stages[0].schedule = schedule_moves(kernel.plan, 0, kernel.backend).at(0);
  size_t asked = 0;
  Bench bench(kernel, compile, [&] { return ++asked >= 3; });
  kernel_runs = 0;
  source_capture::on_run = count_run;
  const auto times = bench.measure({kernel.plan, candidate});
  source_capture::on_run = nullptr;
  check(times.empty() && bench.measured() == 2 && asked == 3 && kernel_runs == 4,
        "a budget spent on compiling starts no timing run");
}

std::vector<fs::path> records(const fs::path &directory) {
  std::vector<fs::path> result;
  if (fs::exists(directory))
    for (const auto &entry : fs::directory_iterator(directory))
      result.push_back(entry.path());
  return result;
}

// A cache record: the line every record starts with, then one per stage.
const std::string record_format = "intellect-schedule-moves-1\n";
std::string line(const StageSchedule &schedule) {
  return schedule_name(schedule.kind) + " " + std::to_string(schedule.reduction_chunk) +
         (schedule.transforms.empty() ? "" : " " + transforms_text(schedule.transforms)) + "\n";
}

// The kernel a search of `kernel` takes from `record`, stored as its cache
// entry, or nullopt when the search refuses the record. The budget of 0
// compiles nothing, so only the cache can select a plan.
std::optional<GeneratedKernel> cached(const GeneratedKernel &kernel, const CompileOptions &compile,
                                      ScheduleSearchOptions search, const std::string &key,
                                      const std::string &record) {
  module_cache::store_bytes(search.cache_directory, key, record);
  search.budget = std::chrono::milliseconds(0);
  const auto found = search_schedule(kernel, compile, search);
  if (found.cache_hit)
    return found.kernel;
  check(!found.complete && found.measured == 0, "a search that refuses its record starts measuring");
  return std::nullopt;
}

// Searches a matmul far enough above the block and tile crossovers that
// scalar cannot win, then exercises the cache. `deep` are schedules several
// moves from the scalar stage, and `foreign` is a legal one no moves build.
template <class Run>
void end_to_end(const GeneratedKernel &kernel, const CompileOptions &compile, const fs::path &cache,
                bool (*expected)(const StageSchedule &), const List &deep,
                const StageSchedule &foreign, const std::string &tag, Run run) {
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const size_t stage = stage_of(kernel.plan, Op::MATMUL);
  check(kernel.plan.stages.size() == 1, tag + ": the cache cases assume one stage");
  const auto reference = run(kernel);

  const auto found = search_schedule(kernel, compile, search);
  const auto &selected = found.kernel.plan.stages[stage].schedule;
  check(found.complete && !found.cache_hit && found.rejected == 0 && found.measured >= 3 && found.rounds >= 1,
        tag + ": searched");
  check(expected(selected), tag + ": selected " + schedule_text(selected));
  check(found.selected_ms > 0 && found.selected_ms <= found.requested_ms * 0.98,
        tag + ": the selection measured faster");
  check(same_bits(run(found.kernel), reference), tag + ": the selected kernel keeps every bit");
  check(records(cache).size() == 1, tag + ": a complete search stores one record");

  const auto hit = search_schedule(kernel, compile, search);
  check(hit.cache_hit && hit.complete && hit.measured == 0 && hit.requested_ms == 0 &&
            hit.kernel.source == found.kernel.source,
        tag + ": the second search is a cache hit with the same kernel");

  // A record is applied only if the search could have measured its plan.
  const auto record = records(cache).at(0);
  const auto key = record.filename().string();
  const std::string own = line({});
  const auto requested = cached(kernel, compile, search, key, record_format + own);
  check(requested && requested->source == kernel.source,
        tag + ": a record that keeps the requested schedules returns the requested kernel");
  // Plans of several moves, each bit for bit the kernel its record names.
  for (const auto &schedule : deep) {
    const auto moves = schedule_moves(kernel.plan, stage, kernel.backend);
    check(std::find(moves.begin(), moves.end(), schedule) == moves.end(),
          tag + ": " + schedule_text(schedule) + " is more than one move away");
    const auto several = cached(kernel, compile, search, key, record_format + line(schedule));
    check(several && several->plan.stages[stage].schedule == schedule &&
              several->plan.stages[stage].reason == "schedule search" &&
              several->source == with_schedule(kernel, stage, schedule).source,
          tag + ": a record of " + schedule_text(schedule) + " is applied");
    check(same_bits(run(*several), reference), tag + ": and keeps every bit");
  }
  // foreign is a plan the backend runs; only the moves refuse it.
  validate_plan(with_schedule(kernel, stage, foreign).plan, kernel.backend);
  const std::pair<const char *, std::string> unusable[] = {
      {"a record with a schedule the stage cannot take", record_format + "scalar 0 group(1,8)\n"},
      {"a record with a transformation no move makes", record_format + line(foreign)},
      {"a record of the format before moves", line(found.kernel.plan.stages[stage].schedule)},
      {"a record with another first line", "intellect-schedule-moves-0\n" + own},
      {"a record with an unknown schedule", record_format + "warp_drive 0\n"},
      {"a record with an unknown transformation", record_format + "scalar 0 fuse(0,8)\n"},
      {"a record with a number written another way", record_format + "scalar 0 unroll(0,08)\n"},
      {"a record with a number no int holds", record_format + "scalar 0 unroll(0,99999999999999999999)\n"},
      {"a record with a row group's threads no int holds", record_format + "scalar 99999999999999999999\n"},
      {"a record with a field no schedule has", record_format + "scalar 0 0\n"},
      {"a record with too many stages", record_format + own + own},
      {"a record with no stage", record_format},
      {"an empty record", ""},
  };
  for (const auto &[what, text] : unusable)
    check(!cached(kernel, compile, search, key, text), tag + ": " + what + " is refused");
  {
    std::ofstream damaged(record, std::ios::binary | std::ios::trunc);
    damaged << "not a record";
  }
  const auto again = search_schedule(kernel, compile, search);
  check(!again.cache_hit && again.complete && again.measured >= 3 &&
            expected(again.kernel.plan.stages[stage].schedule),
        tag + ": a damaged record is searched again, selecting " +
            schedule_text(again.kernel.plan.stages[stage].schedule));
  check(search_schedule(kernel, compile, search).cache_hit, tag + ": and replaced");

  // An unfinished search and a disabled cache store nothing.
  fs::remove_all(cache);
  auto brief = search;
  brief.budget = std::chrono::milliseconds(0);
  check(!search_schedule(kernel, compile, brief).complete && records(cache).empty(),
        tag + ": an unfinished search stores nothing");
  auto uncached = search;
  uncached.cache_directory.clear();
  check(!search_schedule(kernel, compile, uncached).cache_hit && records(cache).empty(),
        tag + ": an empty cache directory disables the cache");
}

// Each move of each stage computes the requested plan's bits under the
// strict sum order. So does each step after such a move from a Baseline
// plan, whose stages start scalar: the plans a search reaches in its second
// round. `second_round` names the graphs to follow that far; empty follows
// all of them.
template <class Run>
void move_bits(Backend backend, const std::string &tag, Run run, const std::set<std::string> &second_round = {}) {
  size_t compared = 0, second = 0;
  std::set<std::string> seen;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (const auto &g : graphs()) {
      const auto kernel = generate(g.root, options(backend, mode));
      // Small graphs get one plan from both modes.
      if (!seen.insert(kernel.source).second)
        continue;
      const bool follow = mode == ScheduleMode::Baseline && (second_round.empty() || second_round.count(g.name));
      const auto reference = run(kernel);
      for (size_t stage = 0; stage < kernel.plan.stages.size(); ++stage)
        for (const auto &move : schedule_moves(kernel.plan, stage, backend)) {
          const auto moved = with_schedule(kernel, stage, move);
          const std::string what = tag + " " + g.name + ": stage " + std::to_string(stage) + " as " +
                                   schedule_text(move);
          check(same_bits(run(moved), reference), what + " keeps every bit");
          ++compared;
          if (follow)
            for (const auto &next : schedule_moves(moved.plan, stage, backend))
              if (next.transforms.size() > move.transforms.size()) {
                check(same_bits(run(with_schedule(moved, stage, next)), reference),
                      what + " then " + schedule_text(next) + " keeps every bit");
                ++second;
              }
        }
    }
  check(compared > 100 && second > 100, tag + ": " + std::to_string(compared) + " moves and " +
                                            std::to_string(second) + " second steps were compared");
}

// A kernel whose fastest plan no single move reaches. Each output row i and
// column j of sum_k f(a[i,k]) * f(b[j,k]) pays for an eighth root of each
// factor, which lanes along a row share for a and lanes along a column for
// b. So lanes along one axis leave one root an output, and lanes along both
// leave less of either: on the CPU 32 lanes, the most one step makes, compute
// 33 roots for 32 outputs in a step of the sum, and 2 lanes the other way
// then 34 for 64. The requested stage is scalar with a fused producer, which
// takes no tile and, under Baseline, no tree: every move is a step.
// Which plan wins depends on the compiler and the machine (on a Ryzen 7
// 7800X3D and an RTX 5070 the best two steps took 0.56 to 0.69 of the best
// single one's time), so the selection of a plan several steps away is
// tested with scripted costs in steps(). Here a real search must reach a
// second round, and a plan two steps away is compiled, run on poisoned
// outputs, timed and re-read from its record.
template <class Run>
void two_steps(Backend backend, int extent, const CompileOptions &compile, const fs::path &cache,
               const std::string &tag, Run run) {
  HostRandom rng(20261117);
  auto positive = [&](std::vector<int> shape) {
    auto host = host_random(rng, std::move(shape));
    for (float &v : host.values) v = std::fabs(v) + 0.5f;
    return tensor(host.shape, host.values);
  };
  auto root = [](std::shared_ptr<Tensor> x) { return sqrt(sqrt(sqrt(std::move(x)))); };
  const auto kernel = generate(sum(root(positive({extent, 1, 32})) * root(positive({1, extent, 32})), {2}),
                               options(backend, ScheduleMode::Baseline));
  check(kernel.plan.stages.size() == 1 && kernel.plan.stages[0].schedule == StageSchedule{},
        tag + ": one scalar stage evaluates the factors and their sum");
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const auto reference = run(kernel);
  const auto found = search_schedule(kernel, compile, search);
  const StagePlan &selected = found.kernel.plan.stages[0];
  const std::string name = schedule_text(selected.schedule);
  const auto first = schedule_moves(kernel.plan, 0, backend);
  check(std::none_of(first.begin(), first.end(), [](const StageSchedule &s) {
          return std::count_if(s.transforms.begin(), s.transforms.end(), [](const Transform &t) {
                   return t.kind != TransformKind::Split && t.kind != TransformKind::Pad;
                 }) > 1;
        }),
        tag + ": every move of the requested plan is one step");
  check(found.complete && !found.cache_hit && found.rejected == 0 && found.rounds >= 2 &&
            found.measured > 1 + first.size(),
        tag + ": the search measured plans of a second round");
  // Lanes share a root among their outputs, so a search that kept the scalar
  // stage did not measure them.
  check(!(selected.schedule == StageSchedule{}) && found.selected_ms > 0 &&
            found.selected_ms <= found.requested_ms * 0.98,
        tag + ": selected " + name + ", measured faster than the scalar stage");
  // A Baseline kernel: the selection keeps every bit.
  check(same_bits(run(found.kernel), reference), tag + ": " + name + " keeps every bit");
  const auto hit = search_schedule(kernel, compile, search);
  check(hit.cache_hit && hit.measured == 0 && hit.kernel.source == found.kernel.source &&
            hit.kernel.plan.stages[0].schedule == selected.schedule,
        tag + ": the record of " + name + " is applied");

  // Lanes along a row are one Unroll and lanes along a column another: the
  // first move with an Unroll, then the first move from it with two.
  auto unrolls = [](const StageSchedule &s) {
    return std::count_if(s.transforms.begin(), s.transforms.end(),
                         [](const Transform &t) { return t.kind == TransformKind::Unroll; });
  };
  const auto one = std::find_if(first.begin(), first.end(), [&](const StageSchedule &s) { return unrolls(s) == 1; });
  check(one != first.end(), tag + ": a move unrolls the output once");
  KernelPlan once = kernel.plan;
  once.stages[0].schedule = *one;
  const auto second = schedule_moves(once, 0, backend);
  const auto two = std::find_if(second.begin(), second.end(), [&](const StageSchedule &s) { return unrolls(s) == 2; });
  check(two != second.end() && std::find(first.begin(), first.end(), *two) == first.end(),
        tag + ": a second move unrolls it again, to a schedule no single move makes");
  KernelPlan twice = kernel.plan;
  twice.stages[0].schedule = *two;
  Bench bench(kernel, compile, [] { return false; });
  const auto times = bench.measure({kernel.plan, once, twice});
  check(times.size() == 3 && times[0] && times[1] && times[2] && bench.measured() == 3 && bench.rejected() == 0,
        tag + ": the plan two steps away is compiled, checked and timed");
  const auto deep = with_schedule(kernel, 0, *two);
  check(same_bits(run(deep), reference), tag + ": " + schedule_text(*two) + " keeps every bit");
  // Its record, of several transformations, selects it.
  std::string key;
  for (const auto &record : records(cache)) key = record.filename().string();
  const auto taken = cached(kernel, compile, search, key, record_format + line(*two));
  check(taken && taken->plan.stages[0].schedule == *two && taken->source == deep.source,
        tag + ": the record of " + schedule_text(*two) + " is applied");
}

// A Baseline kernel whose sum was split by hand. The strict order gives that
// stage no move, and neither the search nor a record may start it over from
// the scalar stage, whose sum has other bits.
template <class Run>
void frozen_sum(Backend backend, const CompileOptions &compile, const fs::path &cache,
                const std::string &tag, Run run) {
  HostRandom rng(20261118);
  auto positive = [&](std::vector<int> shape) {
    auto host = host_random(rng, std::move(shape));
    for (float &v : host.values) v = std::fabs(v) + 0.25f;
    return tensor(host.shape, host.values);
  };
  const auto strict = generate(sum(matmul(positive({16, 16}), positive({16, 64})), {1}),
                               options(backend, ScheduleMode::Baseline));
  const size_t total = stage_of(strict.plan, Op::REDUCE);
  const auto kernel = with_schedule(strict, total, group_sum(strict.plan.stages[total], 4));
  check(kernel.schedule == ScheduleMode::Baseline && kernel.plan.stages.size() == 2 &&
            reassociates(kernel.plan.stages[total]) && schedule_moves(kernel.plan, total, backend).empty(),
        tag + ": a hand-split sum of a Baseline kernel has no move");
  const auto reference = run(kernel);
  check(!same_bits(run(strict), reference), tag + ": the scalar order rounds this sum differently");
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const auto found = search_schedule(kernel, compile, search);
  check(found.complete && !found.cache_hit && found.rejected == 0 && found.measured >= 2 &&
            found.kernel.plan.stages[total].schedule == kernel.plan.stages[total].schedule &&
            same_bits(run(found.kernel), reference),
        tag + ": the search moves the matmul only and keeps the split sum's bits");
  check(records(cache).size() == 1, tag + ": the search of the hand-split kernel stores its record");
  const auto key = records(cache).at(0).filename().string();
  std::string scalar_sum = record_format;
  for (size_t i = 0; i < kernel.plan.stages.size(); ++i)
    scalar_sum += line(i == total ? StageSchedule{} : kernel.plan.stages[i].schedule);
  check(!cached(kernel, compile, search, key, scalar_sum), tag + ": a record cannot put the split sum back in scalar order");
}

// A record is refused for the moves it takes, not only for what it names:
// one step past search_rounds is a legal plan built from the moves, and the
// search could not have measured it.
template <class Run>
void record_depth(const CompileOptions &compile, const fs::path &cache, Run run) {
  HostRandom rng(20261116);
  // 2 lanes along each of the output's five dimensions are five steps.
  const auto kernel = generate(sum(random(rng, {4, 4, 4, 4, 4, 6}), {5}), options(Backend::C, ScheduleMode::Baseline));
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const auto found = search_schedule(kernel, compile, search);
  check(found.complete && records(cache).size() == 1, "C: the sum is searched and its record stored");
  const auto key = records(cache).at(0).filename().string();
  using T = TransformKind;
  StageSchedule steps = recipe({{T::Unroll, 0, 2}});
  const auto reference = run(kernel);
  for (int depth = 2; depth <= search_rounds + 1; ++depth) {
    const auto before = with_schedule(kernel, 0, steps);
    steps = steps + recipe({{T::Split, 0, 2}, {T::Unroll, 0, 2}});
    const auto moves = schedule_moves(before.plan, 0, Backend::C);
    check(std::find(moves.begin(), moves.end(), steps) != moves.end(),
          "C: " + schedule_text(steps) + " is one move from the plan before it");
    const auto taken = cached(kernel, compile, search, key, record_format + line(steps));
    if (depth <= search_rounds)
      check(taken && taken->plan.stages[0].schedule == steps && same_bits(run(*taken), reference),
            "C: a record " + std::to_string(depth) + " steps from the requested plan is applied");
    else
      check(!taken, "C: a record one step past the search's rounds is refused");
  }
}

// Searches of one source under both modes. 16 terms a row are too few for
// Default to split on C and LLVM, so both modes render the same kernel there
// and differ only in the sum order their searches run under.
template <class Run>
void sum_order_searches(Backend backend, const CompileOptions &compile, const fs::path &cache,
                        const std::string &tag, Run run) {
  HostRandom rng(20261114);
  auto host = host_random(rng, {64, 16});
  // Positive terms, so no order of a sum leaves the search's tolerance.
  for (float &v : host.values) v = std::fabs(v) + 0.25f;
  auto x = tensor(host.shape, host.values);
  const auto baseline = generate(sum(x, {1}), options(backend, ScheduleMode::Baseline));
  const auto selected = generate(sum(x, {1}), options(backend, ScheduleMode::Default));
  check(baseline.source == selected.source && baseline.plan.stages.size() == 1,
        tag + ": both modes render the same sum");
  auto reorders = [](const GeneratedKernel &kernel) {
    return std::any_of(kernel.plan.stages.begin(), kernel.plan.stages.end(), reassociates);
  };
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);

  const auto reference = run(baseline);
  const auto strict = search_schedule(baseline, compile, search);
  check(strict.complete && !strict.cache_hit && strict.measured >= 2 && strict.rejected == 0 &&
            !reorders(strict.kernel) && same_bits(run(strict.kernel), reference),
        tag + ": a Baseline search selects no reordered sum and keeps every bit");
  check(records(cache).size() == 1, tag + ": the Baseline search stores its record");
  const auto strict_key = records(cache).at(0).filename().string();

  // The Default search of the same source is no hit of the Baseline record.
  // Its first round measures every strict move and the split sums.
  const auto found = search_schedule(selected, compile, search);
  check(found.complete && !found.cache_hit && found.rejected == 0 &&
            found.measured >= 1 + schedule_moves(selected.plan, 0, backend, SumOrder::Reordered).size(),
        tag + ": a Default search of the same source runs, with the split sums among its moves");
  const auto result = run(found.kernel);
  // Two orders of 16 positive terms: 2 n u of each sum.
  for (size_t i = 0; i < reference.size(); ++i)
    check(std::fabs(double(result[i]) - reference[i]) <= 2 * 16 * 0x1p-24 * reference[i],
          tag + ": the Default selection stays within its reordering bound at " + std::to_string(i));
  check(records(cache).size() == 2, tag + ": each sum order has its own record");
  std::string reordered_key;
  for (const auto &record : records(cache))
    if (record.filename().string() != strict_key)
      reordered_key = record.filename().string();

  // A Default record that selects the split sum is a hit for Default only.
  const std::string split = record_format + "scalar 0 group(1,8)\n";
  module_cache::store_bytes(cache, reordered_key, split);
  const auto hit = search_schedule(selected, compile, search);
  check(hit.cache_hit && reorders(hit.kernel), tag + ": a Default search takes its cached split sum");
  const auto kept = search_schedule(baseline, compile, search);
  check(kept.cache_hit && !reorders(kept.kernel) && kept.kernel.source == strict.kernel.source,
        tag + ": a Baseline search of the same source keeps its own record");
  // Under the Baseline key no move makes the split, so it is searched again.
  module_cache::store_bytes(cache, strict_key, split);
  const auto again = search_schedule(baseline, compile, search);
  check(!again.cache_hit && again.complete && !reorders(again.kernel) && same_bits(run(again.kernel), reference),
        tag + ": a Baseline search does not take a split sum from its cache");
}

std::uint64_t captured = 0;
std::uint64_t count_capture(const GeneratedKernel &) { return ++captured; }

void native(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(20261112);
  auto a = random(rng, {256, 256}), b = random(rng, {256, 256});
  // One thread keeps the block's lead over scalar far above timing noise.
  set_cpu_threads(1);
  for (const auto &[backend, jit, name] :
       {std::tuple{Backend::C, cc, "C"}, std::tuple{Backend::LLVM, clang, "LLVM"}}) {
    if (jit.compiler.empty())
      continue;
    CompileOptions compile;
    compile.native = jit;
    auto run = [&](const GeneratedKernel &kernel) {
      return run_poisoned(JitKernel::compile(kernel, jit), name);
    };
    move_bits(backend, name, run);
    const auto kernel = generate(matmul(a, b), options(backend, ScheduleMode::Baseline));
    bench_rejections(kernel, compile, name);
    budget_before_timing(kernel, compile);
    // 8 lanes along a row by 4 along a column are two steps. 64 lanes along
    // a row are a legal block no move makes.
    using T = TransformKind;
    end_to_end(kernel, compile, jit.work_root / "schedule-cache",
               [](const StageSchedule &s) {
                 return std::any_of(s.transforms.begin(), s.transforms.end(),
                                    [](const Transform &t) { return t.kind == TransformKind::Unroll; });
               },
               {recipe({{T::Unroll, 0, 8}, {T::Split, 0, 32}, {T::Unroll, 0, 4}})}, recipe({{T::Unroll, 0, 64}}),
               name, run);
    reordering_bench(backend, compile, name, run);
    sum_order_searches(backend, compile, jit.work_root / "sum-order-cache", name, run);
    two_steps(backend, 32, compile, jit.work_root / "two-step-cache", name, run);
    frozen_sum(backend, compile, jit.work_root / "frozen-sum-cache", name, run);
    if (backend == Backend::C)
      record_depth(compile, jit.work_root / "depth-cache", run);
  }
  set_cpu_threads(0);

  // The capture hooks see none of the trial kernels and come back.
  CompileOptions compile;
  compile.native = cc;
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  source_capture::on_compile = count_capture;
  const auto kernel = generate(matmul(random(rng, {64, 64}), random(rng, {64, 64})),
                               options(Backend::C, ScheduleMode::Baseline));
  const auto found = search_schedule(kernel, compile, search);
  const bool restored = source_capture::on_compile == count_capture;
  source_capture::on_compile = nullptr;
  check(found.measured >= 3 && captured == 0 && restored, "trial kernels are not captured");

  // The key covers the thread count: a search on one thread says nothing
  // about sixteen. On one CPU a request for two threads gets one.
  search.cache_directory = cc.work_root / "schedule-cache";
  fs::remove_all(search.cache_directory);
  set_cpu_threads(1);
  check(!search_schedule(kernel, compile, search).cache_hit, "first search on one thread");
  set_cpu_threads(2);
  check(search_schedule(kernel, compile, search).cache_hit == (cpu_threads() == 1),
        "two threads are another device");
  check(search_schedule(kernel, compile, search).cache_hit, "which is cached too");
  const auto other = generate(matmul(random(rng, {64, 64}), random(rng, {64, 32})),
                              options(Backend::C, ScheduleMode::Baseline));
  check(!search_schedule(other, compile, search).cache_hit, "another shape is another workload");
  set_cpu_threads(0);
}

// A Default CUDA sum's search runs with trees among its moves and returns a
// kernel within the reordering bound of the requested one; the same sum
// under Baseline is offered none and keeps every bit.
template <class Run>
void cuda_sum_search(const fs::path &cache, Run run) {
  HostRandom rng(20261115);
  auto host = host_random(rng, {64, 2048});
  // Positive terms, so no order of a sum leaves the search's tolerance.
  for (float &v : host.values) v = std::fabs(v) + 0.25f;
  auto x = tensor(host.shape, host.values);
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  auto reorders = [](const GeneratedKernel &kernel) {
    return std::any_of(kernel.plan.stages.begin(), kernel.plan.stages.end(), reassociates);
  };
  const auto baseline = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Baseline));
  const auto reference = run(baseline);
  const auto strict = search_schedule(baseline, {}, search);
  // The requested scalar plan and at least its moves, the first round's.
  const size_t strict_moves = schedule_moves(baseline.plan, 0, Backend::CUDA).size();
  check(strict.complete && strict.measured >= 1 + strict_moves && strict.rejected == 0 &&
            !reorders(strict.kernel) && same_bits(run(strict.kernel), reference),
        "CUDA: a Baseline sum's search selects no tree and keeps every bit");
  const auto selected = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Default));
  check(reorders(selected), "CUDA: Default folds this sum as a tree");
  const auto found = search_schedule(selected, {}, search);
  // The first round measures the requested tree, its moves, and the moves of
  // the scalar stage: the strict ones and the trees, the requested one among
  // them.
  KernelPlan scalar = selected.plan;
  scalar.stages[0].schedule = {};
  const auto from_scalar = schedule_moves(scalar, 0, Backend::CUDA, SumOrder::Reordered);
  check(from_scalar.size() > strict_moves, "CUDA: the reordered order adds trees to the scalar sum's moves");
  List first_round = schedule_moves(selected.plan, 0, Backend::CUDA, SumOrder::Reordered);
  for (const auto &move : from_scalar)
    if (!(move == selected.plan.stages[0].schedule) &&
        std::find(first_round.begin(), first_round.end(), move) == first_round.end())
      first_round.push_back(move);
  check(found.complete && !found.cache_hit, "CUDA: a Default sum's search runs to its end");
  check(found.rejected == 0, "CUDA: a Default sum's search rejects no plan, but rejected " +
                                 std::to_string(found.rejected));
  check(found.measured >= 1 + first_round.size(),
        "CUDA: a Default sum's search measures its strict schedules and other trees: " +
            std::to_string(found.measured) + " of " + std::to_string(1 + first_round.size()));
  const auto first = run(found.kernel);
  check(same_bits(run(found.kernel), first), "CUDA: the Default selection repeats bit for bit");
  // Any two orders of 2,048 positive terms: 2 n u of each sum.
  for (size_t i = 0; i < reference.size(); ++i)
    check(std::fabs(double(first[i]) - reference[i]) <= 2 * 2048 * 0x1p-24 * reference[i],
          "CUDA: the Default selection stays within its reordering bound at " + std::to_string(i));
}

int cuda(bool required, const fs::path &work_root) {
  const auto available = CudaJitKernel::availability();
  if (!available.available) {
    std::cout << available.reason << '\n';
    return required ? 1 : 77;
  }
  auto run = [](const GeneratedKernel &kernel) {
    return run_cuda_poisoned(CudaJitKernel::compile(kernel), "CUDA");
  };
  // The second steps of a matmul's tiles and blocks, a maximum's trees and a
  // convolution's lanes.
  move_bits(Backend::CUDA, "CUDA", run, {"matmul bias relu", "max last axis", "convolution"});
  HostRandom rng(20261112);
  const auto kernel = generate(matmul(random(rng, {1024, 1024}), random(rng, {1024, 1024})),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  bench_rejections(kernel, {}, "CUDA");
  // The 16x16 tile, then 4 lanes a tile apart along the columns: a seed and
  // a step. And that tile in chunks of 32 steps: the seed, back by its
  // chunks, and a step. 64 lanes along a row are a legal schedule no move
  // makes.
  using T = TransformKind;
  const StageSchedule blocks = recipe({{T::Split, 0, 1024}, {T::Local, 0, 16}, {T::Local, 2, 16}});
  end_to_end(kernel, {}, work_root / "schedule-cache",
             [](const StageSchedule &s) { return tiled_schedule(s); },
             {blocks + recipe({{T::Share, 4, 16}, {T::Unroll, 2, 4}}), blocks + recipe({{T::Share, 4, 32}})},
             recipe({{T::Unroll, 0, 64}}), "CUDA", run);
  two_steps(Backend::CUDA, 1024, {}, work_root / "two-step-cache", "CUDA", run);
  reordering_bench(Backend::CUDA, {}, "CUDA", run);
  cuda_sum_search(work_root / "sum-order-cache", run);
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    bool native_mode = false, cuda_mode = false, required = false, require_llvm = false;
    JitOptions cc, clang;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--native") native_mode = true;
      else if (arg == "--cuda") cuda_mode = true;
      else if (arg == "--require") required = true;
      else if (arg == "--require-llvm") require_llvm = true;
      else if (i + 1 < argc && arg == "--cc") cc.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--clang") clang.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--work-root") cc.work_root = clang.work_root = argv[++i];
      else throw std::runtime_error("unknown argument: " + arg);
    }
    if (cuda_mode) {
      check(!cc.work_root.empty(), "CUDA mode requires --work-root");
      if (const int result = cuda(required, cc.work_root))
        return result;
    } else if (native_mode) {
      check(!cc.compiler.empty() && !cc.work_root.empty(), "native mode requires --cc and --work-root");
      check(!require_llvm || !clang.compiler.empty(), "required LLVM compiler present");
      fs::create_directories(cc.work_root);
      native(cc, clang);
    } else {
      moves();
      legality();
      search();
      steps();
      sum_orders();
      rejected_options();
    }
    std::cout << "Schedule search: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Schedule search failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
