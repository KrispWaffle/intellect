#include "support/check.hpp"
#include "support/slow_nvrtc_kernel.hpp"
#include "support/cuda_ops.hpp"
#include "support/cuda_poison.hpp"
#include "support/schedule_cases.hpp"
#include "support/search_clock.hpp"
#include "runtime/capture_hooks.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/moves.hpp"
#include "runtime/module_cache.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "backends/cuda/runtime_internal.hpp"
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

// Draws a before b, which two arguments of one call would not promise.
std::shared_ptr<Tensor> random_matmul(HostRandom &rng, std::vector<int> a_shape, std::vector<int> b_shape) {
  auto a = random(rng, std::move(a_shape));
  auto b = random(rng, std::move(b_shape));
  return matmul(a, b);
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

struct Graph {
  std::string name;
  std::shared_ptr<Tensor> root;
  bool calls_math_library = false;
};
std::vector<Graph> graphs() {
  HostRandom rng(20261112);
  std::vector<Graph> result;
  auto a = random(rng, {24, 40}), b = random(rng, {40, 16}), bias = random(rng, {16});
  result.push_back({"matmul bias relu", relu(matmul(a, b) + bias)});
  result.push_back({"batched matmul", random_matmul(rng, {3, 8, 40}, {3, 40, 16})});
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
  auto image = random(rng, {2, 4, 10, 10}), filters = random(rng, {8, 4, 3, 3});
  result.push_back({"convolution", nn::conv2d(image, filters)});
  result.push_back({"max of 100 rows", max(random(rng, {100, 70}), {1})});
  return result;
}

int block_width(const StageSchedule &s) { return is_cpu_block(s) ? s.transforms[0].amount : 0; }

using List = std::vector<StageSchedule>;
StageSchedule recipe(std::vector<Transform> transforms) {
  return {ScheduleKind::Scalar, 0, std::move(transforms)};
}
StageSchedule operator+(StageSchedule a, const StageSchedule &b) {
  a.transforms.insert(a.transforms.end(), b.transforms.begin(), b.transforms.end());
  return a;
}
std::string text(const List &list) {
  std::string result;
  for (const auto &s : list)
    result += "\n  " + schedule_text(s) + (s.row_threads ? " " + std::to_string(s.row_threads) : "");
  return result;
}
void same_moves(const List &found, const List &expected, const std::string &what) {
  check(found == expected, what + ": moves are" + text(found) + "\nnot" + text(expected));
}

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

  const auto c = generate(matmul(a, b), options(Backend::C, ScheduleMode::Baseline));
  const auto rows = split(0, 64);
  const List cpu_matmul{unroll(0, 32),        unroll(0, 16),         unroll(0, 8),         unroll(0, 4),
                        unroll(0, 2),         rows + unroll(0, 8),   rows + unroll(0, 4),  rows + unroll(0, 16),
                        rows + unroll(0, 2),  rows + unroll(0, 32)};
  List c_matmul{unroll(0, 32) + split(0, 2) + unroll(0, 2)};
  c_matmul.insert(c_matmul.end(), cpu_matmul.begin(), cpu_matmul.end());
  for (auto backend : {Backend::C, Backend::LLVM})
    for (auto sums : {strict, reordered})
      same_moves(schedule_moves(c.plan, 0, backend, sums),
                 backend == Backend::C && cpu_two_matmul_rows(64, 64, cpu_32_vector_registers()) ? c_matmul
                                                                                               : cpu_matmul,
                 "a scalar CPU matmul");
  check(schedule_moves(c.plan, 0, Backend::ASM).empty(), "an assembly matmul has no move");
  const auto wgsl = generate(matmul(a, b), options(Backend::WGSL, ScheduleMode::Default));
  check(schedule_moves(wgsl.plan, 0, Backend::WGSL, reordered).empty(), "a WGSL stage has no move");
  rejects<std::out_of_range>([&] { schedule_moves(c.plan, 1, Backend::C); }, "a stage past the plan");
  const auto block8 = with_schedule(c, 0, unroll(0, 8));
  const auto columns = unroll(0, 8) + split(0, 8);
  same_moves(schedule_moves(block8.plan, 0, Backend::C),
             {columns + unroll(0, 8), columns + unroll(0, 4), columns + unroll(0, 2), {}},
             "a CPU matmul in 8 lanes");
  const auto vector = generate(matmul(random(rng, {64}), b), options(Backend::C, ScheduleMode::Baseline));
  same_moves(schedule_moves(vector.plan, 0, Backend::C),
             {unroll(0, 32), unroll(0, 16), unroll(0, 8), unroll(0, 4), unroll(0, 2)}, "a vector matmul");
  const auto elementwise = generate(a + b, options(Backend::C, ScheduleMode::Baseline));
  check(schedule_moves(elementwise.plan, 0, Backend::C).empty(), "an elementwise stage has no move");
  const auto no_k = generate(random_matmul(rng, {8, 0}, {0, 8}),
                             options(Backend::C, ScheduleMode::Baseline));
  check(schedule_moves(no_k.plan, 0, Backend::C).empty(), "a matmul without steps has no move");

  const auto cuda = generate(matmul(a, b), options(Backend::CUDA, ScheduleMode::Baseline));
  auto tile = [&](int lanes, int padded, bool whole) {
    StageSchedule s = rows;
    if (padded)
      s = s + pad(1, padded) + pad(0, padded);
    if (lanes == 1)
      return s + local(0, 16) + local(2, 16) + share(4, 16);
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
  const auto tiled = with_schedule(cuda, 0, tile16);
  same_moves(schedule_moves(tiled.plan, 0, Backend::CUDA),
             {tile16 + unroll(2, 4), tile16 + unroll(2, 2), tile16 + unroll(0, 4), tile16 + unroll(0, 2),
              rows + local(0, 16) + local(2, 16), {}},
             "a CUDA matmul in 16x16 tiles");

  const auto beside = generate(matmul(cuda_ops::twice(a), b), options(Backend::CUDA, ScheduleMode::Default));
  const size_t op = stage_of(beside.plan, Op::CUDA_OP), product = stage_of(beside.plan, Op::MATMUL);
  for (auto sums : {strict, reordered})
    check(schedule_moves(beside.plan, op, Backend::CUDA, sums).empty() &&
              !schedule_moves(beside.plan, product, Backend::CUDA, sums).empty(),
          "a hand-written stage has no move, and the matmul beside it has moves");
  for (const auto &[stage, schedule, why] :
       {std::tuple{op, StageSchedule{}, "a CUDA_OP stage takes the cuda_op schedule"},
        {op, tile16, "a CUDA_OP stage takes the cuda_op schedule"},
        {product, StageSchedule{ScheduleKind::CudaOp}, "the cuda_op schedule needs a CUDA_OP stage"}}) {
    KernelPlan moved = beside.plan;
    moved.stages[stage].schedule = schedule;
    rejects_exactly<std::invalid_argument>([&] { validate_plan(moved, Backend::CUDA); },
                                           "another schedule on a hand-written stage", why);
  }
  auto has = [](const List &list, const StageSchedule &s) {
    return std::find(list.begin(), list.end(), s) != list.end();
  };
  const auto small = generate(random_matmul(rng, {15, 15}, {15, 15}),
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
  const auto long_rows = generate(random_matmul(rng, {4, 64}, {64, 512}),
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
  const auto one_row = generate(random_matmul(rng, {1, 9}, {9, 32}),
                                options(Backend::CUDA, ScheduleMode::Baseline));
  same_moves(schedule_moves(one_row.plan, 0, Backend::CUDA),
             {pad(0, 64) + local(0, 64) + share(1, 16), local(0, 32) + share(1, 16), unroll(0, 8),
              unroll(0, 4), unroll(0, 16), unroll(0, 2), unroll(0, 32), local(0, 32), local(0, 16),
              pad(0, 64) + local(0, 64)},
             "a skinny CUDA matmul of one row seeds rectangular tiles");
  const auto small_one_row = generate(random_matmul(rng, {1, 9}, {9, 8}),
                                      options(Backend::CUDA, ScheduleMode::Baseline));
  same_moves(schedule_moves(small_one_row.plan, 0, Backend::CUDA),
             {unroll(0, 8), unroll(0, 4), unroll(0, 2), pad(0, 32) + local(0, 32),
              pad(0, 64) + local(0, 64), pad(0, 16) + local(0, 16)},
             "a CUDA matmul with both M and N below 16 takes no tile");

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
  const auto mixed = generate(sum(matmul(a, b), {1}), options(Backend::C, ScheduleMode::Default));
  const bool two_rows = cpu_two_matmul_rows(64, 64, cpu_32_vector_registers());
  check(mixed.plan.stages.size() == 2 &&
            mixed.plan.stages[0].schedule == (two_rows ? unroll(0, 32) + split(0, 2) + unroll(0, 2) : unroll(0, 32)) &&
            reassociates(mixed.plan.stages[1]),
        "Default gives the matmul 32 lanes, in two rows where cpu_two_matmul_rows, and splits the sum");
  same_moves(schedule_moves(mixed.plan, 0, Backend::C, strict),
             two_rows ? List{unroll(0, 32), {}} : List{unroll(0, 32) + split(0, 2) + unroll(0, 2), {}},
             "a matmul beside a split sum");
  check(schedule_moves(mixed.plan, 1, Backend::C, strict).empty(), "the split sum beside it has no move");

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
  const auto tree_sum = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Default));
  check(tree_sum.plan.stages[0].schedule == warp && reassociates(tree_sum.plan.stages[0]),
        "Default folds this sum as a tree of one warp");
  check(schedule_moves(tree_sum.plan, 0, Backend::CUDA, strict).empty(),
        "under the strict order a tree sum has no move");
  same_moves(schedule_moves(tree_sum.plan, 0, Backend::CUDA, reordered),
             {warp + group(1, 8), warp + group(1, 4), warp + group(1, 16), warp + group(1, 2),
              warp + group(1, 32), {}},
             "a tree sum of one warp");
  const auto short_sum = generate(sum(random(rng, {64, 16}), {1}), options(Backend::CUDA, ScheduleMode::Default));
  const StageSchedule blocks32 = local(0, 32);
  check(short_sum.plan.stages[0].schedule == blocks32, "Default runs this sum in 32-thread blocks");
  for (auto sums : {strict, reordered})
    same_moves(schedule_moves(short_sum.plan, 0, Backend::CUDA, sums),
               {blocks32 + share(2, 16), blocks32 + share(2, 32), blocks32 + share(2, 64),
                blocks32 + unroll(0, 2), {}},
               "a CUDA sum in 32-thread blocks");

  const auto softmax = generate(nn::softmax(random(rng, {16, 64}), 1), options(Backend::CUDA, ScheduleMode::Default));
  auto row = [](int threads) { return StageSchedule{ScheduleKind::CudaTreeRow, threads}; };
  check(softmax.plan.stages.size() == 1 && softmax.plan.stages[0].schedule == row(64), "a row group of 64 threads");
  check(schedule_moves(softmax.plan, 0, Backend::CUDA, strict).empty(),
        "under the strict order a row group has no move");
  same_moves(schedule_moves(softmax.plan, 0, Backend::CUDA, reordered), {row(32), row(128), row(256)},
             "a row group's other thread counts");

  std::vector<float> ids(40);
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<float>((i * 7) % 24);
  auto scattered = scatter_add(zeros({24, 16}), tensor({40}, ids), random(rng, {40, 16}), 0);
  for (auto backend : {Backend::C, Backend::LLVM, Backend::ASM, Backend::CUDA}) {
    const StageSchedule lowering{backend == Backend::CUDA ? ScheduleKind::CudaScatter : ScheduleKind::CpuScatter};
    const auto scatter = generate(scattered, options(backend, ScheduleMode::Baseline));
    check(scatter.plan.stages.size() == 1 && scatter.plan.stages[0].schedule == lowering,
          "Baseline lowers the scatter");
    const bool cuda = backend == Backend::CUDA;
    const StageSchedule walk{ScheduleKind::CudaWalk};
    same_moves(schedule_moves(scatter.plan, 0, backend), cuda ? List{{}, walk} : List{{}}, "a lowered scatter");
    same_moves(schedule_moves(with_schedule(scatter, 0, {}).plan, 0, backend),
               cuda ? List{lowering, walk} : List{lowering}, "a scalar scatter");
  }
  const auto across = generate(scatter_add(zeros({24, 16}), tensor({3}, {1.0f, 4.0f, 1.0f}), random(rng, {24, 3}), 1),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  check(across.plan.stages.size() == 1 && across.plan.stages[0].schedule == StageSchedule{},
        "a CUDA scatter of rows of one along a later axis stays scalar");
  same_moves(schedule_moves(across.plan, 0, Backend::CUDA), {{ScheduleKind::CudaScatter}, {ScheduleKind::CudaWalk}},
             "a scalar scatter along a later axis");
}

bool starts(const StageSchedule &prefix, const StageSchedule &whole) {
  return prefix.kind == whole.kind && prefix.transforms.size() < whole.transforms.size() &&
         std::equal(prefix.transforms.begin(), prefix.transforms.end(), whole.transforms.begin());
}

bool one_step(const StageSchedule &from, const StageSchedule &to) {
  if (!starts(from, to))
    return false;
  for (size_t i = from.transforms.size(); i + 1 < to.transforms.size(); ++i)
    if (to.transforms[i].kind != TransformKind::Split && to.transforms[i].kind != TransformKind::Pad)
      return false;
  const auto last = to.transforms.back().kind;
  return last != TransformKind::Split && last != TransformKind::Pad;
}

std::set<std::string> rendered;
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
                               (move.row_threads ? " " + std::to_string(move.row_threads) : "");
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
      if (deeper || rendered.insert(std::to_string(static_cast<int>(backend)) + what + signature(moved, stage)).second) {
        const auto generated = with_schedule(kernel, stage, move);
        check(!generated.source.empty(), name + what + ": the move renders");
        if (deeper)
          legal(generated, name, deeper - 1);
      }
    }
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
      for (const auto &g : graphs())
        if (backend != Backend::ASM || !g.calls_math_library)
          count(backend, legal(generate(g.root, options(backend, mode)), g.name,
                               mode == ScheduleMode::Baseline));
      for (const auto &c : schedule_cases()) {
        Tensors inputs;
        for (const auto &h : c.numeric.inputs)
          inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
        const auto kernel = generate(c.numeric.build(inputs), options(backend, mode));
        if (seen[backend].insert(kernel.source).second)
          count(backend, legal(kernel, c.numeric.name, 0));
      }
    }
  std::cout << "Strict moves: C " << strict_moves[Backend::C] << ", LLVM " << strict_moves[Backend::LLVM] << ", ASM "
            << strict_moves[Backend::ASM] << ", CUDA " << strict_moves[Backend::CUDA] << "; reordering: C "
            << reordering[Backend::C] << ", CUDA " << reordering[Backend::CUDA] << '\n';
  check(strict_moves[Backend::C] == 574 && strict_moves[Backend::LLVM] == strict_moves[Backend::C],
        "C and LLVM stages have 574 moves");
  check(strict_moves[Backend::CUDA] == 1557, "CUDA stages have 1557 moves");
  check(strict_moves[Backend::ASM] == 2, "assembly scatters have 2 moves");
  check(strict_moves[Backend::WGSL] == 0, "WGSL has none");
  check(reordering[Backend::C] == 53 && reordering[Backend::LLVM] == reordering[Backend::C] &&
            reordering[Backend::CUDA] == 57,
        "the reordered sum order adds 53 C and LLVM moves and 57 CUDA moves");
  check(reordering[Backend::ASM] == 0 && reordering[Backend::WGSL] == 0,
        "no assembly or WGSL move reorders a sum");
}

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
  // 15 terms, one fewer than Default needs to split a CPU sum.
  auto x = random(rng, {64, 15});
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
    const auto reordered = beam_search(selected.plan, backend, 2, measure, never, sum_order(selected.schedule, backend));
    check(offered && reordered.complete && reassociates(reordered.plan.stages[0]) && reordered.selected_ms == 1,
          name + ": a Default search may select a reordered sum");
  }
  offered = false;
  const auto assembly = generate(sum(x, {1}), options(Backend::ASM, ScheduleMode::Default));
  beam_search(assembly.plan, Backend::ASM, 2, measure, never, sum_order(assembly.schedule, Backend::ASM));
  check(!offered, "an assembly search measures no reordered sum");
}

GeneratedKernel two_matmuls() {
  HostRandom rng(11);
  auto first = random_matmul(rng, {32, 64}, {64, 48});
  return generate(matmul(first, random(rng, {48, 8})), options(Backend::C, ScheduleMode::Baseline));
}

std::string text(const KernelPlan &plan) {
  std::string result;
  for (const auto &stage : plan.stages)
    result += (result.empty() ? "" : " | ") + schedule_text(stage.schedule);
  return result;
}

struct Script {
  const KernelPlan *requested;
  std::function<std::optional<double>(const KernelPlan &)> cost;
  size_t stop_at = 0;
  size_t batches = 0;
  std::map<std::string, size_t> last_batch;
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
    for (const auto &time : batch.times)
      consistent = consistent && time && *batch.times[batch.kept[0]] <= *time;
  }
  check(consistent, "each batch starts with the requested plan and keeps its fastest");
  check(!seen.empty() && widths(seen.back().plans[seen.back().kept[0]]) == widths(found.plan) &&
            *seen.back().times[seen.back().kept[0]] == found.selected_ms,
        "the last batch's kept plan is the search's selection");

  Cost coupled = [](int x, int y) {
    return x == 4 ? 9.0 : x == 8 ? (y == 8 ? 5.0 : 10.0) : 12.0;
  };
  bench = script(coupled);
  found = beam_search(requested, Backend::C, 1, bench.measure(), never);
  check(widths(found.plan) == std::pair(4, 0) && found.selected_ms == 9, "a beam of 1 is greedy");
  bench = script(coupled);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(widths(found.plan) == std::pair(8, 8) && found.selected_ms == 5, "a beam of 2 keeps the runner-up");

  // Arbitrary costs make a stage's best schedule change with the other
  // stage's, so a stage would be moved back to a schedule it had left.
  auto revisits = [](const schedule_search_detail::Paths &paths) {
    for (const auto &path : paths)
      for (size_t i = 0; i < path.size(); ++i)
        if (std::find(path.begin(), path.begin() + i, path[i]) != path.begin() + i)
          return true;
    return false;
  };
  for (std::uint32_t seed = 0; seed < 200; ++seed)
    for (int beam : {1, 2}) {
      Script tangled{&requested, [seed](const KernelPlan &plan) {
                       std::uint32_t hash = 2166136261u ^ seed;
                       for (char c : text(plan))
                         hash = (hash ^ static_cast<unsigned char>(c)) * 16777619u;
                       return std::optional(1.0 + hash % 1000);
                     }};
      found = beam_search(requested, Backend::C, beam, tangled.measure(), never);
      check(!revisits(found.paths), "a stage never returns to a schedule it left, seed " +
                                        std::to_string(seed) + ", beam " + std::to_string(beam));
    }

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

  Cost marginal = [](int x, int) { return x == 8 ? 9.9 : 10.0; };
  bench = script(marginal);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(text(found.plan) == "scalar | scalar" && found.selected_ms == 10 && found.requested_ms == 10,
        "a plan under 2% faster does not replace the requested one");
  Cost enough = [](int x, int) { return x == 8 ? 9.8 : 10.0; };
  bench = script(enough);
  found = beam_search(requested, Backend::C, 2, bench.measure(), never);
  check(widths(found.plan) == std::pair(8, 0), "a plan 2% faster does");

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
  HostRandom rng(3);
  auto left = random(rng, {8}), right = random(rng, {8});
  const auto plain = generate(left + right, options(Backend::C, ScheduleMode::Baseline));
  auto idle = Script{&plain.plan, [](const KernelPlan &) { return std::optional(1.0); }};
  found = beam_search(plain.plan, Backend::C, 2, idle.measure(), never);
  check(found.complete && idle.batches == 0 && found.rounds == 0, "a plan without moves is complete unmeasured");
}

void steps() {
  auto never = [] { return false; };
  HostRandom rng(17);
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

  auto bench = by_text(requested, {{warp, 6}, {two, 4}}, 10);
  auto found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == two && found.selected_ms == 4 && found.requested_ms == 10 && found.complete &&
            found.rounds == 3,
        "a plan two steps away is found, and a third round without a gain ends the search");
  bench = by_text(requested, {{warp, 6}, {two, 4}, {three, 2}}, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == three && found.selected_ms == 2 && found.complete, "a plan three steps away is found");

  bench = by_text(requested, {{warp, 6}, {two, 5.9}, {three, 1}}, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == two && found.selected_ms == 5.9 && found.complete && found.rounds == 2 &&
            !bench.measured.count(three),
        "the search stops after a round that gained less than 2%");
  bench = by_text(requested, {{warp, 6}, {two, 5.88}, {three, 1}}, 10);
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(text(found.plan) == three && bench.measured.count(three), "and goes on after one that gained 2%");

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

  bench = by_text(requested, {{warp, 6}, {two, 4}}, 10);
  size_t first_round = 0;
  {
    auto count = by_text(requested, {}, 10);
    beam_search(requested, Backend::CUDA, 1, count.measure(), never);
    first_round = count.batches;
  }
  bench.stop_at = first_round + 1;
  found = beam_search(requested, Backend::CUDA, 1, bench.measure(), never);
  check(!found.complete && text(found.plan) == warp && found.selected_ms == 6 && found.rounds == 1 &&
            !bench.measured.count(two),
        "a budget that runs out in the second round returns the first round's plan");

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
  check(found.complete && found.rounds > 4 && unrolls(found.plan) == deepest && deepest > 4,
        "the search goes past four rounds while each one gains");
  KernelPlan onward_plan = found.plan;
  for (const auto &s : schedule_moves(found.plan, 0, Backend::C)) {
    onward_plan.stages[0].schedule = s;
    check(*falling.cost(onward_plan) >= found.selected_ms, "and stops at a plan no move improves on");
  }
  check(found.paths.size() == 1 && found.paths[0].front() == deep.plan.stages[0].schedule &&
            found.paths[0].back() == found.plan.stages[0].schedule &&
            found.paths[0].size() == static_cast<size_t>(deepest) + 1,
        "the selection records the move each round took");
  for (size_t i = 1; i < found.paths[0].size(); ++i) {
    KernelPlan before = deep.plan;
    before.stages[0].schedule = found.paths[0][i - 1];
    const auto moves = schedule_moves(before, 0, Backend::C);
    check(std::find(moves.begin(), moves.end(), found.paths[0][i]) != moves.end(),
          "each recorded schedule is one move from the one before it");
  }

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
  search.compile_timeout = std::chrono::milliseconds(0);
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, {}, search); }, "no compile time",
                                         "schedule search: compile_timeout");
  search.compile_timeout = std::chrono::seconds(10);
  check(!ScheduleSearchOptions{}.budget && ScheduleSearchOptions{}.compile_timeout == std::chrono::seconds(10),
        "a search has no budget by default and gives each compile 10 s");
  CompileOptions graph;
  graph.graph = GraphCompileOptions{};
  rejects_exactly<std::invalid_argument>([&] { search_schedule(kernel, graph, search); }, "graph options",
                                         "schedule search: options.graph");
  const auto none = search_schedule(kernel, {}, search);
  check(!none.complete && !none.cache_hit && none.measured == 0 && none.kernel.source == kernel.source,
        "a zero budget returns the requested kernel");
  HostRandom rng(5);
  const auto empty = generate(random_matmul(rng, {0, 8}, {8, 8}),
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
  {
    Bench bench(kernel, compile, never);
    const auto lanes = bench.confirm(kernel.plan, candidate);
    const auto slower = bench.confirm(candidate, kernel.plan);
    const auto same = bench.confirm(kernel.plan, kernel.plan);
    check(lanes && lanes->faster && lanes->selected_ms < lanes->requested_ms,
          tag + ": " + schedule_text(list[0]) + " is confirmed faster than the scalar stage");
    check(slower && !slower->faster, tag + ": the scalar stage is not confirmed faster than it");
    check(same && !same->faster, tag + ": nor is the requested plan faster than itself");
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

std::string first_line(const std::string &text) { return text.substr(0, text.find('\n')); }

void batch_jobs(const GeneratedKernel &kernel, const CompileOptions &compile, const std::string &tag) {
  const size_t stage = stage_of(kernel.plan, Op::MATMUL);
  const auto list = schedule_moves(kernel.plan, stage, kernel.backend);
  check(list.size() >= 4, tag + ": the matmul has four moves");
  std::vector<KernelPlan> batch{kernel.plan};
  for (size_t i = 0; i < 4; ++i) {
    batch.push_back(kernel.plan);
    batch.back().stages[stage].schedule = list[i];
  }
  const auto broken = mutants(kernel.backend);
  const std::pair<size_t, Mutant> mutated[] = {{2, broken.front()}, {4, broken.back()}};
  auto reasons = [&](int jobs) {
    Bench bench(kernel, compile, [] { return false; }, ScheduleSearchOptions{}.compile_timeout, {}, jobs);
    const auto render = bench.render;
    bench.render = [&, render](KernelPlan plan) {
      auto rendered = render(plan);
      for (const auto &[at, mutant] : mutated)
        if (plan.stages[stage].schedule == batch[at].stages[stage].schedule)
          rendered.source = replaced(rendered.source, mutant.from, mutant.to);
      return rendered;
    };
    const auto times = bench.measure(batch);
    std::vector<std::string> found;
    for (size_t i = 0; i < batch.size(); ++i) {
      const bool rejected = i == 2 || i == 4;
      check(times.at(i).has_value() != rejected && bench.trial(batch[i]).rejected.empty() != rejected,
            tag + ", " + std::to_string(jobs) + " compile jobs: plan " + std::to_string(i) +
                (rejected ? " is rejected with its reason" : " is measured"));
      found.push_back(bench.trial(batch[i]).rejected);
    }
    check(bench.measured() == 3 && bench.rejected() == 2,
          tag + ", " + std::to_string(jobs) + " compile jobs: three plans measured and two rejected");
    return found;
  };
  const auto one = reasons(1), four = reasons(4);
  for (size_t i = 0; i < batch.size(); ++i)
    check(first_line(one[i]) == first_line(four[i]),
          tag + ": plan " + std::to_string(i) + "'s verdict is the same with one compile job and four");
}

void walk_rejections() {
  HostRandom rng(20261119);
  std::vector<float> ids(40);
  for (size_t i = 0; i < ids.size(); ++i)
    ids[i] = static_cast<float>((i * 37) % 4096);
  const auto kernel = generate(scatter_add(zeros({4096, 2}), tensor({40}, ids), random(rng, {40, 2}), 0),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  const StageSchedule walk{ScheduleKind::CudaWalk};
  const auto list = schedule_moves(kernel.plan, 0, Backend::CUDA);
  check(kernel.plan.stages[0].schedule == StageSchedule{} && std::find(list.begin(), list.end(), walk) != list.end(),
        "CUDA walk: a move of the scalar scatter");
  KernelPlan candidate = kernel.plan;
  candidate.stages[0].schedule = walk;
  auto never = [] { return false; };
  {
    Bench bench(kernel, {}, never);
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && times[1] && bench.measured() == 2 && bench.rejected() == 0,
          "CUDA walk: a correct walk is measured");
  }
  for (const Mutant &mutant : {Mutant{"a walk that writes nothing", "  output[", "  if (0) output["},
                               Mutant{"a walk with another result", "__fadd_rn(", "__fmul_rn("}}) {
    Bench bench(kernel, {}, never);
    const auto render = bench.render;
    bench.render = [&, render](KernelPlan plan) {
      auto rendered = render(std::move(plan));
      rendered.source = replaced(rendered.source, mutant.from, mutant.to);
      return rendered;
    };
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && !times[1] && bench.measured() == 1 && bench.rejected() == 1,
          "CUDA walk: rejects " + mutant.name);
  }
}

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

template <class Run>
void reordering_bench(Backend backend, const CompileOptions &compile, const std::string &tag, Run run) {
  HostRandom rng(20261113);
  auto positive = [&](std::vector<int> shape) {
    auto host = host_random(rng, std::move(shape));
    for (float &v : host.values) v = std::fabs(v) + 0.25f;
    return tensor(host.shape, host.values);
  };
  auto a = positive({64, 64}), b = positive({64, 64});
  const auto kernel = generate(sum(matmul(a, b), {1}), options(backend, ScheduleMode::Default));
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
    bool within;
  };
  std::vector<Edit> edits;
  if (backend == Backend::LLVM) {
    edits.push_back({"another result", [](std::string s) { return replaced(std::move(s), "fmul float", "fadd float"); },
                     false});
  } else {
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
  auto x = positive({4, 64});
  const auto rows = generate(x + max(x, {1}, true), options(backend, ScheduleMode::Default));
  check(rows.plan.stages.size() == 1 && rows.plan.stages[0].schedule.kind == ScheduleKind::CudaTreeRow &&
            rows.plan.stages[0].schedule.row_threads == 64 && reordered_terms(rows.plan, 0) == 0,
        tag + ": a row group of maxima reorders nothing");
  KernelPlan narrow = rows.plan;
  narrow.stages[0].schedule.row_threads = 32;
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
  token.sampled = true;
  run(kernel, output);
  token.sampled = false;
}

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

const std::string record_format = "intellect-schedule-moves-2\n";
std::string step(const StageSchedule &schedule) {
  return schedule_name(schedule.kind) + " " + std::to_string(schedule.row_threads) +
         (schedule.transforms.empty() ? "" : " " + transforms_text(schedule.transforms));
}
std::string line(const StageSchedule &schedule) { return step(schedule) + "\n"; }
std::string line(const List &path) {
  std::string text;
  for (const auto &schedule : path)
    text += (text.empty() ? "" : " > ") + step(schedule);
  return text + "\n";
}

// The moves from plan's stage to target, shortest first, as a record lists them.
List walk(const KernelPlan &plan, size_t stage, const StageSchedule &target, Backend backend,
          SumOrder sums = SumOrder::Strict) {
  std::vector<List> paths{{plan.stages[stage].schedule}};
  std::set<std::string> seen{step(plan.stages[stage].schedule)};
  for (size_t at = 0; at < paths.size() && at < 20000; ++at) {
    if (paths[at].back() == target)
      return paths[at];
    KernelPlan from = plan;
    from.stages[stage].schedule = paths[at].back();
    for (const auto &move : schedule_moves(from, stage, backend, sums))
      if (seen.insert(step(move)).second) {
        paths.push_back(paths[at]);
        paths.back().push_back(move);
      }
  }
  throw std::runtime_error("no moves reach " + schedule_text(target));
}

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

void same_search_with_jobs(const GeneratedKernel &kernel, const CompileOptions &compile, const fs::path &cache,
                           const std::string &tag) {
  schedule_search_detail::test_time = lanes_clock;
  std::vector<std::pair<ScheduleSearch, std::string>> runs;
  for (int jobs : {1, 4}) {
    fs::remove_all(cache);
    ScheduleSearchOptions search;
    search.cache_directory = cache / "schedules";
    search.compile_jobs = jobs;
    CompileOptions cold = compile;
    cold.native.compile_cache_directory = cache / "modules";
    auto found = search_schedule(kernel, cold, search);
    const auto stored = records(search.cache_directory);
    check(found.complete && found.measured >= 5 && stored.size() == 1,
          tag + ": a search with " + std::to_string(jobs) + " compile jobs measures and stores one record");
    std::ifstream in(stored.at(0), std::ios::binary);
    runs.emplace_back(std::move(found), stored.at(0).filename().string() + "\n" +
                                            std::string(std::istreambuf_iterator<char>(in), {}));
  }
  const auto &[one, one_record] = runs[0];
  const auto &[four, four_record] = runs[1];
  check(one.kernel.source == four.kernel.source && one.measured == four.measured &&
            one.rejected == four.rejected && one.rounds == four.rounds,
        tag + ": one compile job and four measure the same plans and select the same one");
  check(one_record == four_record, tag + ": and store the same record under the same key");
}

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

  const auto record = records(cache).at(0);
  const auto key = record.filename().string();
  const std::string own = line(StageSchedule{});
  const auto requested = cached(kernel, compile, search, key, record_format + own);
  check(requested && requested->source == kernel.source,
        tag + ": a record that keeps the requested schedules returns the requested kernel");
  for (const auto &schedule : deep) {
    const auto moves = schedule_moves(kernel.plan, stage, kernel.backend);
    check(std::find(moves.begin(), moves.end(), schedule) == moves.end(),
          tag + ": " + schedule_text(schedule) + " is more than one move away");
    const auto several = cached(kernel, compile, search, key,
                                record_format + line(walk(kernel.plan, stage, schedule, kernel.backend)));
    check(several && several->plan.stages[stage].schedule == schedule &&
              several->plan.stages[stage].reason == "schedule search" &&
              several->source == with_schedule(kernel, stage, schedule).source,
          tag + ": a record of " + schedule_text(schedule) + " is applied");
    check(same_bits(run(*several), reference), tag + ": and keeps every bit");
  }
  validate_plan(with_schedule(kernel, stage, foreign).plan, kernel.backend);
  const std::pair<const char *, std::string> unusable[] = {
      {"a record with a schedule the stage cannot take", record_format + "scalar 0 > scalar 0 group(1,8)\n"},
      {"a record with a transformation no move makes", record_format + line(List{{}, foreign})},
      {"a record that starts at a schedule the stage did not request", record_format + line(foreign)},
      {"a record that returns to a schedule it left",
       record_format + line(List{{}, walk(kernel.plan, stage, deep.back(), kernel.backend)[1], {},
                                 walk(kernel.plan, stage, deep.back(), kernel.backend)[1]})},
      {"a record that leaves a move out",
       record_format + line(List{{}, deep.back()})},
      {"a record of the format before moves", line(found.kernel.plan.stages[stage].schedule)},
      {"a record of the format before paths",
       "intellect-schedule-moves-1\n" + line(found.kernel.plan.stages[stage].schedule)},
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

template <class Run>
void move_bits(Backend backend, const std::string &tag, Run run, size_t expected_moves, size_t expected_second,
               const std::set<std::string> &second_round = {}) {
  size_t compared = 0, second = 0;
  std::set<std::string> seen;
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
    for (const auto &g : graphs()) {
      const auto kernel = generate(g.root, options(backend, mode));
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
  check(compared == expected_moves && second == expected_second,
        tag + ": " + std::to_string(compared) + " moves and " + std::to_string(second) +
            " second steps were compared, expected " + std::to_string(expected_moves) + " and " +
            std::to_string(expected_second));
}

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
  auto rows = positive({extent, 1, 32}), columns = positive({1, extent, 32});
  const auto kernel = generate(sum(root(rows) * root(columns), {2}), options(backend, ScheduleMode::Baseline));
  const size_t total = stage_of(kernel.plan, Op::REDUCE);
  check(kernel.plan.stages.size() == 3 && kernel.plan.stages[total].schedule == StageSchedule{},
        tag + ": a scalar stage sums the products of the two stored factors");
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const auto reference = run(kernel);
  const auto found = search_schedule(kernel, compile, search);
  const StagePlan &selected = found.kernel.plan.stages[total];
  const std::string name = schedule_text(selected.schedule);
  const auto first = schedule_moves(kernel.plan, total, backend);
  check(std::none_of(first.begin(), first.end(), [](const StageSchedule &s) {
          return std::count_if(s.transforms.begin(), s.transforms.end(), [](const Transform &t) {
                   return t.kind != TransformKind::Split && t.kind != TransformKind::Pad;
                 }) > 1;
        }),
        tag + ": every move of the requested plan is one step");
  check(found.complete && !found.cache_hit && found.rounds >= 2 && found.measured > 1 + first.size(),
        tag + ": the search measured plans of a second round");
  check(!(selected.schedule == StageSchedule{}) && found.selected_ms > 0 &&
            found.selected_ms <= found.requested_ms * 0.98,
        tag + ": selected " + name + ", measured faster than the scalar stage");
  check(same_bits(run(found.kernel), reference), tag + ": " + name + " keeps every bit");
  const auto hit = search_schedule(kernel, compile, search);
  check(hit.cache_hit && hit.measured == 0 && hit.kernel.source == found.kernel.source &&
            hit.kernel.plan.stages[total].schedule == selected.schedule,
        tag + ": the record of " + name + " is applied");

  auto unrolls = [](const StageSchedule &s) {
    return std::count_if(s.transforms.begin(), s.transforms.end(),
                         [](const Transform &t) { return t.kind == TransformKind::Unroll; });
  };
  const auto one = std::find_if(first.begin(), first.end(), [&](const StageSchedule &s) { return unrolls(s) == 1; });
  check(one != first.end(), tag + ": a move unrolls the output once");
  KernelPlan once = kernel.plan;
  once.stages[total].schedule = *one;
  const auto second = schedule_moves(once, total, backend);
  const auto two = std::find_if(second.begin(), second.end(), [&](const StageSchedule &s) { return unrolls(s) == 2; });
  check(two != second.end() && std::find(first.begin(), first.end(), *two) == first.end(),
        tag + ": a second move unrolls it again, to a schedule no single move makes");
  KernelPlan twice = kernel.plan;
  twice.stages[total].schedule = *two;
  Bench bench(kernel, compile, [] { return false; });
  const auto times = bench.measure({kernel.plan, once, twice});
  check(times.size() == 3 && times[0] && times[1] && times[2] && bench.measured() == 3 && bench.rejected() == 0,
        tag + ": the plan two steps away is compiled, checked and timed");
  const auto deep = with_schedule(kernel, total, *two);
  check(same_bits(run(deep), reference), tag + ": " + schedule_text(*two) + " keeps every bit");
  std::string key;
  for (const auto &record : records(cache)) key = record.filename().string();
  std::string record = record_format;
  for (size_t i = 0; i < kernel.plan.stages.size(); ++i)
    record += i == total ? line(List{{}, *one, *two}) : line(kernel.plan.stages[i].schedule);
  const auto taken = cached(kernel, compile, search, key, record);
  check(taken && taken->plan.stages[total].schedule == *two && taken->source == deep.source,
        tag + ": the record of " + schedule_text(*two) + " is applied");
}

template <class Run>
void frozen_sum(Backend backend, const CompileOptions &compile, const fs::path &cache,
                const std::string &tag, Run run) {
  HostRandom rng(20261118);
  auto positive = [&](std::vector<int> shape) {
    auto host = host_random(rng, std::move(shape));
    for (float &v : host.values) v = std::fabs(v) + 0.25f;
    return tensor(host.shape, host.values);
  };
  auto a = positive({16, 16}), b = positive({16, 64});
  const auto strict = generate(sum(matmul(a, b), {1}), options(backend, ScheduleMode::Baseline));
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

template <class Run>
void record_depth(const CompileOptions &compile, const fs::path &cache, Run run) {
  HostRandom rng(20261116);
  const auto kernel = generate(sum(random(rng, {4, 4, 4, 4, 4, 6}), {5}), options(Backend::C, ScheduleMode::Baseline));
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const auto found = search_schedule(kernel, compile, search);
  check(found.complete && records(cache).size() == 1, "C: the sum is searched and its record stored");
  const auto key = records(cache).at(0).filename().string();
  using T = TransformKind;
  List path{{}, recipe({{T::Unroll, 0, 2}})};
  const auto reference = run(kernel);
  for (int depth = 2; depth <= 5; ++depth) {
    const auto before = with_schedule(kernel, 0, path.back());
    path.push_back(path.back() + recipe({{T::Split, 0, 2}, {T::Unroll, 0, 2}}));
    const auto moves = schedule_moves(before.plan, 0, Backend::C);
    check(std::find(moves.begin(), moves.end(), path.back()) != moves.end(),
          "C: " + schedule_text(path.back()) + " is one move from the plan before it");
    const auto taken = cached(kernel, compile, search, key, record_format + line(path));
    check(taken && taken->plan.stages[0].schedule == path.back() && same_bits(run(*taken), reference),
          "C: a record " + std::to_string(depth) + " moves from the requested plan is applied");
  }
  List skipped = path;
  skipped.erase(skipped.end() - 2);
  check(!cached(kernel, compile, search, key, record_format + line(skipped)),
        "C: the same record without its second to last move is refused");
}

template <class Run>
void sum_order_searches(Backend backend, const CompileOptions &compile, const fs::path &cache,
                        const std::string &tag, Run run) {
  HostRandom rng(20261114);
  // 15 terms, one fewer than Default needs to split a CPU sum.
  auto host = host_random(rng, {64, 15});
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

  const auto found = search_schedule(selected, compile, search);
  check(found.complete && !found.cache_hit && found.rejected == 0 &&
            found.measured >= 1 + schedule_moves(selected.plan, 0, backend, SumOrder::Reordered).size(),
        tag + ": a Default search of the same source runs, with the split sums among its moves");
  const auto result = run(found.kernel);
  for (size_t i = 0; i < reference.size(); ++i)
    check(std::fabs(double(result[i]) - reference[i]) <= 2 * 15 * 0x1p-24 * reference[i],
          tag + ": the Default selection stays within its reordering bound at " + std::to_string(i));
  check(records(cache).size() == 2, tag + ": each sum order has its own record");
  std::string reordered_key;
  for (const auto &record : records(cache))
    if (record.filename().string() != strict_key)
      reordered_key = record.filename().string();

  const std::string split = record_format + "scalar 0 > scalar 0 group(1,8)\n";
  module_cache::store_bytes(cache, reordered_key, split);
  const auto hit = search_schedule(selected, compile, search);
  check(hit.cache_hit && reorders(hit.kernel), tag + ": a Default search takes its cached split sum");
  const auto kept = search_schedule(baseline, compile, search);
  check(kept.cache_hit && !reorders(kept.kernel) && kept.kernel.source == strict.kernel.source,
        tag + ": a Baseline search of the same source keeps its own record");
  module_cache::store_bytes(cache, strict_key, split);
  const auto again = search_schedule(baseline, compile, search);
  check(!again.cache_hit && again.complete && !reorders(again.kernel) && same_bits(run(again.kernel), reference),
        tag + ": a Baseline search does not take a split sum from its cache");
}

std::uint64_t captured = 0;
std::uint64_t count_capture(const GeneratedKernel &) { return ++captured; }

void hanging_compiles(const JitOptions &cc) {
#ifndef _WIN32
  const fs::path dir = cc.work_root / "hanging-compiler";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path compiler = dir / "cc", first = dir / "first work directory";
  std::ofstream(compiler) << "#!/bin/sh\nfor a; do case \"$a\" in *.c) work=$(dirname \"$a\");; esac; done\n"
                          << "if [ -e '" << first.string() << "' ]; then [ \"$(cat '" << first.string()
                          << "')\" = \"$work\" ] || exec sleep 60; else printf %s \"$work\" > \"$work.$$\" && mv \"$work.$$\" '"
                          << first.string() << "'; fi\nexec '" << cc.compiler.string() << "' \"$@\"\n";
  fs::permissions(compiler, fs::perms::owner_all);
  CompileOptions compile;
  compile.native = cc;
  compile.native.compiler = compiler;
  compile.native.compile_cache_directory.clear();
  HostRandom rng(20261115);
  const auto kernel = generate(random_matmul(rng, {16, 16}, {16, 16}),
                               options(Backend::C, ScheduleMode::Baseline));
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  search.compile_timeout = std::chrono::milliseconds(300);
  const auto start = std::chrono::steady_clock::now();
  const auto found = search_schedule(kernel, compile, search);
  const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  check(found.complete && found.measured == 1 && found.rejected >= 2 && found.kernel.source == kernel.source,
        "a trial whose compile hangs is rejected and the search goes on to the next one");
  check(seconds < 5 + 0.5 * double(found.rejected),
        "each hanging compile ends at the search's compile_timeout: " + std::to_string(found.rejected) +
            " in " + std::to_string(seconds) + " s");
  fs::remove_all(dir);
#endif
}

#ifndef _WIN32
fs::path compiler_with_kernel_prelude(const JitOptions &cc, const fs::path &dir, const std::string &prelude) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  const fs::path compiler = dir / "cc";
  std::ofstream(compiler) << "#!/bin/sh\ncase \"$*\" in *kernel.c*) ;; *) exec '" << cc.compiler.string()
                          << "' \"$@\";; esac\n" << prelude << "'" << cc.compiler.string() << "' \"$@\"\n";
  fs::permissions(compiler, fs::perms::owner_all);
  return compiler;
}

void overlapping_compiles(const JitOptions &cc) {
  const fs::path dir = cc.work_root / "overlapping-compiler", running = dir / "running",
                 overlapped = dir / "overlapped";
  const std::string mark_overlap_within_a_second =
      "mkdir '" + running.string() + "/'$$\ni=0\nwhile [ $i -lt 20 ]; do\n  [ $(ls '" + running.string() +
      "' | wc -l) -ge 2 ] && { : > '" + overlapped.string() + "'; break; }\n  sleep 0.05; i=$((i+1))\ndone\n" +
      "trap \"rmdir '" + running.string() + "/'$$\" EXIT\n";
  const auto compiler = compiler_with_kernel_prelude(cc, dir, mark_overlap_within_a_second);
  fs::create_directories(running);
  CompileOptions compile;
  compile.native = cc;
  compile.native.compiler = compiler;
  compile.native.compile_cache_directory.clear();
  HostRandom rng(20261122);
  const auto kernel = generate(random_matmul(rng, {32, 32}, {32, 32}),
                               options(Backend::C, ScheduleMode::Baseline));
  std::vector<KernelPlan> batch{kernel.plan};
  for (const auto &move : schedule_moves(kernel.plan, 0, Backend::C)) {
    if (batch.size() == 5)
      break;
    batch.push_back(kernel.plan);
    batch.back().stages[0].schedule = move;
  }
  check(batch.size() == 5, "the matmul has four moves");
  for (int jobs : {1, 4}) {
    fs::remove(overlapped);
    Bench bench(kernel, compile, [] { return false; }, std::chrono::seconds(30), {}, jobs);
    const auto times = bench.measure(batch);
    check(bench.measured() == batch.size() && bench.rejected() == 0,
          std::to_string(jobs) + " compile jobs measure the batch");
    check(fs::exists(overlapped) == (jobs > 1),
          jobs > 1 ? "four compile jobs compile a batch's plans at once"
                   : "one compile job compiles a batch's plans one at a time");
  }
  fs::remove_all(dir);
}

void trial_memory(const JitOptions &cc) {
  const fs::path dir = cc.work_root / "large-compiler";
  CompileOptions compile;
  compile.native = cc;
  compile.native.compiler =
      compiler_with_kernel_prelude(cc, dir, "{ head -c 300000000 /dev/zero; sleep 1; } | tail -n 1 > /dev/null\n");
  compile.native.compile_cache_directory.clear();
  compile.native.compile_memory_limit = std::uint64_t{800} << 20;
  HostRandom rng(20261122);
  const auto kernel = generate(random_matmul(rng, {32, 32}, {32, 32}),
                               options(Backend::C, ScheduleMode::Baseline));
  KernelPlan candidate = kernel.plan;
  candidate.stages[0].schedule = schedule_moves(kernel.plan, 0, Backend::C).at(0);
  Bench bench(kernel, compile, [] { return false; });
  const auto times = bench.measure({kernel.plan, candidate});
  check(times.size() == 2 && times[0] && !times[1] && bench.rejected() == 1 &&
            bench.trial(candidate).rejected.find("compile_memory_limit") != std::string::npos,
        "a trial that holds 300 MB of a 800 MB limit is stopped at its quarter: " + bench.trial(candidate).rejected);
  Bench alone(kernel, compile, [] { return false; });
  check(alone.check(candidate) == Bench::Verdict::Accepted, "and the same plan checked alone compiles");
  fs::remove_all(dir);
}
#endif

void native(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(20261112);
  auto a = random(rng, {256, 256}), b = random(rng, {256, 256});
  set_cpu_threads(1);
  schedule_search_detail::test_time = lanes_clock;
  for (const auto &[backend, jit, name] :
       {std::tuple{Backend::C, cc, "C"}, std::tuple{Backend::LLVM, clang, "LLVM"}}) {
    if (jit.compiler.empty())
      continue;
    CompileOptions compile;
    compile.native = jit;
    auto run = [&](const GeneratedKernel &kernel) {
      return run_poisoned(JitKernel::compile(kernel, jit), name);
    };
    move_bits(backend, name, run, 112, 262);
    const auto kernel = generate(matmul(a, b), options(backend, ScheduleMode::Baseline));
    bench_rejections(kernel, compile, name);
    batch_jobs(kernel, compile, name);
    same_search_with_jobs(kernel, compile, jit.work_root / "jobs-cache", name);
    budget_before_timing(kernel, compile);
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
  schedule_search_detail::test_time = nullptr;
  set_cpu_threads(0);
  hanging_compiles(cc);
#ifndef _WIN32
  overlapping_compiles(cc);
  trial_memory(cc);
#endif

  CompileOptions compile;
  compile.native = cc;
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  source_capture::on_compile = count_capture;
  const auto kernel = generate(random_matmul(rng, {64, 64}, {64, 64}),
                               options(Backend::C, ScheduleMode::Baseline));
  const auto found = search_schedule(kernel, compile, search);
  const bool restored = source_capture::on_compile == count_capture;
  source_capture::on_compile = nullptr;
  check(found.measured >= 3 && captured == 0 && restored, "trial kernels are not captured");

  search.cache_directory = cc.work_root / "schedule-cache";
  fs::remove_all(search.cache_directory);
  set_cpu_threads(1);
  check(!search_schedule(kernel, compile, search).cache_hit, "first search on one thread");
  set_cpu_threads(2);
  check(search_schedule(kernel, compile, search).cache_hit == (cpu_threads() == 1),
        "two threads are another device");
  check(search_schedule(kernel, compile, search).cache_hit, "which is cached too");
  auto wider = search;
  wider.beam = search.beam + 1;
  check(!search_schedule(kernel, compile, wider).cache_hit, "a wider beam is another search");
  auto patient = search;
  patient.compile_timeout = search.compile_timeout * 2;
  check(!search_schedule(kernel, compile, patient).cache_hit, "a longer trial compile_timeout is another search");
  auto slow_compiles = compile;
  slow_compiles.native.compile_timeout = compile.native.compile_timeout / 2;
  check(!search_schedule(kernel, slow_compiles, search).cache_hit,
        "a shorter native compile_timeout is another search");
  const auto other = generate(random_matmul(rng, {64, 64}, {64, 32}),
                              options(Backend::C, ScheduleMode::Baseline));
  check(!search_schedule(other, compile, search).cache_hit, "another shape is another workload");
  set_cpu_threads(0);
}

void cuda_compile_timeout() {
  HostRandom rng(20261126);
  const auto kernel = generate(random_matmul(rng, {64, 64}, {64, 64}),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  const size_t stage = stage_of(kernel.plan, Op::MATMUL);
  KernelPlan candidate = kernel.plan;
  candidate.stages[stage].schedule = schedule_moves(kernel.plan, stage, Backend::CUDA).at(0);
  Bench bench(kernel, {}, [] { return false; }, std::chrono::milliseconds(200));
  std::cout << "CUDA compile_timeout: "
            << (cuda_detail::nvrtc_stops_compiles()
                    ? "NVRTC can stop a compile; checking that a slow trial is rejected for it"
                    : "NVRTC cannot stop a compile; checking that the search sets no timeout")
            << '\n';
  if (!cuda_detail::nvrtc_stops_compiles()) {
    const auto times = bench.measure({kernel.plan, candidate});
    check(times.size() == 2 && times[0] && times[1] && bench.rejected() == 0,
          "CUDA: without NVRTC's flow callback the search sets no compile timeout");
    return;
  }
  const auto render = bench.render;
  bench.render = [&, render](KernelPlan plan) {
    auto rendered = render(std::move(plan));
    rendered.source += kernel_nvrtc_compiles_for_minutes();
    return rendered;
  };
  const auto times = bench.measure({kernel.plan, candidate});
  const auto &rejected = bench.trial(candidate).rejected;
  check(times.size() == 2 && times[0] && !times[1] && bench.measured() == 1 && bench.rejected() == 1 &&
            rejected.find("compile_timeout") != std::string::npos,
        "CUDA: a trial NVRTC stops at the search's compile_timeout is rejected for it: " + rejected);
}

template <class Run>
void cuda_sum_search(const fs::path &cache, Run run) {
  HostRandom rng(20261115);
  auto host = host_random(rng, {64, 2048});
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
  const size_t strict_moves = schedule_moves(baseline.plan, 0, Backend::CUDA).size();
  check(strict.complete && strict.measured >= 1 + strict_moves && strict.rejected == 0 &&
            !reorders(strict.kernel) && same_bits(run(strict.kernel), reference),
        "CUDA: a Baseline sum's search selects no tree and keeps every bit");
  const auto selected = generate(sum(x, {1}), options(Backend::CUDA, ScheduleMode::Default));
  check(reorders(selected), "CUDA: Default folds this sum as a tree");
  const auto found = search_schedule(selected, {}, search);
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
  for (size_t i = 0; i < reference.size(); ++i)
    check(std::fabs(double(first[i]) - reference[i]) <= 2 * 2048 * 0x1p-24 * reference[i],
          "CUDA: the Default selection stays within its reordering bound at " + std::to_string(i));
}

template <class Run>
void cuda_op_search(const fs::path &cache, Run run) {
  HostRandom rng(20261118);
  auto a = random(rng, {64, 64}), b = random(rng, {64, 64});
  fs::remove_all(cache);
  ScheduleSearchOptions search;
  search.cache_directory = cache;
  search.budget = std::chrono::seconds(120);
  const auto requested = generate(matmul(cuda_ops::twice(a), b), options(Backend::CUDA, ScheduleMode::Baseline));
  const auto reference = run(generate(matmul(a * tensor(2.0f), b), options(Backend::CUDA, ScheduleMode::Baseline)));
  check(same_bits(run(requested), reference), "CUDA: the requested plan matches the graph of ordinary ops");
  const auto found = search_schedule(requested, {}, search);
  const size_t op = stage_of(found.kernel.plan, Op::CUDA_OP);
  check(found.complete && found.measured >= 1 && found.rejected == 0 &&
            found.kernel.plan.stages[op].schedule == StageSchedule{ScheduleKind::CudaOp} &&
            same_bits(run(found.kernel), reference),
        "CUDA: a search beside a hand-written stage keeps it and every bit");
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
  move_bits(Backend::CUDA, "CUDA", run, 249, 322, {"matmul bias relu", "max last axis", "convolution"});
  HostRandom rng(20261112);
  const auto kernel = generate(random_matmul(rng, {1024, 1024}, {1024, 1024}),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  bench_rejections(kernel, {}, "CUDA");
  std::vector<std::uint16_t> bits;
  const auto wide = random(rng, {1024, 1024});
  for (float value : std::as_const(*wide).values())
    bits.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16));
  const auto narrow = generate(matmul(tensor({1024, 1024}, StorageType::BF16, std::move(bits)),
                                      random(rng, {1024, 1024})),
                               options(Backend::CUDA, ScheduleMode::Baseline));
  bench_rejections(narrow, {}, "CUDA with a bf16 input");
  walk_rejections();
  using T = TransformKind;
  const StageSchedule blocks = recipe({{T::Split, 0, 1024}, {T::Local, 0, 16}, {T::Local, 2, 16}});
  end_to_end(kernel, {}, work_root / "schedule-cache",
             [](const StageSchedule &s) { return tiled_schedule(s); },
             {blocks + recipe({{T::Share, 4, 16}, {T::Unroll, 2, 4}}), blocks + recipe({{T::Share, 4, 32}})},
             recipe({{T::Unroll, 0, 64}}), "CUDA", run);
  two_steps(Backend::CUDA, 1024, {}, work_root / "two-step-cache", "CUDA", run);
  reordering_bench(Backend::CUDA, {}, "CUDA", run);
  cuda_sum_search(work_root / "sum-order-cache", run);
  cuda_op_search(work_root / "cuda-op-cache", run);
  cuda_compile_timeout();
  return 0;
}
}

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
