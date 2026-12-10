#include "compiler/moves.hpp"
#include "compiler/linearize.hpp"
#include "compiler/recipe.hpp"
#include "compiler/schedule_internal.hpp"
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <unordered_set>

namespace {
using namespace schedule_detail;

constexpr int unroll_amounts[] = {8, 4, 16, 2, 32};
constexpr int group_amounts[] = {8, 4, 16, 2, 32};
constexpr int local_amounts[] = {32, 64, 16};
constexpr int share_amounts[] = {16, 32, 64};

bool loop_stage(const StagePlan &stage) {
  const IOp *compute = stage.compute.get();
  if (!compute || (compute->op != Op::MATMUL && compute->op != Op::REDUCE))
    return false;
  const int steps = compute->op == Op::MATMUL
                        ? compute->src[0]->shape.back()
                        : reduction_size(compute->src[0]->shape, compute->reduction.axes);
  return steps > 0 && checked_numel(stage.value->shape) > 0;
}

template <class Make, class Add> void attempt(Make make, Add add) {
  try {
    add(make());
  } catch (const std::invalid_argument &) {
  }
}

struct Digit {
  long long stride;
  bool dimension;
};

std::optional<StageSchedule> at_digit(const StagePlan &stage, const LoopNest &nest,
                                      TransformKind kind, Digit digit, int amount) {
  const AxisKind made = kind == TransformKind::Unroll ? AxisKind::Unroll : AxisKind::Local;
  const long long stride = digit.stride;
  for (size_t a = 0; a < nest.axes.size(); a++) {
    const Axis &loop = nest.axes[a];
    const long long end = static_cast<long long>(loop.stride) * loop.extent;
    if (loop.kind != AxisKind::Loop || stride < loop.stride || stride % loop.stride ||
        end % (stride * amount))
      continue;
    if (!digit.dimension && a + 1 < nest.axes.size() && nest.axes[a + 1].kind == made)
      return std::nullopt;
    StageSchedule schedule = stage.schedule;
    if (stride > loop.stride)
      schedule.transforms.push_back(
          {TransformKind::Split, static_cast<int>(a), static_cast<int>(stride / loop.stride)});
    schedule.transforms.push_back({kind, static_cast<int>(a), amount});
    return schedule;
  }
  return std::nullopt;
}

std::vector<Digit> digits(const StagePlan &stage, const LoopNest &nest) {
  std::vector<Digit> result;
  auto add = [&](long long stride, bool dimension) {
    if (std::none_of(result.begin(), result.end(),
                     [&](const Digit &d) { return d.stride == stride; }))
      result.push_back({stride, dimension});
  };
  if (nest.pads.empty()) {
    long long stride = 1;
    const auto &shape = stage.value->shape;
    for (size_t d = shape.size(); d-- > 0; stride *= shape[d])
      if (shape[d] > 1)
        add(stride, true);
  }
  for (auto axis = nest.axes.rbegin(); axis != nest.axes.rend(); ++axis)
    if (axis->kind == AxisKind::Loop)
      add(axis->stride, false);
  return result;
}

void steps(const StagePlan &stage, genType backend, std::vector<StageSchedule> &menu) {
  const LoopNest nest = loop_nest(stage);
  for (size_t a = 0; a < nest.axes.size(); a++)
    if (nest.axes[a].kind == AxisKind::Reduce) {
      auto with = [&](TransformKind kind, int amount) {
        StageSchedule schedule = stage.schedule;
        schedule.transforms.push_back({kind, static_cast<int>(a), amount});
        menu.push_back(std::move(schedule));
      };
      if (nest.threads() && !nest.shared_steps())
        for (int amount : share_amounts)
          with(TransformKind::Share, amount);
      if (stage.compute->op == Op::REDUCE)
        for (int amount : group_amounts)
          with(TransformKind::Group, amount);
    }
  const auto places = digits(stage, nest);
  for (const Digit &digit : places)
    for (int amount : unroll_amounts)
      if (auto schedule = at_digit(stage, nest, TransformKind::Unroll, digit, amount))
        menu.push_back(std::move(*schedule));
  if (backend != genType::CUDA)
    return;
  for (const Digit &digit : places)
    for (int amount : local_amounts)
      if (auto schedule = at_digit(stage, nest, TransformKind::Local, digit, amount))
        menu.push_back(std::move(*schedule));
  if (stage.schedule.transforms.empty())
    for (int amount : local_amounts)
      if (nest.outputs % amount)
        menu.push_back({ScheduleKind::Scalar, 0,
                        {{TransformKind::Pad, 0, amount}, {TransformKind::Local, 0, amount}}});
}

void seeds(const KernelPlan &plan, const StagePlan &stage, genType backend,
           std::vector<StageSchedule> &menu) {
  std::unordered_set<const IOp *> stored;
  for (const auto &other : plan.stages)
    stored.insert(other.value.get());
  std::string reason;
  menu.push_back(default_recipe(stage, backend, stored, reason));
  auto add = [&](StageSchedule schedule) { menu.push_back(std::move(schedule)); };
  const bool matmul = stage.compute->op == Op::MATMUL;
  if (backend != genType::CUDA) {
    if (matmul)
      for (int lanes : {32, 16, 8, 4})
        add(unroll_flat(lanes));
    return;
  }
  if (matmul) {
    const auto &shape = stage.value->shape;
    if (shape.size() >= 2) {
      const int m = shape[shape.size() - 2], n = shape.back();
      if (m >= 1 && m < 16 && n >= 16)
        for (int wide : {64, 32})
          attempt([&] { return schedule_detail::rectangular_shared_tile(stage, m, wide); }, add);
      else if (n >= 1 && n < 16 && m >= 16)
        for (int wide : {64, 32})
          attempt([&] { return schedule_detail::rectangular_shared_tile(stage, wide, n); }, add);
    }
    for (int lanes : {4, 1, 2, 8, 3, 6, 5, 7})
      attempt([&] { return shared_tile(stage, lanes); }, add);
    return;
  }
  for (auto [outputs, chunk] : {std::pair{64, 32}, {64, 64}, {128, 32}, {32, 32}})
    attempt([&] { return reduction_tile(stage, outputs, chunk); }, add);
  for (auto [threads, blocks] : {std::pair{32, 1}, {256, 1}, {1024, 1}, {1024, 8}, {1024, 32}})
    add(tree_reduction_schedule(threads, blocks));
}

bool has_chunk(const StageSchedule &schedule) {
  return std::any_of(schedule.transforms.begin(), schedule.transforms.end(),
                     [](const Transform &t) { return t.kind == TransformKind::Share; });
}

bool lowers_chunks(const KernelPlan &plan, genType backend) {
  Linearizer lowered;
  lowered.linearize(plan, backend);
  return std::all_of(lowered.stage_specs.begin(), lowered.stage_specs.end(),
                     [](const StageDescriptor &stage) {
                       return stage.shared_floats <= max_shared_floats;
                     });
}

StageSchedule without_last(StageSchedule schedule) {
  auto &t = schedule.transforms;
  t.pop_back();
  while (!t.empty() &&
         (t.back().kind == TransformKind::Split || t.back().kind == TransformKind::Pad))
    t.pop_back();
  return schedule;
}
}

std::vector<StageSchedule> schedule_moves(const KernelPlan &plan, size_t index, genType backend,
                                          SumOrder sums,
                                          const std::function<bool(const StageSchedule &)> &wanted) {
  if (index >= plan.stages.size())
    throw std::out_of_range("schedule moves: the plan has no stage " + std::to_string(index));
  const StagePlan &stage = plan.stages[index];
  const StageSchedule &own = stage.schedule;
  const bool strict = sums == SumOrder::Strict;
  if ((strict && reassociates(stage)) || backend == genType::WGSL ||
      own.kind == ScheduleKind::ScatterInPlace)
    return {};
  std::vector<StageSchedule> menu;
  if (own.kind == ScheduleKind::CudaTreeRow) {
    for (int threads : {32, 64, 128, 256})
      menu.push_back({ScheduleKind::CudaTreeRow, threads});
  } else if (is_scatter_stage(stage)) {
    menu.push_back({});
    if (backend == genType::CUDA) {
      menu.push_back({ScheduleKind::CudaScatter});
      menu.push_back({ScheduleKind::CudaWalk});
    } else {
      menu.push_back({ScheduleKind::CpuScatter});
    }
  } else if (own.kind == ScheduleKind::Scalar && loop_stage(stage) && backend != genType::ASM) {
    if (own.transforms.empty())
      seeds(plan, stage, backend, menu);
    steps(stage, backend, menu);
    if (!own.transforms.empty()) {
      menu.push_back(without_last(own));
      menu.push_back({});
    }
  }
  std::vector<StageSchedule> moves;
  KernelPlan trial = plan;
  for (auto &schedule : menu) {
    if (schedule == own || std::find(moves.begin(), moves.end(), schedule) != moves.end() ||
        (wanted && !wanted(schedule)))
      continue;
    trial.stages[index].schedule = schedule;
    if (strict && reassociates(trial.stages[index]))
      continue;
    try {
      validate_plan(trial, backend);
      if (has_chunk(schedule) && !lowers_chunks(trial, backend))
        continue;
    } catch (const std::invalid_argument &) {
      continue;
    }
    moves.push_back(std::move(schedule));
  }
  return moves;
}
