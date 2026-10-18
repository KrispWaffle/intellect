#include "tests_schedule.hpp"
#include "render/cstyle.hpp"
#include <algorithm>
#include <functional>
#include <iostream>
#include <stdexcept>

static size_t checks = 0;
static void check(bool ok, const std::string &what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}
template<class F> static void rejects(F f, const std::string &what) {
  try { f(); }
  catch (const std::exception &e) { check(*e.what() != '\0', what + " diagnostic"); return; }
  throw std::runtime_error("accepted " + what);
}
static size_t scratch_count(const KernelPlan &plan) {
  return static_cast<size_t>(std::count_if(plan.buffer_specs.begin(), plan.buffer_specs.end(),
      [](const auto &b) { return b.role == BufferRole::Scratch; }));
}
static KernelPlan sample_plan() {
  auto a = std::make_shared<Tensor>(std::vector<int>{17, 31}, std::vector<float>(17 * 31, 1.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{31, 33}, std::vector<float>(31 * 33, 2.0f));
  auto bias = std::make_shared<Tensor>(std::vector<int>{33}, std::vector<float>(33, 3.0f));
  ComputationGraph graph;
  return plan_stages(graph.lower(sum(matmul(a, b) + bias, {1})), genType::CUDA, ScheduleMode::Default);
}
static void structure() {
  for (const auto &c : schedule_cases()) {
    Tensors inputs;
    for (const auto &h : c.numeric.inputs)
      inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
    for (bool optimize : {false, true}) {
      ComputationGraph graph;
      auto root = graph.lower(c.numeric.build(inputs));
      if (optimize) graph.optimize(root);
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA}) {
        auto baseline = plan_stages(root, backend, ScheduleMode::Baseline);
        auto selected = plan_stages(root, backend, ScheduleMode::Default);
        validate_plan(baseline, backend);
        validate_plan(selected, backend);
        const auto &name = c.numeric.name;
        check(baseline.root == root && selected.root == root, name + " root identity");
        check(!pretty_print_plan(selected).empty(), name + " printable plan");
        for (const auto &stage : baseline.stages)
          check(stage.schedule.kind == ScheduleKind::Scalar && (!stage.compute || stage.compute == stage.value),
                name + " Baseline scalar materialization");
        for (const auto &stage : selected.stages) {
          check(stage.schedule.kind == ScheduleKind::Scalar, name + " small automatic scalar fallback");
          check(!stage.reason.empty(), name + " fallback reason");
        }
        check(c.fewer_stages ? selected.stages.size() < baseline.stages.size()
                             : selected.stages.size() == baseline.stages.size(), name + " stage fusion count");
        check(c.fewer_stages ? scratch_count(selected) < scratch_count(baseline)
                             : scratch_count(selected) == scratch_count(baseline), name + " scratch fusion count");
        if (name == "schedule_shared_matmul" || name == "schedule_shape_change") {
          size_t materialized = 0;
          for (const auto &stage : selected.stages)
            if (stage.compute && stage.compute->op == Op::MATMUL) {
              ++materialized;
              check(stage.value == stage.compute &&
                    selected.buffer_specs[stage.destination_buffer].role == BufferRole::Scratch,
                    name + " matmul stays materialized");
            }
          check(materialized == 1, name + " one matmul producer");
        }
        Linearizer legacy, planned, fused;
        legacy.linearize(root);
        planned.linearize(baseline);
        fused.linearize(selected);
        check(legacy.pretty_print() == planned.pretty_print(), name + " legacy Baseline lowering");
        validate_stages(fused, "test");
        size_t nonempty = 0;
        for (const auto &stage : selected.stages) nonempty += checked_numel(stage.value->shape) != 0;
        check(fused.stage_specs.size() == nonempty, name + " scalar stage metadata");
      }
    }
  }
  check(schedule_name(ScheduleKind::Scalar) != schedule_name(ScheduleKind::CudaMatmul), "schedule names differ");
  auto a = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 0.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 0.0f));
  ComputationGraph graph;
  auto root = graph.lower(matmul(a, b));
  auto selected = plan_stages(root, genType::CUDA, ScheduleMode::Default);
  check(selected.stages.size() == 1 && selected.stages[0].schedule.kind == ScheduleKind::CudaMatmul,
        "measured large matmul selects tiled CUDA");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM})
    check(plan_stages(root, backend, ScheduleMode::Default).stages[0].schedule.kind == ScheduleKind::Scalar,
          "CPU policy stays scalar");
  check(plan_stages(root, genType::CUDA, ScheduleMode::Baseline).stages[0].schedule.kind == ScheduleKind::Scalar,
        "Baseline ignores tiled auto policy");
  rejects([&] { plan_stages(root, genType::CUDA, static_cast<ScheduleMode>(99)); }, "unknown schedule mode");
}
static void invalid_plans() {
  using Mutation = std::function<void(KernelPlan &)>;
  std::vector<std::pair<std::string, Mutation>> mutations = {
    {"wrong compute identity", [](auto &p) { p.stages[0].compute = std::make_shared<IOp>(*p.stages[0].compute); }},
    {"unrelated compute", [](auto &p) { p.stages[0].compute = p.root; }},
    {"wrong value identity", [](auto &p) { p.stages[0].value = std::make_shared<IOp>(*p.stages[0].value); }},
    {"missing read", [](auto &p) { p.stages[0].read_buffers.pop_back(); }},
    {"extra read", [](auto &p) { p.stages[0].read_buffers.push_back(p.stages[0].destination_buffer); }},
    {"unsorted reads", [](auto &p) { std::reverse(p.stages[0].read_buffers.begin(), p.stages[0].read_buffers.end()); }},
    {"duplicate reads", [](auto &p) { p.stages[0].read_buffers.insert(p.stages[0].read_buffers.begin(), p.stages[0].read_buffers[0]); }},
    {"producer order", [](auto &p) { std::reverse(p.stages.begin(), p.stages.end()); }},
    {"input destination", [](auto &p) { p.stages[0].destination_buffer = 0; }},
    {"missing destination", [](auto &p) { p.stages[0].destination_buffer = p.buffer_specs.size(); }},
    {"wrong capacity", [](auto &p) { ++p.buffer_specs[p.stages[0].destination_buffer].shape.back(); }},
    {"wrong buffer source", [](auto &p) { p.buffer_specs[p.stages[0].destination_buffer].source = p.root; }},
    {"unknown schedule", [](auto &p) { p.stages[0].schedule.kind = static_cast<ScheduleKind>(99); }},
    {"scalar tile metadata", [](auto &p) { p.stages[0].schedule.tile_m = 16; }},
    {"invalid tile", [](auto &p) { p.stages[0].schedule = {ScheduleKind::CudaMatmul, 8, 16, 16}; }},
    {"tile reduction", [](auto &p) { p.stages.back().schedule = {ScheduleKind::CudaMatmul, 16, 16, 16}; }},
    {"missing stage", [](auto &p) { p.stages.erase(p.stages.begin()); }},
    {"extra stage", [](auto &p) { p.stages.push_back(p.stages.back()); }},
    {"missing buffer", [](auto &p) { p.buffer_specs.pop_back(); }},
    {"wrong graph arity", [](auto &p) { p.stages[0].compute->src.pop_back(); }},
    {"wrong graph shape", [](auto &p) { p.stages[0].compute->shape = {17, 34}; }},
    {"null root", [](auto &p) { p.root.reset(); }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto plan = sample_plan();
    check(plan.stages.size() == 2 && plan.stages[0].read_buffers.size() == 3, "negative fixture " + name);
    mutate(plan);
    rejects([&] { validate_plan(plan, genType::CUDA); }, name);
    rejects([&] { generate_cuda(plan, "bad"); }, "CUDA emitter " + name);
  }
  auto cycle = sample_plan();
  auto saved = cycle.root->src;
  cycle.root->src[0] = cycle.root;
  rejects([&] { validate_plan(cycle, genType::CUDA); }, "graph cycle");
  cycle.root->src = std::move(saved);
  auto plan = sample_plan();
  plan.stages[0].schedule = {ScheduleKind::CudaMatmul, 16, 16, 16};
  validate_plan(plan, genType::CUDA);
  rejects([&] { validate_plan(plan, genType::C); }, "CUDA tile on CPU");
}
int main() {
  try {
    structure();
    invalid_plans();
    std::cout << "Schedules: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Schedule failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
