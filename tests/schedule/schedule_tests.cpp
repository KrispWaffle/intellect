#include "support/check.hpp"
#include "support/equal_bits.hpp"
#include "support/schedule_cases.hpp"
#include <regex>
#include "runtime/jit.hpp"
#include "compiler/program_plan.hpp"
#include "compiler/recipe.hpp"
#include "compiler/schedule_internal.hpp"
#include "render/cstyle.hpp"
#include "render/asm.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/moves.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>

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
static size_t transposed_reads(const KernelPlan &plan, const StagePlan &stage) {
  if (!cuda_tile_of(stage))
    return 0;
  size_t reads = 0;
  for (const auto &operand : stage.compute->src) {
    const auto view = matmul_operand(plan.buffer_specs, operand);
    const auto dense = contiguous_strides(operand->shape);
    for (size_t d = 0; d < dense.size(); d++)
      if (operand->shape[d] != 1 && view.strides[d] != dense[d]) {
        ++reads;
        break;
      }
  }
  return reads;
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
        validate_plan(baseline, backend, SumOrder::Strict);
        validate_plan(selected, backend, sum_order(ScheduleMode::Default, backend));
        const auto &name = c.numeric.name;
        check(baseline.root == root && selected.root == root, name + " root identity");
        check(!pretty_print_plan(selected).empty(), name + " printable plan");
        for (const auto &stage : baseline.stages)
          check(stage.schedule == StageSchedule{} && (!stage.compute || stage.compute == stage.value),
                name + " Baseline scalar materialization");
        size_t in_place = 0;
        for (const auto &stage : selected.stages) {
          const size_t transposed = transposed_reads(selected, stage);
          in_place += transposed;
          check(stage.schedule == StageSchedule{} ||
                ((backend == genType::C || backend == genType::LLVM) && is_cpu_block(stage.schedule)) ||
                automatic_reduction_allowed(stage, backend, ScheduleMode::Default) || transposed,
                name + " small automatic schedule");
          check(!stage.reason.empty(), name + " fallback reason");
        }
        check(c.fewer_stages ? selected.stages.size() < baseline.stages.size() - in_place
                             : selected.stages.size() == baseline.stages.size() - in_place,
              name + " stage fusion count");
        check(c.fewer_stages ? scratch_count(selected) < scratch_count(baseline) - in_place
                             : scratch_count(selected) == scratch_count(baseline) - in_place,
              name + " scratch fusion count");
        if (name == "schedule_shape_change" || name == "schedule_shared_side") {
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
        if (backend != genType::C) {
          Linearizer on_c, planned;
          on_c.linearize(root);
          planned.linearize(baseline, backend);
          check(on_c.pretty_print() == planned.pretty_print(), name + " Baseline lowers as on C");
        }
        Linearizer fused;
        fused.linearize(selected, backend);
        validate_stages(fused, "test");
        size_t nonempty = 0;
        for (const auto &stage : selected.stages) nonempty += checked_numel(stage.value->shape) != 0;
        check(fused.stage_specs.size() == nonempty, name + " scalar stage metadata");
        check(lowered_stages(selected, fused).size() == nonempty, name + " lowering source agreement");
      }
    }
  }
  std::set<std::string> names;
  for (auto kind : schedule_kinds)
    names.insert(schedule_name(kind));
  check(names.size() == std::size(schedule_kinds), "schedule names differ, so a parser can map them back");
  auto a = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 0.0f));
  auto b = std::make_shared<Tensor>(std::vector<int>{512, 512}, std::vector<float>(512 * 512, 0.0f));
  ComputationGraph graph;
  auto root = graph.lower(matmul(a, b));
  auto selected = plan_stages(root, genType::CUDA, ScheduleMode::Default);
  check(selected.stages.size() == 1 && cuda_tile_of(selected.stages[0]) == 64 &&
            block_local(selected.stages[0].schedule),
        "measured large matmul selects tiled CUDA");
  const char *tile64 = "split(0,256)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)";
  const char *tile16 = "split(0,256)+local(0,16)+local(2,16)+share(4,16)";
  const char *tile32 = "split(0,256)+local(0,16)+unroll(0,2)+local(3,16)+unroll(3,2)+share(6,16)";
  for (auto [m, k, n, transposed, tile, schedule] :
       std::vector<std::tuple<int, int, int, bool, int, const char *>>{
           {512, 1024, 256, false, 64, tile64}, {384, 2048, 256, false, 64, tile64},
           {320, 2048, 256, false, 32, tile32}, {256, 2048, 256, false, 32, tile32},
           {512, 64, 256, true, 64, tile64}, {384, 64, 256, true, 64, tile64},
           {320, 64, 256, true, 16, tile16},
           {300, 17, 300, false, 64,
            "split(0,300)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)"},
           {256, 200, 320, false, 0, "scalar"},
           {256, 256, 256, false, 32, tile32}, {256, 255, 256, false, 0, "scalar"},
           {64, 4096, 256, false, 16, tile16},
           {4096, 64, 4096, false, 64,
            "split(0,4096)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)"},
           {1000, 64, 1000, false, 64,
            "split(0,1000)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)"},
           {16, 1024, 1024, false, 16, "split(0,1024)+local(0,16)+local(1,16)+share(3,16)"},
           {16, 1024, 1024, true, 16, "split(0,1024)+local(0,16)+local(1,16)+share(3,16)"},
           {15, 4096, 15, false, 0, "scalar"}, {31, 64, 1024, true, 0, "scalar"},
           {450, 2048, 256, false, 64,
            "split(0,256)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)"},
           {520, 500, 517, false, 64,
            "split(0,517)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)"},
           {100, 64, 100, true, 16, "split(0,100)+pad(1,16)+pad(0,16)+local(0,16)+local(2,16)+share(4,16)"},
           {256, 128, 128, false, 32, "split(0,128)+local(0,16)+unroll(0,2)+local(3,16)+unroll(3,2)+share(6,16)"},
           {128, 128, 128, false, 16, "split(0,128)+local(0,16)+local(2,16)+share(4,16)"},
           {16, 128, 1024, false, 16, "split(0,1024)+local(0,16)+local(1,16)+share(3,16)"},
           {128, 128, 112, false, 0, "scalar"}, {64, 128, 64, false, 0, "scalar"},
           {128, 112, 128, false, 0, "scalar"}, {128, 129, 128, false, 0, "scalar"},
           {65, 1024, 64, false, 0, "scalar"}, {16, 1024, 65, true, 0, "scalar"}}) {
    auto x = std::make_shared<Tensor>(std::vector<int>{m, k}, std::vector<float>(size_t(m) * k));
    auto y = std::make_shared<Tensor>(transposed ? std::vector<int>{n, k} : std::vector<int>{k, n},
                                      std::vector<float>(size_t(k) * n));
    ComputationGraph g;
    auto plan = plan_stages(g.lower(matmul(x, transposed ? transpose(y) : y)), genType::CUDA,
                            ScheduleMode::Default);
    const auto &s = plan.stages.back().schedule;
    const std::string name = std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n) +
                             (transposed ? " transposed" : "");
    check(cuda_tile_of(plan.stages.back()) == tile && schedule_text(s) == schedule,
          name + " selects the " + (tile ? std::to_string(tile) + " tile" : "scalar schedule") + ": " +
              schedule_text(s));
    check(tile ? plan.stages.back().reason.starts_with(tile == 64   ? "strict 64x64x16 register-tiled matmul"
                                                                  : tile == 32 ? "strict 32x32x16 register-tiled matmul"
                                                                               : "strict 16x16x16 matmul")
               : plan.stages.back().reason == "matmul below measured tile threshold",
          name + " tile reason");
    check(plan.stages.size() == (transposed && !tile ? 2u : 1u), name + " stage count");
    if (!transposed && m * k * n < (1 << 24) && tile == 16)
      check(plan.stages.back().reason == "strict 16x16x16 matmul under the size threshold, 16 dividing M, N and K",
            name + " names the aligned rule: " + plan.stages.back().reason);
  }
  struct Batched { std::vector<int> a, b; int tile; const char *schedule = "scalar"; };
  const char *batched64 =
      "split(0,65536)+split(1,256)+local(1,16)+unroll(1,4)+local(4,16)+unroll(4,4)+share(7,16)";
  for (const auto &[as, bs, tile, schedule] : std::vector<Batched>{
           {{4, 256, 64}, {4, 64, 256}, 64, batched64}, {{4, 256, 63}, {4, 63, 256}, 64, batched64},
           {{12, 128, 32}, {12, 32, 128}, 64,
            "split(0,16384)+split(1,128)+local(1,16)+unroll(1,4)+local(4,16)+unroll(4,4)+share(7,16)"}, {{5, 128, 32}, {5, 32, 128}, 0},
           {{2, 64, 784}, {2, 784, 256}, 32,
            "split(0,16384)+split(1,256)+local(1,16)+unroll(1,2)+local(4,16)+unroll(4,2)+share(7,16)"},
           {{4, 128, 64}, {4, 64, 128}, 0},
           {{1024, 16, 64}, {1024, 64, 16}, 64,
            "split(0,256)+split(1,16)+pad(2,64)+pad(1,64)+local(1,16)+unroll(1,4)+local(3,16)+unroll(3,4)+share(5,16)"},
           {{2048, 15, 64}, {2048, 64, 15}, 0},
           {{256, 64}, {8, 64, 256}, 64, batched64},
           {{2, 1, 128, 256}, {3, 256, 128}, 64,
            "split(0,16384)+split(1,128)+local(1,16)+unroll(1,4)+local(4,16)+unroll(4,4)+share(7,16)"},
           {{2, 1, 64, 1024}, {3, 1024, 64}, 32,
            "split(0,4096)+split(1,64)+local(1,16)+unroll(1,2)+local(4,16)+unroll(4,2)+share(7,16)"},
           {{12, 500, 64}, {12, 64, 500}, 64,
            "split(0,250000)+split(1,500)+pad(2,64)+pad(1,64)+local(1,16)+unroll(1,4)+local(4,16)+unroll(4,4)+share(7,16)"},
           {{2, 65, 784}, {2, 784, 250}, 32,
            "split(0,16250)+split(1,250)+pad(2,32)+pad(1,32)+local(1,16)+unroll(1,2)+local(4,16)+unroll(4,2)+share(7,16)"},
           {{1024, 1, 16, 64}, {1, 512, 64, 16}, 16, "split(0,256)+split(1,16)+local(1,16)+local(2,16)+share(3,16)"}}) {
    auto x = std::make_shared<Tensor>(as, std::vector<float>(checked_numel(as)));
    auto y = std::make_shared<Tensor>(bs, std::vector<float>(checked_numel(bs)));
    auto dims = [](const std::vector<int> &shape) {
      std::string text;
      for (int d : shape) text += (text.empty() ? "" : "x") + std::to_string(d);
      return text;
    };
    const std::string name = dims(as) + " by " + dims(bs);
    ComputationGraph g;
    auto product = g.lower(matmul(x, y));
    const auto plan = plan_stages(product, genType::CUDA, ScheduleMode::Default);
    const auto &stage = plan.stages.back();
    check(plan.stages.size() == 1 && cuda_tile_of(stage) == tile && schedule_text(stage.schedule) == schedule,
          name + " selects the " + (tile ? std::to_string(tile) + " tile" : "scalar schedule") + ": " +
              schedule_text(stage.schedule));
    check(tile ? stage.reason.starts_with(tile == 64   ? "strict 64x64x16 register-tiled matmul"
                                                    : tile == 32 ? "strict 32x32x16 register-tiled matmul"
                                                                 : "strict 16x16x16 matmul")
               : stage.reason == "matmul below measured tile threshold",
          name + " batched reason");
    check(plan_stages(product, genType::CUDA, ScheduleMode::Baseline).stages.back().schedule == StageSchedule{},
          name + " Baseline stays scalar");
  }
  constexpr std::int64_t n = 46337, padded_n = (n + 15) / 16 * 16, int_max = std::numeric_limits<int>::max();
  static_assert(46336 * n <= int_max && 46336 * padded_n > int_max && 46320 * padded_n <= int_max);
  for (const auto &[m, tiled] : {std::pair{46320, true}, std::pair{46336, false}}) {
    auto x = std::make_shared<Tensor>(std::vector<int>{m, 1}, std::vector<float>(size_t(m)));
    auto y = std::make_shared<Tensor>(std::vector<int>{1, int(n)}, std::vector<float>(size_t(n)));
    ComputationGraph g;
    const auto plan = plan_stages(g.lower(matmul(x, y)), genType::CUDA, ScheduleMode::Default);
    const auto &stage = plan.stages.back();
    check(tiled ? cuda_tile_of(stage) == 16 && stage.reason == "strict 16x16x16 matmul"
                : stage.schedule == StageSchedule{} &&
                      stage.reason == "matmul whose padded tiles exceed the int index range",
          std::to_string(m) + "x1x46337 " + (tiled ? "takes 16x16 tiles" : "stays scalar") + ": " +
              schedule_text(stage.schedule));
  }
  for (auto backend : {genType::C, genType::LLVM}) {
    const auto plan = plan_stages(root, backend, ScheduleMode::Default);
    check(plan.stages[0].schedule == cpu_matmul_lanes(plan.stages[0], backend, 32),
          "large CPU matmul selects 32 lanes, on C in two rows");
  }
  check(plan_stages(root, genType::ASM, ScheduleMode::Default).stages[0].schedule == StageSchedule{},
        "ASM policy stays scalar");
  check(plan_stages(root, genType::CUDA, ScheduleMode::Baseline).stages[0].schedule == StageSchedule{},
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
    {"scalar row threads", [](auto &p) { p.stages[0].schedule.row_threads = 32; }},
    {"a shared chunk of a reduction without a block", [](auto &p) {
       p.stages.back().schedule.transforms = {{TransformKind::Share, 1, 16}};
     }},
    {"missing stage", [](auto &p) { p.stages.erase(p.stages.begin()); }},
    {"extra stage", [](auto &p) { p.stages.push_back(p.stages.back()); }},
    {"missing buffer", [](auto &p) { p.buffer_specs.pop_back(); }},
    {"wrong graph arity", [](auto &p) { p.stages[0].compute->src.pop_back(); }},
    {"wrong graph shape", [](auto &p) { p.stages[0].compute->shape = {17, 34}; }},
    {"integer graph compute", [](auto &p) { p.stages[0].compute->dtype = Dtype::INT; }},
    {"negative graph dimension", [](auto &p) { p.stages[0].compute->src[0]->shape[0] = -1; }},
    {"unnormalized graph axes", [](auto &p) { p.root->reduction.axes = {-1}; }},
    {"unknown graph reduction", [](auto &p) { p.root->reduction.kind = static_cast<ReduceKind>(99); }},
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
  plan.stages[0].schedule = shared_tile(plan.stages[0], 1);
  validate_plan(plan, genType::CUDA);
  rejects([&] { validate_plan(plan, genType::C); }, "CUDA tile on CPU");
}

template<class E, class F> static void rejects_as(F f, const std::string &what) {
  try { f(); }
  catch (const E &e) { check(*e.what() != '\0', what + " diagnostic"); return; }
  throw std::runtime_error("accepted " + what);
}
static void matmul_term_helpers() {
  ComputationGraph graph;
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = std::make_shared<Tensor>(std::vector<int>{3, 4}, std::vector<float>(12, 1.0f));
  auto mm = graph.lower(matmul(a, b));
  auto broadcast = graph.lower(matmul(std::make_shared<Tensor>(std::vector<int>{2, 1, 5, 9}, std::vector<float>(90)),
                                      std::make_shared<Tensor>(std::vector<int>{1, 3, 9, 6}, std::vector<float>(162))));
  auto terms_are = [&](int side, std::vector<MatmulTerm> expected) {
    auto terms = matmul_terms(*broadcast, side, contiguous_strides(broadcast->src[side]->shape));
    check(terms.size() == expected.size() &&
              std::equal(terms.begin(), terms.end(), expected.begin(), [](const auto &x, const auto &y) {
                return x.divisor == y.divisor && x.extent == y.extent && x.stride == y.stride;
              }),
          "broadcast matmul terms of operand " + std::to_string(side));
  };
  terms_are(0, {{90, 0, 45}, {6, 5, 9}});
  terms_are(1, {{30, 3, 54}, {1, 6, 1}});
  auto lhs = matmul_terms(*mm, 0, {3, 1}), rhs = matmul_terms(*mm, 1, {4, 1});
  check(lhs.size() == 1 && lhs[0].divisor == 4 && !lhs[0].extent && lhs[0].stride == 3 &&
            rhs.size() == 1 && rhs[0].divisor == 1 && rhs[0].extent == 4 && rhs[0].stride == 1,
        "2D matmul terms");
}
static void lowering_helpers() {
  ComputationGraph graph;
  auto a = tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  auto plan = plan_stages(graph.lower(sum(a, {1})), genType::C);
  auto other = plan_stages(graph.lower((max)(a, {1})), genType::C);
  validate_plan(plan, genType::C);
  validate_plan(other, genType::C);
  Linearizer lin;
  lin.linearize(plan, genType::C);
  auto matches = [&](const KernelPlan &p, const Linearizer &l) {
    auto stages = lowered_stages(p, l);
    check(stages.size() == 1 && stages[0] == &p.stages[0], "matching lowering source");
  };
  matches(plan, lin);
  rejects_as<std::logic_error>([&] { lowered_stages(other, lin); }, "max plan with sum lowering");
  auto copy = plan;
  copy.stages[0].reason = "different diagnostic only";
  matches(copy, lin);
  a->values()[0] = 7.0f;
  matches(plan, lin);
  for (size_t i = 0; i < plan.buffer_specs.size(); ++i) {
    auto bad = plan;
    bad.buffer_specs[i].role = BufferRole::Scratch;
    rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "lowered buffer role");
    bad = plan;
    bad.buffer_specs[i].shape = {6};
    rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "lowered buffer shape");
    bad = plan;
    bad.buffer_specs[i].source = std::make_shared<IOp>(*bad.buffer_specs[i].source);
    rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "lowered buffer source identity");
    auto changed = lin;
    changed.buffer_specs[i] = bad.buffer_specs[i];
    rejects_as<std::logic_error>([&] { lowered_stages(bad, changed); }, "rebound plan and scalar buffers");
    rejects_as<std::logic_error>([&] { lowered_stages(plan, changed); }, "changed scalar buffer source");
  }
  auto bad = plan;
  bad.buffer_specs.pop_back();
  rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "missing lowered buffer");
  bad = plan;
  bad.stages[0].value.reset();
  rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "null lowered stage value");
  bad = plan;
  bad.stages[0].compute.reset();
  rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "changed lowered compute");
  bad = plan;
  bad.stages[0].schedule = cpu_lanes_schedule(4, 0).of(bad.stages[0]);
  rejects_as<std::logic_error>([&] { lowered_stages(bad, lin); }, "schedule changed after lowering");
  Linearizer blocked;
  blocked.linearize(bad, genType::C);
  matches(bad, blocked);
  auto moved = bad;
  moved.stages[0].schedule = cpu_lanes_schedule(2, 0).of(bad.stages[0]);
  rejects_as<std::logic_error>([&] { lowered_stages(moved, blocked); }, "lanes changed after lowering");
  moved = bad;
  moved.stages[0].schedule.transforms.insert(moved.stages[0].schedule.transforms.begin(),
                                             {TransformKind::Split, 0, 2});
  rejects_as<std::logic_error>([&] { lowered_stages(moved, blocked); },
                               "a transformation added after lowering");
  auto changed = lin;
  changed.buffers[0] = std::make_shared<IOp>(*changed.buffers[0]);
  rejects_as<std::logic_error>([&] { lowered_stages(plan, changed); }, "changed lowered input source");
  changed = lin;
  changed.stage_specs[0].read_buffers.clear();
  rejects_as<std::logic_error>([&] { lowered_stages(plan, changed); }, "changed lowered reads");
  auto scalar_add = *std::find_if(lin.iops.begin(), lin.iops.end(),
                                [](const auto &n) { return n->op == Op::ADD; });
  scalar_add->op = Op::MAXIMUM;
  validate_stages(lin, "changed_scalar");
  rejects_as<std::logic_error>([&] { lowered_stages(plan, lin); }, "in-place scalar instruction mutation");
  scalar_add->op = Op::ADD;
  matches(plan, lin);
  Linearizer unconstructed;
  unconstructed.buffer_specs = lin.buffer_specs;
  unconstructed.buffers = lin.buffers;
  unconstructed.stage_specs = lin.stage_specs;
  unconstructed.iops = lin.iops;
  rejects_as<std::logic_error>([&] { lowered_stages(plan, unconstructed); }, "unconstructed lowering");
  plan.root->reduction.kind = ReduceKind::Max;
  validate_plan(plan, genType::C);
  rejects_as<std::logic_error>([&] { lowered_stages(plan, lin); }, "in-place lowered reduction mutation");
  lin.linearize(plan, genType::C);
  matches(plan, lin);

  auto expr = plan_stages(graph.lower(a - a * tensor(2.0f)), genType::C);
  lin.linearize(expr, genType::C);
  matches(expr, lin);
  auto constant = expr.root->src[1]->src[1];
  constant->arg = -0.0f;
  validate_plan(expr, genType::C);
  rejects_as<std::logic_error>([&] { lowered_stages(expr, lin); }, "in-place lowered constant mutation");
  lin.linearize(expr, genType::C);
  matches(expr, lin);
  std::swap(expr.root->src[0], expr.root->src[1]);
  validate_plan(expr, genType::C);
  rejects_as<std::logic_error>([&] { lowered_stages(expr, lin); }, "in-place lowered edge mutation");
  lin.linearize(expr, genType::C);
  matches(expr, lin);

  auto empty = plan_stages(graph.lower(sum(tensor({0, 3}, {}), {1})), genType::C);
  lin.linearize(empty, genType::C);
  check(lowered_stages(empty, lin).empty() && lin.buffer_specs.size() == 2, "empty lowering retains buffers");
  empty.root->reduction.kind = ReduceKind::Max;
  validate_plan(empty, genType::C);
  rejects_as<std::logic_error>([&] { lowered_stages(empty, lin); }, "in-place empty lowering mutation");
  lin.linearize(empty, genType::C);
  check(lowered_stages(empty, lin).empty(), "empty lowering reconstructed");
}

static void legal_epilogue_rejections() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  ComputationGraph graph;
  const std::string illegal = "stage value is not a legal epilogue of its matmul";
  auto fused_index = [](const KernelPlan &plan) {
    for (size_t i = 0; i < plan.stages.size(); ++i)
      if (plan.stages[i].compute && plan.stages[i].compute->op == Op::MATMUL &&
          plan.stages[i].compute != plan.stages[i].value)
        return i;
    throw std::runtime_error("plan has no fused matmul stage");
  };
  auto rejected = [&](KernelPlan plan, const std::string &what, const std::string &message) {
    rejects_exactly<std::invalid_argument>([&] { validate_plan(plan, genType::C); }, what, message);
  };

  auto a = t({17, 31}), b = t({31, 33}), bias = t({33});
  auto biased = matmul(a, b) + bias;
  auto shorter = plan_stages(graph.lower(relu(biased)), genType::C, ScheduleMode::Baseline);
  check(shorter.stages.size() == 2 && shorter.stages[0].value->op == Op::MATMUL,
        "relu Baseline fixture stores the matmul");
  shorter.stages[0].value = shorter.root->src[0];
  shorter.stages[0].read_buffers = {0, 1, 2};
  shorter.buffer_specs[shorter.stages[0].destination_buffer].source = shorter.root->src[0];
  shorter.stages[1].read_buffers = {shorter.stages[0].destination_buffer};
  validate_plan(shorter, genType::C);
  generate_c(shorter, "shorter");
  generate_cuda(shorter, "shorter");

  auto pair = graph.lower(matmul(a, b) + matmul(t({17, 31}), t({31, 33})));
  auto chosen = plan_stages(pair, genType::C, ScheduleMode::Default);
  check(chosen.stages.size() == 2 && chosen.stages[1].value == pair &&
        chosen.stages[1].compute->op == Op::MATMUL && chosen.stages[0].value->op == Op::MATMUL,
        "m1 + m2 fuses into one matmul and stores the other");
  auto other = chosen;
  const size_t stored = other.stages[0].destination_buffer;
  other.stages[0].value = other.stages[0].compute = chosen.stages[1].compute;
  other.stages[1].compute = chosen.stages[0].value;
  other.buffer_specs[stored].source = other.stages[0].value;
  other.stages[0].read_buffers = chosen.stages[1].read_buffers;
  std::erase(other.stages[0].read_buffers, stored);
  other.stages[1].read_buffers = chosen.stages[0].read_buffers;
  other.stages[1].read_buffers.push_back(stored);
  validate_plan(other, genType::C);
  generate_c(other, "other");

  auto shared = graph.lower(relu(biased) * sum(biased, {1}, true));
  auto past = plan_stages(shared, genType::C, ScheduleMode::Default);
  check(past.stages[fused_index(past)].value == shared->src[0]->src[0],
        "a shared add ends its matmul epilogue");
  past.stages[fused_index(past)].value = shared->src[0];
  rejected(past, "endpoint past a shared node", illegal);

  auto nested = graph.lower(matmul(matmul(t({17, 15}), t({15, 31})), t({31, 33})) + bias);
  auto swapped = plan_stages(nested, genType::C, ScheduleMode::Default);
  swapped.stages[fused_index(swapped)].compute = nested->src[0]->src[0];
  rejected(swapped, "compute swapped to an unrelated matmul", illegal);

  auto widened = graph.lower(matmul(a, t({31, 1})) + t({17, 33}));
  auto broadcast = plan_stages(widened, genType::C, ScheduleMode::Default);
  check(broadcast.stages.size() == 2 && !broadcast.stages[1].compute, "broadcast add stays separate");
  broadcast.stages[1].compute = widened->src[0];
  rejected(broadcast, "epilogue that changes the matmul's shape", illegal);

  auto p = t({33}) * t({33});
  auto side = graph.lower((matmul(a, b) + p) + p * t({2, 17, 33}));
  auto inline_shared = plan_stages(side, genType::C, ScheduleMode::Default);
  check(inline_shared.stages.size() == 2 && inline_shared.stages[0].value == side->src[0]->src[0],
        "a shared side input keeps the matmul stored");
  inline_shared.stages[0].value = side->src[0];
  rejected(inline_shared, "epilogue whose inline value another stage reads", illegal);

  auto r = sum(t({17, 5}), {1}, true);
  auto meet = log(r) + matmul(a, t({31, 1}));
  auto both = graph.lower(exp(meet));
  auto overlap = plan_stages(both, genType::C, ScheduleMode::Default);
  check(overlap.stages.size() == 2 && overlap.stages[1].value == both &&
        overlap.stages[1].compute->op == Op::MATMUL && overlap.stages[0].value->op == Op::REDUCE,
        "the matmul epilogue takes the node a reduction epilogue would also take");
  auto claimed = overlap;
  claimed.stages[0].value = both->src[0];
  claimed.stages[1].compute = claimed.stages[0].compute;
  claimed.stages[0].compute = both->src[0]->src[1];
  rejected(claimed, "a reduction epilogue through a matmul's epilogue",
           "fused stage reads a value no stage stores");
}

static const TestSchedule strict_candidates[] = {
  cpu_block_schedule(4), cpu_block_schedule(8), cpu_lanes_schedule(4, 0), cpu_lanes_schedule(8, 0),
  cpu_lanes_schedule(4, 1), cpu_lanes_schedule(8, 1), cuda_reduction_tile(),
  cuda_thread_blocks()};
static std::string schedule_label(const TestSchedule &choice) {
  const StageSchedule &s = choice.fixed;
  if (choice.tile)
    return "reduction tile";
  if (choice.unrolls())
    return "lanes{" + std::to_string(choice.lanes[0]) + "," + std::to_string(choice.axes[0]) + "}";
  if (!s.transforms.empty())
    return transforms_text(s.transforms);
  return schedule_name(s.kind) + "{" + std::to_string(s.row_threads) + "}";
}
static const char *backend_label(genType backend) {
  switch (backend) {
  case genType::C: return "C";
  case genType::LLVM: return "LLVM";
  case genType::ASM: return "ASM";
  case genType::WGSL: return "WGSL";
  default: return "CUDA";
  }
}
static void render_plan(const KernelPlan &plan, genType backend) {
  if (backend == genType::C) generate_c(plan, "matrix");
  else if (backend == genType::LLVM) generate_llvm(plan, "matrix");
  else if (backend == genType::CUDA) generate_cuda(plan, "matrix");
}
struct CpuMatmulShape { int m, k, n, width; };
static constexpr CpuMatmulShape cpu_matmul_boundary_shapes[] = {
    {7, 64, 8, 8}, {8, 63, 8, 8}, {8, 64, 8, 8}, {9, 64, 8, 8}, {8, 65, 8, 8},
    {7, 8, 16, 16}, {8, 7, 16, 16}, {8, 8, 16, 16}, {9, 8, 16, 16}, {8, 9, 16, 16},
    {8, 63, 16, 16}, {8, 64, 16, 16}, {1, 1, 8, 8}, {3, 2, 24, 8}, {2, 5, 48, 16},
    {16, 16, 16, 16}, {24, 24, 24, 8}, {256, 4, 256, 32}, {1, 512, 512, 32},
    {31, 256, 512, 32}, {32, 255, 512, 32}, {32, 256, 504, 8}, {32, 256, 512, 32},
    {33, 256, 512, 32}, {32, 257, 512, 32}, {33, 257, 520, 8}, {64, 256, 512, 32},
    {8, 64, 7, 4}, {8, 64, 9, 4}, {9, 65, 9, 4}, {8, 64, 15, 4}, {9, 65, 17, 4},
    {32, 256, 511, 4}, {32, 256, 513, 4}, {63, 257, 65, 4}, {31, 47, 29, 4},
    {9, 32, 13, 4}, {300, 32, 300, 4}, {512, 512, 1, 4}, {256, 256, 2, 4},
    {9, 31, 13, 4}, {8, 8, 15, 4}, {8, 8, 17, 4}, {9, 9, 17, 4}, {9, 21, 13, 4},
    {7, 13, 11, 4}, {12, 12, 12, 4},
    {300, 17, 300, 4},
    {1, 32, 3, 0}, {3, 40, 1, 0}, {1, 64, 1, 0}, {1, 32, 4, 4}, {2, 32, 2, 4},
    {8, 255, 256, 32}, {8, 256, 256, 32}, {8, 127, 512, 32}, {8, 128, 512, 32},
};
struct CpuBatchedShape { std::vector<int> a, b; int width; };
static const CpuBatchedShape cpu_batched_matmul_shapes[] = {
    {{3, 9, 65}, {3, 65, 17}, 4},       {{2, 1, 8, 64}, {1, 3, 64, 16}, 16},
    {{8, 64}, {3, 64, 16}, 16},         {{4, 8, 64}, {64, 8}, 8},
    {{4, 1, 64}, {4, 64, 16}, 16},      {{4, 8, 64}, {4, 64, 1}, 4},
    {{4, 32, 32}, {4, 32, 32}, 32},     {{4, 32, 31}, {4, 31, 32}, 32},
    {{1, 16, 16}, {1, 16, 16}, 16},     {{16, 16}, {3, 16, 16}, 16},
    {{2, 32, 256}, {2, 256, 512}, 32},  {{12, 64, 16}, {12, 16, 64}, 32},
    {{4, 300, 17}, {4, 17, 300}, 4},    {{4, 7, 13}, {4, 13, 11}, 4},
    {{2, 1, 32}, {2, 32, 1}, 0},        {{4, 1, 32}, {4, 32, 1}, 4},
    {{4, 8, 256}, {4, 256, 128}, 32},   {{4, 8, 256}, {4, 256, 256}, 32},
};
static std::string dims_name(const std::vector<int> &shape) {
  std::string text;
  for (int d : shape) text += (text.empty() ? "" : "x") + std::to_string(d);
  return text;
}
static void cpu_matmul_policy() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  std::vector<CpuBatchedShape> shapes;
  for (const auto &s : cpu_matmul_boundary_shapes)
    shapes.push_back({{s.m, s.k}, {s.k, s.n}, s.width});
  shapes.insert(shapes.end(), std::begin(cpu_batched_matmul_shapes), std::end(cpu_batched_matmul_shapes));
  for (const auto &s : shapes) {
    auto output = matmul(t(s.a), t(s.b));
    for (bool optimize : {false, true}) {
      ComputationGraph graph;
      auto root = graph.lower(output);
      if (optimize) graph.optimize(root);
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto plan = plan_stages(root, backend, mode);
          std::string tag = "CPU matmul " + dims_name(s.a) + " by " + dims_name(s.b) + " " +
                            backend_label(backend);
          check(plan.stages.size() == 1, tag + " one stage");
          const auto &stage = plan.stages[0];
          const bool cpu = backend == genType::C || backend == genType::LLVM;
          const int width = mode == ScheduleMode::Baseline || !cpu ? 0 : s.width;
          const bool cuda_tile = backend == genType::CUDA && mode == ScheduleMode::Default &&
                                 (cuda_tile_of(stage) != 0 || block_local(stage.schedule));
          check((cuda_tile || stage.schedule == cpu_matmul_lanes(stage, backend, width)) &&
                    !stage.schedule.row_threads,
                tag + " lanes selection");
          check(!stage.reason.empty(), tag + " selection reason");
          if (cpu)
            check(mode == ScheduleMode::Baseline ||
                      stage.reason == (width ? "CPU matmul output block" : "matmul too small for 4 CPU lanes"),
                  tag + " CPU selection reason");
          validate_plan(plan, backend);
          render_plan(plan, backend);
        }
    }
  }
  auto a = t({32, 128}), b = t({128, 64});
  struct ScalarCase { const char *name; TensorPtr output; const char *reason; };
  const ScalarCase scalar[] = {
    {"vector lhs", matmul(t({128}), b), "vector matmul uses scalar promotion"},
    {"vector rhs", matmul(a, t({128})), "vector matmul uses scalar promotion"},
    {"dot", matmul(t({128}), t({128})), "vector matmul uses scalar promotion"},
    {"zero batch", matmul(t({0, 32, 128}), t({0, 128, 64})), "empty output or zero K"},
    {"batched zero K", matmul(t({2, 32, 0}), t({2, 0, 64})), "empty output or zero K"},
    {"zero M", matmul(t({0, 128}), b), "empty output or zero K"},
    {"zero N", matmul(a, t({128, 0})), "empty output or zero K"},
    {"zero K", matmul(t({32, 0}), t({0, 64})), "empty output or zero K"},
    {"min", (min)(a, {1}), "scalar elementwise or reduction stage"},
    {"max", (max)(a, {1}), "scalar elementwise or reduction stage"},
    {"elementwise", a * a, "scalar elementwise or reduction stage"},
  };
  for (const auto &c : scalar)
    for (bool optimize : {false, true})
      for (auto backend : {genType::C, genType::LLVM}) {
        GenerateOptions options{backend};
        options.optimize = optimize;
        options.schedule = ScheduleMode::Default;
        auto generated = generate(c.output, options);
        check(generated.plan.stages.size() == 1, std::string(c.name) + " scalar stage count");
        const auto &stage = generated.plan.stages[0];
        check(stage.schedule == StageSchedule{} && stage.reason == c.reason,
              std::string(c.name) + " CPU scalar exclusion");
      }
}
// Two rows of C matmul lanes: always with 32 vector registers, and with 16
// (x86-64 without AVX-512) from a right operand of 65,536 elements per matrix.
static void two_matmul_rows_policy() {
  check(!cpu_two_matmul_rows(255, 256, false) && cpu_two_matmul_rows(256, 256, false),
        "16 registers take two rows from K x N = 65,536");
  check(!cpu_two_matmul_rows(127, 512, false) && cpu_two_matmul_rows(128, 512, false),
        "16 registers count K times N");
  check(cpu_two_matmul_rows(1024, 1024, false) && cpu_two_matmul_rows(4096, 4096, false),
        "16 registers keep two rows above the largest timed K x N");
  check(cpu_two_matmul_rows(16, 64, true) && cpu_two_matmul_rows(256, 256, true),
        "32 registers take two rows at any K x N");
}
static void recipe_is_the_plan() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  const std::pair<const char *, TensorPtr> graphs[] = {
      {"tiled matmul", relu(matmul(t({512, 128}), t({128, 512})) + t({512}))},
      {"small matmul", matmul(t({9, 21}), t({21, 13}))},
      {"three-output matmul", matmul(t({1, 21}), t({21, 3}))},
      {"transposed view", matmul(t({64, 48}), transpose(t({64, 48})))},
      {"row sums", sum(t({1024, 64}), {1})},
      {"short row sums", sum(t({1024, 16}), {1})},
      {"column sums of a fused product", sum(t({16, 1024}) * t({16, 1024}), {0})},
      {"row maxima", (max)(t({8, 4096}), {1})},
      {"convolution", nn::conv2d(t({2, 8, 64, 64}), t({16, 8, 3, 3}), nullptr, 1, 1)},
      {"softmax", nn::softmax(t({64, 256}))},
      {"scatter", scatter_add(t({64, 16}), t({32}), t({32, 16}))},
      {"narrow scatter", scatter_add(t({64, 1}), t({32}), t({32, 1}))},
      {"tall narrow scatter", scatter_add(t({131072, 2}), t({64}), t({64, 2}))},
      {"gather", gather(t({64, 16}), t({32}))},
      {"elementwise", t({8, 8}) * t({8, 8}) + t({8})},
  };
  std::set<std::string> taken;
  for (const auto &[name, output] : graphs) {
    ComputationGraph graph;
    auto root = graph.lower(output);
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto plan = plan_stages(root, backend, mode);
        const auto groups = row_groups(plan);
        std::unordered_set<const IOp *> stored;
        for (const auto &stage : plan.stages) stored.insert(stage.value.get());
        for (size_t i = 0; i < plan.stages.size(); ++i) {
          const StagePlan &planned = plan.stages[i];
          StagePlan stage = planned;
          stage.schedule = {};
          std::string reason;
          const auto schedule = groups[i] ? cuda_row_group(groups[i]->columns, reason)
                                : mode == ScheduleMode::Baseline
                                    ? baseline_recipe(stage, backend, reason)
                                    : default_recipe(stage, backend, stored, reason);
          const std::string tag = std::string(name) + " " + backend_label(backend) +
                                  (mode == ScheduleMode::Baseline ? " Baseline" : " Default");
          check(schedule == planned.schedule,
                tag + ": the plan has " + schedule_text(planned.schedule) + ", the recipe gives " +
                    schedule_text(schedule));
          check(!reason.empty() && planned.reason.starts_with(reason), tag + " reason: " + planned.reason);
          if (mode == ScheduleMode::Default) taken.insert(reason);
        }
      }
  }
  for (const char *reason :
       {"strict 64x64x16 register-tiled matmul", "strict 16x16x16 matmul reads a transposed operand in place",
        "matmul below measured tile threshold", "CPU matmul output block", "matmul too small for 4 CPU lanes",
        "split CPU sum", "CPU output lanes", "reassociated tree sum", "exact tree min/max",
        "reduction below tree threshold, in 32-thread blocks", "scalar reduction of a fused producer",
        "CUDA output block", "WGSL output block", "WGSL workgroup tree reduction",
        "row group with tree sums", "CPU scatter by id position", "CUDA scatter by table row",
        "CUDA walk by id position", "scalar scatter: rows below the CUDA scatter threshold", "scalar gather or scatter stage",
        "scalar backend", "scalar elementwise or reduction stage", "WGSL renders other stages as scalar loops"})
    check(taken.count(reason) == 1, std::string("a recipe graph takes the rule: ") + reason);
}
static constexpr CpuMatmulShape cpu_matmul_bias_shapes[] = {
    {64, 256, 512, 32}, {8, 64, 8, 8}, {8, 8, 16, 16}, {9, 65, 17, 4}, {9, 21, 13, 4},
};
static void cpu_matmul_epilogue_policy() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  for (const auto &s : cpu_matmul_bias_shapes)
    for (auto bias_shape : {std::vector<int>{}, {s.n}, {s.m, 1}, {s.m, s.n}})
      for (bool left : {false, true}) {
        auto product = matmul(t({s.m, s.k}), t({s.k, s.n}));
        auto bias = t(bias_shape);
        auto output = left ? bias + product : product + bias;
        for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
          for (bool optimize : {false, true})
            for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
              GenerateOptions options{backend};
              options.optimize = optimize;
              options.schedule = mode;
              auto generated = generate(output, options);
              const auto &plan = generated.plan;
              const bool cpu = backend == genType::C || backend == genType::LLVM;
              const int width = mode == ScheduleMode::Baseline || !cpu ? 0 : s.width;
              const bool separate = mode == ScheduleMode::Baseline;
              const std::string tag = "bias " + std::to_string(s.m) + "x" + std::to_string(s.k) +
                                      "x" + std::to_string(s.n) + " " + backend_label(backend);
              check(plan.stages.size() == (separate ? 2u : 1u), tag + " a block runs the fused add");
              check(scratch_count(plan) == (separate ? 1u : 0u), tag + " materialized matmul storage");
              const auto &mm = plan.stages.front();
              check(mm.compute && mm.compute->op == Op::MATMUL &&
                    (mm.compute == mm.value) == separate, tag + " matmul fusion choice");
              const bool cuda_tile = backend == genType::CUDA && mode == ScheduleMode::Default &&
                                     s.m % 16 == 0 && s.n % 16 == 0 && s.k % 16 == 0 && s.k >= 128 &&
                                     s.m * s.n >= 16384;
              check(cuda_tile ? cuda_tile_of(mm) != 0 : mm.schedule == cpu_matmul_lanes(mm, backend, width),
                    tag + " matmul width");
              if (separate)
                check(plan.stages.back().value->op == Op::ADD && !plan.stages.back().compute &&
                      plan.stages.back().schedule == StageSchedule{}, tag + " separate add");
            }
      }
  ComputationGraph graph;
  auto root = graph.lower(matmul(t({64, 256}), t({256, 512})) + t({512}));
  auto fused = plan_stages(root, genType::ASM, ScheduleMode::Default);
  check(fused.stages.size() == 1 && fused.stages[0].compute != fused.stages[0].value &&
        fused.stages[0].schedule == StageSchedule{}, "explicit fused scalar matmul plan");
  for (auto backend : {genType::C, genType::LLVM}) {
    validate_plan(fused, backend);
    render_plan(fused, backend);
  }
  auto reduced = graph.lower(sqrt(mean(t({8, 16}), {1})));
  auto separate = plan_stages(reduced, genType::C, ScheduleMode::Baseline);
  auto joined = plan_stages(reduced, genType::C, ScheduleMode::Default);
  check(separate.stages.size() == 2 && joined.stages.size() == 1 &&
        joined.stages[0].compute == reduced->src[0], "reduction epilogue fixture");
  separate.stages[0].schedule = joined.stages[0].schedule = cpu_block_schedule(4);
  for (auto backend : {genType::C, genType::LLVM})
    for (const auto *plan : {&separate, &joined}) {
      const std::string tag = std::string("block on a ") + (plan == &joined ? "fused " : "") +
                              "reduction " + backend_label(backend);
      check(loop_nest(plan->stages[0]).lanes() == 4, tag + " has 4 lanes");
      validate_plan(*plan, backend);
      render_plan(*plan, backend);
    }
}
static void epilogue_matmul_choice() {
  size_t seen = 0;
  for (const auto &c : schedule_cases()) {
    const auto &name = c.numeric.name;
    const bool dot = name.starts_with("schedule_dot_plus_matmul_");
    if (!dot && !name.starts_with("schedule_shared_plus_matmul_")) continue;
    ++seen;
    auto inputs = host_inputs(c.numeric);
    ComputationGraph graph;
    auto root = graph.lower(c.numeric.build(inputs));
    const auto &add = dot ? root : root->src[0];
    const auto &other = dot ? (add->src[0]->shape == add->shape ? add->src[1] : add->src[0]) : root->src[1];
    const auto &fused = add->src[0] == other ? add->src[1] : add->src[0];
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA}) {
      const std::string tag = name + " " + backend_label(backend);
      auto plan = plan_stages(root, backend, ScheduleMode::Default);
      validate_plan(plan, backend);
      check(plan.stages.size() == (dot ? 2u : 3u), tag + " stage count");
      check(std::count_if(plan.stages.begin(), plan.stages.end(), [&](const StagePlan &s) {
              return s.value == add && s.compute == fused;
            }) == 1, tag + " add fuses into the matmul it ends");
    }
  }
  check(seen == 4, "both operand orders of both matmul choices");
}
static void accepted_and_rejected(const KernelPlan &good, const KernelPlan &bad, genType backend,
                                  const std::string &what) {
  validate_plan(good, backend);
  render_plan(good, backend);
  rejects([&] { validate_plan(bad, backend); }, what);
  if (backend != genType::ASM) rejects([&] { render_plan(bad, backend); }, "renderer " + what);
}
static void cpu_split_sum_policy() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  const std::string split = "split CPU sum", scalar = "scalar elementwise or reduction stage",
                    prologue = "; fused reduction prologue";
  auto x = t({3, 16}), shared = exp(t({3, 16}));
  struct Case { const char *name; TensorPtr output; std::string reason; bool math = false; };
  const Case cases[] = {
    {"sum of 16", sum(x, {1}), split},
    {"mean of 16", mean(x, {1}), split},
    {"sum of 15", sum(t({3, 15}), {1}), scalar},
    {"trailing run", sum(t({3, 4, 8}), {1, 2}), split},
    {"before unit axes", sum(t({3, 32, 1, 1}), {1}), split},
    {"prefix sum", sum(t({32, 3}), {0}), scalar},
    {"nonadjacent sum", sum(t({4, 3, 8}), {0, 2}), scalar},
    {"sum to one output", sum(t({4, 8})), split},
    {"min", (min)(x, {1}), scalar},
    {"max", (max)(x, {1}), scalar},
    {"empty output", sum(t({0, 32}), {1}), scalar},
    {"prologue", sum(x * x, {1}), split + prologue},
    {"epilogue", sqrt(mean(x, {1})), split + "; fused reduction epilogue"},
    {"exp prologue", sum(exp(x), {1}), split + prologue, true},
    {"log prologue", mean(log(x) * x, {1}), split + prologue, true},
    {"stored exp", sum(shared, {1}, true) * shared, split, true},
  };
  for (const auto &c : cases)
    for (bool optimize : {false, true})
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          if (c.math && backend == genType::ASM) continue;
          GenerateOptions options{backend};
          options.optimize = optimize;
          options.schedule = mode;
          auto plan = generate(c.output, options).plan;
          const std::string tag = std::string(c.name) + " " + backend_label(backend) + " mode " +
                                  std::to_string(static_cast<int>(mode));
          const bool cpu = (backend == genType::C || backend == genType::LLVM) &&
                           mode != ScheduleMode::Baseline;
          const StageSchedule split_sum{ScheduleKind::Scalar, 0,
                                        {{TransformKind::Group, 1, 8}}};
          const auto splits = std::count_if(plan.stages.begin(), plan.stages.end(), [&](const auto &s) {
            return s.schedule == split_sum;
          });
          const bool registers = backend == genType::C || backend == genType::LLVM;
          check(std::all_of(plan.stages.begin(), plan.stages.end(), [&](const auto &s) {
                  return (!registers || (s.schedule == split_sum) == (loop_nest(s).partials() > 1)) &&
                         (s.schedule != split_sum || reassociates(s));
                }), tag + " exactly the split sums have partial sums, which reassociate");
          check(splits == (cpu && c.reason.starts_with(split)), tag + " split selection");
          if (!cpu) continue;
          const auto reduce = std::find_if(plan.stages.begin(), plan.stages.end(), [](const auto &s) {
            return s.compute && s.compute->op == Op::REDUCE;
          });
          check(reduce != plan.stages.end() && reduce->reason == c.reason,
                tag + " reason: " + (reduce == plan.stages.end() ? "none" : reduce->reason));
        }

  auto split_of = [](const TensorPtr &out) {
    GenerateOptions options{genType::C};
    options.schedule = ScheduleMode::Default;
    for (const auto &stage : generate(out, options).plan.stages)
      if (stage.compute && stage.compute->op == Op::REDUCE) return stage.schedule.transforms;
    return std::vector<Transform>{};
  };
  check(split_of(sum(t({3, 1024}), {1})) == std::vector<Transform>{{TransformKind::Group, 1, 16}},
        "1,024 plain terms split into 16 partial sums");
  check(split_of(sum(exp(t({3, 1024})), {1})) == std::vector<Transform>{{TransformKind::Group, 1, 8}},
        "1,024 terms that call exp split into 8 partial sums");

  auto short_sum = generate(sum(t({3, 2}), {1}), {genType::C});
  auto good = short_sum.plan;
  good.stages[0].schedule = group_sum(good.stages[0]);
  check(good.stages[0].schedule.transforms == std::vector<Transform>{{TransformKind::Group, 1, 8}},
        "group_sum groups the reduce axis into 8 partial sums");
  for (auto backend : {genType::C, genType::LLVM}) {
    validate_plan(good, backend);
    render_plan(good, backend);
    rejects([&] { validate_plan(good, backend, SumOrder::Strict); }, "split sum under the strict sum order");
  }
  for (auto backend : {genType::ASM, genType::CUDA, genType::WGSL})
    rejects([&] { validate_plan(good, backend); },
            "split sum on backend " + std::to_string(static_cast<int>(backend)));
  auto threaded = good;
  threaded.stages[0].schedule.row_threads = 8;
  accepted_and_rejected(good, threaded, genType::C, "split sum with row threads");
  auto rejected = [&](const TensorPtr &output, const std::string &what) {
    auto plan = generate(output, {genType::C}).plan;
    for (auto &stage : plan.stages)
      if (stage.compute) stage.schedule.transforms = {{TransformKind::Group, 1, 8}};
    rejects([&] { validate_plan(plan, genType::C); }, what);
    rejects([&] { render_plan(plan, genType::C); }, "renderer " + what);
  };
  rejected((max)(x, {1}), "split max");
  rejected(matmul(t({2, 32}), t({32, 2})), "split matmul");
  rejected(sum(t({0, 32}), {1}), "split sum with an empty output");
  rejected(sum(t({3, 0}), {1}), "split sum with an empty domain");
}
static void cpu_output_lanes_policy() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  auto window_sum = [&](const TensorPtr &source, int channels) {
    auto window = reshape(slice(slice(source, 2, 1, 9), 3, 1, 9), {2, 1, 4, 8, 8});
    return sum(window * reshape(t({channels, 4, 1, 1}), {1, channels, 4, 1, 1}), {2});
  };
  auto stored = t({2, 4, 10, 10});
  auto padded = pad(t({2, 4, 8, 8}), {{0, 0}, {0, 0}, {1, 1}, {1, 1}});
  struct Case { const char *name; TensorPtr output; int width = 0, axis = 0; bool math = false; };
  const Case cases[] = {
    {"stored window sum along columns", window_sum(stored, 8), 8, 3},
    {"relu window sum along columns", window_sum(relu(stored), 8), 8, 3},
    {"padded window sum along columns", window_sum(padded, 8), 8, 3},
    {"padded window sum of 6 channels along columns", window_sum(padded, 6), 8, 3},
    {"nn::conv2d along columns", nn::conv2d(t({1, 4, 8, 8}), t({16, 4, 3, 3}), nullptr, 1, 1), 8, 3},
    {"nn::conv2d over 3 channels", nn::conv2d(t({1, 3, 8, 8}), t({16, 3, 3, 3}), nullptr, 1, 1), 8, 3},
    {"nn::conv2d along channels", nn::conv2d(t({1, 3, 6, 6}), t({8, 3, 3, 3}), nullptr, 1, 1), 8, 1},
    {"batched products along columns", sum(t({2, 4, 5, 1}) * t({2, 1, 5, 8}), {2}), 8, 2},
    {"batched products of a stored slice of an exp along columns",
     sum(t({2, 4, 5, 1}) * slice(exp(t({2, 1, 5, 64})), 3, 0, 8), {2}), 8, 2, true},
    {"batched products of two exps along columns",
     sum(exp(t({2, 4, 5, 1})) * exp(t({2, 1, 5, 8})), {2}), 8, 2, true},
    {"column products", mean(t({16, 12}) * t({16, 1}), {0}), 4, 0},
    {"products of 3 terms", sum(t({3, 8}) * t({3, 1}), {0})},
    {"products sharing nothing", sum(t({16, 8}) * t({16, 8}), {0})},
    {"row products", sum(t({8, 16}) * t({16}), {1})},
    {"constant factor", sum(t({16, 8}) * tensor(2.0f), {0})},
    {"max of products", (max)(t({16, 8}) * t({16, 1}), {0})},
  };
  for (const auto &c : cases)
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        if (c.math && backend == genType::ASM) continue;
        GenerateOptions options{backend};
        options.schedule = mode;
        const auto plan = generate(c.output, options).plan;
        const std::string tag = std::string(c.name) + " " + backend_label(backend) + " mode " +
                                std::to_string(static_cast<int>(mode));
        const bool cpu = (backend == genType::C || backend == genType::LLVM) &&
                         mode != ScheduleMode::Baseline;
        std::vector<const StagePlan *> lanes;
        for (const auto &stage : plan.stages)
          if (loop_nest(stage).lanes() > 1) {
            lanes.push_back(&stage);
            check(stage.reason.starts_with("CPU output lanes"), tag + " reason");
            check(!reassociates(stage), tag + " lanes keep the sum order");
          }
        check(lanes.size() == size_t(cpu && c.width), tag + " lane selection");
        if (!lanes.empty())
          check(lanes[0]->schedule == cpu_lanes_schedule(c.width, c.axis).of(*lanes[0]),
                tag + " lanes " + transforms_text(lanes[0]->schedule.transforms));
      }
}
static void cuda_output_block_policy() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  struct Case { const char *name; TensorPtr output; int m = 0, n = 1, axis_m = 0, axis_n = 0; };
  const Case cases[] = {
    {"3x3 convolution", nn::conv2d(t({2, 8, 128, 128}), t({16, 8, 3, 3}), nullptr, 1, 1), 8, 4, 1, 3},
    {"small 3x3 convolution", nn::conv2d(t({2, 8, 64, 64}), t({16, 8, 3, 3}), nullptr, 1, 1), 2, 4, 1, 3},
    {"1x1 convolution", nn::conv2d(t({2, 64, 32, 32}), t({64, 64, 1, 1})), 2, 4, 1, 3},
    {"batched products", sum(t({4, 128, 256, 1}) * t({4, 1, 256, 128}), {2}), 2, 2, 1, 2},
    {"convolution under 2^15 outputs", nn::conv2d(t({1, 3, 32, 32}), t({16, 3, 3, 3}), nullptr, 1, 1)},
    {"batched products with 2 lanes left", sum(t({8, 64, 64, 1}) * t({8, 1, 64, 64}), {2})},
    {"products sharing nothing", sum(t({64, 512, 8}) * t({64, 512, 8}), {0})},
    {"maximum of products", (max)(t({4, 128, 256, 1}) * t({4, 1, 256, 128}), {2})},
    {"row sums", sum(t({1024, 64}) * t({1024, 64}), {1})},
    {"sum over no terms", sum(t({4, 128, 0, 1}) * t({4, 1, 0, 128}), {2})},
    {"mean over no terms", mean(t({4, 128, 0, 1}) * t({4, 1, 0, 128}), {2})},
  };
  for (const auto &c : cases)
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions options{genType::CUDA};
      options.schedule = mode;
      const auto generated = generate(c.output, options);
      const std::string tag = std::string("CUDA ") + c.name + " mode " + std::to_string(static_cast<int>(mode));
      size_t blocks = 0;
      for (size_t k = 0, launch = 0; k < generated.plan.stages.size(); ++k) {
        const auto &stage = generated.plan.stages[k];
        const size_t numel = static_cast<size_t>(checked_numel(stage.value->shape));
        if (!stage.schedule.transforms.empty() && !groups_steps(stage.schedule)) {
          ++blocks;
          check(stage.schedule == wgsl_block_schedule(c.m, c.n, c.axis_m, c.axis_n).of(stage) &&
                    stage.reason.starts_with("CUDA output block") && !reassociates(stage),
                tag + " takes " + transforms_text(stage.schedule.transforms));
          check(generated.launches.at(launch).grid_x == (numel / (c.m * c.n) + 255) / 256 &&
                    generated.launches[launch].block_x == 256,
                tag + " launches one thread per block");
        }
        launch += numel != 0;
      }
      check(blocks == size_t(c.m != 0 && mode != ScheduleMode::Baseline), tag + " block selection");
      validate_plan(generated.plan, genType::CUDA, sum_order(mode, genType::CUDA));
    }
  GenerateOptions options{genType::CUDA};
  const auto matmul_plan = generate(matmul(t({1024, 1024}), t({1024, 1024})), options).plan;
  check(cuda_tile_of(matmul_plan.stages.at(0)) == 64, "a CUDA matmul keeps its tile");
}
static void stored_pads() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  auto padded = pad(t({2, 3, 4, 4}), {{0, 0}, {0, 0}, {1, 1}, {1, 1}});
  auto shared = padded * t({3, 1, 1});
  struct Case { const char *name; TensorPtr output; bool stored; };
  const Case cases[] = {
    {"sum reading a pad 4 times",
     sum(reshape(padded, {2, 1, 3, 6, 6}) * t({1, 4, 3, 1, 1}), {2}), true},
    {"sum reading a pad once", sum(padded * t({3, 1, 1}), {1}), false},
    {"pad in an elementwise stage", padded * t({3, 1, 1}), false},
    {"pad in a shared reduction operand", sum(shared, {1}) + (max)(shared, {1}), false},
  };
  for (const auto &c : cases)
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        GenerateOptions options{backend};
        options.schedule = mode;
        const auto plan = generate(c.output, options).plan;
        size_t pads = 0;
        for (const auto &stage : plan.stages)
          pads += stage.value->op == Op::PAD;
        check(pads == size_t(c.stored), std::string(c.name) + " " + backend_label(backend) +
                                            " mode " + std::to_string(static_cast<int>(mode)));
      }
}
static size_t nonempty_before(const KernelPlan &plan, size_t stage) {
  size_t n = 0;
  for (size_t i = 0; i < stage; ++i) n += checked_numel(plan.stages[i].value->shape) != 0;
  return n;
}
static void forced_launch(const KernelPlan &plan, const KernelPlan &forced, size_t stage,
                          const std::string &what) {
  auto before = generate_cuda(plan, "matrix").launches;
  auto after = generate_cuda(forced, "matrix").launches;
  check(before.size() == after.size(), what + " launch count");
  size_t j = nonempty_before(plan, stage);
  const auto &st = forced.stages[stage];
  size_t numel = static_cast<size_t>(checked_numel(st.value->shape));
  for (size_t i = 0; i < after.size(); ++i) {
    const auto &l = after[i], &old = before[i];
    check(l.entry_name == stage_name("matrix", i) && l.output_numel == old.output_numel &&
          l.destination_buffer == old.destination_buffer && l.read_buffers == old.read_buffers,
          what + " launch identity " + std::to_string(i));
    if (i != j) {
      check(l.schedule == old.schedule && l.grid_x == old.grid_x && l.block_x == old.block_x &&
            l.shared_bytes == old.shared_bytes, what + " neighbouring launch unchanged");
      continue;
    }
    if (st.schedule == cuda_thread_blocks()) {
      check(l.schedule == st.schedule && l.block_x == 32 && !l.shared_bytes && l.grid_x == numel / 32,
            what + " launch runs one block per 32 outputs");
      continue;
    }
    if (st.schedule != cuda_tile_transforms(static_cast<int>(numel))) {
      const size_t lanes = static_cast<size_t>(loop_nest(st).lanes());
      check(l.schedule == st.schedule && l.block_x == 256 && !l.shared_bytes &&
                l.grid_x == (numel / lanes + 255) / 256,
            what + " launch runs one thread per group of lanes");
      continue;
    }
    const auto geometry = expected_reduction_geometry(numel);
    check(l.schedule == st.schedule, what + " launch schedule");
    check(l.block_x == geometry.block_x && l.shared_bytes == geometry.shared_bytes &&
          l.grid_x == geometry.grid_x, what + " launch geometry");
    check(l.output_numel == numel && l.destination_buffer == st.destination_buffer &&
          l.read_buffers == st.read_buffers, what + " launch plan identity");
  }
}
static std::vector<NumericCase> matrix_cases() {
  auto cases = numeric_cases();
  for (auto &c : schedule_cases()) cases.push_back(std::move(c.numeric));
  for (auto &c : strict_schedule_cases()) cases.push_back(std::move(c.numeric));
  for (auto &c : lane_cases()) cases.push_back(std::move(c.numeric));
  return cases;
}
static void loop_nests() {
  using A = AxisKind;
  using T = TransformKind;
  using Axes = std::vector<Axis>;
  auto nest = [](int outputs, int steps, std::vector<Transform> transforms) {
    return loop_nest(outputs, steps, transforms);
  };
  check(nest(96, 13, {}).axes == Axes{{A::Loop, 1, 96}, {A::Reduce, 1, 13}} &&
            nest(96, 13, {}).lanes() == 1 && nest(96, 13, {}).partials() == 1,
        "an untransformed nest loops over its outputs, then its steps");
  check(nest(96, 0, {}).axes == Axes{{A::Loop, 1, 96}}, "a stage without steps has no reduce axis");
  check(nest(96, 13, {{T::Split, 0, 8}}).axes ==
            Axes{{A::Loop, 8, 12}, {A::Loop, 1, 8}, {A::Reduce, 1, 13}},
        "a split cuts the inner positions off a loop axis");
  const auto lanes = nest(96, 13, {{T::Split, 0, 8}, {T::Unroll, 0, 4}});
  check(lanes.axes == Axes{{A::Loop, 32, 3}, {A::Unroll, 8, 4}, {A::Loop, 1, 8}, {A::Reduce, 1, 13}} &&
            lanes.lanes() == 4,
        "an unroll turns the inner positions of a loop axis into lanes");
  const auto block = nest(96, 13, {{T::Split, 0, 8}, {T::Unroll, 0, 4}, {T::Unroll, 2, 8}});
  check(block.axes == Axes{{A::Loop, 32, 3}, {A::Unroll, 8, 4}, {A::Unroll, 1, 8}, {A::Reduce, 1, 13}} &&
            block.lanes() == 32,
        "an unroll of a whole axis leaves no loop over it");
  const auto ragged = nest(33, 13, {{T::Unroll, 0, 4}});
  check(ragged.axes == Axes{{A::Loop, 4, 8}, {A::Unroll, 1, 4}, {A::Reduce, 1, 13}} &&
            ragged.tail == 1 && ragged.lanes() == 4 && nest(32, 13, {{T::Unroll, 0, 4}}).tail == 0,
        "lanes that do not divide the whole output leave a tail");
  const auto grouped = nest(96, 13, {{T::Group, 1, 8}});
  check(grouped.axes == Axes{{A::Loop, 1, 96}, {A::Reduce, 8, 2}, {A::Group, 1, 8}} &&
            grouped.partials() == 8 && grouped.lanes() == 1,
        "a group deals the steps across partial sums, in groups that may end short");
  check(nest(96, 5, {{T::Group, 1, 8}}).axes == Axes{{A::Loop, 1, 96}, {A::Reduce, 8, 1}, {A::Group, 1, 8}},
        "fewer steps than partial sums make one short group");
  check(nest(1, std::numeric_limits<int>::max(), {{T::Group, 1, 8}}).axes[1] ==
            Axis{A::Reduce, 8, std::numeric_limits<int>::max() / 8 + 1},
        "the group count of the longest sum stays in range");
  const auto tree = nest(96, 1000, {{T::Group, 1, 32}, {T::Group, 1, 4}, {T::Group, 1, 2}});
  check(tree.axes == Axes{{A::Loop, 1, 96}, {A::Reduce, 256, 4}, {A::Group, 128, 2}, {A::Group, 32, 4},
                          {A::Group, 1, 32}} &&
            tree.partials() == 256 && tree.groups() == std::vector<int>{2, 4, 32} && tree.lanes() == 1 &&
            nest(96, 13, {}).groups().empty(),
        "groups nest, the first innermost");
  check(nest(96, 1000, {{T::Group, 1, max_group}}).partials() == max_group, "the widest group");
  const auto tile = nest(65536, 40, {{T::Split, 0, 64}, {T::Local, 0, 16}, {T::Unroll, 0, 4},
                                     {T::Local, 3, 16}, {T::Unroll, 3, 4}, {T::Share, 5, 16}});
  check(tile.axes == Axes{{A::Loop, 4096, 16}, {A::Unroll, 1024, 4}, {A::Local, 64, 16},
                          {A::Unroll, 16, 4}, {A::Local, 1, 16}, {A::Reduce, 16, 3}, {A::Shared, 1, 16}} &&
            tile.threads() == 256 && tile.lanes() == 16 && tile.shared_steps() == 16 && tile.partials() == 1 &&
            nest(96, 13, {}).threads() == 0 && nest(96, 13, {}).shared_steps() == 0,
        "local digits are a block's threads and a share cuts the steps into chunks");
  check(nest(1024, 13, {{T::Local, 0, 1024}}).axes == Axes{{A::Local, 1, 1024}, {A::Reduce, 1, 13}},
        "a whole axis may be one block");
  for (const auto &bad : std::vector<std::vector<Transform>>{
           {{T::Local, 0, 2048}},
           {{T::Local, 0, 1024}, {T::Local, 0, 2}},
           {{T::Local, 0, 48}},
           {{T::Local, 0, 1}},
           {{T::Unroll, 0, 4}, {T::Local, 1, 2}},
           {{T::Local, 1, 8}},
           {{T::Share, 1, 1}},
           {{T::Share, 1, 2 * max_shared_steps}},
           {{T::Share, 0, 16}},
           {{T::Share, 1, 16}, {T::Share, 1, 4}},
           {{T::Share, 1, 16}, {T::Share, 2, 4}},
           {{T::Share, 1, 16}, {T::Group, 1, 8}},
           {{T::Group, 1, 8}, {T::Share, 1, 16}}})
    rejects([&] { nest(65536, 1000, bad); }, "the nest takes " + transforms_text(bad));
  check(transforms_text({{T::Local, 0, 16}, {T::Share, 2, 16}}) == "local(0,16)+share(2,16)",
        "local and share print");
  using Pads = std::vector<PaddedDigit>;
  const auto flat = nest(10, 5, {{T::Pad, 0, 4}});
  check(flat.axes == Axes{{A::Loop, 1, 12}, {A::Reduce, 1, 5}} && flat.pads == Pads{{1, 12, 10}} &&
            flat.positions == 12 && flat.outputs == 10 && flat.tail == 0 &&
            nest(10, 5, {}).pads.empty() && nest(10, 5, {}).positions == 10,
        "a pad rounds a loop axis up and records the digit it padded");
  check(nest(10, 5, {{T::Pad, 0, 4}, {T::Unroll, 0, 4}}).axes ==
            Axes{{A::Loop, 4, 3}, {A::Unroll, 1, 4}, {A::Reduce, 1, 5}} &&
            nest(10, 5, {{T::Pad, 0, 4}, {T::Unroll, 0, 4}}).tail == 0,
        "lanes divide a padded axis and leave no tail");
  const auto rows_first = nest(60, 0, {{T::Split, 0, 10}, {T::Pad, 0, 4}, {T::Pad, 1, 16}});
  check(rows_first.axes == Axes{{A::Loop, 16, 8}, {A::Loop, 1, 16}} &&
            rows_first.pads == Pads{{1, 16, 10}, {16, 8, 6}} && rows_first.positions == 128 &&
            rows_first.outputs == 60 &&
            nest(60, 0, {{T::Split, 0, 10}, {T::Pad, 1, 16}, {T::Pad, 0, 4}}).axes == rows_first.axes &&
            nest(60, 0, {{T::Split, 0, 10}, {T::Pad, 1, 16}, {T::Pad, 0, 4}}).pads == rows_first.pads,
        "a pad moves every digit above its axis, padded ones too");
  const auto ragged_tile = nest(520 * 517, 40, {{T::Split, 0, 517}, {T::Pad, 1, 64}, {T::Pad, 0, 64},
                                                {T::Local, 0, 16}, {T::Unroll, 0, 4}, {T::Local, 3, 16},
                                                {T::Unroll, 3, 4}, {T::Share, 6, 16}});
  check(ragged_tile.axes == Axes{{A::Loop, 36864, 9}, {A::Unroll, 9216, 4}, {A::Local, 576, 16},
                                 {A::Loop, 64, 9}, {A::Unroll, 16, 4}, {A::Local, 1, 16},
                                 {A::Reduce, 16, 3}, {A::Shared, 1, 16}} &&
            ragged_tile.pads == Pads{{1, 576, 517}, {576, 576, 520}} && ragged_tile.positions == 331776 &&
            ragged_tile.outputs == 268840 && ragged_tile.threads() == 256 && ragged_tile.lanes() == 16,
        "a tile divides padded rows and columns");
  struct BadPad { int outputs; std::vector<Transform> transforms; };
  for (const auto &bad : std::vector<BadPad>{
           {96, {{T::Pad, 0, 16}}},
           {10, {{T::Pad, 0, 1}}},
           {10, {{T::Pad, 0, 0}}},
           {10, {{T::Pad, 1, 4}}},
           {10, {{T::Pad, 2, 4}}},
           {10, {{T::Pad, 0, 4}, {T::Pad, 0, 5}}},
           {10, {{T::Pad, 0, 4}, {T::Split, 0, 4}, {T::Pad, 0, 2}}},
           {10, {{T::Pad, 0, 4}, {T::Split, 0, 4}, {T::Pad, 1, 3}}},
           {10, {{T::Pad, 0, 4}, {T::Unroll, 0, 5}}},
           {33, {{T::Unroll, 0, 4}, {T::Pad, 0, 3}}},
           {40, {{T::Local, 0, 8}, {T::Pad, 1, 3}}},
           {40, {{T::Unroll, 0, 8}, {T::Pad, 1, 3}}},
           {std::numeric_limits<int>::max() - 7, {{T::Pad, 0, 1 << 20}}}})
    rejects([&] { nest(bad.outputs, 5, bad.transforms); }, "the nest takes " + transforms_text(bad.transforms));
  check(transforms_text({{T::Split, 0, 517}, {T::Pad, 1, 64}}) == "split(0,517)+pad(1,64)", "a pad prints");
  for (const auto &bad : std::vector<std::vector<Transform>>{
           {{T::Group, 1, 2 * max_group}},
           {{T::Group, 1, 48}},
           {{T::Group, 1, 1}},
           {{T::Group, 1, 2}, {T::Group, 1, 2}, {T::Group, 1, 2}, {T::Group, 1, 2}},
           {{T::Group, 1, 8}, {T::Group, 2, 8}},
           {{T::Group, 0, 8}}})
    rejects([&] { nest(96, 1000, bad); }, "the nest takes " + transforms_text(bad));
  check(transforms_text({}) .empty() &&
            transforms_text({{T::Split, 0, 8}, {T::Unroll, 0, 4}, {T::Group, 3, 8}}) ==
                "split(0,8)+unroll(0,4)+group(3,8)",
        "transformations print in order");

  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  ComputationGraph graph;
  auto plan = plan_stages(graph.lower(matmul(t({3, 12, 5}), t({5, 8}))), genType::C, ScheduleMode::Baseline);
  StagePlan &stage = plan.stages.at(0);
  using S = std::vector<Transform>;
  check(unroll_axis(stage, 2, 4).transforms == S{{T::Unroll, 0, 4}} &&
            unroll_axis(stage, 2, 8).transforms == S{{T::Unroll, 0, 8}} &&
            unroll_axis(stage, 1, 6).transforms == S{{T::Split, 0, 8}, {T::Unroll, 0, 6}} &&
            unroll_axis(stage, 0, 3).transforms == S{{T::Split, 0, 96}, {T::Unroll, 0, 3}},
        "unroll_axis splits off the axes inside the lanes, then unrolls");
  for (int axis = 0; axis < 3; axis++)
    for (int width : {2, 3, 4})
      if (stage.value->shape[axis] % width == 0)
        check(unroll_axis(stage, axis, width) == cpu_lanes_schedule(width, axis).of(stage),
              "unroll_axis along axis " + std::to_string(axis));
  StagePlan rows = stage;
  rows.schedule = unroll_axis(stage, 1, 4);
  check(unroll_axis(rows, 2, 2).transforms == S{{T::Split, 0, 8}, {T::Unroll, 0, 4}, {T::Unroll, 2, 2}} &&
            unroll_axis(rows, 2, 2) == wgsl_block_schedule(4, 2, 1, 2).of(stage) &&
            unroll_axis(rows, 0, 3).transforms ==
                S{{T::Split, 0, 8}, {T::Unroll, 0, 4}, {T::Split, 0, 3}, {T::Unroll, 0, 3}},
        "unroll_axis counts the axes earlier lanes added");
  check(loop_nest(rows).axes == Axes{{A::Loop, 32, 9}, {A::Unroll, 8, 4}, {A::Loop, 1, 8}, {A::Reduce, 1, 5}},
        "a stage's nest counts its outputs and its matmul's K");
  rejects([&] { unroll_axis(rows, 1, 3); }, "unroll_axis along an axis that already has lanes");
  stage.schedule = group_sum(stage);
  rejects([&] { validate_plan(plan, genType::C); }, "partial sums of a matmul");
  stage.schedule = {};
  const auto scalar_c = generate_c(plan, "k").source, scalar_llvm = generate_llvm(plan, "k");
  stage.schedule.transforms = {{T::Split, 0, 8}, {T::Split, 0, 12}};
  check(generate_c(plan, "k").source == scalar_c && generate_llvm(plan, "k") == scalar_llvm,
        "splits alone leave the scalar source");
  stage.schedule = {};

  using M = ScheduleMode;
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL}) {
    check(sum_order(M::Baseline, backend) == SumOrder::Strict, "Baseline keeps every sum's order");
    check((sum_order(M::Default, backend) == SumOrder::Reordered) == (backend != genType::ASM),
          "Default reorders sums on every backend but assembly");
  }
  auto rows_of = t({16, 2048});
  struct Reordering { const char *name; TensorPtr out; genType backend; ScheduleMode mode; bool reorders; };
  const Reordering reorderings[] = {
    {"a C split sum", sum(rows_of, {1}), genType::C, M::Default, true},
    {"an LLVM split mean", mean(rows_of, {1}), genType::LLVM, M::Default, true},
    {"a C sum in lanes", sum(t({16, 8}) * t({16, 1}), {0}), genType::C, M::Default, false},
    {"a WGSL tree sum", sum(rows_of, {1}), genType::WGSL, M::Default, true},
    {"a CUDA tree sum", sum(rows_of, {1}), genType::CUDA, M::Default, true},
    {"a CUDA sum in 32-thread blocks", sum(t({64, 16}), {1}), genType::CUDA, M::Default, false},
    {"a CUDA tree maximum", (max)(rows_of, {1}), genType::CUDA, M::Default, false},
    {"a CUDA tree row group", rows_of - mean(rows_of, {1}, true), genType::CUDA, M::Default, true},
  };
  for (const auto &r : reorderings) {
    ComputationGraph g;
    const auto planned = plan_stages(g.lower(r.out), r.backend, r.mode);
    const bool any = std::any_of(planned.stages.begin(), planned.stages.end(), reassociates);
    check(any == r.reorders, std::string(r.name) + (r.reorders ? " reorders" : " keeps the scalar order"));
    validate_plan(planned, r.backend);
    if (r.reorders)
      rejects([&] { validate_plan(planned, r.backend, SumOrder::Strict); },
              std::string(r.name) + " under the strict sum order");
    else
      validate_plan(planned, r.backend, SumOrder::Strict);
  }
}
static void strict_legality() {
  size_t accepted = 0, rejected = 0;
  for (const auto &c : matrix_cases()) {
    auto inputs = host_inputs(c);
    for (bool optimize : {false, true}) {
      ComputationGraph graph;
      auto root = graph.lower(c.build(inputs));
      if (optimize) graph.optimize(root);
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA}) {
          auto plan = plan_stages(root, backend, mode);
          std::string tag = c.name + " " + backend_label(backend) + (optimize ? " opt" : " noopt");
          for (const auto &stage : plan.stages)
            check(stage.schedule == StageSchedule{} || cuda_tile_of(stage) ||
                  (mode != ScheduleMode::Baseline && stage.compute && stage.compute->op == Op::MATMUL &&
                   is_cpu_block(stage.schedule) &&
                   strict_schedule_legal(stage, backend, stage.schedule, &plan)) ||
                  ((stage.schedule.kind == ScheduleKind::CpuScatter) == (backend != genType::CUDA) &&
                   (stage.schedule.kind == ScheduleKind::CpuScatter ||
                    stage.schedule.kind == ScheduleKind::CudaScatter) &&
                   stage.compute == stage.value && checked_numel(stage.value->shape) > 0 &&
                   (stage.compute->op == Op::SCATTER || stage.compute->op == Op::SCATTER_ADD)) ||
                  automatic_reduction_allowed(stage, backend, mode),
                  tag + " automatic policy selects no unapproved schedule");
          for (size_t i = 0; i < plan.stages.size(); ++i)
            for (const auto &s : strict_candidates) {
              auto forced = plan;
              std::string what = tag + " stage " + std::to_string(i) + " " + schedule_label(s);
              if (!s.fits(plan.stages[i])) {
                rejects([&] { unroll_axis(plan.stages[i], s.axes[0], s.lanes[0]); }, "unroll_axis " + what);
                ++rejected;
                continue;
              }
              if (s.tile && backend == genType::CUDA && plan.stages[i].compute &&
                  plan.stages[i].compute->op == Op::MATMUL)
                continue;
              forced.stages[i].schedule = s.of(plan.stages[i]);
              if (strict_schedule_legal(plan.stages[i], backend, s, &plan)) {
                validate_plan(forced, backend);
                render_plan(forced, backend);
                if (backend == genType::CUDA) forced_launch(plan, forced, i, what);
                ++accepted;
              } else {
                rejects([&] { validate_plan(forced, backend); }, what);
                if (backend != genType::ASM) rejects([&] { render_plan(forced, backend); }, "renderer " + what);
                ++rejected;
              }
            }
        }
    }
  }
  for (const auto &c : strict_schedule_cases()) {
    auto inputs = host_inputs(c.numeric);
    for (bool optimize : {false, true}) {
      ComputationGraph graph;
      auto root = graph.lower(c.numeric.build(inputs));
      if (optimize) graph.optimize(root);
      auto count = [&](genType backend, const TestSchedule &s, bool matrices = false) {
        size_t n = 0;
        for (const auto &stage : plan_stages(root, backend, ScheduleMode::Baseline).stages) {
          const auto &m = stage.compute;
          n += (!matrices || (m && m->op == Op::MATMUL && m->src[0]->shape.size() >= 2 &&
                              m->src[1]->shape.size() >= 2)) &&
               strict_schedule_legal(stage, backend, s);
        }
        return n;
      };
      const auto &name = c.numeric.name;
      check(count(genType::C, cpu_block_schedule(4), true) == c.cpu_blocks &&
            count(genType::LLVM, cpu_block_schedule(8), true) == c.cpu_blocks,
            name + " expected CPU blocks");
      check(count(genType::CUDA, cuda_reduction_tile()) == c.cuda_tiles, name + " expected tiled reductions");
      check(count(genType::ASM, cpu_block_schedule(4)) == 0, name + " ASM stays scalar");
    }
  }
  for (const auto &c : lane_cases()) {
    auto inputs = host_inputs(c.numeric);
    ComputationGraph graph;
    auto root = graph.lower(c.numeric.build(inputs));
    for (int width : {4, 8}) {
      size_t n = 0, asm_lanes = 0;
      for (const auto &stage : plan_stages(root, genType::C, ScheduleMode::Baseline).stages)
        for (int axis = 0; axis < static_cast<int>(stage.value->shape.size()); ++axis)
          if (strict_schedule_legal(stage, genType::C, cpu_lanes_schedule(width, axis))) {
            ++n;
            break;
          }
      for (const auto &stage : plan_stages(root, genType::ASM, ScheduleMode::Baseline).stages)
        asm_lanes += strict_schedule_legal(stage, genType::ASM, cpu_lanes_schedule(width, 0));
      check(n == (width == 4 ? c.lanes4 : c.lanes8) && !asm_lanes,
            c.numeric.name + " expected stages with " + std::to_string(width) + " lanes");
    }
  }
  std::cout << "Strict legality: " << accepted << " accepted, " << rejected << " rejected\n";
  check(accepted == 6510 && rejected == 119966, "legality matrix: 6510 accepted and 119966 rejected");
}

static KernelPlan strict_plan(genType backend) {
  HostRandom rng(5);
  auto t = [&](std::vector<int> shape) {
    auto h = host_random(rng, shape);
    return std::make_shared<Tensor>(h.shape, h.values);
  };
  auto a = t({12, 33}), b = t({33, 13}), c = t({9, 37});
  ComputationGraph graph;
  return plan_stages(graph.lower(sum(matmul(a, b), {1}) + mean(c, {0, 1}, true)), backend,
                     ScheduleMode::Baseline);
}
static size_t stage_of(const KernelPlan &plan, Op op) {
  for (size_t i = 0; i < plan.stages.size(); ++i)
    if ((plan.stages[i].compute ? plan.stages[i].compute->op : plan.stages[i].value->op) == op) return i;
  throw std::runtime_error("strict fixture lacks " + op_to_str(op));
}
static void strict_tampering() {
  struct Tamper { const char *name; Op stage; StageSchedule good, bad; };
  using SK = ScheduleKind;
  const StageSchedule scalar{};
  const auto cpu4 = cpu_block_schedule(4);
  using T = TransformKind;
  auto transformed = [](std::vector<Transform> transforms) {
    return StageSchedule{SK::Scalar, 0, std::move(transforms)};
  };
  const std::vector<Transform> reduction_tile_transforms{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}};
  const StageSchedule rtile = transformed(reduction_tile_transforms);
  const std::vector<Transform> tile_transforms{{T::Split, 0, 13}, {T::Pad, 1, 16}, {T::Pad, 0, 16},
                                               {T::Local, 0, 16}, {T::Local, 1, 16}, {T::Share, 2, 16}};
  const StageSchedule tile = transformed(tile_transforms);
  const auto lanes4 = transformed({{T::Unroll, 0, 4}});
  const auto matmul_lanes4 = transformed({{T::Split, 0, 13}, {T::Unroll, 0, 4}});
  const auto blocks4 = transformed({{T::Local, 0, 4}});
  std::vector<std::pair<genType, std::vector<Tamper>>> sets;
  std::vector<Tamper> cpu = {
    {"scalar reduction row threads", Op::REDUCE, scalar, {SK::Scalar, 32}},
    {"scalar elementwise row threads", Op::ADD, scalar, {SK::Scalar, 8}},
    {"block wider than the output", Op::MATMUL, cpu4, transformed({{T::Unroll, 0, 157}})},
    {"block elementwise stage", Op::ADD, scalar, cpu4},
    {"lanes row threads", Op::REDUCE, lanes4, {SK::Scalar, 32, {{T::Unroll, 0, 4}}}},
    {"lanes width 0", Op::REDUCE, lanes4, transformed({{T::Unroll, 0, 0}})},
    {"lanes width 1", Op::REDUCE, lanes4, transformed({{T::Unroll, 0, 1}})},
    {"lanes width negative", Op::REDUCE, lanes4, transformed({{T::Unroll, 0, -4}})},
    {"more lanes than outputs", Op::REDUCE, transformed({{T::Unroll, 0, 8}}), transformed({{T::Unroll, 0, 24}})},
    {"lanes not dividing an inner axis", Op::MATMUL, transformed({{T::Unroll, 0, 5}}),
     transformed({{T::Split, 0, 13}, {T::Unroll, 1, 5}})},
    {"lanes not dividing a split axis", Op::MATMUL, matmul_lanes4,
     transformed({{T::Split, 0, 13}, {T::Unroll, 0, 5}})},
    {"lanes above a tail", Op::REDUCE, transformed({{T::Unroll, 0, 5}}),
     transformed({{T::Unroll, 0, 5}, {T::Unroll, 0, 2}})},
    {"a split above a tail", Op::REDUCE, transformed({{T::Unroll, 0, 5}}),
     transformed({{T::Unroll, 0, 5}, {T::Split, 0, 2}})},
    {"lanes along the reduce axis", Op::REDUCE, lanes4, transformed({{T::Unroll, 1, 13}})},
    {"lanes along an unrolled axis", Op::REDUCE, lanes4, transformed({{T::Unroll, 0, 4}, {T::Unroll, 1, 2}})},
    {"lanes past the nest", Op::REDUCE, lanes4, transformed({{T::Unroll, 2, 4}})},
    {"lanes negative axis", Op::REDUCE, lanes4, transformed({{T::Unroll, -1, 4}})},
    {"more than 64 lanes", Op::MATMUL, matmul_lanes4, transformed({{T::Unroll, 0, 78}})},
    {"lanes elementwise stage", Op::ADD, scalar, lanes4},
    {"split of the whole axis", Op::REDUCE, transformed({{T::Split, 0, 4}}), transformed({{T::Split, 0, 12}})},
    {"split not dividing the axis", Op::REDUCE, lanes4, transformed({{T::Split, 0, 5}})},
    {"split of the reduce axis", Op::REDUCE, lanes4, transformed({{T::Split, 1, 13}})},
    {"partial sums of the output axis", Op::REDUCE, transformed({{T::Group, 1, 8}}), transformed({{T::Group, 0, 4}})},
    {"3 partial sums", Op::REDUCE, transformed({{T::Group, 1, 2}}), transformed({{T::Group, 1, 3}})},
    {"128 partial sums", Op::REDUCE, transformed({{T::Group, 1, 64}}), transformed({{T::Group, 1, 128}})},
    {"partial sums twice", Op::REDUCE, lanes4, transformed({{T::Group, 1, 8}, {T::Group, 1, 8}})},
    {"partial sums of partial sums", Op::REDUCE, lanes4, transformed({{T::Group, 1, 8}, {T::Group, 2, 8}})},
    {"partial sums with lanes", Op::REDUCE, lanes4, transformed({{T::Unroll, 0, 4}, {T::Group, 2, 8}})},
    {"partial sums of a matmul", Op::MATMUL, matmul_lanes4, transformed({{T::Group, 1, 8}})},
    {"CUDA reduction tile on CPU", Op::REDUCE, lanes4, rtile},
    {"thread blocks on CPU", Op::REDUCE, lanes4, blocks4},
    {"CUDA tile on CPU", Op::MATMUL, cpu4, tile},
  };
  sets.push_back({genType::C, cpu});
  sets.push_back({genType::LLVM, cpu});
  sets.push_back({genType::ASM, {
    {"block on ASM reduction", Op::REDUCE, scalar, cpu4},
    {"lanes on ASM reduction", Op::REDUCE, scalar, lanes4},
    {"block on ASM matmul", Op::MATMUL, scalar, cpu_block_schedule(8)},
    {"CUDA reduction tile on ASM", Op::REDUCE, scalar, rtile},
    {"thread blocks on ASM", Op::REDUCE, scalar, blocks4},
    {"ASM scalar row threads", Op::REDUCE, scalar, {SK::Scalar, 4}},
  }});
  sets.push_back({genType::CUDA, {
    {"scalar reduction row threads", Op::REDUCE, scalar, {SK::Scalar, 32}},
    {"scalar elementwise row threads", Op::ADD, scalar, {SK::Scalar, 32}},
    {"tile row threads", Op::MATMUL, tile, {SK::Scalar, 32, tile_transforms}},
    {"tile without its row pad", Op::MATMUL, tile,
     transformed({{T::Split, 0, 13}, {T::Pad, 1, 16}, {T::Local, 0, 16}, {T::Local, 1, 16}, {T::Share, 2, 16}})},
    {"matmul tile on the reduction", Op::REDUCE, rtile, tile},
    {"reduction tile without a block", Op::REDUCE, rtile, transformed({{T::Share, 1, 32}})},
    {"reduction tile without its pad", Op::REDUCE, rtile, transformed({{T::Local, 0, 64}, {T::Share, 1, 32}})},
    {"reduction tile padded to another multiple than its block", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 48}, {T::Local, 0, 64}, {T::Share, 1, 32}})},
    {"reduction tile of 2048 threads", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 2048}, {T::Local, 0, 2048}, {T::Share, 1, 32}})},
    {"reduction tile chunk of 1 step", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 1}})},
    {"reduction tile chunk of 2048 steps", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 2048}})},
    {"reduction tile chunk of the output axis", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 0, 32}})},
    {"reduction tile shared twice", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}, {T::Share, 1, 4}})},
    {"reduction tile with partials", Op::REDUCE, rtile,
     transformed({{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}, {T::Group, 1, 32}})},
    {"reduction tile with two padded axes", Op::REDUCE,
     transformed({{T::Split, 0, 4}, {T::Pad, 0, 4}, {T::Local, 0, 4}, {T::Local, 1, 4}, {T::Share, 2, 32}}),
     transformed({{T::Split, 0, 4}, {T::Pad, 1, 8}, {T::Pad, 0, 8}, {T::Local, 0, 8}, {T::Local, 1, 8},
                  {T::Share, 2, 32}})},
    {"reduction tile row threads", Op::REDUCE, rtile, {SK::Scalar, 32, reduction_tile_transforms}},
    {"reduction tile on the matmul", Op::MATMUL, tile, rtile},
    {"reduction tile on elementwise", Op::ADD, scalar, rtile},
    {"thread blocks not dividing the outputs", Op::REDUCE, blocks4, transformed({{T::Local, 0, 5}})},
    {"thread blocks of one output", Op::REDUCE, blocks4, transformed({{T::Local, 0, 1}})},
    {"thread blocks along the reduce axis", Op::REDUCE, blocks4, transformed({{T::Local, 1, 13}})},
    {"thread blocks past the nest", Op::REDUCE, blocks4, transformed({{T::Local, 2, 4}})},
    {"thread blocks with partials", Op::REDUCE, blocks4, transformed({{T::Local, 0, 4}, {T::Group, 2, 32}})},
    {"thread blocks row threads", Op::REDUCE, blocks4, {SK::Scalar, 32, {{T::Local, 0, 4}}}},
    {"thread blocks on a row kind", Op::REDUCE, blocks4, {SK::CudaTreeRow, 32, {{T::Local, 0, 4}}}},
    {"a tail on CUDA", Op::MATMUL, matmul_lanes4, cpu_block_schedule(8)},
    {"8 partials on CUDA", Op::REDUCE, transformed({{T::Group, 1, 32}}), transformed({{T::Group, 1, 8}})},
  }});
  size_t count = 0;
  for (const auto &[backend, tampers] : sets)
    for (const auto &t : tampers) {
      auto good = strict_plan(backend);
      good.stages[stage_of(good, t.stage)].schedule = t.good;
      auto bad = good;
      bad.stages[stage_of(bad, t.stage)].schedule = t.bad;
      accepted_and_rejected(good, bad, backend, std::string(backend_label(backend)) + " " + t.name);
      ++count;
    }
  auto x = std::make_shared<Tensor>(std::vector<int>{37, 10}, std::vector<float>(370, 1.0f));
  const std::pair<const char *, std::shared_ptr<Tensor>> others[] = {
    {"tiled prefix reduction", sum(x, {0})},
    {"tiled reduction with an epilogue", sum(x, {1}) * tensor(2.0f)},
    {"tiled reduction of a fused producer", sum(x * x, {1})},
  };
  for (const auto &[name, out] : others) {
    ComputationGraph graph;
    auto good = plan_stages(graph.lower(out), genType::CUDA, ScheduleMode::Default);
    check(good.stages.size() == 1, std::string(name) + " is one stage");
    auto bad = good;
    bad.stages[0].schedule = rtile;
    accepted_and_rejected(good, bad, genType::CUDA, name);
    ++count;
  }
  {
    ComputationGraph graph;
    auto plan = plan_stages(graph.lower(sum(x, {1})), genType::CUDA, ScheduleMode::Baseline);
    plan.stages[0].schedule = rtile;
    validate_plan(plan, genType::CUDA);
    render_plan(plan, genType::CUDA);
  }
  std::cout << "Strict tampering: " << count << " single-field rejections\n";
}

static void native_cpu_matmul(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(19);
  std::vector<CpuBatchedShape> shapes;
  for (const CpuMatmulShape &s : std::initializer_list<CpuMatmulShape>{
           {7, 64, 8, 8}, {8, 63, 8, 8}, {8, 64, 7, 4}, {8, 64, 8, 8},
           {8, 8, 15, 4}, {8, 8, 16, 16}, {9, 65, 17, 4}, {5, 4, 8, 8}, {16, 16, 16, 16},
           {32, 256, 512, 32}, {33, 257, 513, 4}, {9, 21, 13, 4}, {1, 512, 512, 32},
           {300, 17, 300, 4}, {1, 32, 4, 4}, {1, 32, 3, 0}})
    shapes.push_back({{s.m, s.k}, {s.k, s.n}, s.width});
  shapes.insert(shapes.end(), std::begin(cpu_batched_matmul_shapes), std::end(cpu_batched_matmul_shapes));
  size_t runs = 0;
  for (const auto &s : shapes) {
    const int k = s.a.back(), n = s.b.back(), rows = int(checked_numel(s.a)) / k;
    NumericCase c{"automatic_matmul_" + dims_name(s.a) + "_by_" + dims_name(s.b),
                  {host_random(rng, s.a), host_random(rng, s.b)},
                  [](const Tensors &t) { return matmul(t[0], t[1]); },
                  [](const Hosts &h) { return host_matmul(h[0], h[1]); }};
    Hosts specials = c.inputs;
    std::fill(specials[0].values.begin(), specials[0].values.end(), 0.0f);
    std::fill(specials[1].values.begin(), specials[1].values.end(), 1.0f);
    for (int j = 0; j < n; ++j)
      specials[1].values[n + j] = std::bit_cast<float>(0x3f7ffffeu);
    for (int i = 0; i < rows; ++i) {
      float *row = specials[0].values.data() + i * k;
      switch (i % 8) {
      case 0:
        row[0] = -1.0f;
        row[1] = std::bit_cast<float>(0x3f800001u);
        break;
      case 1:
        row[0] = 16777216.0f; row[2] = 1.0f; row[3] = -16777216.0f;
        break;
      case 2: std::fill(row, row + k, -0.0f); break;
      case 3: std::fill(row, row + k, std::bit_cast<float>(0x00000001u)); break;
      case 4: row[0] = std::numeric_limits<float>::infinity(); break;
      case 5: row[0] = -std::numeric_limits<float>::infinity(); break;
      case 6: row[k - 1] = std::numeric_limits<float>::quiet_NaN(); break;
      case 7:
        row[0] = std::numeric_limits<float>::infinity();
        row[2] = -std::numeric_limits<float>::infinity();
        break;
      }
    }
    auto expected_specials = c.ref(specials).values;
    for (auto backend : {genType::C, genType::LLVM}) {
      const int width = s.width;
      const auto &compiler = backend == genType::C ? cc : clang;
      if (compiler.compiler.empty()) continue;
      auto inputs = host_inputs(c);
      auto output = c.build(inputs);
      GenerateOptions reference{backend};
      reference.schedule = ScheduleMode::Baseline;
      auto baseline = JitKernel::compile(generate(output, reference), compiler);
      std::set<std::string> compiled_sources;
      for (bool optimize : {false, true}) {
        GenerateOptions options{backend};
        options.optimize = optimize;
        options.schedule = ScheduleMode::Default;
        auto generated = generate(output, options);
        std::string tag = c.name + " " + backend_label(backend) + (optimize ? " opt" : " noopt") +
                          " Default";
        check(generated.plan.stages.size() == 1 &&
              generated.plan.stages[0].schedule == cpu_matmul_lanes(generated.plan.stages[0], backend, width),
              tag + " automatic schedule");
        if (!compiled_sources.insert(generated.source).second) continue;
        for (size_t j = 0; j < inputs.size(); ++j)
          std::copy(c.inputs[j].values.begin(), c.inputs[j].values.end(), inputs[j]->values().begin());
        auto kernel = JitKernel::compile(std::move(generated), compiler);
        equal_bits(run_poisoned(kernel, tag), baseline.run(), tag + " compiled baseline");
        exercise_inputs(kernel, c, inputs, equal_bits, check);
        for (size_t j = 0; j < inputs.size(); ++j)
          std::copy(specials[j].values.begin(), specials[j].values.end(), inputs[j]->values().begin());
        equal_bits(run_poisoned(kernel, tag + " specials"), expected_specials, tag + " strict specials");
        equal_bits(kernel.run(), baseline.run(), tag + " compiled baseline strict specials");
        ++runs;
      }
    }
  }
  std::cout << "Native automatic matmul: " << runs << " distinct kernels plus compiled baseline oracles\n";
}
// Both plans of a matmul at the two-row boundary give Baseline's bits, whichever
// one this host's Default takes.
static void native_two_matmul_rows(const JitOptions &cc) {
  HostRandom rng(23);
  NumericCase c{"two_rows_8x256_by_256x256", {host_random(rng, {8, 256}), host_random(rng, {256, 256})},
                [](const Tensors &t) { return matmul(t[0], t[1]); },
                [](const Hosts &h) { return host_matmul(h[0], h[1]); }};
  auto inputs = host_inputs(c);
  auto output = c.build(inputs);
  const auto expected = c.ref(c.inputs).values;
  GenerateOptions options{genType::C};
  options.schedule = ScheduleMode::Default;
  auto generated = generate(output, options);
  StagePlan laned = generated.plan.stages[0];
  laned.schedule = unroll_flat(32);
  const StageSchedule plans[] = {laned.schedule, unroll_axis(laned, 0, 2)};
  check(generated.plan.stages[0].schedule == plans[0] || generated.plan.stages[0].schedule == plans[1],
        "Default takes one or two rows of 32 lanes at the boundary");
  for (const auto &schedule : plans) {
    auto forced = generated;
    forced.plan.stages[0].schedule = schedule;
    render_test_plan(forced);
    const std::string tag = c.name + " " + schedule_text(schedule);
    auto kernel = JitKernel::compile(std::move(forced), cc);
    equal_bits(run_poisoned(kernel, tag), expected, tag);
  }
}
static void native_epilogues(const JitOptions &cc, const JitOptions &clang) {
  HostTensor input{{3, 37}, std::vector<float>(3 * 37)};
  for (size_t i = 0; i < input.values.size(); ++i)
    input.values[i] = static_cast<float>(i % 13 + 1) / 16.0f;
  auto x = std::make_shared<Tensor>(input.shape, input.values);
  auto means = host_reduce(input, ReduceKind::Mean, {1}, true);
  auto denominator = sqrt(mean(x, {1}, true) + tensor(0.25f));
  auto ordered = tensor(3.0f) / (tensor(8.0f) - mean(x, {1}, true));
  auto expected_denominator = means, expected_ordered = means;
  for (size_t i = 0; i < means.values.size(); ++i) {
    expected_denominator.values[i] = std::sqrt(means.values[i] + 0.25f);
    expected_ordered.values[i] = 3.0f / (8.0f - means.values[i]);
  }
  const std::pair<TensorPtr, HostTensor> cases[] = {
    {denominator, expected_denominator}, {ordered, expected_ordered},
    {x / denominator, host_binary('/', input, expected_denominator)},
  };
  for (auto backend : {genType::C, genType::LLVM}) {
    const auto &compiler = backend == genType::C ? cc : clang;
    if (compiler.compiler.empty()) continue;
    for (const auto &[root, expected] : cases) {
      GenerateOptions options{backend}; options.schedule = ScheduleMode::Default;
      auto kernel = JitKernel::compile(generate(root, options), compiler);
      equal_bits(run_poisoned(kernel, "native reduction epilogue"), expected.values, "native reduction epilogue");
    }
  }
}
template<class F> static void fails_with(F f, const std::string &expected) {
  try { f(); } catch (const std::exception &e) {
    check(std::string(e.what()).find(expected) != std::string::npos, "expected " + expected + ": " + e.what());
    return;
  }
  throw std::runtime_error("accepted " + expected);
}
static GeneratedKernel forced_native(const NumericCase &c, const Tensors &inputs, genType backend,
                                     int width, size_t &forced) {
  GenerateOptions options{backend};
  options.kernel_name = "native_" + c.name + "_b" + std::to_string(width);
  auto generated = generate(c.build(inputs), options);
  forced = force_test_blocks(generated, width);
  return generated;
}
static bool replace_once(std::string &s, const std::string &before, const std::string &after) {
  auto at = s.find(before);
  if (at == std::string::npos) return false;
  s.replace(at, before.size(), after);
  return true;
}
static bool fuse_multiply_add(std::string &s) {
  static const std::regex step(R"((%v\d+) = fmul float (%v\d+), (%v\d+)\n(\s*)(%v\d+) = load float, ptr (%acc\d+), align 4\n\s*(%v\d+) = fadd float \5, \1\n)");
  std::smatch m;
  if (!std::regex_search(s, m, step)) return false;
  const std::string fused = m[1].str() + " = fmul float " + m[2].str() + ", " + m[3].str() + "\n" +
                            m[4].str() + m[5].str() + " = load float, ptr " + m[6].str() +
                            ", align 4\n" + m[4].str() + m[7].str() +
                            " = call float @llvm.fma.f32(float " + m[2].str() + ", float " +
                            m[3].str() + ", float " + m[5].str() + ")\n";
  s.replace(static_cast<size_t>(m.position(0)), static_cast<size_t>(m.length(0)), fused);
  s += "declare float @llvm.fma.f32(float, float, float)\n";
  return true;
}
static void native_cpu_matmul_epilogue(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(25);
  using Epilogue = std::function<TensorPtr(const TensorPtr &, const TensorPtr &)>;
  const std::pair<const char *, Epilogue> epilogues[] = {
    {"bias", [](const TensorPtr &m, const TensorPtr &b) { return m + b; }},
    {"left bias", [](const TensorPtr &m, const TensorPtr &b) { return b + m; }},
    {"relu", [](const TensorPtr &m, const TensorPtr &b) { return relu(m + b); }},
    {"leaky relu", [](const TensorPtr &m, const TensorPtr &b) {
       auto x = m + b;
       return x * where(less(tensor(0.0f), x), tensor(1.0f), tensor(0.125f));
     }},
    {"backward mask", [](const TensorPtr &m, const TensorPtr &b) { return m * less(tensor(0.0f), b); }},
    {"gelu", [](const TensorPtr &m, const TensorPtr &b) { return nn::gelu(m + b); }},
  };
  auto flip_c_relu = [](std::string &source) {
    for (size_t at = source.find(" != "); at != std::string::npos; at = source.find(" != ", at + 1)) {
      auto begin = source.rfind('\n', at) + 1, compare = source.find(" > ", begin);
      if (compare < at) {
        source.replace(compare, 3, " < ");
        return true;
      }
    }
    return false;
  };
  auto flip_llvm_relu = [](std::string &source) {
    return replace_once(source, ".lt = fcmp ogt ", ".lt = fcmp olt ");
  };
  size_t runs = 0, mutants = 0;
  bool c_mutant = false, llvm_mutant = false;
  for (const auto &s : cpu_matmul_bias_shapes) {
    const Hosts data{host_random(rng, {s.m, s.k}), host_random(rng, {s.k, s.n}),
                     host_random(rng, {s.n})};
    for (const auto &[name, epilogue] : epilogues)
      for (auto backend : {genType::C, genType::LLVM}) {
        const auto &compiler = backend == genType::C ? cc : clang;
        if (compiler.compiler.empty()) continue;
        Tensors inputs;
        for (const auto &h : data)
          inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
        auto output = epilogue(matmul(inputs[0], inputs[1]), inputs[2]);
        GenerateOptions reference{backend};
        reference.schedule = ScheduleMode::Baseline;
        auto baseline = JitKernel::compile(generate(output, reference), compiler);
        const int width = s.width;
        std::set<std::string> compiled_sources;
        for (bool optimize : {false, true}) {
          GenerateOptions options{backend};
          options.optimize = optimize;
          options.schedule = ScheduleMode::Default;
          auto generated = generate(output, options);
          const auto &stage = generated.plan.stages.back();
          const std::string tag = std::string("native ") + name + " " + std::to_string(s.m) + "x" +
                                  std::to_string(s.k) + "x" + std::to_string(s.n) + " " +
                                  backend_label(backend);
          check(generated.plan.stages.size() == 1 &&
                stage.compute && stage.compute->op == Op::MATMUL && stage.compute != stage.value &&
                stage.schedule == cpu_matmul_lanes(stage, backend, width),
                tag + " fused plan keeps its block");
          if (!compiled_sources.insert(generated.source).second) continue;
          auto mutated = generated;
          auto kernel = JitKernel::compile(std::move(generated), compiler);
          for (size_t j = 0; j < data.size(); ++j)
            std::copy(data[j].values.begin(), data[j].values.end(), inputs[j]->values().begin());
          equal_bits(run_poisoned(kernel, tag), baseline.run(), tag + " finite baseline");
          auto a = inputs[0]->values(), b = inputs[1]->values(), bias = inputs[2]->values();
          std::fill(a.begin(), a.end(), 0.0f);
          std::fill(b.begin(), b.end(), 1.0f);
          for (int j = 0; j < s.n; ++j) {
            b[s.n + j] = std::bit_cast<float>(0x3f7ffffeu);
            const float specials[] = {-0.0f, 0.0f, std::bit_cast<float>(0x00000001u),
                                      std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity(),
                                      std::numeric_limits<float>::quiet_NaN()};
            bias[j] = specials[j % 6];
          }
          for (int i = 0; i < s.m; ++i) {
            auto row = a.subspan(size_t(i) * s.k, s.k);
            if (i % 3 == 0) {
              row[0] = -1.0f;
              row[1] = std::bit_cast<float>(0x3f800001u);
            } else if (i % 3 == 1) {
              row[0] = 16777216.0f; row[2] = 1.0f; row[3] = -16777216.0f;
            } else {
              std::fill(row.begin(), row.end(), -0.0f);
            }
          }
          equal_bits(run_poisoned(kernel, tag + " specials"), baseline.run(), tag + " strict special baseline");
          ++runs;
          bool &mutated_once = backend == genType::C ? c_mutant : llvm_mutant;
          if (name != std::string("relu") || !width || mutated_once)
            continue;
          mutated_once = true;
          check(backend == genType::C ? flip_c_relu(mutated.source) : flip_llvm_relu(mutated.source),
                tag + " mutant anchor");
          auto wrong = JitKernel::compile(std::move(mutated), compiler);
          for (size_t j = 0; j < data.size(); ++j)
            std::copy(data[j].values.begin(), data[j].values.end(), inputs[j]->values().begin());
          fails_with([&] { equal_bits(wrong.run(), baseline.run(), tag + " lane mutant"); },
                     tag + " lane mutant element");
          ++mutants;
        }
      }
  }
  check(c_mutant == !cc.compiler.empty() && llvm_mutant == !clang.compiler.empty(),
        "every available backend ran its lane mutant");
  std::cout << "Native automatic matmul epilogues: " << runs << " distinct kernels, " << mutants
            << " lane mutants detected\n";
}
static void native(const JitOptions &cc, const JitOptions &clang) {
  size_t runs = 0;
  for (auto backend : {genType::C, genType::LLVM}) {
    const auto &options = backend == genType::C ? cc : clang;
    if (options.compiler.empty()) continue;
    for (const auto &c : strict_schedule_cases())
      for (int width : {4, 8}) {
        auto inputs = host_inputs(c.numeric);
        size_t forced = 0;
        auto generated = forced_native(c.numeric, inputs, backend, width, forced);
        check(forced == c.cpu_blocks, c.numeric.name + " native forced blocks");
        if (!forced) continue;
        auto kernel = JitKernel::compile(std::move(generated), options);
        exercise_inputs(kernel, c.numeric, inputs, equal_bits, check);
        ++runs;
      }
  }
  std::vector<NumericCase> cases;
  for (auto &c : strict_schedule_cases()) cases.push_back(std::move(c.numeric));
  for (auto &c : schedule_cases()) cases.push_back(std::move(c.numeric));
  size_t mutants = 0;
  if (!clang.compiler.empty()) {
    const auto c = std::find_if(cases.begin(), cases.end(),
                                [](const NumericCase &c) { return c.name == "schedule_no_fma"; });
    check(c != cases.end(), "schedule_no_fma native mutant case found");
    auto inputs = host_inputs(*c);
    size_t forced = 0;
    auto generated = forced_native(*c, inputs, genType::LLVM, 4, forced);
    check(forced && fuse_multiply_add(generated.source), c->name + " native mutant anchor");
    auto wrong = JitKernel::compile(std::move(generated), clang);
    auto expected = c->ref(c->inputs).values;
    fails_with([&] { equal_bits(wrong.run(), expected, c->name + " mutant"); }, c->name + " mutant element");
    ++mutants;
  }
  std::cout << "Native blocks: " << runs << " forced kernels, " << mutants << " mutants detected\n";
}

static void native_lanes(const JitOptions &cc, const JitOptions &clang) {
  size_t runs = 0;
  for (auto backend : {genType::C, genType::LLVM}) {
    const auto &options = backend == genType::C ? cc : clang;
    if (options.compiler.empty()) continue;
    for (const auto &c : lane_cases()) {
      auto inputs = host_inputs(c.numeric);
      for (int width : {4, 8}) {
        GenerateOptions forced{backend};
        forced.kernel_name = "lanes" + std::to_string(width);
        auto generated = generate(c.numeric.build(inputs), forced);
        check(force_test_lanes(generated, width) == (width == 4 ? c.lanes4 : c.lanes8),
              c.numeric.name + " forced " + std::to_string(width) + " lanes");
        auto kernel = JitKernel::compile(std::move(generated), options);
        exercise_inputs(kernel, c.numeric, inputs, equal_bits, check);
        ++runs;
      }
      GenerateOptions automatic{backend};
      automatic.schedule = ScheduleMode::Default;
      auto generated = generate(c.numeric.build(inputs), automatic);
      const bool product = c.numeric.name.find("product") != std::string::npos;
      const bool laned = std::any_of(generated.plan.stages.begin(), generated.plan.stages.end(),
                                     [](const auto &stage) {
                                       return loop_nest(stage).lanes() > 1;
                                     });
      check(laned == (product && c.lanes4), c.numeric.name + " Default lanes");
      auto kernel = JitKernel::compile(std::move(generated), options);
      equal_bits(run_poisoned(kernel, c.numeric.name + " Default"), c.numeric.ref(c.numeric.inputs).values,
                 c.numeric.name + " Default");
    }
  }
  if (!cc.compiler.empty()) {
    const auto c = lane_cases().front();
    auto inputs = host_inputs(c.numeric);
    auto lines = [](const std::string &text, const std::string &needle) {
      std::vector<size_t> at;
      for (size_t p = text.find(needle); p != std::string::npos; p = text.find(needle, p + 1))
        at.push_back(text.rfind('\n', p) + 1);
      return at;
    };
    for (int width : {4, 8}) {
      auto generated = generate(c.numeric.build(inputs), GenerateOptions{genType::C, "lanes"});
      force_test_lanes(generated, width);
      const std::string tag = c.numeric.name + " " + std::to_string(width) + " lanes";
      const auto stores = lines(generated.source, " output[");
      check(lines(generated.source, "float acc").size() == size_t(width) && stores.size() == size_t(width),
            tag + " hold one accumulator and one store per lane");
      check(generated.cpu_stages.at(0).iterations == size_t(8 / width), tag + " iterations");
      auto skipped = generated;
      skipped.source.erase(stores[3], skipped.source.find('\n', stores[3]) + 1 - stores[3]);
      auto kernel = JitKernel::compile(std::move(skipped), cc);
      fails_with([&] { run_poisoned(kernel, tag + " without lane 3's store"); }, "not written");
    }
  }
  check(runs > 0 || (cc.compiler.empty() && clang.compiler.empty()), "native lanes ran");
  std::cout << "Native lanes: " << runs << " forced kernels\n";
}

static void native_transformations(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(93);
  auto host = [&](std::vector<int> shape) { return host_random(rng, std::move(shape)); };
  auto input = [](const HostTensor &h) { return std::make_shared<Tensor>(h.shape, h.values); };
  size_t runs = 0;
  for (auto backend : {genType::C, genType::LLVM}) {
    const auto &options = backend == genType::C ? cc : clang;
    if (options.compiler.empty()) continue;
    auto run = [&](GeneratedKernel generated, const std::string &what) {
      render_test_plan(generated);
      auto kernel = JitKernel::compile(std::move(generated), options);
      ++runs;
      return run_poisoned(kernel, what);
    };
    GenerateOptions baseline{backend};
    baseline.schedule = ScheduleMode::Baseline;

    for (int terms : {5, 37, 64})
      for (bool is_mean : {false, true})
        for (int partials : {2, 4, 8, 16, 64}) {
          const auto x = host({3, terms});
          auto generated = generate(is_mean ? mean(input(x), {1}) : sum(input(x), {1}), baseline);
          StagePlan &stage = generated.plan.stages.at(0);
          stage.schedule = group_sum(stage, partials);
          check(loop_nest(stage).partials() == partials && reassociates(stage), "forced partial sums");
          std::vector<float> want;
          for (int row = 0; row < 3; row++) {
            const std::vector<float> row_terms(x.values.begin() + row * terms,
                                               x.values.begin() + (row + 1) * terms);
            float value = host_split_sum(row_terms, static_cast<size_t>(partials));
            if (is_mean) {
              volatile float count = static_cast<float>(terms);
              value = value / count;
            }
            want.push_back(value);
          }
          equal_bits(run(generated, "partial sums"), want,
                     std::to_string(partials) + " partial sums of " + std::to_string(terms) + " terms");
        }
    {
      const auto x = host({37, 3});
      auto generated = generate(sum(input(x), {0}), baseline);
      generated.plan.stages.at(0).schedule = group_sum(generated.plan.stages.at(0), 4);
      std::vector<float> want;
      for (int column = 0; column < 3; column++) {
        std::vector<float> terms;
        for (int row = 0; row < 37; row++) terms.push_back(x.values[row * 3 + column]);
        want.push_back(host_split_sum(terms, 4));
      }
      equal_bits(run(generated, "column partial sums"), want, "4 partial sums of a column");
    }

    struct Lanes { const char *name; TensorPtr out; HostTensor want; Op compute; TestSchedule lanes; };
    std::vector<Lanes> cases;
    {
      const auto a = host({8, 5}), b = host({5, 12});
      const auto out = matmul(input(a), input(b));
      const auto want = host_matmul(a, b);
      cases.push_back({"matmul rows", out, want, Op::MATMUL, cpu_lanes_schedule(4, 0)});
      cases.push_back({"matmul columns", out, want, Op::MATMUL, cpu_lanes_schedule(4, 1)});
      cases.push_back({"matmul 3 columns", out, want, Op::MATMUL, cpu_lanes_schedule(3, 1)});
      cases.push_back({"matmul rows by columns", out, want, Op::MATMUL, wgsl_block_schedule(4, 4, 0, 1)});
      cases.push_back({"matmul whole output", out, want, Op::MATMUL, wgsl_block_schedule(8, 4, 0, 1)});
    }
    {
      const auto a = host({2, 1, 4, 3}), b = host({3, 6, 3}), bias = host({6});
      cases.push_back({"batched matmul with an epilogue",
                       matmul(input(a), permute(input(b), {0, 2, 1})) + input(bias),
                       host_binary('+', host_matmul(a, host_permute(b, {0, 2, 1})), bias), Op::MATMUL,
                       wgsl_block_schedule(2, 2, 2, 3)});
    }
    {
      const auto x = host({8, 6, 1}), w = host({1, 6, 4});
      cases.push_back({"sum of a product along two axes", sum(input(x) * input(w), {1}),
                       host_reduce(host_binary('*', x, w), ReduceKind::Sum, {1}, false), Op::REDUCE,
                       wgsl_block_schedule(4, 2, 0, 1)});
      cases.push_back({"max along two axes", (max)(input(x) * input(w), {1}),
                       host_reduce(host_binary('*', x, w), ReduceKind::Max, {1}, false), Op::REDUCE,
                       wgsl_block_schedule(2, 4, 0, 1)});
    }
    {
      HostTensor zeros{{8, 6, 1}, {}}, ones{{1, 6, 4}, std::vector<float>(24, 1.0f)};
      for (int i = 0; i < 8; ++i)
        for (int k = 0; k < 6; ++k) zeros.values.push_back((i + k) % 2 ? -0.0f : 0.0f);
      for (const auto kind : {ReduceKind::Min, ReduceKind::Max})
        cases.push_back({kind == ReduceKind::Min ? "min keeps the later tied zero" : "max keeps the later tied zero",
                         reduce(input(zeros) * input(ones), kind, std::vector<int>{1}),
                         host_reduce(host_binary('*', zeros, ones), kind, {1}, false), Op::REDUCE,
                         wgsl_block_schedule(2, 4, 0, 1)});
    }
    struct Tail { const char *name; TensorPtr out; HostTensor want; int lanes; };
    std::vector<Tail> tails;
    {
      const auto a = host({7, 5}), b = host({5, 9}), bias = host({9});
      for (int lanes : {2, 4, 8, 62})
        tails.push_back({"matmul with a bias", matmul(input(a), input(b)) + input(bias),
                         host_binary('+', host_matmul(a, b), bias), lanes});
      const auto x = host({7, 6, 1}), w = host({1, 6, 9});
      tails.push_back({"sum of a product", sum(input(x) * input(w), {1}),
                       host_reduce(host_binary('*', x, w), ReduceKind::Sum, {1}, false), 4});
      tails.push_back({"min of a product", (min)(input(x) * input(w), {1}),
                       host_reduce(host_binary('*', x, w), ReduceKind::Min, {1}, false), 8});
      const auto p = host({65, 33}), q = host({33, 63});
      tails.push_back({"matmul across threads", matmul(input(p), input(q)), host_matmul(p, q), 8});
      const auto row = host({31}), right = host({31, 33}), left = host({17, 31});
      tails.push_back({"vector by matrix", matmul(input(row), input(right)), host_matmul(row, right), 4});
      tails.push_back({"matrix by vector", matmul(input(left), input(row)), host_matmul(left, row), 4});
    }
    for (const auto &c : tails) {
      GenerateOptions fused{backend};
      auto generated = generate(c.out, fused);
      const std::string name = std::string(c.name) + " in " + std::to_string(c.lanes) + " lanes and a tail";
      check(generated.plan.stages.size() == 1, name + " is one stage");
      StagePlan &stage = generated.plan.stages[0];
      stage.schedule = {ScheduleKind::Scalar, 0, {{TransformKind::Unroll, 0, c.lanes}}};
      const size_t outputs = c.want.values.size();
      check(loop_nest(stage).tail == static_cast<int>(outputs % c.lanes) && outputs % c.lanes != 0 &&
                !reassociates(stage),
            name + " has a tail and keeps the scalar order");
      render_test_plan(generated);
      if (backend == genType::C)
        check(generated.cpu_stages.at(0).iterations == outputs / c.lanes + 1,
              name + " runs one iteration per group and one for the tail");
      auto kernel = JitKernel::compile(std::move(generated), options);
      ++runs;
      const unsigned threads = cpu_threads();
      set_cpu_threads(1);
      const auto got = run_poisoned(kernel, name);
      equal_bits(got, c.want.values, name + " matches the host reference");
      set_cpu_threads(8);
      equal_bits(run_poisoned(kernel, name + " on eight threads"), got, name + " on eight threads");
      set_cpu_threads(threads);
    }
    for (const auto &c : cases) {
      auto generated = generate(c.out, baseline);
      const auto scalar_source = generated.source;
      const auto scalar = run(generated, c.name);
      size_t forced = generated.plan.stages.size();
      for (size_t k = 0; k < generated.plan.stages.size(); k++) {
        StagePlan &stage = generated.plan.stages[k];
        if (!stage.compute || stage.compute->op != c.compute) continue;
        check(forced == generated.plan.stages.size(), std::string(c.name) + " has one compute stage");
        stage.schedule = c.lanes.of(stage);
        check(!reassociates(stage), std::string(c.name) + " lanes keep the scalar order");
        forced = k;
      }
      const int lanes = c.lanes.lanes[0] * c.lanes.lanes[1];
      render_test_plan(generated);
      check(generated.source != scalar_source, std::string(c.name) + " lanes change the source");
      if (backend == genType::C)
        check(generated.cpu_stages.at(forced).iterations * static_cast<size_t>(lanes) ==
                  static_cast<size_t>(checked_numel(generated.plan.stages.at(forced).value->shape)),
              std::string(c.name) + " one iteration per group of lanes");
      const auto got = run(generated, c.name);
      equal_bits(got, scalar, std::string(c.name) + " matches Baseline");
      equal_bits(got, c.want.values, std::string(c.name) + " matches the host reference");
    }
  }
  std::cout << "Native transformations: " << runs << " kernels\n";
}

static void thread_block_legality() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  const StageSchedule blocks32{ScheduleKind::Scalar, 0, {{TransformKind::Local, 0, 32}}};
  struct Case { std::vector<int> shape; int axis; bool whole; };
  const Case cases[] = {
    {{32, 16}, 1, true},  {{64, 16}, 1, true},  {{4096, 16}, 1, true}, {{8192, 3}, 1, true},
    {{16, 64}, 0, true},  {{40, 2048}, 0, true},
    {{1, 16}, 1, false},  {{31, 16}, 1, false}, {{33, 16}, 1, false},  {{48, 16}, 1, false},
    {{63, 16}, 1, false}, {{65, 16}, 1, false}, {{16, 100}, 0, false},
  };
  for (const auto &c : cases)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Max})
      for (bool epilogue : {false, true}) {
        ComputationGraph graph;
        TensorPtr out = reduce(t(c.shape), kind, std::vector<int>{c.axis}, false);
        if (epilogue) out = sqrt(out + tensor(0.25f));
        auto plan = plan_stages(graph.lower(out), genType::CUDA, ScheduleMode::Default);
        const std::string name = shape_to_str(c.shape) + " over axis " + std::to_string(c.axis) +
                                 (epilogue ? " under an epilogue" : "");
        check(plan.stages.size() == 1 && (plan.stages[0].compute != plan.stages[0].value) == epilogue,
              name + " is one stage");
        plan.stages[0].schedule = blocks32;
        const int outputs = c.shape[1 - c.axis];
        if (c.whole) {
          validate_plan(plan, genType::CUDA, SumOrder::Strict);
          check(!reassociates(plan.stages[0]) && reordered_terms(plan, 0) == 0, name + " keeps the scalar order");
          const auto launch = generate_cuda(plan, "blocks").launches.at(0);
          check(launch.schedule == blocks32 && launch.block_x == 32 && launch.shared_bytes == 0 &&
                    launch.grid_x == static_cast<size_t>(outputs / 32),
                name + " launches one block per 32 outputs");
        } else {
          rejects([&] { validate_plan(plan, genType::CUDA); }, name + " in 32-thread blocks");
          rejects([&] { generate_cuda(plan, "blocks"); }, "renderer " + name + " in 32-thread blocks");
        }
        for (auto backend : {genType::C, genType::LLVM, genType::ASM})
          rejects([&] { validate_plan(plan, backend); }, name + " in 32-thread blocks off CUDA");
      }
}

static void reordered_term_counts() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  using M = ScheduleMode;
  auto rows = t({3, 40});
  struct Case { const char *name; TensorPtr out; genType backend; M mode; size_t stage; std::uint64_t terms; };
  const Case cases[] = {
    {"a CUDA tree sum of 100 terms", sum(t({8, 100}), {1}), genType::CUDA, M::Default, 0, 100},
    {"a CUDA tree mean over two axes", mean(t({4, 5, 20}), {1, 2}), genType::CUDA, M::Default, 0, 100},
    {"a split CUDA tree sum", sum(t({512, 512})), genType::CUDA, M::Default, 0, 512 * 512},
    {"a C split sum", sum(t({8, 64}), {1}), genType::C, M::Default, 0, 64},
    {"an LLVM split mean", mean(t({8, 64}), {1}), genType::LLVM, M::Default, 0, 64},
    {"a WGSL tree sum", sum(t({16, 2048}), {1}), genType::WGSL, M::Default, 0, 2048},
    {"a CUDA row group of 40 columns", rows - mean(rows, {1}, true), genType::CUDA, M::Default, 0, 40},
    {"a CUDA softmax row group", nn::softmax(rows), genType::CUDA, M::Default, 0, 40},
    {"a WGSL attention over 300 keys",
     matmul(nn::softmax(matmul(t({2, 64, 8}), permute(t({2, 300, 8}), {0, 2, 1}))), t({2, 300, 8})),
     genType::WGSL, M::Default, 0, 300},
    {"a CUDA tree maximum", (max)(t({8, 100}), {1}), genType::CUDA, M::Default, 0, 0},
    {"a CUDA row group of maxima", rows - (max)(rows, {1}, true), genType::CUDA, M::Default, 0, 0},
    {"a CUDA tree minimum", (min)(t({8, 100}), {1}), genType::CUDA, M::Default, 0, 0},
    {"a C sum in lanes", sum(t({16, 8}) * t({16, 1}), {0}), genType::C, M::Default, 0, 0},
    {"a CUDA sum in 32-thread blocks", sum(t({64, 16}), {1}), genType::CUDA, M::Default, 0, 0},
    {"a scalar CUDA sum", sum(t({8, 100}), {1}), genType::CUDA, M::Baseline, 0, 0},
    {"a scalar C sum", sum(t({8, 64}), {1}), genType::C, M::Baseline, 0, 0},
    {"an elementwise stage", rows + rows, genType::CUDA, M::Default, 0, 0},
    {"a matmul", matmul(t({64, 64}), t({64, 64})), genType::CUDA, M::Default, 0, 0},
  };
  for (const auto &c : cases) {
    ComputationGraph graph;
    const auto plan = plan_stages(graph.lower(c.out), c.backend, c.mode);
    check(plan.stages.size() == 1, std::string(c.name) + " is one stage");
    check(reordered_terms(plan, c.stage) == c.terms,
          std::string(c.name) + " reorders " + std::to_string(reordered_terms(plan, c.stage)) + " terms");
    const bool row = plan.stages[c.stage].schedule.kind == ScheduleKind::CudaTreeRow;
    check(reassociates(plan.stages[c.stage]) == (c.terms != 0 || row), std::string(c.name) + " reassociates");
  }
  ComputationGraph graph;
  auto plan = plan_stages(graph.lower(sum(t({8, 100}), {1})), genType::CUDA, M::Baseline);
  for (const auto &[schedule, terms] :
       {std::pair{StageSchedule{ScheduleKind::Scalar, 0,
                                {{TransformKind::Pad, 0, 64}, {TransformKind::Local, 0, 64},
                                 {TransformKind::Share, 1, 32}}}, 0},
        {StageSchedule{ScheduleKind::Scalar, 0, {{TransformKind::Unroll, 0, 4}}}, 0},
        {tree_reduction_schedule(64), 100},
        {tree_reduction_schedule(1024, 8), 100}}) {
    plan.stages[0].schedule = schedule;
    validate_plan(plan, genType::CUDA);
    check(reordered_terms(plan, 0) == static_cast<std::uint64_t>(terms),
          "a forced " + schedule_text(schedule) + " reorders " + std::to_string(terms) + " terms");
  }
  rejects<std::out_of_range>([&] { reordered_terms(plan, 1); }, "reordered terms of a stage past the plan");
}

static void reduction_launch_policy() {
  enum Layout { Scalar256, Blocks32, Tree, Tile, Tile16 };
  struct Case {
    std::vector<int> shape, axes;
    Layout layout;
    int threads = 0, blocks = 1;
  };
  const Case cases[] = {
    {{1024, 1024}, {1}, Tree, 64}, {{257, 513}, {1}, Tree, 64},
    {{4095, 64}, {1}, Tree, 32}, {{4096, 64}, {1}, Tree, 32}, {{4097, 64}, {1}, Tree, 32},
    {{8192, 64}, {1}, Tile}, {{8128, 64}, {1}, Tree, 32}, {{32768, 256}, {1}, Tile},
    {{32704, 256}, {1}, Tree, 32}, {{65536, 512}, {1}, Tree, 32}, {{65536, 96}, {1}, Tile},
    {{65535, 64}, {1}, Tree, 32}, {{65536, 64}, {1}, Tile}, {{65537, 64}, {1}, Tree, 32},
    {{4096, 63}, {1}, Tree, 32}, {{4096, 65}, {1}, Tree, 32}, {{4096, 32}, {1}, Tile},
    {{4032, 32}, {1}, Tree, 32}, {{65536, 33}, {1}, Tree, 32},
    {{8192, 16}, {1}, Tile16}, {{8256, 16}, {1}, Tile16}, {{8128, 16}, {1}, Scalar256},
    {{2048, 16}, {1}, Blocks32}, {{4096, 16}, {1}, Blocks32}, {{8160, 16}, {1}, Scalar256},
    {{4096, 15}, {1}, Blocks32}, {{16, 4096}, {0}, Blocks32},
    {{32, 16384}, {1}, Tree, 1024}, {{64, 8192}, {1}, Tree, 512}, {{65, 8192}, {1}, Tree, 512},
    {{16384, 32}, {0}, Tree, 1024}, {{128, 4096}, {1}, Tree, 512},
    {{65536, 8, 8, 1}, {1, 2}, Tile}, {{33, 65, 1}, {1}, Tree, 32},
    {{65}, {0}, Tree, 32}, {{1, 33}, {1}, Tree, 32}, {{4096}, {0}, Tree, 512}, {{4097}, {0}, Tree, 512},
    {{512, 512}, {0, 1}, Tree, 1024, 32}, {{3, 1, 4099}, {0, 2}, Tree, 1024},
    {{1024, 1024}, {0}, Tree, 32}, {{257, 513}, {0}, Tree, 32}, {{1024, 256}, {0}, Tree, 32},
    {{1024, 255}, {0}, Tree, 128}, {{4096, 64}, {0}, Tree, 512}, {{64, 1024}, {0}, Blocks32},
    {{127, 1024}, {0}, Blocks32}, {{128, 1024}, {0}, Tree, 32}, {{32, 256}, {0}, Blocks32},
    {{127, 1000}, {0}, Tree, 32},
    {{1023, 3}, {1}, Scalar256}, {{1024, 3}, {1}, Blocks32}, {{1025, 3}, {1}, Scalar256},
    {{3, 1023}, {0}, Scalar256}, {{3, 1024}, {0}, Blocks32}, {{3, 1025}, {0}, Scalar256},
    {{4096, 31}, {1}, Blocks32}, {{4128, 31}, {1}, Scalar256}, {{32, 31}, {1}, Blocks32},
    {{64, 1025}, {0}, Scalar256}, {{64, 1056}, {0}, Blocks32},
    {{64, 4095}, {0}, Scalar256}, {{64, 4096}, {0}, Blocks32}, {{64, 4097}, {0}, Scalar256},
    {{63, 4096}, {0}, Blocks32}, {{65, 4096}, {0}, Blocks32}, {{64, 4128}, {0}, Scalar256},
    {{64, 4096, 1}, {0}, Blocks32}, {{8, 4096, 8}, {0, 2}, Blocks32}, {{8, 4097, 8}, {0, 2}, Scalar256},
    {{3, 5, 33}, {1}, Scalar256}, {{3, 33, 5}, {0, 2}, Scalar256},
    {{1}, {0}, Scalar256}, {{1, 1}, {0, 1}, Scalar256}, {{33, 1}, {1}, Scalar256}, {{1, 33}, {0}, Scalar256},
    {{0, 33}, {1}, Scalar256}, {{33, 0}, {0}, Scalar256},
    {{33, 0}, {1}, Scalar256}, {{0, 33}, {0}, Scalar256},
  };
  StageSchedule blocks32;
  blocks32.transforms.push_back({TransformKind::Local, 0, 32});
  for (const auto &c : cases)
    for (auto kind : {ReduceKind::Sum, ReduceKind::Mean})
      for (bool keepdims : {false, true}) {
        auto input = tensor(c.shape, std::vector<float>(checked_numel(c.shape), 1.0f));
        auto root = reduce(input, kind, c.axes, keepdims);
        GenerateOptions options{genType::CUDA};
        options.schedule = ScheduleMode::Default;
        auto generated = generate(root, options);
        check(generated.plan.stages.size() == 1, "shape-selected reduction has one stage");
        const auto &stage = generated.plan.stages[0];
        const std::string name = shape_to_str(c.shape) + " over " + shape_to_str(c.axes);
        const bool tile = c.layout == Tile || c.layout == Tile16;
        check(stage.schedule == (c.layout == Tree       ? tree_reduction_schedule(c.threads, c.blocks)
                                 : c.layout == Blocks32 ? blocks32
                                 : c.layout == Tile     ? reduction_tile(stage)
                                 : c.layout == Tile16   ? reduction_tile(stage, reduction_tile_outputs, 16)
                                                        : StageSchedule{}),
              name + " selects " + schedule_text(stage.schedule));
        check(reassociates(stage) == (c.layout == Tree), name + ": only a tree reorders the sum");
        check((stage.reason == "reassociated tree sum") == (c.layout == Tree) &&
                  (stage.reason == "CUDA reduction tile") == tile &&
                  stage.reason.ends_with(", in 32-thread blocks") == (c.layout == Blocks32),
              name + " reason: " + stage.reason);
        const auto outputs = checked_numel(root->shape);
        check(generated.launches.size() == (outputs ? 1u : 0u), "empty output has no launch");
        if (outputs) {
          const auto &launch = generated.launches[0];
          const unsigned threads = c.layout == Blocks32                    ? 32
                                   : tile                                ? reduction_tile_outputs
                                   : c.layout == Tree && c.threads != 32 ? c.threads
                                                                         : 256;
          const size_t grid = c.layout != Tree     ? (outputs + threads - 1) / threads
                              : c.threads == 32    ? (outputs + 7) / 8
                                                   : outputs * c.blocks;
          check(launch.block_x == threads && launch.grid_x == grid &&
                    (launch.shared_bytes != 0) == tile,
                name + " launch geometry");
        }
        options.schedule = ScheduleMode::Baseline;
        check(generate(root, options).plan.stages[0].schedule == StageSchedule{},
              "Baseline reduction launch remains scalar");
        options.schedule = ScheduleMode::Default;
        int terms = 1;
        for (int axis : c.axes) terms *= c.shape[axis];
        bool trailing = true;
        for (size_t q = 1; q < c.axes.size(); q++)
          trailing = trailing && c.axes[q] == c.axes[q - 1] + 1;
        for (size_t d = static_cast<size_t>(c.axes.back()) + 1; d < c.shape.size(); d++)
          trailing = trailing && c.shape[d] == 1;
        const bool split = outputs && terms >= 16 && trailing;
        for (auto backend : {genType::C, genType::LLVM, genType::ASM}) {
          options.backend = backend;
          const StagePlan stage = generate(root, options).plan.stages[0];
          StagePlan scalar = stage;
          scalar.schedule = {};
          const int partials = terms >= 128 ? 16 : cpu_split_sum_lanes;
          check(stage.schedule == (split && backend != genType::ASM ? group_sum(scalar, partials) : StageSchedule{}),
                "CPU schedules ignore the CUDA launch and split long C and LLVM sums over "
                "trailing axes");
        }
      }
  auto input = tensor({257, 513}, std::vector<float>(257 * 513, 1.0f));
  auto short_rows = tensor({1024, 16}, std::vector<float>(1024 * 16, 1.0f));
  for (const auto &[root, tree] : {std::pair{sqrt(mean(input, {0}, true) + tensor(0.25f)), true},
                                   {sqrt(mean(input, {1}, true) + tensor(0.25f)), true},
                                   {sqrt(mean(input) + tensor(0.25f)), true},
                                   {sqrt(mean(short_rows, {1}, true) + tensor(0.25f)), false}}) {
    auto generated = generate(root, {genType::CUDA});
    const auto &stage = generated.plan.stages.at(0);
    check(generated.plan.stages.size() == 1 && stage.compute != stage.value &&
              (tree ? groups_steps(stage.schedule) : stage.schedule == blocks32),
          "a tree and a 32-thread block retain the fused epilogue");
    generated.plan.stages[0].schedule =
        cuda_tile_transforms(checked_numel(generated.plan.stages[0].value->shape));
    rejects([&] { generate_cuda(generated.plan, generated.kernel_name); },
            "the reduction tile rejects fused epilogues");
  }
  {
    auto fused = generate(sum(short_rows * short_rows, {1}), {genType::CUDA});
    check(fused.plan.stages.size() == 1 && fused.plan.stages[0].schedule == StageSchedule{} &&
              fused.plan.stages[0].reason == "scalar reduction of a fused producer; fused reduction prologue" &&
              fused.launches.at(0).block_x == 256,
          "a scalar sum of a fused producer keeps 256-thread blocks: " + fused.plan.stages[0].reason);
  }
  for (int axis : {0, 1}) {
    auto producer = input * input;
    GenerateOptions options{genType::CUDA};
    options.schedule = ScheduleMode::Default;
    auto forest = program_detail::plan_program({sum(producer, {axis}), producer}, options);
    program_detail::validate_program(forest);
    check(forest.stages.size() == 2 && forest.results[0] != forest.results[1],
          "multi-root reduction retains the returned producer");
    const auto &stage = forest.stages.back();
    check(stage.binding_values.front() == forest.results[1] &&
          stage.binding_values.back() == forest.results[0] &&
          stage.kernel.plan.stages.at(0).schedule == tree_reduction_schedule(axis ? 64 : 32),
          "few-output multi-root reduction selects a tree on either axis");
  }
}

static void tree_policy() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(static_cast<size_t>(checked_numel(shape)), 1.0f));
  };
  auto plan = [](const TensorPtr &root, genType backend, ScheduleMode mode) {
    ComputationGraph graph;
    return plan_stages(graph.lower(root), backend, mode);
  };
  auto only = [](const KernelPlan &p) -> StagePlan {
    check(p.stages.size() == 1, "tree policy fixture has one stage");
    return p.stages[0];
  };
  auto rows = t({64, 512});
  using M = ScheduleMode;
  const auto &row_max = only(plan((max)(rows, {1}), genType::CUDA, M::Default));
  check(row_max.schedule == tree_reduction_schedule(64) && row_max.reason == "exact tree min/max",
        "max rows select an exact 64-lane tree");
  check(groups_steps(only(plan((min)(rows, {1}), genType::CUDA, M::Default)).schedule),
        "Default min tree");
  const std::function<TensorPtr(const TensorPtr &)> sums[] = {
    [](const TensorPtr &x) { return sum(x, {1}); }, [](const TensorPtr &x) { return mean(x, {1}); }};
  for (const auto &reduction : sums) {
    const auto &tree = only(plan(reduction(rows), genType::CUDA, M::Default));
    check(tree.schedule == tree_reduction_schedule(64) && tree.reason == "reassociated tree sum",
          "Default reassociates sums");
  }
  for (auto backend : {genType::C, genType::LLVM, genType::ASM})
    check(only(plan((max)(rows, {1}), backend, M::Default)).schedule == StageSchedule{},
          "CPU backends never select trees");
  check(only(plan((max)(rows, {1}), genType::CUDA, M::Baseline)).schedule == StageSchedule{},
        "Baseline never selects trees");
  const auto &short_rows = only(plan(sum(t({4096, 31}), {1}), genType::CUDA, M::Default));
  check(!groups_steps(short_rows.schedule) && block_local(short_rows.schedule) &&
            short_rows.reason == "reduction below tree threshold, in 32-thread blocks",
        "31-term rows stay scalar");
  auto short_input = t({64, 16});
  for (auto kind : {ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Min, ReduceKind::Max}) {
    const bool sums = kind == ReduceKind::Sum || kind == ReduceKind::Mean;
    auto short_plan = plan(reduce(short_input, kind, std::vector<int>{1}), genType::CUDA, M::Default);
    const auto &stage = only(short_plan);
    const auto launch = generate_cuda(short_plan, "short_reduction").launches.at(0);
    check(!groups_steps(stage.schedule) && block_local(stage.schedule) == sums &&
              launch.block_x == (sums ? 32u : 256u) && launch.grid_x == (sums ? 2u : 1u) &&
              launch.shared_bytes == 0,
          "below 32 terms a sum or mean runs in 32-thread blocks and min/max in 256-thread ones");
  }
  for (auto kind : {ReduceKind::Min, ReduceKind::Max})
    check(only(plan(reduce(t({8192, 16}), kind, std::vector<int>{1}), genType::CUDA, M::Default)).schedule ==
              StageSchedule{},
          "a min or max of 16 terms keeps the scalar path; only sums took the 16-term tile");
  check(only(plan(sum(exp(t({8192, 16})), {1}), genType::CUDA, M::Default)).reason != "CUDA reduction tile",
        "a 16-term sum of a fused producer keeps off the tile");
  check(only(plan(reduce(t({32, 16384}), ReduceKind::Max, std::vector<int>{1}), genType::CUDA, M::Default)).schedule ==
            tree_reduction_schedule(1024, 2),
        "a max over few outputs keeps the full tree; only sums took half the threads");
  check(only(plan(sum(exp(t({32, 16384})), {1}), genType::CUDA, M::Default)).schedule ==
            tree_reduction_schedule(1024, 2),
        "a sum of a fused producer over few outputs keeps the full tree; only stored inputs took half");
  const auto &strided = only(plan(sum(t({64, 2048}), {0}), genType::CUDA, M::Default));
  check(!groups_steps(strided.schedule) && block_local(strided.schedule) &&
            strided.reason == "strided reduction keeps coalesced scalar loads, in 32-thread blocks",
        "wide prefix sum stays scalar");
  for (auto kind : {ReduceKind::Sum, ReduceKind::Max})
    check(only(plan(reduce(t({1024, 256}), kind, std::vector<int>{0}), genType::CUDA, M::Default)).schedule ==
                  tree_reduction_schedule(32) &&
              only(plan(reduce(t({1024, 128}), kind, std::vector<int>{0}), genType::CUDA, M::Default)).schedule ==
                  tree_reduction_schedule(128),
          "over the leading axis a tree keeps 32 lanes from 256 outputs");
  check(only(plan(sum(t({4096, 64}), {1}), genType::CUDA, M::Default)).schedule == tree_reduction_schedule(32),
        "many short rows get one warp each");
  auto full = plan(sum(t({512, 512})), genType::CUDA, M::Default);
  const auto s = only(full).schedule;
  check(s == tree_reduction_schedule(1024, 32) && cuda_tree(s)->threads == 1024 &&
            cuda_tree(s)->blocks == 32 && cuda_tree(s)->outputs_per_block() == 1,
        "full sum splits across 32 blocks of 1024 lanes");
  check(pretty_print_plan(full).find("schedule=group(1,32)+group(1,32)+group(1,32)") !=
        std::string::npos, "printed tree schedule");
  auto launch = generate_cuda(full, "tree").launches.at(0);
  check(launch.grid_x == 32 && launch.block_x == 1024 && !launch.shared_bytes, "split launch geometry");
  auto warp = generate_cuda(plan(sum(t({70, 64}), {1}), genType::CUDA, M::Default), "tree").launches.at(0);
  check(warp.grid_x == 9 && warp.block_x == 256, "one-warp outputs pack eight to a block");
  rejects([&] { plan(sum(rows, {1}), genType::CUDA, static_cast<ScheduleMode>(2)); }, "mode past Default");
}
static void reduction_epilogues() {
  auto array = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  auto x = array({3, 64}), eps = array({3, 1});
  const TensorPtr roots[] = {
    log(sum(x, {1}, true)), sqrt(mean(x, {1}, true) + eps),
    tanh(abs(sum(x, {1}, true))), erf(sum(x, {1}, true)),
    pow(sum(x, {1}, true), eps), sin(sum(x, {1}, true)), cos(mean(x, {1}, true)),
    tensor(3.0f) / (tensor(8.0f) - mean(x, {1}, true)),
    sqrt(mean(array({2, 3, 4}), {0, 2}) + tensor(0.25f)),
    sqrt(sum(array({3, 0}), {1}) + tensor(0.25f)),
    sqrt(mean(array({3, 0}), {1}) + tensor(0.25f)),
    sqrt(sum(array({0, 64}), {1}) + tensor(0.25f)),
  };
  for (const auto &root : roots) {
    ComputationGraph graph;
    auto lowered = graph.lower(root);
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA}) {
      auto plan = plan_stages(lowered, backend, ScheduleMode::Default);
      check(plan.stages.size() == 1, "same-shape reduction epilogue has one stage");
      const auto &stage = plan.stages[0];
      check(stage.value == lowered && stage.compute && stage.compute->op == Op::REDUCE &&
            stage.compute->shape == stage.value->shape && stage.compute != stage.value,
            "reduction epilogue retains the reduction and row shape");
      validate_plan(plan, backend);
      Linearizer lin; lin.linearize(plan, backend);
      validate_stages(lin, "reduction_epilogue");
      check(lin.stage_specs.size() == (checked_numel(root->shape) ? 1u : 0u),
            "empty reduction epilogue has no writes");
      if (backend == genType::CUDA) generate_cuda(plan, "epilogue");
    }
  }
  auto narrow = array({3, 31});
  ComputationGraph graph;
  auto row = sqrt(mean(narrow, {1}, true) + eps);
  auto expanded = plan_stages(graph.lower(narrow / row), genType::CUDA, ScheduleMode::Default);
  check(expanded.stages.size() == 2 && expanded.stages[0].value->shape == std::vector<int>({3, 1}) &&
        expanded.stages[0].compute->op == Op::REDUCE && !expanded.stages[1].compute,
        "epilogue stops before broadcasting to elements");
  Linearizer lin; lin.linearize(expanded, genType::CUDA);
  check(lin.stage_specs[0].output_numel == 3 && lin.stage_specs[1].output_numel == 93,
        "sqrt is computed once per row before elementwise division");
  size_t row_sqrts = 0, element_sqrts = 0;
  for (size_t i = 0; i < lin.stage_specs.size(); ++i)
    for (size_t j = lin.stage_specs[i].instruction_begin; j < lin.stage_specs[i].instruction_end; ++j)
      if (lin.iops[j]->op == Op::SQRT) (i ? element_sqrts : row_sqrts)++;
  check(row_sqrts == 1 && element_sqrts == 0, "row sqrt is absent from the broadcast stage");

  auto reduced = sum(x, {1}, true);
  auto shared = plan_stages(graph.lower(log(reduced) + reduced), genType::CUDA, ScheduleMode::Default);
  check(shared.stages.size() == 2 && shared.stages[0].value == shared.stages[0].compute,
        "shared reduction stays materialized");
  auto broadcast = plan_stages(graph.lower(narrow / sum(narrow, {1}, true)), genType::CUDA, ScheduleMode::Default);
  check(broadcast.stages.size() == 2 && broadcast.stages[0].value == broadcast.stages[0].compute,
        "broadcast operation is not a reduction epilogue");

  auto shorter = plan_stages(graph.lower(row), genType::CUDA, ScheduleMode::Default);
  auto prefix = shorter.stages[0];
  prefix.value = shorter.root->src[0];
  shorter.buffer_specs.insert(shorter.buffer_specs.end() - 1,
      {BufferRole::Scratch, prefix.value->shape, prefix.value});
  shorter.stages[0].compute.reset();
  shorter.stages[0].schedule = {};
  shorter.stages[0].destination_buffer++;
  shorter.stages[0].read_buffers = {prefix.destination_buffer};
  shorter.stages.insert(shorter.stages.begin(), prefix);
  validate_plan(shorter, genType::CUDA);
  generate_cuda(shorter, "short_epilogue");
  auto duplicate = shorter;
  duplicate.stages[1].compute = prefix.compute;
  duplicate.stages[1].schedule = prefix.schedule;
  rejects_exactly<std::invalid_argument>([&] { validate_plan(duplicate, genType::CUDA); },
      "two epilogues claim one reduction", "duplicate fused compute");
}
static void row_fusion() {
  auto input = [](std::vector<int> shape) {
    std::vector<float> values(checked_numel(shape));
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 16.0f;
    return tensor(std::move(shape), std::move(values));
  };
  auto norm = [](const TensorPtr &x, const TensorPtr &gain, const TensorPtr &bias) {
    auto centered = x - mean(x, {-1}, true);
    return centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f)) * gain + bias;
  };
  auto plan = [](const TensorPtr &root, genType backend, ScheduleMode mode) {
    ComputationGraph graph;
    return plan_stages(graph.lower(root), backend, mode);
  };
  auto row_stages = [](const KernelPlan &p) {
    return static_cast<size_t>(std::count_if(p.stages.begin(), p.stages.end(), [](const StagePlan &s) {
      return s.schedule.kind == ScheduleKind::CudaTreeRow;
    }));
  };
  auto x = input({5, 64}), small = input({3, 64}), heads = input({2, 3, 5, 33});
  const float inf = std::numeric_limits<float>::infinity();
  auto causal = where(less(input({5, 1}), input({33})), tensor(-inf), tensor(0.0f));
  nn::MultiheadAttention attention(8, 2), batched_attention(8, 2, 0.0f, true, true);
  // Read twice, so a walk that stops at a value with two readers does not see its row reductions.
  auto probs = nn::softmax(small);
  struct Case {
    std::string name;
    TensorPtr root;
    size_t stages, rows, row_count;
    int threads;
  };
  const Case cases[] = {
    {"norm", norm(x, input({64}), input({64})), 1, 1, 5, 64},
    {"softmax", nn::softmax(x), 1, 1, 5, 64},
    {"log_softmax", nn::log_softmax(x), 1, 1, 5, 64},
    {"logsumexp", nn::logsumexp(x, -1, true), 1, 1, 5, 64},
    {"sparse_ce", nn::sparse_categorical_crossentropy(x, tensor({5}, {0, 3, 63, 7, 1})), 3, 1, 5, 64},
    {"small_sparse_ce", nn::sparse_categorical_crossentropy(input({3, 33}), tensor({3}, {0, 32, 7})),
     3, 1, 3, 64},
    {"prologue_one_row", sum(small - mean(small, {1}, true)), 2, 0, 0, 0},
    {"rank3_norm", norm(input({2, 3, 33}), input({33}), input({3, 1})), 1, 1, 6, 64},
    {"row_terminal", nn::softmax(x * input({5, 1})), 1, 1, 5, 64},
    {"one_reduction_rows", x - mean(x, {1}, true), 1, 1, 5, 64},
    {"min_columns", nn::softmax(input({3, 32})), 1, 1, 3, 32},
    {"wide_columns", nn::softmax(input({2, 300})), 1, 1, 2, 256},
    {"max_columns", nn::softmax(input({2, 4096})), 1, 1, 2, 256},
    {"computed_mask", nn::softmax(heads + causal), 1, 1, 30, 64},
    {"computed_lower_rank", nn::softmax(heads * exp(input({33}))), 1, 1, 30, 64},
    {"computed_singleton", nn::softmax(heads + exp(input({2, 1, 5, 33}))), 1, 1, 30, 64},
    {"computed_row_terms", nn::softmax(heads) * exp(input({5, 1})) + exp(input({})), 1, 1, 30, 64},
    {"computed_per_row_result", nn::logsumexp(heads + exp(input({5, 33})), -1, true), 1, 1, 30, 64},
    {"causal_attention", attention.forward(input({5, 8}), input({33, 8}), input({33, 8}), nullptr, true),
     0, 1, 10, 64},
    {"batched_causal_attention",
     batched_attention.forward(input({2, 5, 8}), input({2, 33, 8}), input({2, 33, 8}), nullptr, true), 0, 1, 20, 64},
    {"shared_rows_beside_gather",
     sum(probs + probs * input({3, 64}) + gather(input({9, 64}), tensor({3}, {4, 0, 8})), {0}), 0, 1, 3, 64},
    {"short_columns", nn::softmax(input({3, 31})), 0, 0, 0, 0},
    {"long_columns", nn::softmax(input({2, 4097})), 0, 0, 0, 0},
    {"first_axis", nn::softmax(input({64, 5}), 0), 0, 0, 0, 0},
    {"flat_sum", exp(x) / reshape(sum(exp(x), {1}), {5, 1}), 0, 0, 0, 0},
    {"row_epilogue", sqrt(mean(x, {1}, true) + tensor(0.25f)), 0, 0, 0, 0},
    {"expand", exp(x) / expand(sum(exp(x), {1}, true), {5, 64}), 0, 0, 0, 0},
  };
  for (const auto &c : cases) {
    const auto selected = plan(c.root, genType::CUDA, ScheduleMode::Default);
    check((!c.stages || selected.stages.size() == c.stages) && row_stages(selected) == c.rows,
          c.name + " row stage budget");
    validate_plan(selected, genType::CUDA);
    const auto code = generate_cuda(selected, "rows");
    for (size_t i = 0; i < selected.stages.size(); ++i) {
      const auto &stage = selected.stages[i];
      if (stage.schedule.kind != ScheduleKind::CudaTreeRow)
        continue;
      check(stage.schedule.kind == ScheduleKind::CudaTreeRow && !stage.compute &&
            stage.schedule.row_threads == c.threads && stage.reason == "row group with tree sums",
            c.name + " row stage metadata");
      const auto &launch = code.launches.at(i);
      check(launch.grid_x == c.row_count && launch.block_x == static_cast<uint32_t>(c.threads) &&
            launch.shared_bytes == 0 && launch.output_numel == static_cast<size_t>(
                checked_numel(stage.value->shape)), c.name + " one block per row");
    }
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        if (backend != genType::CUDA || mode == ScheduleMode::Baseline)
          check(row_stages(plan(c.root, backend, mode)) == 0, c.name + " no row stage off CUDA Default");
  }

  {
    auto m = (max)(x, {1}, true);
    auto e = exp(x - m);
    auto options = GenerateOptions{genType::CUDA};
    options.schedule = ScheduleMode::Default;
    auto forest = program_detail::plan_program({e / sum(e, {1}, true), m}, options);
    program_detail::validate_program(forest);
    check(forest.stages.size() == 2 && forest.results[1] != forest.results[0],
          "outside consumer stores its reduction");
    const auto &rows = forest.stages[1].kernel;
    const auto &reads = forest.stages[1].binding_values;
    check(rows.plan.stages.size() == 1 && rows.plan.stages[0].schedule.kind == ScheduleKind::CudaTreeRow &&
          std::find(reads.begin(), reads.end(), forest.results[1]) != reads.end(),
          "row group reads the stored reduction");
    auto single = plan(e / sum(e, {1}, true) + m, genType::CUDA, ScheduleMode::Default);
    check(single.stages.size() == 1 && row_stages(single) == 1,
          "a consumer in the same group keeps the reduction inline");

    auto masked = program_detail::plan_program({nn::softmax(heads + causal), causal}, options);
    program_detail::validate_program(masked);
    const auto &mask_rows = masked.stages.back().kernel;
    const auto &mask_reads = masked.stages.back().binding_values;
    check(masked.stages.size() == 2 && mask_rows.plan.stages.size() == 1 &&
          mask_rows.plan.stages[0].schedule.kind == ScheduleKind::CudaTreeRow &&
          std::find(mask_reads.begin(), mask_reads.end(), masked.results[1]) != mask_reads.end(),
          "row group reads the stored mask");
  }

  for (const auto &root : {nn::softmax(x) + input({2, 5, 64}), nn::softmax(input({1, 5, 64})) + input({3, 5, 64}),
                           nn::logsumexp(x, -1, true) + input({2, 5, 1})}) {
    ComputationGraph graph;
    check(!schedule_detail::row_group(graph.lower(root), {}), "a broadcast result is no row group");
  }

  {
    auto layers = [&](TensorPtr y, int count) {
      for (int layer = 0; layer < count; ++layer) {
        auto centered = y - mean(y, {1}, true);
        y = centered / sqrt(mean(centered * centered, {1}, true) + tensor(1e-5f));
      }
      return y;
    };
    auto group_of = [](const KernelPlan &p) { return row_groups(p).back(); };
    auto stored = [](const KernelPlan &p) {
      return static_cast<size_t>(std::count_if(p.stages.begin(), p.stages.end(), [](const StagePlan &s) {
        return s.compute && s.compute->op == Op::REDUCE;
      }));
    };
    auto norms = plan(nn::softmax(layers(x, 3)), genType::CUDA, ScheduleMode::Default);
    const auto group = group_of(norms);
    check(row_stages(norms) == 4 && norms.stages.back().schedule.kind == ScheduleKind::CudaTreeRow && group &&
          group->reductions.size() == 2 && stored(norms) == 3,
          "each norm's centering is a row group with its mean, its variance a stored reduction");
    std::vector<ReduceKind> kinds;
    for (const auto &reduce : group->reductions) kinds.push_back(reduce->reduction.kind);
    check(kinds == std::vector<ReduceKind>{ReduceKind::Max, ReduceKind::Sum},
          "the last group is the softmax, evaluating the last norm");
    auto stacked = plan(layers(x, 20), genType::CUDA, ScheduleMode::Default);
    check(row_stages(stacked) == 20 && group_of(stacked)->reductions.size() == 2 && stored(stacked) == 19 &&
          stacked.stages.size() == 39 && generate_cuda(stacked, "rows").launches.size() == stacked.stages.size(),
          "20 stacked norms take a row group and a reduction each, the last group computing the last norm");
    auto chain = x;
    for (int i = 0; i < 20000; ++i)
      chain = chain + tensor(0.5f);
    auto deep = plan(nn::softmax(chain), genType::CUDA, ScheduleMode::Default);
    check(deep.stages.size() == 1 && row_stages(deep) == 1 &&
          generate_cuda(deep, "rows").launches.size() == 1, "20000-operation chain in a row group");
  }

  auto wide = input({5, 256}), narrow_rows = input({5, 128});
  auto meeting = plan(nn::softmax(wide + sum(narrow_rows, {1}, true)), genType::CUDA, ScheduleMode::Default);
  const auto group = row_groups(meeting).back();
  check(meeting.stages.size() == 2 && row_stages(meeting) == 1 && meeting.stages[0].compute &&
        meeting.stages[0].compute->op == Op::REDUCE &&
        meeting.stages[0].compute->src[0]->shape == std::vector<int>({5, 128}) && group &&
        group->reductions.size() == 2 && group->shape == std::vector<int>({5, 256}),
        "a softmax keeps its row group beside a narrower row sum");

  const auto selected = plan(cases[0].root, genType::CUDA, ScheduleMode::Default);
  IOpPtr reduction;
  for (std::vector<IOpPtr> pending{selected.root}; !reduction;) {
    auto node = pending.back();
    pending.pop_back();
    if (node->op == Op::REDUCE) reduction = node;
    pending.insert(pending.end(), node->src.begin(), node->src.end());
  }
  check(selected.stages[0].schedule.kind == ScheduleKind::CudaTreeRow, "the selected plan is a row group");
  for (int threads : {32, 128, 256}) {
    auto chosen = selected;
    chosen.stages[0].schedule.row_threads = threads;
    validate_plan(chosen, genType::CUDA);
    const auto launch = generate_cuda(chosen, "rows").launches[0];
    check(launch.schedule.kind == ScheduleKind::CudaTreeRow && launch.block_x == static_cast<uint32_t>(threads),
          "explicit row thread count");
  }
  rejects([&] { validate_plan(selected, genType::CUDA, SumOrder::Strict); }, "row group under strict sums");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM})
    rejects([&] { validate_plan(selected, backend); }, "row stage off CUDA");
  using Mutation = std::function<void(KernelPlan &)>;
  const std::pair<std::string, Mutation> mutations[] = {
    {"16 threads", [](auto &p) { p.stages[0].schedule.row_threads = 16; }},
    {"48 threads", [](auto &p) { p.stages[0].schedule.row_threads = 48; }},
    {"512 threads", [](auto &p) { p.stages[0].schedule.row_threads = 512; }},
    {"reduction compute", [&](auto &p) { p.stages[0].compute = reduction; }},
    {"scalar inline reductions", [](auto &p) { p.stages[0].schedule = {}; }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = selected;
    mutate(bad);
    rejects([&] { validate_plan(bad, genType::CUDA); }, "row plan " + name);
    rejects([&] { generate_cuda(bad, "rows"); }, "row emitter " + name);
  }
  auto narrow = plan(nn::softmax(input({3, 31})), genType::CUDA, ScheduleMode::Default);
  for (size_t i = 0; i < narrow.stages.size(); ++i) {
    auto bad = narrow;
    bad.stages[i].compute.reset();
    bad.stages[i].schedule = {ScheduleKind::CudaTreeRow, 32};
    rejects([&] { validate_plan(bad, genType::CUDA); }, "row schedule without inline reductions");
  }
}
static TensorPtr split_heads(const TensorPtr &x, int heads) {
  return permute(reshape(x, {x->shape[0], x->shape[1], heads, x->shape[2] / heads}), {0, 2, 1, 3});
}
static TensorPtr head_attention(const TensorPtr &q, const TensorPtr &k, const TensorPtr &v, int heads) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(q->shape[2] / heads));
  auto scores = matmul(split_heads(q, heads), permute(split_heads(k, heads), {0, 1, 3, 2})) * tensor(scale);
  return matmul(nn::softmax(scores), split_heads(v, heads));
}

static void wgsl_attention_plans() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  auto plan = [](const TensorPtr &root, genType backend, ScheduleMode mode = ScheduleMode::Default) {
    ComputationGraph graph;
    return plan_stages(graph.lower(root), backend, mode);
  };
  auto fused = [](const KernelPlan &p) {
    return std::count_if(p.stages.begin(), p.stages.end(), [](const StagePlan &s) {
      return s.schedule.kind == ScheduleKind::WgslAttention;
    });
  };
  auto stores = [](const KernelPlan &p, const std::vector<int> &shape) {
    return std::any_of(p.buffer_specs.begin(), p.buffer_specs.end(),
                       [&](const BufferDescriptor &b) { return b.shape == shape; });
  };
  const std::vector<int> sd_scores{2, 8, 4096, 4096};
  const auto sd = head_attention(t({2, 4096, 320}), t({2, 4096, 320}), t({2, 4096, 320}), 8);
  const auto selected = plan(sd, genType::WGSL);
  check(selected.stages.size() == 1 && fused(selected) == 1 && !stores(selected, sd_scores),
        "Stable Diffusion's self-attention is one WGSL attention stage that stores no scores");
  const auto &stage = selected.stages[0];
  check(!stage.compute && stage.read_buffers == std::vector<size_t>{0, 1, 2} &&
            stage.reason == "attention with an online softmax over 4096 keys" &&
            pretty_print_plan(selected).find(" schedule=wgsl_attention ") != std::string::npos,
        "the attention stage reads the three projections in place");
  const auto found = attentions(selected).at(0);
  check(found && found->queries() == 4096 && found->keys() == 4096 && found->head() == 40 &&
            found->value_head() == 40 && found->leads() == 16 &&
            found->scale == 1.0f / std::sqrt(40.0f),
        "attentions() describes the stage");
  check(reassociates(stage) && reordered_terms(selected, 0) == 4096, "the attention reorders 4096 terms");
  {
    Linearizer lin;
    lin.linearize(selected, genType::WGSL);
    validate_stages(lin, "attention");
    check(lowered_stages(selected, lin).size() == 1, "the attention's scalar program lowers");
  }
  check(fused(plan(sd, genType::WGSL, ScheduleMode::Baseline)) == 0 &&
            stores(plan(sd, genType::WGSL, ScheduleMode::Baseline), sd_scores),
        "Baseline stores the scores");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
    check(fused(plan(sd, backend)) == 0, "no WGSL attention off WGSL");

  {
    auto x = t({2, 4096, 320});
    auto project = [&] { return reshape(matmul(reshape(x, {8192, 320}), t({320, 320})), {2, 4096, 320}); };
    GenerateOptions options{genType::WGSL};
    auto forest = program_detail::plan_program({head_attention(project(), project(), project(), 8)}, options);
    program_detail::validate_program(forest);
    const auto &last = forest.stages.back().kernel;
    check(last.plan.stages.size() == 1 &&
              last.plan.stages[0].schedule.kind == ScheduleKind::WgslAttention &&
              last.kernel_name.ends_with("_matmul_2x8x4096x40"),
          "a program runs the attention after its projections as one stage");
  }

  auto q = split_heads(t({1, 128, 32}), 2), kt = permute(split_heads(t({1, 128, 32}), 2), {0, 1, 3, 2}),
       v = split_heads(t({1, 128, 32}), 2);
  auto scores = matmul(q, kt) * tensor(0.25f);
  auto probs = nn::softmax(scores);
  auto out = matmul(probs, v);
  const std::vector<int> small{1, 2, 128, 128};
  const auto small_plan = plan(out, genType::WGSL);
  check(fused(small_plan) == 1 && !stores(small_plan, small), "the small attention fuses");
  check(fused(plan(matmul(nn::softmax(matmul(q, kt)), v), genType::WGSL)) == 1, "an unscaled attention fuses");
  const auto scaled_q = plan(matmul(nn::softmax(matmul(q * tensor(2.0f), kt) * tensor(0.25f)), v), genType::WGSL);
  check(fused(scaled_q) == 1 && scaled_q.stages.size() == 2 && !stores(scaled_q, small),
        "a q that is no view is stored and the attention fuses");
  {
    const auto masked = plan(matmul(nn::softmax(scores + t({128, 128})), v), genType::WGSL);
    const auto a = attentions(masked).at(0);
    check(fused(masked) == 1 && !stores(masked, small) && a && a->mask && a->mask->shape == std::vector<int>{128, 128} &&
              a->scale == 0.25f && !a->divides &&
              masked.stages[0].reason == "masked attention with an online softmax over 128 keys",
          "a masked attention fuses and reads its mask in place");
    const auto divided = plan(matmul(nn::softmax(t({1, 2, 1, 128}) + matmul(q, kt) / tensor(8.0f)), v), genType::WGSL);
    const auto d = attentions(divided).at(0);
    check(fused(divided) == 1 && d && d->divides && d->scale == 8.0f && d->mask->shape == std::vector<int>{1, 2, 1, 128},
          "a mask on the left of a product divided by a constant fuses");
    auto computed = where(less(reshape(arange(128), {128, 1}), arange(128)), tensor(-1e9f), tensor(0.0f));
    const auto stored_mask = plan(matmul(nn::softmax(scores + computed), v), genType::WGSL);
    check(fused(stored_mask) == 1 && stored_mask.stages.size() == 2 && !stores(stored_mask, small) &&
              stores(stored_mask, {128, 128}),
          "a computed mask is stored and the attention fuses");
    check(fused(plan(matmul(nn::softmax(scores + t({2, 1, 2, 128, 128})), v), genType::WGSL)) == 0,
          "a mask that widens the scores keeps them stored");
    auto x = t({1, 128, 32});
    auto project = [&] { return split_heads(matmul(x, t({32, 32})) + t({32}), 2); };
    const auto biased = plan(matmul(nn::softmax(matmul(project(), permute(project(), {0, 1, 3, 2})) * tensor(0.25f) +
                                                t({128, 128})),
                                    project()),
                             genType::WGSL);
    check(fused(biased) == 1 && biased.stages.size() == 4 && !stores(biased, small),
          "an attention over projections with a bias reads them in place");
    validate_plan(biased, genType::WGSL);
    auto u = [](std::vector<int> shape) { return nn::uniform(std::move(shape), -1, 1); };
    auto y = u({1, 128, 32});
    auto p = matmul(y, u({32, 32}));
    for (size_t i = 0; i + 1 < wgsl_max_stage_reads; ++i) p = p + u({32});
    auto unbiased = [&] { return split_heads(matmul(y, u({32, 32})), 2); };
    const auto keys = unbiased(), values = unbiased(), side = u({32, 32});
    const auto capped =
        plan(matmul(nn::softmax(matmul(split_heads(p, 2), permute(keys, {0, 1, 3, 2})) * tensor(0.25f)), values) +
                 reshape(split_heads(matmul(p, side), 2), {1, 2, 128, 16}),
             genType::WGSL);
    validate_plan(capped, genType::WGSL);
    check(fused(capped) == 0, "an attention over a projection the read cap split keeps its scores");
    const auto full = plan(matmul(nn::softmax(scores + t({1, 2, 128, 128}) * tensor(2.0f)), v), genType::WGSL);
    check(fused(full) == 0 && stores(full, small), "a computed mask as large as the scores keeps them stored");
  }
  const std::pair<std::string, TensorPtr> misses[] = {
      {"returned probabilities", out + sum(probs, {3}, true)},
      {"scores read elsewhere", out + sum(scores, {3}, true)},
      {"two products added", matmul(nn::softmax(scores + matmul(q, kt)), v)},
      {"a constant divided by the product", matmul(nn::softmax(tensor(8.0f) / matmul(q, kt)), v)},
      {"a vector dot divided by a constant", matmul(nn::softmax(matmul(t({128}), t({128})) /
                                                       expand(tensor(8.0f), {1, 2, 128, 128})), v)},
      {"a masked product scaled after the mask", matmul(nn::softmax((matmul(q, kt) + t({128, 128})) * tensor(0.25f)), v)},
      {"a softmax over queries", matmul(nn::softmax(scores, 2), v)},
      {"a log softmax", matmul(nn::log_softmax(scores), v)},
      {"a scale that is an input", matmul(nn::softmax(matmul(q, kt) * t({1})), v)},
  };
  for (const auto &[name, root] : misses) {
    const auto p = plan(root, genType::WGSL);
    check(fused(p) == 0 && stores(p, small), name + " keeps its scores");
  }
  const auto few = plan(head_attention(t({1, 63, 32}), t({1, 128, 32}), t({1, 128, 32}), 2), genType::WGSL);
  check(fused(few) == 0 && stores(few, {1, 2, 63, 128}), "63 queries keep their scores");
  const auto wide = plan(head_attention(t({1, 128, 81}), t({1, 128, 81}), t({1, 128, 81}), 1), genType::WGSL);
  check(fused(wide) == 0 && stores(wide, {1, 1, 128, 128}), "a head of 81 keeps its scores");

  using Mutation = std::function<void(KernelPlan &)>;
  const std::pair<std::string, Mutation> mutations[] = {
      {"a compute", [](auto &p) { p.stages[0].compute = p.stages[0].value; }},
      {"row threads", [](auto &p) { p.stages[0].schedule.row_threads = 64; }},
      {"a transformation", [](auto &p) { p.stages[0].schedule.transforms = {{TransformKind::Unroll, 0, 2}}; }},
      {"a scalar schedule", [](auto &p) { p.stages[0].schedule = {}; }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = small_plan;
    mutate(bad);
    rejects([&] { validate_plan(bad, genType::WGSL); }, "a WGSL attention stage with " + name);
  }
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
    rejects([&] { validate_plan(small_plan, backend); }, "a WGSL attention off WGSL");
  rejects([&] { validate_plan(small_plan, genType::WGSL, SumOrder::Strict); }, "a WGSL attention under strict sums");
  auto stored = plan(out, genType::WGSL, ScheduleMode::Baseline);
  stored.stages.back().schedule = {ScheduleKind::WgslAttention};
  stored.stages.back().compute.reset();
  rejects([&] { validate_plan(stored, genType::WGSL); }, "a WGSL attention whose scores a stage stores");
}

static void rectangular_shared_tile_plans() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  ComputationGraph graph;
  auto plan_of = [&](const TensorPtr &out, ScheduleMode mode = ScheduleMode::Default) {
    return plan_stages(graph.lower(out), genType::CUDA, mode);
  };
  using T = TransformKind;
  using S = std::vector<Transform>;

  // Direct rectangular_shared_tile builder checks.
  {
    auto m1 = plan_of(matmul(t({1, 64}), t({64, 128})), ScheduleMode::Baseline);
    check(schedule_detail::rectangular_shared_tile(m1.stages.at(0), 1, 64).transforms ==
              S{{T::Local, 0, 64}, {T::Share, 2, 16}},
          "M=1 rectangular tile omits Local on M");
    auto m1_pad = plan_of(matmul(t({1, 64}), t({64, 100})), ScheduleMode::Baseline);
    check(schedule_detail::rectangular_shared_tile(m1_pad.stages.at(0), 1, 64).transforms ==
              S{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 2, 16}},
          "M=1 rectangular tile pads non-divisible N");
    auto m3 = plan_of(matmul(t({3, 64}), t({64, 128})), ScheduleMode::Baseline);
    check(schedule_detail::rectangular_shared_tile(m3.stages.at(0), 3, 64).transforms ==
              S{{T::Split, 0, 128}, {T::Local, 0, 3}, {T::Local, 1, 64}, {T::Share, 3, 16}},
          "M=3 rectangular tile places Local on M and N");
    auto n1_pad = plan_of(matmul(t({40, 64}), t({64, 1})), ScheduleMode::Baseline);
    check(schedule_detail::rectangular_shared_tile(n1_pad.stages.at(0), 32, 1).transforms ==
              S{{T::Pad, 0, 32}, {T::Local, 0, 32}, {T::Share, 2, 16}},
          "N=1 rectangular tile pads non-divisible M and omits Local on N");
    auto gqa = plan_of(matmul(t({5, 3, 64}), t({5, 64, 512})), ScheduleMode::Baseline);
    check(schedule_detail::rectangular_shared_tile(gqa.stages.at(0), 3, 64).transforms ==
              S{{T::Split, 0, 1536}, {T::Split, 1, 512}, {T::Local, 1, 3}, {T::Local, 2, 64}, {T::Share, 4, 16}},
          "batched GQA rectangular tile keeps batches separate");
    rejects([&] { schedule_detail::rectangular_shared_tile(m1.stages.at(0), 2, 64); },
            "rectangular tile with block_m > 1 when M == 1");
    rejects([&] { schedule_detail::rectangular_shared_tile(n1_pad.stages.at(0), 32, 2); },
            "rectangular tile with block_n > 1 when N == 1");
    rejects([&] { schedule_detail::rectangular_shared_tile(m3.stages.at(0), 1, 1); },
            "rectangular tile with 1x1 block");
    rejects([&] { schedule_detail::rectangular_shared_tile(m3.stages.at(0), 17, 64); },
            "rectangular tile exceeding max_local_threads");
    rejects([&] {
              schedule_detail::rectangular_shared_tile(
                  plan_of(matmul(t({1, 64}), t({64})), ScheduleMode::Baseline).stages.at(0), 1, 32);
            },
            "rectangular tile of rank-1 vector matmul");
    rejects([&] {
              schedule_detail::rectangular_shared_tile(
                  plan_of(matmul(t({1, 0}), t({0, 64})), ScheduleMode::Baseline).stages.at(0), 1, 32);
            },
            "rectangular tile with K == 0");
  }

  // Default policy routing, view retention, Baseline fallback, strict validation, and CUDA lowering.
  struct Case {
    std::string name;
    TensorPtr root;
    bool transposed;
    int block_m, block_n;
    uint32_t grid_x;
  };
  const Case cases[] = {
      {"15x4096x1024", matmul(t({15, 4096}), t({4096, 1024})), false, 15, 64, 16},
      {"2048x15x64x16", matmul(t({2048, 15, 64}), t({2048, 64, 16})), false, 15, 32, 2048},
      {"2048x16x64x15", matmul(t({2048, 16, 64}), t({2048, 64, 15})), false, 32, 15, 2048},
      {"64x1x512x512", matmul(t({64, 1, 512}), t({512, 512})), false, 1, 64, 512},
      {"linear M=1 transposed", matmul(t({1, 960}), transpose(t({2560, 960}))), true, 1, 64, 40},
      {"linear M=1 non-divisible N=100 transposed", matmul(t({1, 64}), transpose(t({100, 64}))), true, 1, 64, 2},
      {"linear M=1 fused bias epilogue", matmul(t({1, 960}), transpose(t({2560, 960}))) + t({2560}), true, 1, 64, 40},
      {"GQA decode QK^T", matmul(t({5, 3, 64}), transpose(t({5, 512, 64}))), true, 3, 64, 40},
      {"GQA decode PV", matmul(t({5, 3, 512}), t({5, 512, 64})), false, 3, 64, 5},
      {"16-cache decode PV", matmul(t({8, 1, 4096}), t({8, 4096, 128})), false, 1, 64, 16},
      {"N=1 padded M=40 left transposed", matmul(transpose(t({64, 40})), t({64, 1})), true, 32, 1, 2},
      {"N=1 padded M=40 deep", matmul(t({40, 8192}), t({8192, 1})), false, 32, 1, 2},
      {"N=3 padded M=40 transposed", matmul(t({40, 64}), transpose(t({3, 64}))), true, 32, 3, 2},
  };
  for (const auto &c : cases) {
    auto def = plan_of(c.root, ScheduleMode::Default);
    check(def.stages.size() == 1, c.name + " Default keeps a single stage");
    const auto &stage = def.stages.at(0);
    check(block_local(stage.schedule) && !reassociates(stage),
          c.name + " Default is block-local and strict");
    const std::string want_reason =
        "strict " + std::to_string(c.block_m) + "x" + std::to_string(c.block_n) +
        "x16 rectangular matmul" + (c.transposed ? " reads a transposed operand in place" : "") +
        (stage.value != stage.compute ? "; fused matmul epilogue" : "");
    check(stage.reason == want_reason, c.name + " reason: " + stage.reason);
    validate_plan(def, genType::CUDA, SumOrder::Strict);
    Linearizer lin;
    lin.linearize(def, genType::CUDA);
    validate_stages(lin, "skinny");
    const auto cuda = generate_cuda(def, "skinny");
    check(cuda.launches.size() == 1 && cuda.launches[0].grid_x == c.grid_x &&
              cuda.launches[0].block_x == static_cast<uint32_t>(c.block_m * c.block_n) &&
              cuda.launches[0].shared_bytes ==
                  static_cast<uint32_t>((c.block_m + c.block_n) * 16 * sizeof(float)),
          c.name + " CUDA launch geometry");
    auto base = plan_of(c.root, ScheduleMode::Baseline);
    const size_t base_stages = 1u + (c.transposed ? 1u : 0u) + (stage.value != stage.compute ? 1u : 0u);
    check(base.stages.size() == base_stages &&
              std::all_of(base.stages.begin(), base.stages.end(),
                          [](const StagePlan &s) { return s.schedule == StageSchedule{}; }),
          c.name + " Baseline stays scalar and copies transposed operands");
  }

  // Edge cases that must remain scalar.
  {
    for (const auto &[name, root, expected_stages] :
         std::vector<std::tuple<std::string, TensorPtr, size_t>>{
             {"both < 16", matmul(t({15, 64}), transpose(t({15, 64}))), 2},
             {"tiny non-transposed skinny", matmul(t({1, 16}), t({16, 32})), 1},
             {"K == 0 skinny", matmul(t({1, 0}), t({0, 64})), 1},
             {"rank-1 vector", matmul(t({64, 32}), t({32})), 1},
         }) {
      auto plan = plan_of(root, ScheduleMode::Default);
      check(plan.stages.size() == expected_stages && plan.stages.back().schedule == StageSchedule{},
            name + " stays scalar");
    }
    constexpr int b = 46336, n = 46337;
    auto overflow = plan_of(matmul(t({b, 1, 1}), t({1, n})), ScheduleMode::Default);
    check(overflow.stages.size() == 1 && overflow.stages[0].schedule == StageSchedule{} &&
              overflow.stages[0].reason == "matmul whose padded tiles exceed the int index range",
          "skinny padded index overflow falls back to scalar");
  }
}

static void shared_tile_plans() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  ComputationGraph graph;
  auto plan_of = [&](const TensorPtr &out, genType backend) {
    return plan_stages(graph.lower(out), backend, ScheduleMode::Baseline);
  };
  using T = TransformKind;
  using S = std::vector<Transform>;
  auto plan = plan_of(matmul(t({64, 37}), t({37, 128})), genType::CUDA);
  StagePlan &stage = plan.stages.at(0);
  check(shared_tile(stage, 1).transforms ==
                S{{T::Split, 0, 128}, {T::Local, 0, 16}, {T::Local, 2, 16}, {T::Share, 4, 16}} &&
            shared_tile(stage, 4, 8).transforms ==
                S{{T::Split, 0, 128}, {T::Local, 0, 16}, {T::Unroll, 0, 4}, {T::Local, 2, 16},
                  {T::Unroll, 2, 4}, {T::Share, 5, 8}},
        "a shared tile is local digits, lanes above them and a shared chunk");
  auto batched = plan_of(matmul(t({3, 32, 8}), t({8, 32})), genType::CUDA);
  check(shared_tile(batched.stages.at(0), 2).transforms ==
            S{{T::Split, 0, 1024}, {T::Split, 1, 32}, {T::Local, 1, 16}, {T::Unroll, 1, 2}, {T::Local, 3, 16},
              {T::Unroll, 3, 2}, {T::Share, 5, 16}},
        "a batch keeps its matrices apart");
  rejects([&] { shared_tile(plan_of(matmul(t({64, 40}), t({40})), genType::CUDA).stages.at(0), 1); },
          "a shared tile of a vector product");
  rejects([&] { shared_tile(plan_of(matmul(t({64, 0}), t({0, 128})), genType::CUDA).stages.at(0), 1); },
          "a shared tile of a matmul without steps");
  rejects([&] { shared_tile(plan_of(sum(t({64, 40}), {1}), genType::CUDA).stages.at(0), 1); },
          "a shared tile of a sum");

  const StageSchedule scalar = stage.schedule;
  stage.schedule = shared_tile(stage, 4);
  validate_plan(plan, genType::CUDA, SumOrder::Strict);
  check(!reassociates(stage), "a shared tile keeps the scalar order");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::WGSL})
    rejects([&] { validate_plan(plan, backend); },
            "a shared tile on backend " + std::to_string(static_cast<int>(backend)));
  const auto launch = generate_cuda(plan, "tile").launches.at(0);
  check(launch.grid_x == 2 && launch.block_x == 256 && launch.shared_bytes == 2 * 1024 * sizeof(float),
        "a 64x64 tile launches a block per tile with both operand tiles shared");

  auto bound = [](const IOpPtr &loop) { return std::get<int>(loop->src[0]->arg); };
  auto count = [](const Linearizer &l, Op op) {
    const auto &s = l.stage_specs.at(0);
    size_t n = 0;
    for (size_t i = s.instruction_begin; i < s.instruction_end; i++) n += l.iops[i]->op == op;
    return n;
  };
  auto shared_stores = [](const Linearizer &l) {
    const auto &s = l.stage_specs.at(0);
    size_t n = 0;
    for (size_t i = s.instruction_begin; i < s.instruction_end; i++)
      n += l.iops[i]->op == Op::STORE && l.iops[i]->src[0]->op == Op::DEFINE_SHARED;
    return n;
  };
  {
    Linearizer whole;
    whole.linearize(plan, genType::CUDA);
    validate_stages(whole, "tile");
    const auto &s = whole.stage_specs.at(0);
    check(s.loops.size() == 3 && s.local == 2 && bound(s.loops[0]) == 2 && bound(s.loops[1]) == 16 &&
              bound(s.loops[2]) == 16 && s.iterations == 512 && s.output_numel == 64 * 128,
          "a tile's stage loops are its blocks and its two local digits");
    check(s.dealt.empty() && shared_stores(whole) == 4 * 4 && count(whole, Op::INDEX) == 2 * 4 &&
              s.shared_steps.size() == 2 && bound(s.shared_steps[0]) == 16 && bound(s.shared_steps[1]) == 5 &&
              s.shared_floats == 2048 && count(whole, Op::DEFINE_SHARED) == 2 && count(whole, Op::BARRIER) == 4 &&
              count(whole, Op::DEFINE_ACC) == 16 && !s.reduction,
          "a tile copies each chunk's operand tiles, the last chunk's as a whole chunk's");
  }
  stage.schedule = shared_tile(stage, 4, 10);
  Linearizer lin;
  lin.linearize(plan, genType::CUDA);
  validate_stages(lin, "tile");
  const auto &spec = lin.stage_specs.at(0);
  check(spec.dealt.size() == 4 && bound(spec.dealt[0]) == 640 && bound(spec.dealt[1]) == 640 &&
            bound(spec.dealt[2]) == 448 && bound(spec.dealt[3]) == 448 && shared_stores(lin) == 4 &&
            count(lin, Op::INDEX) == 0 && spec.shared_steps.size() == 2 && bound(spec.shared_steps[0]) == 10 &&
            bound(spec.shared_steps[1]) == 7 && spec.shared_floats == 1280 && count(lin, Op::BARRIER) == 4,
        "threads that cannot split a tile evenly deal it in a loop, the last chunk's cut to its steps");
  auto nth = [](Linearizer &l, Op op, size_t skip, bool shared_store = false) {
    for (auto &u : l.iops)
      if (u->op == op && (!shared_store || u->src[0]->op == Op::DEFINE_SHARED) && skip-- == 0)
        return u;
    throw std::logic_error("the tile fixture has no such instruction");
  };
  auto blank = [](const IOpPtr &u) {
    u->op = Op::CONST;
    u->dtype = Dtype::FLOAT;
    u->arg = 0.0f;
    u->src.clear();
  };
  auto make = [](Op op, Dtype dtype, std::vector<IOpPtr> src, int arg = 0) {
    auto u = std::make_shared<IOp>();
    u->op = op;
    u->dtype = dtype;
    u->src = std::move(src);
    u->arg = arg;
    return u;
  };
  auto insert = [](Linearizer &l, const IOpPtr &before, std::vector<IOpPtr> ops) {
    l.iops.insert(std::find(l.iops.begin(), l.iops.end(), before), ops.begin(), ops.end());
    l.stage_specs[0].instruction_end += ops.size();
    for (size_t i = 0; i < l.iops.size(); i++) l.iops[i]->id = static_cast<int>(i);
  };
  auto binary = [&](Op op, const IOpPtr &x, const IOpPtr &y) { return make(op, Dtype::INT, {x, y}); };
  auto zero_trip_loop = [&](Linearizer &l, bool around) {
    auto zero = make(Op::CONST, Dtype::INT, {});
    auto loop = make(Op::LOOP, Dtype::INT, {zero});
    auto end = make(Op::ENDLOOP, Dtype::FLOAT, {loop});
    const auto barrier = nth(l, Op::BARRIER, 0);
    insert(l, barrier, {zero, loop});
    insert(l, around ? *(std::find(l.iops.begin(), l.iops.end(), barrier) + 1) : barrier, {end});
  };
  auto dealt_index = [&](Linearizer &l, bool own) {
    const IOpPtr f = l.stage_specs[0].dealt.at(2);
    IOpPtr copy;
    bool inside = false;
    for (auto &u : l.iops) {
      inside = inside || u == f;
      if (inside && u->op == Op::STORE && u->src[0]->op == Op::DEFINE_SHARED) {
        copy = u;
        break;
      }
    }
    auto c7 = make(Op::CONST, Dtype::INT, {}, 7), c10 = make(Op::CONST, Dtype::INT, {}, 10);
    auto row = binary(Op::IDIV, f, c7), high = binary(Op::IMUL, row, c10);
    auto low = binary(Op::IREM, own ? f : l.stage_specs[0].loops[2], c7);
    auto index = binary(Op::IADD, high, low);
    insert(l, copy, {c7, c10, row, high, low, index});
    copy->src[1] = index;
  };
  {
    Linearizer control;
    control.linearize(plan, genType::CUDA);
    zero_trip_loop(control, false);
    validate_stages(control, "tile");
    Linearizer digits;
    digits.linearize(plan, genType::CUDA);
    dealt_index(digits, true);
    validate_stages(digits, "tile");
    Linearizer doubled;
    doubled.linearize(plan, genType::CUDA);
    IOpPtr load;
    for (auto &u : doubled.iops)
      if (u->op == Op::LOAD && u->src[0]->op == Op::DEFINE_SHARED) {
        load = u;
        break;
      }
    std::vector<IOpPtr> chain{make(Op::CONST, Dtype::INT, {})};
    for (int k = 0; k < 45; k++) chain.push_back(binary(Op::IADD, chain.back(), chain.back()));
    insert(doubled, load, chain);
    load->src[1] = chain.back();
    validate_stages(doubled, "tile");
  }
  auto long_index = [&](Linearizer &l, int length) {
    IOpPtr load;
    for (auto &u : l.iops)
      if (u->op == Op::LOAD && u->src[0]->op == Op::DEFINE_SHARED) {
        load = u;
        break;
      }
    auto zero = make(Op::CONST, Dtype::INT, {});
    std::vector<IOpPtr> chain{zero};
    for (int k = 0; k < length; k++) chain.push_back(binary(Op::IADD, chain.back(), zero));
    insert(l, load, chain);
    load->src[1] = chain.back();
  };
  auto nested_copy = [&](Linearizer &l, int trips) {
    auto one = make(Op::CONST, Dtype::INT, {}, 1), zero = make(Op::CONST, Dtype::INT, {});
    auto bound = make(Op::CONST, Dtype::INT, {}, trips);
    auto f = make(Op::LOOP, Dtype::INT, {bound}), j = make(Op::LOOP, Dtype::INT, {bound});
    std::vector<IOpPtr> ops{one, zero, bound, f, j, binary(Op::IREM, f, one), binary(Op::IREM, j, one)};
    ops.push_back(binary(Op::IADD, ops[5], ops[6]));
    for (int k = 0; k < 9; k++) ops.push_back(binary(Op::IADD, ops.back(), zero));
    const IOpPtr index = ops.back();
    auto value = make(Op::CONST, Dtype::FLOAT, {});
    value->arg = 0.0f;
    auto store = make(Op::STORE, Dtype::FLOAT, {nth(l, Op::DEFINE_SHARED, 0), index, value});
    ops.insert(ops.end(), {value, store, make(Op::ENDLOOP, Dtype::FLOAT, {j}),
                           make(Op::ENDLOOP, Dtype::FLOAT, {f})});
    insert(l, nth(l, Op::BARRIER, 0), ops);
    l.stage_specs[0].dealt.push_back(f);
  };
  {
    Linearizer control;
    control.linearize(plan, genType::CUDA);
    long_index(control, 1000);
    validate_stages(control, "tile");
    Linearizer few;
    few.linearize(plan, genType::CUDA);
    nested_copy(few, 4);
    validate_stages(few, "tile");
  }
  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> broken[] = {
      {"a shared array one float short", [&](Linearizer &l) { nth(l, Op::DEFINE_SHARED, 0)->arg = 639; }},
      {"no barrier between the copies and the steps", [&](Linearizer &l) { blank(nth(l, Op::BARRIER, 0)); }},
      {"no barrier before the next chunk's copies", [&](Linearizer &l) { blank(nth(l, Op::BARRIER, 1)); }},
      {"a tile nobody copies", [&](Linearizer &l) { blank(nth(l, Op::STORE, 0, true)); }},
      {"a tile copied in part", [&](Linearizer &l) {
         auto fewer = make(Op::CONST, Dtype::INT, {}, 600);
         const IOpPtr f = l.stage_specs[0].dealt.at(0);
         insert(l, f, {fewer});
         f->src[0] = fewer;
       }},
      {"a barrier inside a loop without a trip", [&](Linearizer &l) { zero_trip_loop(l, true); }},
      {"a chunk's steps dealt among the threads",
       [](Linearizer &l) { l.stage_specs[0].dealt.push_back(l.stage_specs[0].shared_steps[0]); }},
      {"a shared index that reads the loop over chunks", [&](Linearizer &l) {
         for (auto &u : l.iops)
           if (u->op == Op::LOOP && std::get<int>(u->src[0]->arg) == 3) {
             nth(l, Op::STORE, 0, true)->src[1] = u;
             return;
           }
         throw std::logic_error("the tile fixture has no loop over chunks");
       }},
      {"a shared index that reads a loop over blocks",
       [&](Linearizer &l) { nth(l, Op::STORE, 0, true)->src[1] = l.stage_specs[0].loops[0]; }},
      {"a dealt copy indexed by the thread that runs it", [&](Linearizer &l) { dealt_index(l, false); }},
      {"a dealt loop that starts at 1", [](Linearizer &l) { l.stage_specs[0].dealt.at(0)->arg = 1; }},
      {"a shared index of 100,000 instructions", [&](Linearizer &l) { long_index(l, 100000); }},
      {"a shared index with 2^60 values", [&](Linearizer &l) { nested_copy(l, 1 << 30); }},
      {"shared floats the descriptor does not count", [](Linearizer &l) { l.stage_specs[0].shared_floats = 0; }},
      {"shared arrays in a stage without blocks", [](Linearizer &l) { l.stage_specs[0].local = 0; }},
      {"more local loops than loops", [](Linearizer &l) { l.stage_specs[0].local = 4; }},
      {"a barrier inside a dealt loop", [&](Linearizer &l) {
         for (auto &u : l.iops)
           if (u->op == Op::LOOP && std::get<int>(u->src[0]->arg) == 3) {
             l.stage_specs[0].dealt.push_back(u);
             return;
           }
         throw std::logic_error("the tile fixture has no loop over chunks");
       }},
      {"a stage loop among the dealt loops",
       [](Linearizer &l) { l.stage_specs[0].dealt.push_back(l.stage_specs[0].loops[1]); }},
  };
  for (const auto &[name, mutate] : broken) {
    Linearizer bad;
    bad.linearize(plan, genType::CUDA);
    validate_stages(bad, "tile");
    mutate(bad);
    rejects([&] { validate_stages(bad, "tile"); }, name);
  }
  struct Bound { const char *name, *message; Mutation mutate; };
  auto call_local = [](Linearizer &l, const IOpPtr &loop) {
    auto &spec = l.stage_specs[0];
    spec.loops.push_back(loop);
    spec.local++;
    spec.iterations *= static_cast<size_t>(std::get<int>(loop->src[0]->arg));
  };
  const Bound bounds[] = {
      {"a Local loop that starts at 3", "Local loops must start at 0",
       [&](Linearizer &l) {
         l.stage_specs[0].shared_steps.at(1)->arg = 3;
         call_local(l, l.stage_specs[0].shared_steps[1]);
       }},
      {"Local loops of 2560 threads", "Local loops must start at 0 and count at most 1024",
       [&](Linearizer &l) { call_local(l, l.stage_specs[0].shared_steps.at(0)); }},
      {"a shared array of 2^31 - 1 floats", "past 48 KiB",
       [&](Linearizer &l) { nth(l, Op::DEFINE_SHARED, 1)->arg = std::numeric_limits<int>::max(); }},
  };
  for (const auto &b : bounds) {
    Linearizer bad;
    bad.linearize(plan, genType::CUDA);
    b.mutate(bad);
    validate_kernel(bad, "tile");
    std::string message;
    try {
      validate_stages(bad, "tile");
    } catch (const std::exception &e) {
      message = e.what();
    }
    check(message.find(b.message) != std::string::npos,
          std::string(b.name) + " is rejected by its bound: " + message);
  }

  struct Bad { const char *name; StageSchedule schedule; };
  auto with = [&](S transforms) {
    StageSchedule s;
    s.transforms = std::move(transforms);
    return s;
  };
  const Bad bad[] = {
      {"a shared chunk without a block", with({{T::Share, 1, 16}})},
      {"a block of 2048 threads", with({{T::Local, 0, 2048}})},
      {"tiles above 48 KiB", shared_tile(stage, 4, 1024)},
  };
  for (const auto &b : bad) {
    auto forced = plan;
    forced.stages[0].schedule = b.schedule;
    rejects([&] { generate_cuda(forced, "tile"); }, std::string("the CUDA renderer on ") + b.name);
  }
  auto rows = plan;
  rows.stages[0].schedule = with({{T::Local, 0, 256}, {T::Share, 2, 16}});
  check(generate_cuda(rows, "tile").launches.at(0).grid_x == 32, "a block of two rows");
  auto crossing = plan_of(matmul(t({48, 40}), t({40, 100})), genType::CUDA);
  crossing.stages.at(0).schedule = with({{T::Local, 0, 16}, {T::Share, 2, 16}});
  rejects([&] { generate_cuda(crossing, "tile"); }, "the CUDA renderer on blocks that cross row ends");
  crossing.stages[0].schedule = with({{T::Local, 0, 16}});
  generate_cuda(crossing, "tile");
  auto interleaved = plan_of(matmul(t({4, 32, 2}), t({4, 2, 16})), genType::CUDA);
  interleaved.stages.at(0).schedule = shared_tile(interleaved.stages[0], 2);
  const auto tile = interleaved.stages[0].schedule;
  interleaved.stages[0].schedule.transforms.push_back({T::Unroll, 0, 2});
  validate_plan(interleaved, genType::CUDA);
  check(rejects<std::invalid_argument>([&] { generate_cuda(interleaved, "tile"); },
                                       "lanes along the batch and the padded columns") ==
            "shared lanes must step a padded operand along its padded axis or outside it, not both",
        "lanes along the batch and the padded columns are rejected for both");
  interleaved.stages[0].schedule = tile;
  const auto moves = schedule_moves(interleaved, 0, genType::CUDA);
  check(std::none_of(moves.begin(), moves.end(),
                     [&](const StageSchedule &s) {
                       return !s.transforms.empty() && s.transforms.back() == Transform{T::Unroll, 0, 2};
                     }),
        "no move unrolls the batch of the interleaved tile");
  for (bool left : {false, true}) {
    const auto out = left ? matmul(transpose(t({40, 64})), t({40, 128})) : matmul(t({64, 40}), transpose(t({128, 40})));
    auto viewed = plan_stages(graph.lower(out), genType::CUDA, ScheduleMode::Default);
    check(viewed.stages.size() == 1 && cuda_tile_of(viewed.stages[0]) == 16 &&
              block_local(viewed.stages[0].schedule) &&
              viewed.stages[0].read_buffers == std::vector<size_t>{0, 1},
          "a transposed operand is read in place by a tile of transformations");
    viewed.stages[0].schedule = shared_tile(viewed.stages[0], 4);
    Linearizer in_place;
    in_place.linearize(viewed, genType::CUDA);
    validate_stages(in_place, "tile");
    const auto viewed_launch = generate_cuda(viewed, "tile").launches.at(0);
    check(viewed_launch.grid_x == 2 && viewed_launch.block_x == 256 &&
              viewed_launch.shared_bytes == 2 * 1024 * sizeof(float) &&
              in_place.stage_specs.at(0).shared_floats == 2048,
          "a transposed operand's tile launches as the plain matmul's");
  }
  auto reduction = plan_of(sum(t({64, 40}), {1}), genType::CUDA);
  reduction.stages.at(0).schedule = with({{T::Local, 0, 16}});
  validate_plan(reduction, genType::CUDA);
  reduction.stages[0].schedule = with({{T::Local, 0, 16}, {T::Share, 2, 16}});
  validate_plan(reduction, genType::CUDA);
  auto leading = plan_of(sum(t({40, 64}), {0}), genType::CUDA);
  leading.stages.at(0).schedule = with({{T::Local, 0, 16}, {T::Share, 2, 16}});
  rejects([&] { validate_plan(leading, genType::CUDA); }, "a shared chunk of a sum over its leading axis");
  rejects([&] { generate_cuda(leading, "tile"); },
          "the CUDA renderer on a shared chunk of a sum over its leading axis");
  reduction.stages[0].schedule = with({{T::Local, 0, 16}, {T::Group, 2, 32}});
  rejects([&] { validate_plan(reduction, genType::CUDA); }, "a tree with block-local axes");
  rejects([&] { generate_cuda(reduction, "tile"); }, "the CUDA renderer on a tree with block-local axes");
  stage.schedule = scalar;
}

static void reduction_tile_plans() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  ComputationGraph graph;
  auto plan_of = [&](const TensorPtr &out, ScheduleMode mode = ScheduleMode::Baseline) {
    return plan_stages(graph.lower(out), genType::CUDA, mode);
  };
  using T = TransformKind;
  using S = std::vector<Transform>;
  auto tile_of = [&](const TensorPtr &out) { return reduction_tile(plan_of(out).stages.at(0)).transforms; };
  check(tile_of(sum(t({128, 40}), {1})) == S{{T::Local, 0, 64}, {T::Share, 2, 32}} &&
            tile_of((max)(t({64, 40}), {1})) == S{{T::Local, 0, 64}, {T::Share, 1, 32}} &&
            tile_of(mean(t({65, 40}), {1})) == S{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 2, 32}} &&
            tile_of(sum(t({7, 11}))) == S{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}} &&
            tile_of((min)(t({4, 32, 5, 8}), {2, 3}, true)) == S{{T::Local, 0, 64}, {T::Share, 2, 32}} &&
            tile_of(sum(t({3, 44, 1}), {1})) == S{{T::Pad, 0, 64}, {T::Local, 0, 64}, {T::Share, 1, 32}},
        "a reduction tile is a block of outputs, padded where it does not divide them, and a shared chunk");
  auto plan = plan_of(mean(t({65, 40}), {1}));
  StagePlan &stage = plan.stages.at(0);
  check(reduction_tile(stage, 32, 16).transforms == S{{T::Pad, 0, 32}, {T::Local, 0, 32}, {T::Share, 2, 16}} &&
            reduction_tile(stage, 13, 100).transforms == S{{T::Local, 0, 13}, {T::Share, 2, 100}} &&
            reduction_tile(stage, 256, 8).transforms == S{{T::Pad, 0, 256}, {T::Local, 0, 256}, {T::Share, 1, 8}},
        "a reduction tile takes its block and its chunk");
  const std::pair<const char *, TensorPtr> others[] = {
      {"a sum over its leading axis", sum(t({40, 64}), {0})},
      {"a sum over a middle axis", sum(t({4, 40, 16}), {1})},
      {"a sum over nonadjacent axes", sum(t({4, 5, 6}), {0, 2})},
      {"a matmul", matmul(t({64, 40}), t({40, 64}))},
      {"an elementwise stage", t({64, 40}) + t({64, 40})},
      {"a sum without outputs", sum(t({0, 40}), {1})},
      {"a sum without terms", sum(t({64, 0}), {1})},
  };
  for (const auto &[name, out] : others)
    rejects([&] { reduction_tile(plan_of(out).stages.at(0)); }, std::string("a reduction tile of ") + name);
  for (const auto &out : {sum(t({64, 40}), {1}) * tensor(2.0f), sum(t({64, 40}) * t({64, 40}), {1})}) {
    auto fused = plan_of(out, ScheduleMode::Default);
    check(fused.stages.size() == 1, "the fused fixture is one stage");
    const bool epilogue = fused.stages[0].compute != fused.stages[0].value;
    if (epilogue) {
      rejects([&] { reduction_tile(fused.stages[0]); }, "a reduction tile of a fused epilogue");
      continue;
    }
    fused.stages[0].schedule = reduction_tile(fused.stages[0]);
    rejects([&] { validate_plan(fused, genType::CUDA); }, "a reduction tile of a fused producer");
    rejects([&] { generate_cuda(fused, "tile"); }, "the CUDA renderer on a reduction tile of a fused producer");
  }
  rejects([&] { reduction_tile(stage, 1); }, "a reduction tile of one output to a block");
  rejects([&] { reduction_tile(stage, 2048); }, "a reduction tile of 2048 threads");
  rejects([&] { reduction_tile(stage, 64, 1); }, "a reduction tile in chunks of one term");

  stage.schedule = reduction_tile(stage);
  const LoopNest nest = loop_nest(stage);
  check(nest.axes == std::vector<Axis>{{AxisKind::Loop, 64, 2}, {AxisKind::Local, 1, 64},
                                       {AxisKind::Reduce, 32, 2}, {AxisKind::Shared, 1, 32}} &&
            nest.outputs == 65 && nest.positions == 128 && nest.steps == 40 &&
            nest.pads == std::vector<PaddedDigit>{{1, 128, 65}} && nest.threads() == 64 &&
            nest.shared_steps() == 32 && nest.lanes() == 1 && nest.partials() == 1 && nest.tail == 0,
        "a reduction tile's nest");
  validate_plan(plan, genType::CUDA, SumOrder::Strict);
  check(!reassociates(stage) && reordered_terms(plan, 0) == 0, "a reduction tile keeps the scalar order");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::WGSL})
    rejects([&] { validate_plan(plan, backend); },
            "a reduction tile on backend " + std::to_string(static_cast<int>(backend)));
  const auto launch = generate_cuda(plan, "tile").launches.at(0);
  check(launch.grid_x == 2 && launch.block_x == 64 && launch.shared_bytes == 64 * 32 * sizeof(float) &&
            launch.output_numel == 65 && launch.schedule == stage.schedule,
        "a reduction tile launches a block of 64 threads per 64 outputs with its tile shared");

  auto bound = [](const IOpPtr &loop) { return std::get<int>(loop->src[0]->arg); };
  auto count = [](const Linearizer &l, Op op) {
    const auto &s = l.stage_specs.at(0);
    size_t n = 0;
    for (size_t i = s.instruction_begin; i < s.instruction_end; i++) n += l.iops[i]->op == op;
    return n;
  };
  auto stores = [](const Linearizer &l, bool shared) {
    const auto &s = l.stage_specs.at(0);
    size_t n = 0;
    for (size_t i = s.instruction_begin; i < s.instruction_end; i++)
      n += l.iops[i]->op == Op::STORE && (l.iops[i]->src[0]->op == Op::DEFINE_SHARED) == shared;
    return n;
  };
  {
    Linearizer whole;
    whole.linearize(plan, genType::CUDA);
    validate_stages(whole, "tile");
    const auto &s = whole.stage_specs.at(0);
    check(s.loops.size() == 2 && s.local == 1 && bound(s.loops[0]) == 2 && bound(s.loops[1]) == 64 &&
              s.iterations == 128 && s.output_numel == 65,
          "a reduction tile's stage loops are its blocks and its local digit");
    const IOpPtr *output = nullptr;
    for (size_t i = s.instruction_begin; i < s.instruction_end; i++)
      if (whole.iops[i]->op == Op::STORE && whole.iops[i]->src[0]->op != Op::DEFINE_SHARED)
        output = &whole.iops[i];
    check(s.dealt.empty() && stores(whole, true) == 2 * 32 && stores(whole, false) == 1 && output &&
              (*output)->src.size() == 4 && s.shared_steps.size() == 2 && bound(s.shared_steps[0]) == 32 &&
              bound(s.shared_steps[1]) == 8 && s.shared_floats == 2048 && count(whole, Op::DEFINE_SHARED) == 1 &&
              count(whole, Op::BARRIER) == 4 && count(whole, Op::DEFINE_ACC) == 1 && count(whole, Op::DIV) == 1,
          "a reduction tile copies each chunk's tile and adds its steps in one accumulator");
  }
  auto wide = plan_of(sum(t({128, 250}), {1}));
  wide.stages.at(0).schedule = reduction_tile(wide.stages[0], 64, 100);
  Linearizer lin;
  lin.linearize(wide, genType::CUDA);
  validate_stages(lin, "tile");
  const auto &spec = lin.stage_specs.at(0);
  check(spec.dealt.size() == 1 && bound(spec.dealt[0]) == 6400 && stores(lin, true) == 1 + 50 &&
            spec.shared_steps.size() == 2 && bound(spec.shared_steps[0]) == 100 &&
            bound(spec.shared_steps[1]) == 50 && spec.shared_floats == 6400 && count(lin, Op::BARRIER) == 4 &&
            count(lin, Op::INDEX) == 0,
        "a block that copies more than its threads' own instructions deals its tile in a loop");
  auto nth = [](Linearizer &l, Op op, size_t skip, bool shared_store = false) {
    for (auto &u : l.iops)
      if (u->op == op && (!shared_store || u->src[0]->op == Op::DEFINE_SHARED) && skip-- == 0)
        return u;
    throw std::logic_error("the reduction tile fixture has no such instruction");
  };
  auto blank = [](const IOpPtr &u) {
    u->op = Op::CONST;
    u->dtype = Dtype::FLOAT;
    u->arg = 0.0f;
    u->src.clear();
  };
  auto insert_before = [](Linearizer &l, const IOpPtr &before, const IOpPtr &u) {
    l.iops.insert(std::find(l.iops.begin(), l.iops.end(), before), u);
    l.stage_specs[0].instruction_end++;
    for (size_t i = 0; i < l.iops.size(); i++) l.iops[i]->id = static_cast<int>(i);
  };
  using Mutation = std::function<void(Linearizer &)>;
  const std::pair<const char *, Mutation> broken[] = {
      {"a shared array one float short", [&](Linearizer &l) { nth(l, Op::DEFINE_SHARED, 0)->arg = 6399; }},
      {"no barrier between the copies and the steps", [&](Linearizer &l) { blank(nth(l, Op::BARRIER, 0)); }},
      {"no barrier before the next chunk's copies", [&](Linearizer &l) { blank(nth(l, Op::BARRIER, 1)); }},
      {"no barrier before the last chunk's steps", [&](Linearizer &l) { blank(nth(l, Op::BARRIER, 2)); }},
      {"a tile nobody copies", [&](Linearizer &l) { blank(nth(l, Op::STORE, 0, true)); }},
      {"a tile copied in part", [&](Linearizer &l) {
         auto fewer = std::make_shared<IOp>();
         fewer->op = Op::CONST;
         fewer->dtype = Dtype::INT;
         fewer->arg = 6336;
         const IOpPtr f = l.stage_specs[0].dealt.at(0);
         insert_before(l, f, fewer);
         f->src[0] = fewer;
       }},
      {"a chunk's steps dealt among the threads",
       [](Linearizer &l) { l.stage_specs[0].dealt.push_back(l.stage_specs[0].shared_steps[0]); }},
      {"a copy indexed by the loop over blocks",
       [&](Linearizer &l) { nth(l, Op::STORE, 0, true)->src[1] = l.stage_specs[0].loops[0]; }},
      {"a term read at the loop over blocks", [&](Linearizer &l) {
         for (auto &u : l.iops)
           if (u->op == Op::LOAD && u->src[0]->op == Op::DEFINE_SHARED) {
             u->src[1] = l.stage_specs[0].loops[0];
             return;
           }
         throw std::logic_error("the reduction tile fixture reads no shared term");
       }},
      {"a dealt loop that starts at 1", [](Linearizer &l) { l.stage_specs[0].dealt.at(0)->arg = 1; }},
      {"shared floats the descriptor does not count", [](Linearizer &l) { l.stage_specs[0].shared_floats = 0; }},
      {"a shared tile in a stage without blocks", [](Linearizer &l) { l.stage_specs[0].local = 0; }},
  };
  for (const auto &[name, mutate] : broken) {
    Linearizer bad;
    bad.linearize(wide, genType::CUDA);
    validate_stages(bad, "tile");
    mutate(bad);
    rejects([&] { validate_stages(bad, "tile"); }, std::string("a reduction tile with ") + name);
  }
  {
    Linearizer bad;
    bad.linearize(plan, genType::CUDA);
    for (auto &u : bad.iops)
      if (u->op == Op::STORE && u->src[0]->op != Op::DEFINE_SHARED) u->src.resize(3);
    rejects([&] { validate_stages(bad, "tile"); }, "a padded reduction tile whose store has no mask");
  }
}
static void padded_plans() {
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  ComputationGraph graph;
  auto plan_of = [&](const TensorPtr &out, genType backend) {
    return plan_stages(graph.lower(out), backend, ScheduleMode::Baseline);
  };
  auto with = [](std::vector<Transform> transforms) {
    StageSchedule s;
    s.transforms = std::move(transforms);
    return s;
  };
  using T = TransformKind;
  using S = std::vector<Transform>;
  auto plan = plan_of(matmul(t({520, 500}), t({500, 517})), genType::CUDA);
  StagePlan &stage = plan.stages.at(0);
  check(shared_tile(stage, 4).transforms ==
                S{{T::Split, 0, 517}, {T::Pad, 1, 64}, {T::Pad, 0, 64}, {T::Local, 0, 16}, {T::Unroll, 0, 4},
                  {T::Local, 3, 16}, {T::Unroll, 3, 4}, {T::Share, 6, 16}} &&
            schedule_text(shared_tile(stage, 4)) ==
                "split(0,517)+pad(1,64)+pad(0,64)+local(0,16)+unroll(0,4)+local(3,16)+unroll(3,4)+share(6,16)",
        "a tile pads the rows and columns it does not divide");
  check(shared_tile(plan_of(matmul(t({100, 40}), t({40, 64})), genType::CUDA).stages.at(0), 1).transforms ==
            S{{T::Split, 0, 64}, {T::Pad, 0, 16}, {T::Local, 0, 16}, {T::Local, 2, 16}, {T::Share, 4, 16}},
        "a tile that divides N pads M alone");
  check(shared_tile(plan_of(matmul(t({64, 40}), t({40, 100})), genType::CUDA).stages.at(0), 2).transforms ==
            S{{T::Split, 0, 100}, {T::Pad, 1, 32}, {T::Local, 0, 16}, {T::Unroll, 0, 2}, {T::Local, 3, 16},
              {T::Unroll, 3, 2}, {T::Share, 6, 16}},
        "a tile that divides M pads N alone");
  check(shared_tile(plan_of(matmul(t({3, 20, 7}), t({7, 70})), genType::CUDA).stages.at(0), 1).transforms ==
            S{{T::Split, 0, 1400}, {T::Split, 1, 70}, {T::Pad, 2, 16}, {T::Pad, 1, 16}, {T::Local, 1, 16},
              {T::Local, 3, 16}, {T::Share, 5, 16}},
        "a batch pads each matrix's rows and columns");
  check(shared_tile(plan_of(matmul(t({5, 3}), t({3, 2})), genType::CUDA).stages.at(0), 4).transforms ==
            S{{T::Split, 0, 2}, {T::Pad, 1, 64}, {T::Pad, 0, 64}, {T::Local, 0, 16}, {T::Unroll, 0, 4},
              {T::Local, 2, 16}, {T::Unroll, 2, 4}, {T::Share, 4, 16}},
        "an output smaller than a tile pads to one block");
  for (int lanes : {0, 9})
    rejects([&] { shared_tile(stage, lanes); }, "a shared tile of " + std::to_string(lanes) + " lanes");
  rejects([&] { shared_tile(plan_of(matmul(t({1, 40}), t({40, 64})), genType::CUDA).stages.at(0), 1); },
          "a shared tile of one row");
  rejects([&] { shared_tile(plan_of(matmul(t({64, 40}), t({40, 1})), genType::CUDA).stages.at(0), 1); },
          "a shared tile of one column");

  stage.schedule = shared_tile(stage, 4);
  validate_plan(plan, genType::CUDA, SumOrder::Strict);
  check(!reassociates(stage), "a padded tile keeps the scalar order");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::WGSL})
    rejects([&] { validate_plan(plan, backend); },
            "a padded tile on backend " + std::to_string(static_cast<int>(backend)));
  const auto launch = generate_cuda(plan, "tile").launches.at(0);
  check(launch.grid_x == 81 && launch.block_x == 256 && launch.shared_bytes == 2 * 1024 * sizeof(float) &&
            launch.output_numel == 520 * 517,
        "a padded tile launches a block per tile of the padded output");
  auto bound = [](const IOpPtr &loop) { return std::get<int>(loop->src[0]->arg); };
  {
    Linearizer lin;
    lin.linearize(plan, genType::CUDA);
    validate_stages(lin, "tile");
    const auto &spec = lin.stage_specs.at(0);
    size_t stores = 0, copies = 0, selects = 0;
    std::set<const IOp *> columns, rows;
    bool masked = true, selected = true;
    for (size_t i = spec.instruction_begin; i < spec.instruction_end; i++) {
      const IOp &u = *lin.iops[i];
      selects += u.op == Op::INDEX;
      if (u.op != Op::STORE)
        continue;
      if (u.src[0]->op == Op::DEFINE_SHARED) {
        ++copies;
        std::vector<const IOp *> pending{u.src[2]->src[1].get()};
        bool found = false;
        while (!pending.empty()) {
          const IOp *x = pending.back();
          pending.pop_back();
          found = found || x->op == Op::INDEX;
          for (const auto &operand : x->src) pending.push_back(operand.get());
        }
        selected = selected && u.src[2]->op == Op::LOAD && found;
        continue;
      }
      ++stores;
      masked = masked && u.src.size() == 5 && u.src[3]->op == Op::INDEX && std::get<int>(u.src[3]->arg) == 517 &&
               u.src[4]->op == Op::INDEX && std::get<int>(u.src[4]->arg) == 520;
      if (u.src.size() == 5) {
        columns.insert(u.src[3].get());
        rows.insert(u.src[4].get());
      }
    }
    check(spec.loops.size() == 4 && spec.local == 2 && bound(spec.loops[0]) == 9 && bound(spec.loops[1]) == 9 &&
              bound(spec.loops[2]) == 16 && bound(spec.loops[3]) == 16 && spec.iterations == 81 * 256 &&
              spec.output_numel == 520 * 517,
          "a padded tile's stage loops are the blocks of the padded output and two local digits");
    check(stores == 16 && masked && columns.size() == 4 && rows.size() == 4,
          "each lane's store is masked by its column's and its row's INDEX");
    check(copies == 16 && selected && selects == 8 + 8 + 2 * 8 && spec.dealt.empty() &&
              spec.shared_floats == 2048,
          "each copy into a padded tile loads through an INDEX");
  }
  {
    auto rows_only = plan_of(matmul(t({100, 40}), t({40, 64})), genType::CUDA);
    rows_only.stages.at(0).schedule = shared_tile(rows_only.stages.at(0), 1);
    Linearizer lin;
    lin.linearize(rows_only, genType::CUDA);
    validate_stages(lin, "tile");
    const auto &spec = lin.stage_specs.at(0);
    size_t selects = 0, operands = 0;
    for (size_t i = spec.instruction_begin; i < spec.instruction_end; i++) {
      selects += lin.iops[i]->op == Op::INDEX;
      if (lin.iops[i]->op == Op::STORE && lin.iops[i]->src[0]->op == Op::DEFINE_GLOBAL)
        operands = lin.iops[i]->src.size();
    }
    check(operands == 4 && selects == 1 + 1 + 2 + 1 && spec.dealt.empty() && spec.iterations == 7 * 4 * 256 && generate_cuda(rows_only, "tile").launches.at(0).grid_x == 28,
          "a tile padded along M selects rows only");
  }
  stage.schedule = {};

  auto sum_plan = plan_of(t({6, 10}) + t({6, 10}), genType::CUDA);
  const StageSchedule blocks = with({{T::Split, 0, 10}, {T::Pad, 1, 16}, {T::Pad, 0, 4}, {T::Local, 0, 4},
                                     {T::Local, 2, 16}});
  sum_plan.stages.at(0).schedule = blocks;
  validate_plan(sum_plan, genType::CUDA);
  const auto sum_launch = generate_cuda(sum_plan, "padded").launches.at(0);
  check(sum_launch.grid_x == 2 && sum_launch.block_x == 64 && sum_launch.shared_bytes == 0 &&
            sum_launch.output_numel == 60,
        "a padded elementwise stage launches the blocks of its padded output");
  sum_plan.stages[0].schedule = with({{T::Pad, 0, 256}});
  check(generate_cuda(sum_plan, "padded").launches.at(0).grid_x == 1 &&
            loop_nest(sum_plan.stages[0]).positions == 256,
        "a pad alone runs the padded positions in the default blocks");
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::WGSL}) {
    auto other = plan_of(t({6, 10}) + t({6, 10}), backend);
    other.stages.at(0).schedule = with({{T::Pad, 0, 256}});
    rejects([&] { validate_plan(other, backend); },
            "a padded axis on backend " + std::to_string(static_cast<int>(backend)));
  }
  auto tree = plan_of(sum(t({15, 2048}), {1}), genType::CUDA);
  tree.stages.at(0).schedule = with({{T::Group, 1, 32}});
  validate_plan(tree, genType::CUDA);
  tree.stages[0].schedule = with({{T::Pad, 0, 4}, {T::Group, 1, 32}});
  rejects([&] { validate_plan(tree, genType::CUDA); }, "a padded tree");
  auto batch = plan_of(matmul(t({3, 16, 8}), t({8, 16})), genType::CUDA);
  batch.stages.at(0).schedule = with({{T::Split, 0, 256}, {T::Pad, 0, 2}, {T::Local, 1, 256}, {T::Share, 2, 8}});
  rejects([&] { generate_cuda(batch, "tile"); }, "a shared chunk with a padded batch axis");
  batch.stages[0].schedule = with({{T::Split, 0, 256}, {T::Pad, 0, 2}, {T::Local, 1, 256}});
  check(generate_cuda(batch, "tile").launches.at(0).grid_x == 4, "blocks without a shared chunk pad any axis");

  auto lanes_plan = plan_of(matmul(t({5, 7}), t({7, 6})), genType::CUDA);
  lanes_plan.stages.at(0).schedule = with({{T::Split, 0, 6}, {T::Pad, 1, 4}, {T::Unroll, 1, 4}});
  check(generate_cuda(lanes_plan, "lanes").launches.at(0).grid_x == 1 &&
            loop_nest(lanes_plan.stages[0]).positions == 40 && loop_nest(lanes_plan.stages[0]).lanes() == 4,
        "lanes divide a padded axis");

  sum_plan.stages[0].schedule = blocks;
  auto make = [](Op op, Dtype dtype, std::vector<IOpPtr> src, int arg = 0) {
    auto u = std::make_shared<IOp>();
    u->op = op;
    u->dtype = dtype;
    u->src = std::move(src);
    u->arg = arg;
    return u;
  };
  auto insert = [](Linearizer &l, const IOpPtr &before, std::vector<IOpPtr> ops) {
    l.iops.insert(std::find(l.iops.begin(), l.iops.end(), before), ops.begin(), ops.end());
    l.stage_specs[0].instruction_end += ops.size();
    for (size_t i = 0; i < l.iops.size(); i++) l.iops[i]->id = static_cast<int>(i);
  };
  auto integer = [&](int value) { return make(Op::CONST, Dtype::INT, {}, value); };
  auto binary = [&](Op op, const IOpPtr &x, const IOpPtr &y) { return make(op, Dtype::INT, {x, y}); };
  auto stores_of = [](Linearizer &l) {
    std::vector<IOpPtr> stores;
    for (auto &u : l.iops)
      if (u->op == Op::STORE && u->src[0]->op == Op::DEFINE_GLOBAL) stores.push_back(u);
    return stores;
  };
  auto load_of = [](Linearizer &l) {
    for (auto &u : l.iops)
      if (u->op == Op::LOAD) return u;
    throw std::logic_error("the fixture has no LOAD");
  };
  auto unselected = [&](Linearizer &l, const IOpPtr &before) {
    const IOpPtr store = stores_of(l).at(0);
    auto ten = integer(10);
    auto row = binary(Op::IMUL, store->src[4]->src[0], ten);
    auto index = binary(Op::IADD, store->src[3]->src[0], row);
    insert(l, before, {ten, row, index});
    return index;
  };
  auto select = [&](Linearizer &l, const IOpPtr &digit, int bound, int start = 0) {
    auto from = integer(start);
    auto index = make(Op::INDEX, Dtype::INT, {digit, from}, bound);
    insert(l, stores_of(l).at(0), {from, index});
    return index;
  };
  {
    Linearizer lin;
    lin.linearize(sum_plan, genType::CUDA);
    validate_stages(lin, "padded");
    const auto &spec = lin.stage_specs.at(0);
    const IOpPtr store = stores_of(lin).at(0);
    check(stores_of(lin).size() == 1 && store->src.size() == 5 && spec.loops.size() == 3 && spec.local == 2 &&
              spec.iterations == 128 && spec.output_numel == 60 &&
              std::get<int>(store->src[3]->arg) == 10 && store->src[3]->src[0] == spec.loops[2] &&
              std::get<int>(store->src[4]->arg) == 6 && load_of(lin)->src[1] == store->src[1],
          "a padded stage stores and loads at the position its INDEXes select");
    for (const char *renderer : {"C", "LLVM", "x86"}) {
      const std::string name = renderer;
      std::string message;
      try {
        if (name == "C") CodegenC().generate(lin, "padded");
        else if (name == "LLVM") CodegenLLVM().generate(lin, "padded");
        else CodegenX86().generate(lin, "padded");
      } catch (const std::invalid_argument &e) {
        message = e.what();
      }
      check(message.find("masked STORE") != std::string::npos, name + " renders no masked STORE: " + message);
    }
  }
  using Mutation = std::function<void(Linearizer &)>;
  struct Broken { const char *name, *message; Mutation mutate; };
  const char *once = "do not write each element", *operand = "mask operand must be an INDEX";
  const Broken broken[] = {
      {"a store that only its column masks", once, [&](Linearizer &l) { stores_of(l).at(0)->src.pop_back(); }},
      {"a store without masks", once, [&](Linearizer &l) { stores_of(l).at(0)->src.resize(3); }},
      {"a mask of fewer columns than the index selects", once,
       [&](Linearizer &l) {
         const IOpPtr store = stores_of(l).at(0);
         store->src[3] = select(l, store->src[3]->src[0], 9);
       }},
      {"a store that selects and masks 9 of 10 columns", once,
       [&](Linearizer &l) { stores_of(l).at(0)->src[3]->arg = 9; }},
      {"a store that selects 11 of 10 columns", "spans",
       [&](Linearizer &l) { stores_of(l).at(0)->src[3]->arg = 11; }},
      {"a mask on a loop another digit reads", once,
       [&](Linearizer &l) {
         stores_of(l).at(0)->src.push_back(select(l, l.stage_specs[0].loops[1], 2));
       }},
      {"the same mask twice", once,
       [&](Linearizer &l) { stores_of(l).at(0)->src.push_back(stores_of(l).at(0)->src[4]); }},
      {"a padded digit that is no mixed radix", once,
       [&](Linearizer &l) {
         const IOpPtr store = stores_of(l).at(0);
         auto two = integer(2);
         auto block = binary(Op::IMUL, l.stage_specs[0].loops[0], two);
         auto digit = binary(Op::IADD, block, l.stage_specs[0].loops[1]);
         insert(l, store->src[4], {two, block, digit});
         store->src[4]->src[0] = digit;
       }},
      {"a masked store at the unselected position", "spans",
       [&](Linearizer &l) {
         const IOpPtr store = stores_of(l).at(0);
         store->src[1] = unselected(l, store);
       }},
      {"a load at the unselected position", "spans",
       [&](Linearizer &l) {
         const IOpPtr load = load_of(l);
         load->src[1] = unselected(l, load);
       }},
      {"a mask that is a loop index", operand,
       [&](Linearizer &l) { stores_of(l).at(0)->src[3] = l.stage_specs[0].loops[2]; }},
      {"a mask that selects from 1", operand,
       [&](Linearizer &l) {
         const IOpPtr store = stores_of(l).at(0);
         store->src[3] = select(l, store->src[3]->src[0], 10, 1);
       }},
  };
  for (const auto &b : broken) {
    Linearizer bad;
    bad.linearize(sum_plan, genType::CUDA);
    validate_stages(bad, "padded");
    b.mutate(bad);
    std::string message;
    try {
      validate_stages(bad, "padded");
    } catch (const std::exception &e) {
      message = e.what();
    }
    check(message.find(b.message) != std::string::npos, std::string(b.name) + " is rejected: " + message);
  }
  const Broken broken_lanes[] = {
      {"one lane without its mask", once, [&](Linearizer &l) { stores_of(l).at(3)->src.resize(3); }},
      {"a lane masked by another lane's column", once,
       [&](Linearizer &l) { stores_of(l).at(3)->src[3] = stores_of(l).at(1)->src[3]; }},
      {"a lane that stores at another lane's column", once,
       [&](Linearizer &l) {
         stores_of(l).at(3)->src[1] = stores_of(l).at(1)->src[1];
         stores_of(l).at(3)->src[3] = stores_of(l).at(1)->src[3];
       }},
  };
  for (const auto &b : broken_lanes) {
    Linearizer bad;
    bad.linearize(lanes_plan, genType::CUDA);
    validate_stages(bad, "lanes");
    check(stores_of(bad).size() == 4 && stores_of(bad).at(3)->src.size() == 4, "each lane has its mask");
    b.mutate(bad);
    std::string message;
    try {
      validate_stages(bad, "lanes");
    } catch (const std::exception &e) {
      message = e.what();
    }
    check(message.find(b.message) != std::string::npos, std::string(b.name) + " is rejected: " + message);
  }
  const Broken broken_tile[] = {
      {"a masked copy into a shared tile", "is masked",
       [&](Linearizer &l) {
         IOpPtr copy;
         for (auto &u : l.iops)
           if (!copy && u->op == Op::STORE && u->src[0]->op == Op::DEFINE_SHARED) copy = u;
         copy->src.push_back(stores_of(l).at(0)->src[3]);
       }},
      {"a copy that loads the unselected row", "spans",
       [&](Linearizer &l) {
         IOpPtr copy;
         for (auto &u : l.iops)
           if (!copy && u->op == Op::STORE && u->src[0]->op == Op::DEFINE_SHARED) copy = u;
         IOpPtr chosen;
         std::vector<IOpPtr> pending{copy->src[2]->src[1]};
         while (!pending.empty()) {
           const IOpPtr x = pending.back();
           pending.pop_back();
           if (x->op == Op::INDEX) chosen = x;
           pending.insert(pending.end(), x->src.begin(), x->src.end());
         }
         for (auto &user : l.iops)
           for (auto &x : user->src)
             if (x == chosen) x = chosen->src[0];
       }},
  };
  auto tile_plan = plan_of(matmul(t({100, 40}), t({40, 64})), genType::CUDA);
  tile_plan.stages.at(0).schedule = shared_tile(tile_plan.stages.at(0), 1);
  for (const auto &b : broken_tile) {
    Linearizer bad;
    bad.linearize(tile_plan, genType::CUDA);
    validate_stages(bad, "tile");
    b.mutate(bad);
    std::string message;
    try {
      validate_stages(bad, "tile");
    } catch (const std::exception &e) {
      message = e.what();
    }
    check(message.find(b.message) != std::string::npos, std::string(b.name) + " is rejected: " + message);
  }
}

static void tree_tampering() {
  HostRandom rng(13);
  auto t = [&](std::vector<int> shape) {
    auto h = host_random(rng, shape);
    return std::make_shared<Tensor>(h.shape, h.values);
  };
  ComputationGraph graph;
  auto a = t({9, 33}), b = t({33, 13}), rows = t({4096, 40});
  auto root = graph.lower(sum(matmul(a, b), {1}) + sum((max)(rows, {1})));
  auto base = plan_stages(root, genType::CUDA, ScheduleMode::Baseline);
  size_t reduce = 0, wide = 0, matmul_stage = 0;
  for (size_t i = 0; i < base.stages.size(); ++i) {
    const auto &c = base.stages[i].compute;
    if (!c) continue;
    if (c->op == Op::MATMUL) matmul_stage = i;
    else if (checked_numel(c->shape) == 4096) wide = i;
    else reduce = i;
  }
  using SK = ScheduleKind;
  auto groups = [](std::initializer_list<int> amounts) {
    StageSchedule s;
    for (int amount : amounts) s.transforms.push_back({TransformKind::Group, 1, amount});
    return s;
  };
  check(tree_reduction_schedule(32) == groups({32}) && tree_reduction_schedule(64) == groups({32, 2}) &&
            tree_reduction_schedule(1024) == groups({32, 32}) &&
            tree_reduction_schedule(128, 4) == groups({32, 4, 4}),
        "a tree groups a warp's lanes, then warps, then blocks");
  rejects([] { tree_reduction_schedule(32, 2); }, "one-warp tree split across blocks");
  for (auto [threads, blocks] : {std::pair{16, 1}, {48, 1}, {65, 1}, {2048, 1}, {0, 1}, {-64, 1},
                                 {64, 0}, {64, -1}, {64, 3}, {64, 64}})
    rejects([=] { tree_reduction_schedule(threads, blocks); },
            "a tree of " + std::to_string(threads) + " threads in " + std::to_string(blocks) + " blocks");
  auto fielded = [&](StageSchedule s, int StageSchedule::*field, int value) {
    s.*field = value;
    return s;
  };
  struct Tamper { const char *name; size_t stage; StageSchedule s; };
  const Tamper bad[] = {
    {"16 lanes", reduce, groups({16})},
    {"48 lanes", reduce, groups({48})},
    {"64 lanes in one group", reduce, groups({64})},
    {"2048 lanes", reduce, groups({32, 64})},
    {"3 warps", reduce, groups({32, 3})},
    {"one warp of warps", reduce, groups({32, 1})},
    {"3 blocks", reduce, groups({32, 2, 3})},
    {"64 blocks", reduce, groups({32, 2, 64})},
    {"a fourth group", reduce, groups({32, 2, 2, 2})},
    {"groups of the output axis", reduce, {SK::Scalar, 0, {{TransformKind::Group, 0, 32}}}},
    {"groups with lanes", reduce,
     {SK::Scalar, 0, {{TransformKind::Unroll, 0, 3}, {TransformKind::Group, 2, 32}}}},
    {"row threads", reduce, fielded(groups({32, 2}), &StageSchedule::row_threads, 64)},
    {"split over 65536 slots", wide, tree_reduction_schedule(1024, 32)},
    {"tree matmul", matmul_stage, tree_reduction_schedule(64)},
    {"tiled reduction with a group", reduce,
     {SK::Scalar, 0, {{TransformKind::Pad, 0, 64}, {TransformKind::Local, 0, 64},
                      {TransformKind::Share, 1, 32}, {TransformKind::Group, 1, 32}}}},
    {"blocks of a matmul with a group", matmul_stage,
     {SK::Scalar, 0, {{TransformKind::Local, 0, 2}, {TransformKind::Group, 2, 32}}}},
  };
  for (const auto &b : bad) {
    auto good = base, forced = base;
    forced.stages[b.stage].schedule = b.s;
    accepted_and_rejected(good, forced, genType::CUDA, std::string("tree tamper ") + b.name);
  }
  for (const auto &s : {tree_reduction_schedule(32), tree_reduction_schedule(1024, 32)}) {
    auto good = base;
    good.stages[reduce].schedule = s;
    validate_plan(good, genType::CUDA);
    generate_cuda(good, "tree");
  }
  auto wide_split = base;
  wide_split.stages[wide].schedule = tree_reduction_schedule(1024, 16);
  validate_plan(wide_split, genType::CUDA);
  ComputationGraph cpu_graph;
  auto cpu = plan_stages(cpu_graph.lower((max)(t({8, 40}), {1})), genType::C, ScheduleMode::Baseline);
  auto tree_on_c = cpu;
  tree_on_c.stages[0].schedule = tree_reduction_schedule(32);
  accepted_and_rejected(cpu, tree_on_c, genType::C, "tree on C");
}

static void one_term_groups() {
  using RK = ReduceKind;
  const char *kind_names[] = {"sum", "mean", "min", "max"};
  auto t = [](std::vector<int> shape) {
    return std::make_shared<Tensor>(shape, std::vector<float>(checked_numel(shape), 1.0f));
  };
  auto group = [](int amount) {
    return StageSchedule{ScheduleKind::Scalar, 0, {{TransformKind::Group, 1, amount}}};
  };
  struct Case { genType backend; std::vector<RK> kinds; std::vector<StageSchedule> schedules; };
  const Case cases[] = {
    {genType::CUDA, {RK::Min, RK::Max, RK::Sum, RK::Mean},
     {tree_reduction_schedule(32), tree_reduction_schedule(64, 2), tree_reduction_schedule(1024, 32)}},
    {genType::WGSL, {RK::Min, RK::Max, RK::Sum, RK::Mean}, {group(64), group(256)}},
    {genType::C, {RK::Sum, RK::Mean}, {group(2), group(64)}},
    {genType::LLVM, {RK::Sum, RK::Mean}, {group(2), group(64)}},
  };
  for (const auto &c : cases)
    for (RK kind : c.kinds)
      for (const auto &[shape, axes] : {std::pair{std::vector<int>{8, 1}, std::vector<int>{1}},
                                        {std::vector<int>{8, 1, 1}, std::vector<int>{1, 2}},
                                        {std::vector<int>{8, 2}, std::vector<int>{1}}}) {
        const bool one = shape.back() == 1;
        const std::string tag = std::string(backend_label(c.backend)) + " " + kind_names[int(kind)] + " over " +
                                shape_to_str(shape);
        ComputationGraph graph;
        const auto base = plan_stages(graph.lower(reduce(t(shape), kind, axes, false)), c.backend,
                                      ScheduleMode::Baseline);
        for (const auto &s : c.schedules) {
          auto forced = base;
          forced.stages.at(0).schedule = s;
          GenerateOptions options{c.backend};
          if (!one) {
            validate_plan(forced, c.backend);
            kernel_detail::render_plan(forced, options);
            continue;
          }
          const std::string message = rejects([&] { validate_plan(forced, c.backend); }, tag);
          check(message.find("a reduction of 1 step") != std::string::npos, tag + " names the step count: " + message);
          rejects([&] { kernel_detail::render_plan(forced, options); }, "renderer " + tag);
        }
        if (one && c.backend != genType::WGSL)
          for (auto sums : {SumOrder::Strict, SumOrder::Reordered})
            for (const auto &move : schedule_moves(base, 0, c.backend, sums))
              check(!groups_steps(move), tag + " has no grouped move");
      }
}

static void matmul_views() {
  auto input = [](std::vector<int> shape) {
    const auto n = checked_numel(shape);
    return std::make_shared<Tensor>(std::move(shape), std::vector<float>(n, 1.0f));
  };
  auto copies = [](const KernelPlan &plan) {
    return (size_t)std::count_if(plan.stages.begin(), plan.stages.end(), [](const auto &stage) {
      return stage.value->op == Op::RESHAPE || stage.value->op == Op::PERMUTE;
    });
  };
  auto tiles = [](const KernelPlan &plan) {
    return (size_t)std::count_if(plan.stages.begin(), plan.stages.end(), [](const auto &stage) {
      return cuda_tile_of(stage) != 0;
    });
  };
  auto q = input({33, 34}), k = input({40, 34}), v = input({40, 36}), flat = input({34 * 16});
  auto q2 = input({33, 34}), batch = input({31, 2, 17}), w = input({31, 16});
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const std::string tag = std::to_string(int(backend)) + "/" + std::to_string(int(mode));
      const size_t tile = backend == genType::CUDA && mode != ScheduleMode::Baseline;
      ComputationGraph graph;
      auto scores = plan_stages(graph.lower(matmul(q, transpose(k))), backend, mode);
      check(copies(scores) == 1 - tile && tiles(scores) == tile &&
            (!tile || scores.stages[0].read_buffers == std::vector<size_t>{0, 1}),
            tag + " transposed right operand: copied, or read in place by a tile");
      auto left = plan_stages(graph.lower(matmul(transpose(k), v)), backend, mode);
      check(copies(left) == 1 - tile && tiles(left) == tile,
            tag + " transposed left operand: copied, or read in place by a tile");
      for (auto [rows, columns] : {std::pair{31, 40}, {40, 31}, {1, 8}}) {
        auto small = plan_stages(graph.lower(matmul(input({rows, 34}), transpose(input({columns, 34})))),
                                 backend, mode);
        check(copies(small) == 1 && tiles(small) == 0,
              tag + " " + std::to_string(rows) + "x" + std::to_string(columns) +
                  " output keeps its copy and scalar matmul");
      }
      auto boundary = plan_stages(graph.lower(matmul(input({32, 34}), transpose(input({32, 34})))),
                                  backend, mode);
      check(copies(boundary) == 1 - tile && tiles(boundary) == tile,
            tag + " 32x32 output reads its transposed operand in place");
      auto reshaped = plan_stages(graph.lower(matmul(q, reshape(flat, {34, 16}))), backend, mode);
      check(copies(reshaped) == 0 && tiles(reshaped) == 0,
            tag + " reshaped right operand read in place without a tile");
      if (backend == genType::LLVM && mode == ScheduleMode::Default)
        check(is_cpu_block(reshaped.stages.back().schedule),
              tag + " CPU output block reads a reshaped operand in place");
      auto expression = plan_stages(graph.lower(matmul(q, transpose(k * tensor(2.0f)))), backend, mode);
      check(copies(expression) == 1 && tiles(expression) == 0,
            tag + " expression under a view keeps its copy and scalar matmul");
      auto keys = transpose(k);
      auto shared = plan_stages(graph.lower(matmul(q, keys) + matmul(q2, keys)), backend, mode);
      check(copies(shared) == 1 && tiles(shared) == 0,
            tag + " shared transposed operand keeps its copy and scalar matmuls");
      auto batched = plan_stages(graph.lower(matmul(permute(batch, {1, 2, 0}), w)), backend, mode);
      check(copies(batched) == 1 && tiles(batched) == 0,
            tag + " batched matmul keeps its copy and scalar schedule");
    }

  {
    ComputationGraph graph;
    auto wide = plan_stages(graph.lower(matmul(input({1, 8192}), transpose(input({8, 8192})))),
                            genType::CUDA, ScheduleMode::Default);
    check(wide.stages.size() == 2 && copies(wide) == 1 && tiles(wide) == 0 &&
          wide.stages[1].schedule == StageSchedule{},
          "1x8192 by transpose(8x8192) keeps its copy and stays scalar");
  }

  auto query = input({256, 256}), key = input({256, 256});
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    ComputationGraph graph;
    auto scores = plan_stages(graph.lower(matmul(query, transpose(key))), genType::CUDA, mode);
    const size_t tile = mode != ScheduleMode::Baseline;
    check(scores.stages.size() == 2 - tile && copies(scores) == 1 - tile &&
          tiles(scores) == tile, "attention N=256 QK^T tiles over K in place outside Baseline");
    GenerateOptions options{genType::CUDA};
    options.schedule = mode;
    auto forest = program_detail::plan_program({matmul(query, transpose(key)), key * tensor(2.0f)}, options);
    program_detail::validate_program(forest);
    size_t program_tiles = 0, program_copies = 0;
    for (const auto &stage : forest.stages) {
      program_tiles += tiles(stage.kernel.plan);
      program_copies += copies(stage.kernel.plan);
    }
    check(forest.stages.size() == 3 - tile && program_copies == 1 - tile &&
          program_tiles == tile, "program plan tiles QK^T over K in place outside Baseline");
  }

  auto heads = [&](const std::shared_ptr<Tensor> &x) { return permute(reshape(x, {256, 4, 64}), {1, 0, 2}); };
  auto xq = input({256, 256}), xk = input({256, 256}), xv = input({256, 256}), probs = input({4, 256, 256});
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const std::string tag = std::to_string(int(backend)) + "/" + std::to_string(int(mode));
      const bool tile = backend == genType::CUDA && mode != ScheduleMode::Baseline;
      const bool block = (backend == genType::C || backend == genType::LLVM) && mode != ScheduleMode::Baseline;
      ComputationGraph graph;
      for (const auto &[what, root, views, size] :
           {std::tuple{"QK^T", matmul(heads(xq), transpose(heads(xk))), size_t(2), 64},
            std::tuple{"PV", matmul(probs, heads(xv)), size_t(1), 16}}) {
        auto plan = plan_stages(graph.lower(root), backend, mode);
        const auto &stage = plan.stages.back();
        check(tile ? plan.stages.size() == 1 && copies(plan) == 0 &&
                         stage.read_buffers.size() == 2 && transposed_reads(plan, stage) == views &&
                         cuda_tile_of(stage) == size
                   : copies(plan) == views &&
                         (block ? is_cpu_block(stage.schedule) : stage.schedule == StageSchedule{}),
              tag + " attention " + what + (tile ? " tiles its head views in place" : " copies its head views"));
      }
    }

  auto a = input({512, 512}), b = input({512, 512});
  ComputationGraph graph;
  auto root = graph.lower(matmul(a, transpose(b)));
  auto tiled = plan_stages(root, genType::CUDA, ScheduleMode::Default);
  check(tiled.stages.size() == 1 && cuda_tile_of(tiled.stages[0]) == 64 &&
        block_local(tiled.stages[0].schedule) && tiled.stages[0].read_buffers == std::vector<size_t>{0, 1},
        "CUDA tile reads a transposed right operand in place");
  check(copies(plan_stages(graph.lower(matmul(transpose(a), b)), genType::CUDA,
                           ScheduleMode::Default)) == 0,
        "CUDA tile reads a transposed left operand in place");
  check(copies(plan_stages(root, genType::CUDA, ScheduleMode::Baseline)) == 1,
        "scalar CUDA matmul keeps the copy");
  auto deep = input({4096, 64}), deep_rows = input({64, 4096});
  auto copied = plan_stages(graph.lower(matmul(transpose(deep), deep)), genType::CUDA, ScheduleMode::Default);
  check(copied.stages.size() == 2 && copies(copied) == 1 && cuda_tile_of(copied.stages[1]) == 16,
        "CUDA 64x4096x64 copies its transposed left operand and tiles the copy");
  auto wide_m = plan_stages(graph.lower(matmul(transpose(input({4096, 65})), deep)), genType::CUDA,
                            ScheduleMode::Default);
  check(wide_m.stages.size() == 1 && tiles(wide_m) == 1,
        "CUDA left view with M of 65 and N of 64 is tiled in place");
  for (auto [m, k, n, copied_left] :
       {std::tuple{32, 1024, 32, true}, {32, 512, 32, false}, {128, 1024, 128, true}, {128, 512, 128, false},
        {128, 1024, 127, false}, {64, 32768, 16, true}, {16, 4096, 2048, true}, {784, 128, 128, false},
        {2048, 512, 1024, false}, {128, 4096, 1024, true}, {33, 1024, 33, false}, {16, 1024, 64, false},
        {64, 1024, 32, true}, {64, 512, 32, false}, {64, 65536, 16, false}, {64, 65536, 64, false},
        {32, 65536, 16, true}}) {
    auto plan = plan_stages(graph.lower(matmul(transpose(input({k, m})), input({k, n}))), genType::CUDA,
                            ScheduleMode::Default);
    const std::string name = "CUDA left view " + std::to_string(m) + "x" + std::to_string(k) + "x" +
                             std::to_string(n);
    check(copied_left ? plan.stages.size() == 2 && copies(plan) == 1 && cuda_tile_of(plan.stages[1]) != 0
                      : copies(plan) == 0 || cuda_tile_of(plan.stages.back()) == 0,
          name + (copied_left ? " is copied and the copy tiled" : " is not copied to be tiled"));
  }
  {
    auto x = input({1024, 32}), y = input({1024, 64}), z = input({1024, 64});
    auto shared = transpose(x);
    for (const auto &[what, root] :
         {std::pair{"a shared transpose", matmul(shared, y) + matmul(shared, z)},
          std::pair{"a transposed expression", matmul(transpose(x * x), y)},
          std::pair{"two transposed views, copied together", matmul(transpose(x), transpose(input({16, 1024})))}}) {
      auto plan = plan_stages(graph.lower(root), genType::CUDA, ScheduleMode::Default);
      size_t matmuls = 0, tiled = 0;
      for (const auto &stage : plan.stages)
        if (stage.compute && stage.compute->op == Op::MATMUL)
          ++matmuls, tiled += cuda_tile_of(stage) != 0;
      check(matmuls >= 1 && tiled == 0, std::string("CUDA 32x1024 left operand from ") + what +
                                            " keeps the scalar matmul under the size threshold");
    }
  }
  auto batched_right = plan_stages(graph.lower(matmul(input({4, 64, 256}), transpose(input({4, 64, 256})))),
                                   genType::CUDA, ScheduleMode::Default);
  check(batched_right.stages.size() == 1 && cuda_tile_of(batched_right.stages[0]) == 16,
        "CUDA batched 4x64x256x64 right view is tiled in place under the size threshold");
  auto batched_left = plan_stages(graph.lower(matmul(transpose(input({4, 512, 64})), input({4, 512, 64}))),
                                  genType::CUDA, ScheduleMode::Default);
  check(batched_left.stages.size() == 2 && copies(batched_left) == 1 && tiles(batched_left) == 0,
        "CUDA batched 4x64x512x64 left view alone keeps the copy and the scalar matmul");
  auto heads8 = [&](const std::shared_ptr<Tensor> &x) { return permute(reshape(x, {64, 8, 32}), {1, 0, 2}); };
  auto small_qk = plan_stages(graph.lower(matmul(heads8(input({64, 256})), transpose(heads8(input({64, 256}))))),
                              genType::CUDA, ScheduleMode::Default);
  check(small_qk.stages.size() == 1 && cuda_tile_of(small_qk.stages[0]) == 32,
        "CUDA 8x64x32x64 QK^T over head views takes the 32x32 tile in place under the size threshold");
  auto wide_left = plan_stages(graph.lower(matmul(transpose(input({512, 784})), input({512, 64}))),
                               genType::CUDA, ScheduleMode::Default);
  check(wide_left.stages.size() == 1 && cuda_tile_of(wide_left.stages[0]) == 32,
        "CUDA 784x512x64 left view takes the 32x32 tile in place");
  auto narrow_right = plan_stages(graph.lower(matmul(input({192, 1024}), transpose(input({96, 1024})))),
                                  genType::CUDA, ScheduleMode::Default);
  check(narrow_right.stages.size() == 1 && cuda_tile_of(narrow_right.stages[0]) == 16,
        "CUDA 192x1024x96 right view keeps the 16x16 tile in place");
  auto both = plan_stages(graph.lower(matmul(transpose(deep), transpose(deep_rows))), genType::CUDA,
                          ScheduleMode::Default);
  check(both.stages.size() == 1 && tiles(both) == 1, "CUDA matmul of two transposed views tiles both in place");
  auto shared_right = transpose(deep_rows);
  for (const auto &[what, product, other] :
       {std::tuple{"a transposed expression", matmul(transpose(deep), transpose(deep_rows * deep_rows)), TensorPtr{}},
        std::tuple{"a shared transpose", matmul(transpose(deep), shared_right), matmul(input({64, 4096}), shared_right)}}) {
    auto plan = plan_stages(graph.lower(other ? product + other : product), genType::CUDA, ScheduleMode::Default);
    const auto left_copies = std::count_if(plan.stages.begin(), plan.stages.end(), [](const auto &s) {
      return s.value->op == Op::PERMUTE && s.value->shape == std::vector<int>{64, 4096};
    });
    const auto left_tiles = std::count_if(plan.stages.begin(), plan.stages.end(), [](const auto &s) {
      return s.compute && s.compute->op == Op::MATMUL && s.compute->src[0]->op == Op::PERMUTE && cuda_tile_of(s) == 16;
    });
    check(left_copies == 1 && left_tiles == 1,
          std::string("CUDA left view beside ") + what + " on the right, which is copied, is copied and tiled");
    GenerateOptions options{genType::CUDA};
    auto forest = program_detail::plan_program(other ? std::vector<TensorPtr>{product, other}
                                                     : std::vector<TensorPtr>{product},
                                               options);
    program_detail::validate_program(forest);
  }
  auto right = plan_stages(graph.lower(matmul(deep_rows, transpose(deep_rows))), genType::CUDA,
                           ScheduleMode::Default);
  check(right.stages.size() == 1 && tiles(right) == 1,
        "CUDA 64x4096x64 tiles its transposed right operand in place");
  auto scalar = tiled;
  scalar.stages[0].schedule = {};
  validate_plan(scalar, genType::CUDA);
  validate_plan(scalar, genType::ASM);
  auto blocked = tiled;
  blocked.stages[0].schedule = cpu_block_schedule(8);
  validate_plan(blocked, genType::C);
}

static void native_matmul_views(const JitOptions &cc, const JitOptions &clang) {
  HostRandom rng(23);
  const Hosts host{host_random(rng, {512, 512}), host_random(rng, {512, 512})};
  const auto transposed = host_permute(host[1], {1, 0});
  Tensors inputs;
  for (const auto &h : host) inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
  for (bool left : {false, true}) {
    const auto expected = (left ? host_matmul(transposed, host[0])
                                : host_matmul(host[0], transposed)).values;
    ComputationGraph graph;
    auto root = left ? matmul(transpose(inputs[1]), inputs[0]) : matmul(inputs[0], transpose(inputs[1]));
    const auto in_place = plan_stages(graph.lower(root), genType::CUDA, ScheduleMode::Default);
    const std::string side = left ? " left" : " right";
    check(in_place.stages.size() == 1, "tiled plan reads the transposed" + side + " operand in place");
    for (auto backend : {genType::C, genType::LLVM}) {
      const auto &compiler = backend == genType::C ? cc : clang;
      if (compiler.compiler.empty()) continue;
      for (int width : {0, 4, 8}) {
        auto plan = in_place;
        plan.stages[0].schedule = width ? cpu_block_schedule(width) : StageSchedule{};
        GenerateOptions options{backend};
        options.kernel_name = "views";
        auto kernel = JitKernel::compile(kernel_detail::render_plan(std::move(plan), options), compiler);
        const auto tag = std::string(backend_label(backend)) + side + " transposed view, block " +
                         std::to_string(width);
        equal_bits(run_poisoned(kernel, tag), expected, tag);
      }
    }
  }
}

static void shared_views() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4, 6}, std::vector<float>(24, 1.0f));
  using T = std::shared_ptr<Tensor>;
  auto columns = [](const T &rows) {
    return slice(rows, 1, 0, rows->shape[1] - 2) * slice(rows, 1, 2, rows->shape[1]);
  };
  auto windows = [&](const T &v) {
    auto padded = pad(v, {{1, 1}, {1, 1}});
    T out;
    for (int i = 0; i < 3; i++) {
      auto term = columns(slice(padded, 0, i, i + v->shape[0]));
      out = out ? out + term : term;
    }
    return out;
  };
  auto stored = [](const KernelPlan &plan) {
    std::vector<Op> ops;
    for (size_t i = 0; i + 1 < plan.stages.size(); i++)
      ops.push_back(plan.stages[i].value->op);
    return ops;
  };
  auto reduced = sum(std::make_shared<Tensor>(std::vector<int>{4, 5, 6}, std::vector<float>(120, 1.0f)),
                     std::vector<int>{1});
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const std::string tag = std::to_string(int(backend)) + "/" + std::to_string(int(mode));
      ComputationGraph graph;
      check(stored(plan_stages(graph.lower(columns(slice(x, 0, 0, 3))), backend, mode)).empty(),
            tag + " a shared slice of an input is read in place");
      check(stored(plan_stages(graph.lower(windows(x)), backend, mode)) == std::vector<Op>{Op::PAD},
            tag + " row slices of a shared pad read the stored pad in place");
      check(stored(plan_stages(graph.lower(columns(slice(reduced, 0, 0, 3))), backend, mode)) ==
                std::vector<Op>{Op::REDUCE},
            tag + " a shared slice of a reduction reads the reduction's stage");
      check(stored(plan_stages(graph.lower(columns(slice(exp(x) / x, 0, 0, 3))), backend, mode)) ==
                std::vector<Op>{Op::SLICE},
            tag + " a shared slice of an expression that costs more than a store is stored once");
      check(stored(plan_stages(graph.lower(columns(slice(x * x, 0, 0, 3))), backend, mode)).empty(),
            tag + " both slices of a shared slice of x * x evaluate it");
    }
}

static void distinct_consumers() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4, 6}, std::vector<float>(24, 1.0f));
  auto d = x - tensor(2.0f);
  auto s = sum(std::make_shared<Tensor>(std::vector<int>{4, 5, 6}, std::vector<float>(120, 1.0f)),
               std::vector<int>{1});
  for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      const std::string tag = std::to_string(int(backend)) + "/" + std::to_string(int(mode));
      ComputationGraph graph;
      check(plan_stages(graph.lower(transpose(d * d)), backend, mode).stages.size() == 1,
            tag + " d * d under a permute is one stage");
      const auto square = plan_stages(graph.lower(s * s), backend, mode);
      const auto &last = square.stages.back();
      const bool epilogue = mode == ScheduleMode::Default;
      check(square.stages.size() == (epilogue ? 1u : 2u) &&
                (last.compute && last.compute != last.value) == epilogue,
            tag + " s * s is an epilogue of s's reduction in Default");
    }
}

int main(int argc, char **argv) {
  try {
    bool native_only = false, require_llvm = false;
    JitOptions cc, clang;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--native") native_only = true;
      else if (a == "--require-llvm") require_llvm = true;
      else if (i + 1 < argc && a == "--cc") cc.compiler = argv[++i];
      else if (i + 1 < argc && a == "--clang") clang.compiler = argv[++i];
      else if (i + 1 < argc && a == "--work-root") cc.work_root = clang.work_root = argv[++i];
      else throw std::runtime_error("unknown argument: " + a);
    }
    if (native_only) {
      if (cc.compiler.empty() || cc.work_root.empty())
        throw std::runtime_error("usage: intellect_schedule_tests --native --cc CC --work-root DIR "
                                 "[--clang CLANG] [--require-llvm]");
      check(!require_llvm || !clang.compiler.empty(), "required LLVM compiler present");
      std::filesystem::create_directories(cc.work_root);
      native(cc, clang);
      native_lanes(cc, clang);
      native_transformations(cc, clang);
      native_cpu_matmul(cc, clang);
      native_two_matmul_rows(cc);
      native_cpu_matmul_epilogue(cc, clang);
      native_epilogues(cc, clang);
      native_matmul_views(cc, clang);
    } else {
      structure();
      cpu_matmul_policy();
      two_matmul_rows_policy();
      recipe_is_the_plan();
      cpu_matmul_epilogue_policy();
      cpu_split_sum_policy();
      cpu_output_lanes_policy();
      stored_pads();
      loop_nests();
      cuda_output_block_policy();
      invalid_plans();
      matmul_term_helpers();
      lowering_helpers();
      legal_epilogue_rejections();
      epilogue_matmul_choice();
      strict_legality();
      strict_tampering();
      reduction_launch_policy();
      thread_block_legality();
      reordered_term_counts();
      tree_policy();
      reduction_epilogues();
      row_fusion();
      wgsl_attention_plans();
      tree_tampering();
      one_term_groups();
      shared_tile_plans();
      rectangular_shared_tile_plans();
      reduction_tile_plans();
      padded_plans();
      matmul_views();
      shared_views();
      distinct_consumers();
    }
    std::cout << "Schedules: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Schedule failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
