#include "compiler/kernel_internal.hpp"
#include "compiler/program_plan.hpp"
#include "compiler/schedule_internal.hpp"
#include "frontend/autograd.hpp"
#include "frontend/nn.hpp"
#include "runtime/jit.hpp"
#include "support/check.hpp"
#include "support/poison.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>

namespace {
using namespace program_detail;
using TensorList = std::vector<std::shared_ptr<Tensor>>;
JitOptions jit_options;

void same(const std::vector<float> &actual, const std::vector<float> &expected,
          const std::string &what) {
  check(actual.size() == expected.size(), what + " size");
  for (size_t i = 0; i < actual.size(); ++i)
    check((std::isnan(actual[i]) && std::isnan(expected[i])) ||
              std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]),
          what + " element " + std::to_string(i));
}

struct RunPlan {
  ProgramPlan plan;
  std::vector<std::vector<float>> values;
  std::vector<JitKernel> kernels;
  explicit RunPlan(ProgramPlan source) : plan(std::move(source)) {
    validate_program(plan);
    for (const auto &value : plan.values)
      values.emplace_back(static_cast<size_t>(checked_numel(value.shape)));
    std::vector<std::shared_ptr<Tensor>> backing(plan.values.size());
    for (const auto &stage : plan.stages) {
      auto kernel = stage.kernel;
      for (auto &binding : kernel.bindings) {
        const auto id = stage.binding_values[binding.argument_index];
        if (binding.role != BufferRole::Input || plan.values[id].input)
          continue;
        if (!backing[id]) backing[id] = zeros(binding.shape);
        binding.input = backing[id];
      }
      kernels.push_back(JitKernel::compile(std::move(kernel), jit_options));
    }
  }
  std::vector<std::vector<float>> run() {
    for (size_t i = 0; i < plan.values.size(); ++i) {
      const auto &input = plan.values[i].input;
      if (input && !values[i].empty())
        std::copy_n(input->values().begin(), values[i].size(), values[i].begin());
      else if (!input)
        std::fill(values[i].begin(), values[i].end(), std::bit_cast<float>(0xdeadbeefu));
    }
    for (size_t i = 0; i < kernels.size(); ++i) {
      const auto &stage = plan.stages[i];
      ValueId output = no_value;
      for (const auto &binding : stage.kernel.bindings) {
        const auto id = stage.binding_values[binding.argument_index];
        if (binding.role == BufferRole::Input)
          kernels[i].bind_input(binding.argument_index, std::span<const float>(values[id]));
        else if (binding.role == BufferRole::Output)
          output = id;
      }
      kernels[i].run_into(values.at(output));
    }
    std::vector<std::vector<float>> results;
    for (auto id : plan.results)
      results.push_back(values[id]);
    return results;
  }
};

size_t count_op(const ProgramPlan &plan, Op op) {
  size_t count = 0;
  for (const auto &stage : plan.stages) {
    std::unordered_set<const IOp *> seen;
    std::vector<IOpPtr> stack{stage.kernel.plan.root};
    while (!stack.empty()) {
      auto node = std::move(stack.back());
      stack.pop_back();
      if (!seen.insert(node.get()).second)
        continue;
      count += node->op == op;
      for (const auto &source : node->src)
        stack.push_back(source);
    }
  }
  return count;
}

void compare(const TensorList &outputs, GenerateOptions options,
             const std::string &what) {
  RunPlan shared(plan_program(outputs, options));
  const auto actual = shared.run();
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto baseline = JitKernel::compile(outputs[i], options, jit_options);
    same(actual[i], run_poisoned(baseline, what), what + " output " + std::to_string(i));
  }
}

void shared_forward() {
  auto x = tensor({2, 2}, {1, 2, 3, 4});
  auto w = tensor({2, 2}, {0.5f, -1, 2, 0.25f});
  auto b = tensor({2}, {0.5f, 1});
  auto forward = matmul(x, w) + b;
  TensorList outputs{sum(forward), forward + tensor(3.0f),
                     forward * tensor(3.0f), forward, x, forward};
  auto plan = plan_program(outputs);
  check(count_op(plan, Op::MATMUL) == 1, "shared forward matmul is computed exactly once");
  check(plan.results[3] == plan.results[5], "duplicate roots map to one value");
  check(plan.values[plan.results[4]].input == x, "ARRAY root returns its external value");
  check(forward->op == Op::ADD && forward->src[0]->op == Op::MATMUL &&
            forward->src[1] == b,
        "planning does not mutate the caller graph");
  size_t output_stage = 0, reduction_stage = 0;
  for (size_t i = 0; i < plan.stages.size(); ++i) {
    const auto &stage = plan.stages[i];
    check(stage.kernel.plan.stages.size() == 1, "each global stage is one valid ordinary stage");
    if (stage.binding_values.back() == plan.results[3])
      output_stage = i;
    if (stage.binding_values.back() == plan.results[0])
      reduction_stage = i;
  }
  check(output_stage < reduction_stage, "later requested forward root precedes its first consumer");
  RunPlan shared(std::move(plan));
  std::vector<JitKernel> independent;
  for (const auto &output : outputs)
    independent.push_back(JitKernel::compile(output, {}, jit_options));
  for (int iteration = 0; iteration < 2; ++iteration) {
    auto actual = shared.run();
    for (size_t i = 0; i < outputs.size(); ++i)
      same(actual[i], independent[i].run(), "shared live forward");
    x->values()[0] = -9.0f;
    w->values()[3] = -0.75f;
    b->values()[1] = 2.0f;
  }
  GenerateOptions cuda;
  cuda.backend = genType::CUDA;
  auto device_plan = plan_program(outputs, cuda);
  check(count_op(device_plan, Op::MATMUL) == 1, "CUDA source shares the same forward matmul");
  for (const auto &stage : device_plan.stages)
    check(stage.kernel.backend == genType::CUDA && !stage.kernel.launches.empty(),
          "CUDA stage retains its ordinary launch metadata");
}

void scheduled_forests() {
  auto x = zeros({3, 65});
  for (size_t i = 0; i < x->values().size(); ++i)
    x->values()[i] = 0.125f * static_cast<float>(i % 17 + 1);
  auto rows = mean(x, {1}, true);
  auto denominator = sqrt(rows + tensor(0.25f));
  TensorList roots{rows, denominator, x / denominator, denominator};
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    GenerateOptions selected;
    selected.schedule = mode;
    auto plan = plan_program(roots, selected);
    check(count_op(plan, Op::REDUCE) == 1,
          "scheduled forest computes shared requested reduction once");
    check(plan.results[1] == plan.results[3], "scheduled duplicate roots share a value");
    check(plan.results[0] != plan.results[1], "scheduled requested reduction remains available");
    const auto copied = append_program_copy(plan, plan.results[1], selected);
    plan.results.push_back(copied);
    auto actual = RunPlan(std::move(plan)).run();
    for (size_t i = 0; i < roots.size(); ++i) {
      auto baseline = JitKernel::compile(roots[i], {}, jit_options);
      same(actual[i], baseline.run(), "scheduled shared CPU result");
    }
    same(actual.back(), actual[1], "scheduled result copy");

    selected.backend = genType::CUDA;
    auto device = plan_program(roots, selected);
    validate_program(device);
    size_t trees = 0;
    for (const auto &stage : device.stages)
      for (const auto &local : stage.kernel.plan.stages)
        trees += groups_steps(local.schedule);
    check(trees == (mode == ScheduleMode::Default ? 1u : 0u),
          "shared CUDA program selects tree sums only in Default");
    check(count_op(device, Op::REDUCE) == 1, "scheduled CUDA shared reduction is not duplicated");
  }

  auto w = tensor({65, 1}, std::vector<float>(65, 0.5f));
  auto product = matmul(x, w), shifted = product + tensor(0.25f);
  GenerateOptions selected;
  selected.schedule = ScheduleMode::Default;
  auto pinned = plan_program({product, shifted, shifted}, selected);
  check(count_op(pinned, Op::MATMUL) == 1, "requested matmul remains shared");
  compare({product, shifted, shifted}, selected, "requested matmul and epilogue");
  auto fused = plan_program({shifted}, selected);
  check(fused.stages.size() == 1 &&
            fused.stages[0].kernel.plan.stages[0].compute->op == Op::MATMUL,
        "unshared matmul bias uses selected fusion policy");
  compare({shifted}, selected, "fused program matmul bias");
}

void training_forest() {
  auto x = tensor({2, 2}, {1, -2, 3, 0.5f});
  auto w = tensor({2, 2}, {0.1f, 0.25f, -0.5f, 0.125f});
  auto b = tensor({2}, {0.25f, -0.125f});
  auto forward = matmul(x, w) + b;
  auto loss = sum(forward * forward);
  const auto grads = gradients(loss, {w, b});
  TensorList outputs{loss, grads[0], grads[1], w - tensor(0.01f) * grads[0],
                     b - tensor(0.01f) * grads[1]};
  auto plan = plan_program(outputs);
  for (size_t gradient = 1; gradient <= 2; ++gradient) {
    const auto id = plan.results[gradient];
    size_t producer = plan.stages.size(), consumer = plan.stages.size();
    for (size_t i = 0; i < plan.stages.size(); ++i) {
      const auto &stage = plan.stages[i];
      if (stage.binding_values.back() == id)
        producer = i;
      if (stage.binding_values.back() == plan.results[gradient + 2])
        consumer = i;
    }
    check(producer < consumer, "gradient root is materialized before its update");
    const auto &update = plan.stages.at(consumer);
    check(std::find(update.binding_values.begin(), update.binding_values.end(), id) !=
              update.binding_values.end(),
          "update reads the produced gradient instead of recomputing it");
  }
  compare(outputs, {}, "loss/gradient/update forest");
}

void numerical_edges() {
  for (bool optimize : {false, true}) {
    GenerateOptions options;
    options.optimize = optimize;
    const float denorm = std::numeric_limits<float>::denorm_min();
    const float inf = std::numeric_limits<float>::infinity();
    auto a = tensor({8}, {4097, -0.0f, 0.0f, denorm, -denorm, inf, -inf,
                          std::numeric_limits<float>::quiet_NaN()});
    auto b = tensor({8}, {4097, 1, -1, 1, 1, 0, 1, 1});
    auto product = a * b;
    auto cancellation = product - tensor(16785408.0f);
    compare({product, cancellation, sum(product), transpose(reshape(product, {2, 4}))},
            options, "strict numeric materializations");
  }
  auto empty = zeros({0, 2});
  auto y = empty + tensor(2.0f);
  compare({y, sum(y), tensor(-0.0f)}, {}, "empty and constant roots");
  auto a = tensor({1}, {1.0e20f});
  auto b = tensor({1}, {-1.0e20f});
  auto c = tensor({1}, {3.0f});
  auto ab = a + b;
  compare({ab, ab + c, a + (b + c)}, {}, "addition order");
}

void constant_roots_beside_gathers() {
  auto ids = tensor({2}, {2, 0});
  auto table = tensor({4, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  auto unused = tensor({}, {1.0f});
  const std::vector<std::pair<TensorList, std::string>> forests{
      {{gather(expand(tensor(1.0f), {4, 3}), ids), tensor(1.0f)},
       "gather of a broadcast constant root"},
      {gradients(sum(gather(table, ids)), {table, unused}),
       "scatter gradient beside a constant gradient"}};
  for (const auto &[outputs, what] : forests)
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions options;
      options.schedule = schedule;
      compare(outputs, options, what);
      options.backend = genType::CUDA;
      check(plan_program(outputs, options).stages.size() == outputs.size(),
            what + " plans one CUDA stage per output");
    }
}

void kernel_stages_kept() {
  std::vector<float> values(4 * 2 * 8);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(i % 7) * 0.125f - 0.25f;
  auto x = tensor({4, 2, 8}, values);
  auto w = tensor({2, 3}, {0.5f, -1, 2, 0.25f, 1.5f, -0.75f});
  auto root = matmul(exp(sum(x, {2})), w);
  GenerateOptions options;
  options.schedule = ScheduleMode::Baseline;
  GenerateOptions fused = options;
  fused.schedule = ScheduleMode::Default;
  KernelPlan plan = generate(root, fused).plan;
  for (auto &stage : plan.stages)
    stage.schedule = {};
  validate_plan(plan, options.backend, sum_order(options.schedule, options.backend));
  check(plan.stages.size() == 2 && plan.stages[0].value->op == Op::EXP &&
            plan.stages[0].compute->op == Op::REDUCE,
        "the explicit plan fuses the exp into its reduction");
  check(plan_stages(plan.stages[0].value, options.backend, options.schedule).stages.size() == 2,
        "Baseline plans that stage on its own as two");

  const auto program = kernel_program(plan, options);
  check(program.stages.size() == plan.stages.size(), "one program stage per kernel stage");
  for (size_t s = 0; s < plan.stages.size(); ++s) {
    const auto &own = plan.stages[s];
    const auto &local = program.stages[s].kernel.plan.stages.at(0);
    check(local.value->op == own.value->op && local.value->shape == own.value->shape &&
              !local.compute == !own.compute &&
              (!own.compute || local.compute->op == own.compute->op),
          "program stage " + std::to_string(s) + " is the kernel's stage");
    check(local.schedule == own.schedule, "program stage keeps its schedule");
  }
  RunPlan run(program);
  auto kernel = JitKernel::compile(kernel_detail::render_plan(plan, options), jit_options);
  same(run.run().at(0), kernel.run(), "kernel program computes its kernel");
}

void forest_stages_kept() {
  auto x = zeros({3, 65}), w = zeros({65, 4}), b = zeros({4});
  auto rows = zeros({64, 512});
  auto split = [](const std::shared_ptr<Tensor> &t) {
    return permute(reshape(t, {1, 128, 2, 16}), {0, 2, 1, 3});
  };
  auto q = zeros({1, 128, 32}), k = zeros({1, 128, 32}), v = zeros({1, 128, 32});
  auto attention = matmul(nn::softmax(matmul(split(q), permute(split(k), {0, 1, 3, 2})) *
                                      tensor(0.25f)),
                          split(v));
  const std::vector<std::tuple<genType, TensorList, std::string>> forests{
      {genType::C, {matmul(x, w) + b, sum(exp(x) * tensor(2.0f), {1})},
       "fused matmul epilogue"},
      {genType::CUDA, {nn::softmax(rows, 1), nn::layer_norm(rows, {512})},
       "row group with tree sums"},
      {genType::WGSL, {attention, q * tensor(2.0f)}, "attention with an online softmax"}};
  for (const auto &[backend, outputs, kind] : forests) {
    GenerateOptions options{backend};
    options.schedule = ScheduleMode::Default;
    options.optimize = false;
    ComputationGraph graph;
    std::vector<IOpPtr> roots;
    for (const auto &output : outputs)
      roots.push_back(graph.lower(output));
    const auto recorded = schedule_detail::partition_forest(
        roots, schedule_detail::validate_forest(roots), backend, options.schedule);
    const auto program = plan_program(outputs, options);
    check(program.stages.size() == recorded.size(),
          kind + ": one program stage per recorded stage");
    bool found = false;
    for (size_t s = 0; s < recorded.size(); ++s) {
      const auto &own = recorded[s];
      const auto &local = program.stages[s].kernel.plan.stages.at(0);
      check(local.value->op == own.value->op && local.value->shape == own.value->shape &&
                !local.compute == !own.compute &&
                (!own.compute || (local.compute->op == own.compute->op &&
                                  local.compute->shape == own.compute->shape)),
            kind + ": program stage " + std::to_string(s) + " keeps its recorded compute");
      check(local.schedule == own.schedule && local.reason == own.reason,
            kind + ": program stage " + std::to_string(s) + " keeps its recorded schedule");
      found = found || own.reason.find(kind) != std::string::npos;
    }
    check(found, kind + ": the forest records such a stage");
  }
}

void constant_root_lanes() {
  GenerateOptions options;
  options.schedule = ScheduleMode::Default;
  auto x = zeros({8, 8});
  auto c = expand(tensor(2.0f), {8, 1});
  const auto program = plan_program({c, sum(x * c, {0})}, options);
  const auto alone = generate(sum(x * zeros({8, 1}), {0}), options).plan.stages.at(0);
  const auto &reader = program.stages.at(1).kernel.plan.stages.at(0);
  check(alone.reason == "CPU output lanes; fused reduction prologue" &&
            reader.schedule == alone.schedule && reader.reason == alone.reason,
        "a stage reading a stored constant root takes the lanes of one reading an input");
  const auto kernel = generate(matmul(c, zeros({1, 8})) + sum(x * c, {0}), options).plan;
  check(kernel.stages.at(1).schedule == alone.schedule,
        "a stage reading a constant a matmul stored takes the lanes of one reading an input");

  auto spread = mean(expand(tensor(2.0f), {16, 64}), {0});
  const auto spread_alone = generate(spread, options).plan.stages.at(0);
  const auto beside = plan_program({tensor(2.0f), spread}, options);
  const auto &spread_stage = beside.stages.at(1).kernel.plan.stages.at(0);
  check(spread_stage.schedule == spread_alone.schedule &&
            spread_stage.reason == spread_alone.reason,
        "a scalar constant root stays inline in the stages that read it");
}

void copy_results() {
  auto x = tensor({2}, {3, -4});
  auto plan = plan_program({x, x * tensor(3.0f)});
  const auto a = append_program_copy(plan, plan.results[0]);
  const auto b = append_program_copy(plan, plan.results[1]);
  check(a != plan.results[0] && b != plan.results[1] && a != b,
        "copy stages have distinct produced values");
  plan.results.push_back(a);
  plan.results.push_back(b);
  validate_program(plan);
  RunPlan run(std::move(plan));
  auto results = run.run();
  same(results[0], results[2], "external state identity copy");
  same(results[1], results[3], "shared state result copy");
}

void forest_validation() {
  auto x = tensor({2}, {1, 2});
  auto shared = x;
  constexpr size_t depth = 2048, count = 64;
  for (size_t i = 0; i < depth; ++i) shared = exp(shared);
  ComputationGraph graph;
  const auto common = graph.lower(shared);
  std::vector<IOpPtr> roots;
  for (size_t i = 0; i < count; ++i)
    roots.push_back(graph.lower(shared + tensor(static_cast<float>(i))));
  roots.push_back(common);
  roots.push_back(roots.front());
  const auto order = schedule_detail::validate_forest(roots);
  check(order.size() == depth + 1 + 2 * count,
        "forest validates each shared node once and retains distinct roots");
  check(order[depth] == common && order.back() == roots[count - 1],
        "forest validation retains dependency and root order");
  check(schedule_detail::validate_forest({}).empty(), "empty IOp forest is valid");
  auto bad = std::make_shared<IOp>(*roots.front());
  roots.push_back(bad);
  bad->shape = {3};
  rejects<std::invalid_argument>([&] { schedule_detail::validate_forest(roots); },
                                 "later forest root with invalid result shape");
  bad->shape = {2};
  bad->dtype = Dtype::INT;
  rejects<std::invalid_argument>([&] { schedule_detail::validate_forest(roots); },
                                 "later forest root with invalid dtype");
  bad->dtype = Dtype::FLOAT;
  bad->src[0] = nullptr;
  rejects<std::invalid_argument>([&] { schedule_detail::validate_forest(roots); },
                                 "later forest root with null source");
  bad->src[0] = bad;
  rejects<std::invalid_argument>([&] { schedule_detail::validate_forest(roots); },
                                 "later forest root with cycle");
  bad->src[0] = common;
  roots.push_back(nullptr);
  rejects<std::invalid_argument>([&] { schedule_detail::validate_forest(roots); },
                                 "null later forest root");
}

void metadata_only_materializations() {
  auto x = tensor({1}, {2});
  auto expanded = exp(expand(x, {1024 * 1024}));
  for (auto backend : {genType::C, genType::CUDA}) {
    GenerateOptions options;
    options.backend = backend;
    auto plan = plan_program({expanded, sum(expanded)}, options);
    plan.results.push_back(append_program_copy(plan, plan.results[0], options));
    validate_program(plan);
    size_t placeholders = 0;
    for (const auto &stage : plan.stages)
      for (const auto &binding : stage.kernel.bindings) {
        const auto id = stage.binding_values[binding.argument_index];
        if (binding.role != BufferRole::Input || plan.values[id].input)
          continue;
        ++placeholders;
        check(binding.input->numel() == 1024 * 1024 && !binding.input->has_storage(),
              "materialization and copy metadata allocate no host array");
      }
    check(placeholders >= 2, "large intermediate is shared by reduction and copy");
  }
}

void in_place_states() {
  using States = std::vector<std::pair<ValueId, ValueId>>;
  auto cache = tensor({4, 3}, std::vector<float>(12, 1.0f)), ids = tensor({2}, {3, 1}),
       rows = tensor({2, 3}, std::vector<float>(6, 2.0f));
  auto value_of = [](const ProgramPlan &plan, const std::shared_ptr<Tensor> &input) {
    for (ValueId id = 0; id < plan.values.size(); ++id)
      if (plan.values[id].input == input) return id;
    throw std::logic_error("missing program input");
  };
  auto updating = [](const ProgramPlan &plan) {
    return std::count_if(plan.stages.begin(), plan.stages.end(),
                         [](const ProgramStage &stage) { return stage.updates != no_value; });
  };
  // The plan of a resident step: its outputs are results, and the state's new value is not.
  auto step = [&](const TensorList &outputs, const std::shared_ptr<Tensor> &next) {
    TensorList roots = outputs;
    roots.push_back(next);
    auto plan = plan_program(roots);
    const ValueId written = plan.results.back();
    plan.results.pop_back();
    return std::pair(std::move(plan), written);
  };
  auto next = scatter(cache, ids, rows);
  auto [copying, written] = step({next + next}, next);
  const ValueId state = value_of(copying, cache);
  auto plan = copying;
  scatter_states_in_place(plan, States{{state, written}});
  validate_program(plan);
  check(updating(plan) == 1, "a scatter into a state updates it in place");
  size_t at = 0;
  while (plan.stages[at].updates == no_value) ++at;
  const auto &stage = plan.stages[at];
  check(stage.updates == state && stage.kernel.bindings.size() == 3 &&
            stage.kernel.plan.stages[0].schedule.kind == ScheduleKind::ScatterInPlace &&
            stage.binding_values == std::vector<ValueId>{value_of(plan, ids), value_of(plan, rows), written} &&
            stage.kernel.kernel_name == copying.stages[at].kernel.kernel_name,
        "the stage binds its ids, its values and the state's storage under its own name");
  check(copying.stages[at].kernel.bindings.size() == 4, "the copying stage binds the table too");
  scatter_states_in_place(plan, States{{state, written}});
  check(updating(plan) == 1, "a stage already in place stays as it is");

  auto bad = plan;
  bad.stages[at].updates = no_value;
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "an in-place stage that updates no value");
  bad = copying;
  bad.stages[at].updates = state;
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "a copying stage that updates a value");
  bad = plan;
  bad.stages[at].updates = value_of(plan, rows);
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "an in-place stage that updates another value");
  bad = plan;
  bad.results.push_back(state);
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "the updated state as a result");
  bad = plan;
  bad.results.push_back(written);
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "the in-place value as a result");
  bad = plan;
  for (size_t later = at + 1; later < bad.stages.size(); ++later)
    for (const auto &binding : bad.stages[later].kernel.bindings)
      if (binding.role == BufferRole::Input) bad.stages[later].binding_values[binding.argument_index] = state;
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "a later stage that reads the updated state");

  auto unchanged = [&](ProgramPlan plan, const States &states, const std::string &what) {
    scatter_states_in_place(plan, states);
    check(updating(plan) == 0, what + " keeps the copy");
    validate_program(plan);
  };
  {
    auto [read_later, value] = step({next - cache}, next);
    unchanged(read_later, {{value_of(read_later, cache), value}}, "a state that a later stage reads");
  }
  auto kept = copying;
  kept.results.push_back(written);
  unchanged(kept, {{state, written}}, "a new value that is a result");
  kept = copying;
  kept.results.push_back(state);
  unchanged(kept, {{state, written}}, "a state that is a result");
  unchanged(copying, {{value_of(copying, rows), written}}, "a scatter into another value than the state");
  unchanged(copying, {{state, copying.results[0]}}, "a new value that is not the scatter");
  unchanged(copying, {{no_value, written}, {state, no_value}}, "an absent value");
  {
    auto many = tensor({5}, {0, 1, 2, 3, 0});
    auto [wide, value] = step({}, scatter(cache, many, tensor({5, 3}, std::vector<float>(15, 2.0f))));
    unchanged(wide, {{value_of(wide, cache), value}}, "more ids than rows");
  }
  {
    auto [scaled, value] = step({}, scatter(cache, ids, rows) * tensor(2.0f));
    unchanged(scaled, {{value_of(scaled, cache), value}}, "a value computed from the scatter");
  }
  {
    auto [reversed, value] = step({}, scatter(cache, tensor({4}, {3, 2, 1, 0}), cache));
    unchanged(reversed, {{value_of(reversed, cache), value}}, "values that are the state");
  }
  {
    auto [none, value] = step({}, scatter(cache, tensor({0}, std::vector<float>{}), tensor({0, 3}, std::vector<float>{})));
    unchanged(none, {{value_of(none, cache), value}}, "a scatter of no ids");
  }
  for (const auto &values : {slice(cache, 0, 0, 2), gather(cache, ids)}) {
    auto [earlier, value] = step({}, scatter(cache, ids, values));
    scatter_states_in_place(earlier, States{{value_of(earlier, cache), value}});
    validate_program(earlier);
    check(updating(earlier) == 1, "an earlier stage may read the state");
  }
}

void validation() {
  auto x = tensor({2}, {1, 2});
  auto y = x + tensor(1.0f);
  auto valid = plan_program({y, sum(y)});
  auto bad = valid;
  bad.stages[0].binding_values.pop_back();
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "missing binding mapping");
  bad = plan_program({y, y + tensor(2.0f)});
  bad.stages[0].binding_values[0] = bad.results[1];
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "future value read");
  bad = valid;
  bad.stages[0].binding_values.back() = 0;
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "overwrite external input");
  bad = valid;
  bad.stages[1].binding_values.back() = valid.results[0];
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "overwrite intermediate");
  bad = valid;
  bad.stages[0].kernel.bindings[0].byte_size += sizeof(float);
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "invalid binding byte size");
  bad = valid;
  bad.stages[0].kernel.bindings[0].argument_index += 1;
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "invalid argument order");
  bad = valid;
  bad.results.push_back(no_value);
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "absent result");
  bad = valid;
  bad.values.push_back({{1}, {}});
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "unproduced value");
  auto other = tensor({2}, {1, 2});
  bad = valid;
  bad.values[0].input = other;
  rejects<std::invalid_argument>([&] { validate_program(bad); }, "wrong external identity");
  GenerateOptions unsupported;
  unsupported.backend = genType::ASM;
  rejects<std::invalid_argument>([&] { (void)plan_program({y}, unsupported); }, "unsupported backend");
  unsupported.backend = genType::C;
  unsupported.schedule = static_cast<ScheduleMode>(-1);
  rejects<std::invalid_argument>([&] { (void)plan_program({y}, unsupported); }, "unsupported schedule");
  rejects<std::invalid_argument>([&] { (void)plan_program({nullptr}); }, "null root");
  rejects<std::invalid_argument>([&] { (void)append_program_copy(valid, no_value); }, "absent copy source");
  auto none = plan_program({});
  check(none.values.empty() && none.stages.empty() && none.results.empty(), "empty forest is valid");
  validate_program(valid);
  check(valid.results.size() == 2, "invalid copies do not change valid original plan");
}
}

int main(int argc, char **argv) {
  try {
    for (int i = 1; i < argc; ++i) {
      std::string argument = argv[i];
      if (argument == "--work-root" && i + 1 < argc)
        jit_options.work_root = argv[++i];
      else if (argument == "--cc" && i + 1 < argc)
        jit_options.compiler = argv[++i];
      else
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
    }
    if (jit_options.work_root.empty())
      throw std::invalid_argument("--work-root is required");
    std::filesystem::create_directories(jit_options.work_root);
    shared_forward();
    scheduled_forests();
    training_forest();
    numerical_edges();
    constant_roots_beside_gathers();
    kernel_stages_kept();
    forest_stages_kept();
    constant_root_lanes();
    copy_results();
    forest_validation();
    metadata_only_materializations();
    in_place_states();
    validation();
    std::cout << "Program plan: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Program plan failure: " << error.what() << '\n';
    return 1;
  }
}
