#include "intellect.hpp"
#include "backends/webgpu/device.hpp"
#include "backends/webgpu/dispatch.hpp"
#include "backends/webgpu/render.hpp"
#include "support/check.hpp"
#include "support/grouping_locale.hpp"
#include "support/numeric_cases.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>

static size_t count(const std::string &text, const std::string &needle) {
  size_t n = 0;
  for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++n;
  return n;
}

static std::vector<std::pair<std::string, GeneratedKernel>> compiled_by_dawn;

static void check_bindings(const GeneratedKernel &g, const std::string &name) {
  compiled_by_dawn.emplace_back(name, g);
  check(g.backend == genType::WGSL, name + " backend");
  const auto stages = std::ranges::count_if(g.plan.stages, [](const StagePlan &s) { return checked_numel(s.value->shape) > 0; });
  check(g.launches.size() == static_cast<size_t>(stages), name + " one launch per stage with outputs");
  for (size_t k = 0; k < g.launches.size(); ++k) {
    const auto &launch = g.launches[k];
    const std::string stage = name + " stage " + std::to_string(k);
    check(launch.output_numel > 0 && launch.grid_x > 0, stage + " has outputs and workgroups");
    check(launch.entry_name == stage_name(g.kernel_name, k), stage + " entry name");
    check(count(g.source, "fn " + launch.entry_name + "(") == 1, stage + " defines its entry once");
    const auto bindings = wgsl_stage_bindings(launch);
    check(bindings.size() <= 8, stage + " binds at most the 8 storage buffers WebGPU guarantees");
    const std::string prefix = "> s" + std::to_string(k) + "_";
    check(count(launch.source, "var<storage, ") == bindings.size(), stage + " declares each binding");
    for (size_t b = 0; b < bindings.size(); ++b) {
      const bool written = b + 1 == bindings.size();
      std::ostringstream declaration;
      declaration << "@group(0) @binding(" << b << ") var<storage, " << (written ? "read_write" : "read")
                  << prefix;
      check(launch.source.find(declaration.str()) != std::string::npos &&
                g.source.find(declaration.str()) != std::string::npos,
            stage + " binding " + std::to_string(b));
    }
    if (launch.schedule.kind == ScheduleKind::WgslAttention) {
      size_t index = 0;
      while (g.plan.stages.at(index).destination_buffer != launch.destination_buffer) ++index;
      const auto a = attentions(g.plan).at(index).value();
      check(launch.block_x == wgsl_attention_rows, stage + " attention workgroup size");
      check(launch.grid_x == a.leads() * ((a.queries() + wgsl_attention_rows - 1) / wgsl_attention_rows),
            stage + " one workgroup per 64 queries of a lead");
      const std::string written = "s" + std::to_string(k) + "_" +
                                  (launch.destination_buffer + 1 == g.bindings.size()
                                       ? "output" : "scratch" + std::to_string(launch.destination_buffer));
      check(count(launch.source, "\n    " + written + "[") == static_cast<size_t>(a.value_head()),
            stage + " one store per output column");
    } else if (groups_steps(launch.schedule)) {
      check(launch.schedule.transforms.size() == 1 &&
                launch.block_x == static_cast<std::uint32_t>(launch.schedule.transforms[0].amount),
            stage + " tree workgroup size");
      check(launch.grid_x == launch.output_numel, stage + " one workgroup per output");
      check(launch.source.find("workgroupBarrier();") != std::string::npos, stage + " combines in a tree");
    } else {
      size_t lanes = 1;
      for (const Transform &t : launch.schedule.transforms)
        if (t.kind == TransformKind::Unroll) lanes *= static_cast<size_t>(t.amount);
      check(launch.block_x == wgsl_workgroup_size, stage + " workgroup size");
      check(launch.output_numel % lanes == 0 &&
                launch.grid_x == (launch.output_numel / lanes + wgsl_workgroup_size - 1) / wgsl_workgroup_size,
            stage + " one invocation per output or block");
      const std::string written = "s" + std::to_string(k) + "_" +
                                  (launch.destination_buffer + 1 == g.bindings.size()
                                       ? "output" : "scratch" + std::to_string(launch.destination_buffer));
      check(count(launch.source, "\n  " + written + "[") == lanes, stage + " one store per lane");
    }
    check(launch.source.find("fn " + launch.entry_name + "(") != std::string::npos &&
              launch.source.find("fn " + g.kernel_name + "_stage_" + std::to_string(k + 1) + "(") == std::string::npos,
          stage + " has its own module");
  }
}

static GeneratedKernel unchecked_kernel(const TensorPtr &out, const std::string &name) {
  auto g = generate(out, {genType::WGSL});
  check(!g.launches.empty() && std::ranges::all_of(g.launches, [](const KernelLaunch &l) { return l.grid_x > 0; }),
        name + " has launches with workgroups");
  compiled_by_dawn.emplace_back(name, g);
  return g;
}

static void numeric_corpus() {
  for (const auto &c : numeric_cases()) {
    Tensors inputs;
    for (const auto &h : c.inputs)
      inputs.push_back(std::make_shared<Tensor>(h.shape, h.values));
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions options{genType::WGSL};
      options.schedule = mode;
      check_bindings(generate(c.build(inputs), options), c.name);
    }
  }
}

static void tree_schedules() {
  auto kind = [](const TensorPtr &out, ScheduleMode mode) {
    GenerateOptions options{genType::WGSL};
    options.schedule = mode;
    const auto g = generate(out, options);
    check_bindings(g, "tree schedule");
    return g.launches.at(0).schedule;
  };
  auto rows = zeros({4, 2048});
  const auto tree = kind(sum(rows, {1}), ScheduleMode::Default);
  check(tree == StageSchedule{ScheduleKind::Scalar, 0, {{TransformKind::Group, 1, 128}}},
        "2048-term rows sum in a 128-invocation tree");
  check(kind(sum(rows, {1}), ScheduleMode::Baseline) == StageSchedule{}, "Baseline stays scalar");
  check(kind(sum(zeros({4, 63}), {1}), ScheduleMode::Default) == StageSchedule{}, "short rows stay scalar");
  check(kind(sum(rows, {0}), ScheduleMode::Default) == StageSchedule{}, "strided sums stay scalar");
  check(kind(max(zeros({2, 100000}), {1}), ScheduleMode::Default) ==
            StageSchedule{ScheduleKind::Scalar, 0, {{TransformKind::Group, 1, 256}}},
        "very long rows use 256");
}

static StageSchedule block(StagePlan stage, int m, int n, int axis_m, int axis_n) {
  stage.schedule = {};
  if (m != 1) stage.schedule = unroll_axis(stage, axis_m, m);
  if (n != 1) stage.schedule = unroll_axis(stage, axis_n, n);
  return stage.schedule;
}

static TensorPtr filled(std::vector<int> shape) {
  size_t n = 1;
  for (int d : shape) n *= static_cast<size_t>(d);
  return tensor(shape, std::vector<float>(n, 1.0f));
}

static void block_schedules() {
  auto plan = [](const TensorPtr &out, ScheduleMode mode = ScheduleMode::Default) {
    GenerateOptions options{genType::WGSL};
    options.schedule = mode;
    auto g = generate(out, options);
    check_bindings(g, "block schedule");
    return g;
  };
  auto compute = [](const GeneratedKernel &g, Op op) {
    for (size_t k = 0; k < g.plan.stages.size(); ++k)
      if (g.plan.stages[k].compute && g.plan.stages[k].compute->op == op) return g.plan.stages[k];
    throw std::runtime_error("plan has no " + op_to_str(op) + " stage");
  };
  auto is = [](const StagePlan &stage, int m, int n, int axis_m, int axis_n) {
    return stage.schedule == block(stage, m, n, axis_m, axis_n);
  };
  auto scalar = [](const StagePlan &stage) { return stage.schedule == StageSchedule{}; };
  auto mm = [&](std::vector<int> a, std::vector<int> b, ScheduleMode mode = ScheduleMode::Default) {
    return compute(plan(matmul(filled(a), filled(b)), mode), Op::MATMUL);
  };
  check(is(mm({1024, 8}, {8, 1024}), 8, 4, 0, 1), "a matmul takes 8 rows by 4 columns");
  check(is(mm({3, 512, 8}, {8, 512}), 8, 4, 1, 2), "a batched matmul blocks its last two axes");
  check(is(mm({1022, 8}, {8, 1026}), 2, 2, 0, 1), "lanes halve until they divide each axis");
  check(is(mm({1023, 8}, {8, 1024}), 1, 4, 0, 1), "an odd axis takes no lanes");
  check(scalar(mm({1023, 8}, {8, 1025})), "two odd axes stay scalar");
  check(is(mm({512, 8}, {8, 256}), 2, 4, 0, 1), "a small matmul takes fewer lanes");
  check(scalar(mm({64, 8}, {8, 64})), "a matmul under 2^15 outputs stays scalar");
  check(scalar(mm({1024}, {1024, 1024})), "a vector matmul stays scalar");
  check(scalar(mm({1024, 8}, {8, 1024}, ScheduleMode::Baseline)), "Baseline keeps a scalar matmul");

  auto x = filled({2, 8, 128, 128}), w = filled({16, 8, 3, 3});
  const auto conv = plan(nn::conv2d(x, w, nullptr, 1, 1));
  check(is(compute(conv, Op::REDUCE), 8, 4, 1, 3), "a convolution blocks output channels by columns");
  check(is(compute(plan(nn::conv2d(filled({2, 8, 64, 64}), w, nullptr, 1, 1)), Op::REDUCE), 2, 4, 1, 3),
        "a small convolution takes fewer lanes");
  check(scalar(compute(plan(nn::conv2d(x, w, nullptr, 1, 1), ScheduleMode::Baseline), Op::REDUCE)),
        "Baseline keeps a scalar convolution");
  check(groups_steps(compute(plan(sum(filled({64, 2048}) * filled({64, 2048}), {1})), Op::REDUCE).schedule),
        "a contiguous sum of a product keeps its tree");
  check(scalar(compute(plan((max)(filled({512, 4, 512}) * filled({1, 4, 512}), {1})), Op::REDUCE)),
        "a maximum of a product stays scalar");
  check(is(compute(plan(sum(filled({512, 4, 512}) * filled({1, 4, 1}), {1})), Op::REDUCE), 8, 1, 1, 0),
        "a sum sharing one factor takes lanes along one axis");
}

static void reread_values() {
  auto stored = [](const TensorPtr &out, genType backend) {
    GenerateOptions options{backend};
    options.schedule = ScheduleMode::Default;
    std::vector<Op> ops;
    const auto g = generate(out, options);
    if (backend == genType::WGSL) check_bindings(g, "reread values");
    for (size_t k = 0; k + 1 < g.plan.stages.size(); ++k) ops.push_back(g.plan.stages[k].value->op);
    return ops;
  };
  auto x = filled({2, 8, 16, 16}), w = filled({16, 8, 1, 1});
  using Ops = std::vector<Op>;
  check(stored(nn::conv2d(x, w), genType::WGSL).empty(), "a convolution reads an input in place");
  check(stored(nn::conv2d(x * x, w), genType::WGSL) == Ops{Op::MUL},
        "WGSL stores the product a 1x1 convolution reads 16 times");
  check(stored(nn::conv2d(x * x, w), genType::C) == Ops{Op::MUL}, "C stores the same product");
  auto t = filled({2, 256, 8});
  check(stored(nn::conv2d(reshape(permute(t + t, {0, 2, 1}), {2, 8, 16, 16}), w), genType::WGSL) ==
            Ops{Op::PERMUTE},
        "WGSL stores a re-read permute, with the sum under it");
  check(stored(sum(x * x, {1}), genType::WGSL).empty(), "a product read once stays fused");
}

static void binding_limit() {
  std::vector<TensorPtr> parts, terms;
  for (int i = 0; i < 12; ++i) parts.push_back(filled({4, 64}));
  auto x = filled({4, 64});
  auto shared = parts[0] * x;
  for (int i = 1; i < 12; ++i) shared = shared + parts[i] * x;
  auto product = parts[0];
  for (int i = 1; i < 9; ++i) product = product * parts[i];
  auto epilogue = matmul(filled({4, 4}), parts[0]);
  for (int i = 1; i < 9; ++i) epilogue = epilogue + parts[i];
  auto reduction_epilogue = sum(product, {1}, true);
  for (int i = 0; i < 9; ++i) reduction_epilogue = reduction_epilogue + filled({4, 1});
  auto reduced = parts[0];
  for (int i = 1; i < 7; ++i) reduced = reduced * parts[i];
  auto prologue = sum(reduced, {1}, true);
  for (int i = 0; i < 9; ++i) prologue = prologue + filled({4, 1});
  auto twice = matmul(filled({4, 4}), parts[0]), side = twice;
  for (int i = 1; i < 7; ++i) side = side + parts[i];
  twice = (twice + parts[7]) * side;
  for (int i = 8; i < 11; ++i) twice = twice + parts[i];
  auto sum5 = parts[1];
  for (int i = 2; i < 6; ++i) sum5 = sum5 + parts[i];
  auto reread_side = matmul(filled({4, 4}), parts[0]) + sum5 + parts[6] + sum5;
  const std::tuple<const char *, TensorPtr, std::optional<Op>> cases[] = {
      {"concat of 12", concat(parts), std::nullopt},
      {"12 products with a shared factor", shared, std::nullopt},
      {"a reduction of a product of 9", sum(product, {1}), std::nullopt},
      {"a matmul epilogue reading 9", epilogue, Op::MATMUL},
      {"a reduction epilogue reading 9", reduction_epilogue, Op::REDUCE},
      {"a stored prologue under a wide epilogue", prologue, Op::REDUCE},
      {"a matmul read twice in its epilogue", twice, std::nullopt},
      {"a side value read again past the split", reread_side, std::nullopt},
  };
  for (const auto &[name, out, fused] : cases)
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      GenerateOptions options{genType::WGSL};
      options.schedule = mode;
      const auto g = generate(out, options);
      check_bindings(g, name);
      check(g.launches.size() > 1, std::string(name) + " splits into stages that fit");
      if (mode == ScheduleMode::Default && fused)
        check(std::any_of(g.plan.stages.begin(), g.plan.stages.end(),
                          [&](const StagePlan &stage) {
                            return stage.compute && stage.compute != stage.value && stage.compute->op == *fused;
                          }),
              std::string(name) + " keeps part of its epilogue fused");
    }
  check(generate(concat(parts), {genType::C}).plan.stages.size() == 1, "C keeps concat in one stage");
}

static void block_plans() {
  GenerateOptions options{genType::WGSL};
  auto fixture = [&] { return generate(matmul(filled({3, 12, 5}), filled({5, 8})) + filled({8}), options); };
  auto with = [&](const StageSchedule &schedule) {
    auto g = fixture();
    g.plan.stages.at(0).schedule = schedule;
    return g;
  };
  check_bindings(fixture(), "block plan fixture");
  const StagePlan stage = fixture().plan.stages.at(0);
  struct Good {
    StageSchedule schedule;
    int lanes;
  };
  using T = TransformKind;
  const Good good[] = {
      {block(stage, 4, 8, 1, 2), 32}, {block(stage, 1, 2, 0, 2), 2},  {block(stage, 2, 1, 1, 0), 2},
      {block(stage, 1, 4, 0, 1), 4},  {block(stage, 2, 2, 1, 2), 4},  {block(stage, 3, 8, 0, 2), 24},
      {{ScheduleKind::Scalar, 0, {{T::Split, 0, 48}, {T::Unroll, 0, 6}}}, 6},
      {{ScheduleKind::Scalar, 0, {{T::Split, 0, 8}}}, 1},
  };
  for (const auto &[schedule, lanes] : good) {
    auto g = with(schedule);
    validate_plan(g.plan, genType::WGSL);
    const auto code = generate_wgsl(g.plan, g.kernel_name);
    g.source = code.source;
    g.launches = code.launches;
    check_bindings(g, "explicit block");
    check(g.launches.at(0).grid_x == static_cast<std::uint32_t>((3 * 12 * 8 / lanes + 255) / 256),
          "an explicit block's workgroups");
  }
  const std::pair<const char *, StageSchedule> bad[] = {
      {"a reduction chunk", {ScheduleKind::Scalar, 64, {{T::Unroll, 0, 8}}}},
      {"one lane", {ScheduleKind::Scalar, 0, {{T::Unroll, 0, 1}}}},
      {"negative lanes", {ScheduleKind::Scalar, 0, {{T::Unroll, 0, -4}}}},
      {"lanes that leave a tail", {ScheduleKind::Scalar, 0, {{T::Unroll, 0, 5}}}},
      {"lanes that do not divide an inner axis",
       {ScheduleKind::Scalar, 0, {{T::Split, 0, 8}, {T::Unroll, 1, 5}}}},
      {"more than 64 lanes", {ScheduleKind::Scalar, 0, {{T::Unroll, 0, 96}}}},
      {"more than 64 lanes on two axes",
       {ScheduleKind::Scalar, 0, {{T::Unroll, 0, 8}, {T::Unroll, 0, 12}}}},
      {"an axis past the nest", {ScheduleKind::Scalar, 0, {{T::Unroll, 2, 8}}}},
      {"a negative axis", {ScheduleKind::Scalar, 0, {{T::Unroll, -1, 8}}}},
      {"lanes along an unrolled axis",
       {ScheduleKind::Scalar, 0, {{T::Unroll, 0, 8}, {T::Unroll, 1, 2}}}},
      {"lanes along the reduce axis", {ScheduleKind::Scalar, 0, {{T::Unroll, 1, 5}}}},
      {"a split of the whole axis", {ScheduleKind::Scalar, 0, {{T::Split, 0, 288}}}},
      {"a split that does not divide the axis", {ScheduleKind::Scalar, 0, {{T::Split, 0, 7}}}},
  };
  for (const auto &[name, schedule] : bad) {
    const auto g = with(schedule);
    rejects<std::invalid_argument>([&] { validate_plan(g.plan, genType::WGSL); }, std::string("a block with ") + name);
    rejects<std::invalid_argument>([&] { generate_wgsl(g.plan, g.kernel_name); },
                                   std::string("the renderer on a block with ") + name);
  }
  for (const auto &[name, axis, lanes] : {std::tuple{"lanes that do not divide the axis", 1, 8},
                                         std::tuple{"an axis past the rank", 3, 2},
                                         std::tuple{"a negative axis", -1, 2},
                                         std::tuple{"one lane", 1, 1}})
    rejects<std::invalid_argument>([&] { unroll_axis(stage, axis, lanes); }, std::string("unroll_axis with ") + name);
  StagePlan unrolled = stage;
  unrolled.schedule = unroll_axis(stage, 2, 4);
  rejects<std::invalid_argument>([&] { unroll_axis(unrolled, 2, 2); }, "unroll_axis on an unrolled axis");
  auto ids = tensor({4}, {0, 1, 2, 3});
  for (const auto &out : {filled({8, 8}) * filled({8, 8}), gather(filled({8, 8}), ids, 0)}) {
    auto g = generate(out, options);
    check_bindings(g, "an elementwise or gather stage");
    g.plan.stages.at(0).schedule.transforms = {{T::Unroll, 0, 2}};
    rejects<std::invalid_argument>([&] { validate_plan(g.plan, genType::WGSL); },
                                   "lanes on a stage without a matmul or reduction");
  }
}

static void tree_plans() {
  using T = TransformKind;
  auto with = [](std::vector<Transform> transforms) {
    auto g = generate(sum(filled({4, 2048}), {1}), {genType::WGSL});
    g.plan.stages.at(0).schedule = {ScheduleKind::Scalar, 0, std::move(transforms)};
    return g;
  };
  for (int partials : {64, 128, 256}) {
    auto g = with({{T::Group, 1, partials}});
    validate_plan(g.plan, genType::WGSL);
    auto code = generate_wgsl(g.plan, g.kernel_name);
    check(code.launches.at(0).block_x == static_cast<std::uint32_t>(partials),
          std::to_string(partials) + " partials run as one workgroup of that size");
    g.source = std::move(code.source);
    g.launches = std::move(code.launches);
    check_bindings(g, std::to_string(partials) + " partials");
  }
  for (int partials : {32, 512}) {
    const auto g = with({{T::Group, 1, partials}});
    const auto message = rejects<std::invalid_argument>([&] { validate_plan(g.plan, genType::WGSL); },
                                                        std::to_string(partials) + " partials");
    check(message.find("64 to 256") != std::string::npos,
          std::to_string(partials) + " partials fail the WGSL group bound: " + message);
    rejects<std::invalid_argument>([&] { generate_wgsl(g.plan, g.kernel_name); },
                                   "the renderer on " + std::to_string(partials) + " partials");
  }
  const std::pair<const char *, std::vector<Transform>> bad[] = {
      {"96 partials", {{T::Group, 1, 96}}},
      {"groups of groups", {{T::Group, 1, 64}, {T::Group, 1, 2}}},
      {"partials with lanes", {{T::Unroll, 0, 2}, {T::Group, 2, 64}}},
      {"partials of the output axis", {{T::Group, 0, 64}}},
  };
  for (const auto &[name, transforms] : bad) {
    const auto g = with(transforms);
    rejects<std::invalid_argument>([&] { validate_plan(g.plan, genType::WGSL); }, std::string("a tree with ") + name);
    rejects<std::invalid_argument>([&] { generate_wgsl(g.plan, g.kernel_name); },
                                   std::string("the renderer on a tree with ") + name);
  }
}

static TensorPtr split_heads(const TensorPtr &x, int heads) {
  return permute(reshape(x, {x->shape[0], x->shape[1], heads, x->shape[2] / heads}), {0, 2, 1, 3});
}

static void attention_sources() {
  struct Case {
    int queries, keys, heads, head;
    std::uint32_t tile;
  };
  for (const auto &c : {Case{4096, 4096, 8, 40, 32}, Case{1024, 1024, 8, 80, 16},
                        Case{4096, 77, 8, 40, 32}, Case{100, 70, 3, 10, 64}, Case{64, 5, 1, 8, 8}}) {
    const std::string name = std::to_string(c.queries) + " queries of " + std::to_string(c.keys) +
                             " keys at d " + std::to_string(c.head);
    auto q = filled({2, c.queries, c.heads * c.head}), k = filled({2, c.keys, c.heads * c.head}),
         v = filled({2, c.keys, c.heads * c.head});
    auto scores = matmul(split_heads(q, c.heads), permute(split_heads(k, c.heads), {0, 1, 3, 2})) * tensor(0.125f);
    const auto g = generate(matmul(nn::softmax(scores), split_heads(v, c.heads)), {genType::WGSL});
    check(g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::WgslAttention,
          name + " is one attention stage");
    check_bindings(g, name);
    const std::string &source = g.launches[0].source;
    const int vec4s = (c.head + 3) / 4;
    const std::string tile = "array<vec4<f32>, " + std::to_string(c.tile * vec4s) + ">;";
    check(count(source, "var<workgroup> s0_keys: " + tile) == 1 &&
              count(source, "var<workgroup> s0_values: " + tile) == 1 && 2 * c.tile * vec4s * 16 <= 16384,
          name + " holds " + std::to_string(c.tile) + " keys in WebGPU's 16 KiB of workgroup storage");
    check((source.find("if (j0 + ") != std::string::npos) == (c.keys % c.tile != 0),
          name + " guards the keys past the end only when the tile does not divide them");
  }
  {
    auto q = filled({12, 256, 64}), k = filled({12, 256, 64}), v = filled({12, 256, 64});
    const auto mask = filled({256, 256});
    const auto g = generate(matmul(nn::softmax(matmul(q, transpose(k)) / tensor(8.0f) + mask), v), {genType::WGSL});
    check(g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::WgslAttention &&
              g.launches[0].read_buffers.size() == 4,
          "a masked attention is one stage that reads q, k, the mask and v");
    check_bindings(g, "masked attention");
    const std::string &source = g.launches[0].source;
    check(count(source, "let ma = row * 256u;") == 1 && count(source, "[ma + j0 + 31u]") == 1 &&
              count(source, ") / f32_bits(0x41000000u) + s0_") == 32,
          "each score divides by 8 and adds the mask row's entry for its key");
  }
}

static void constants() {
  auto x = tensor({3}, {1, 2, 3});
  const float inf = std::numeric_limits<float>::infinity();
  auto g = unchecked_kernel(maximum(x, tensor(-inf)) + tensor(0.5f), "constants");
  // A constant expression may not be or compute an infinity, so every float
  // constant is a runtime value.
  check(g.source.find("f32_bits(0xff800000u)") != std::string::npos, "negative infinity is a runtime value");
  check(g.source.find("f32_bits(0x3f000000u)") != std::string::npos, "finite constants keep their bits");
  check(g.source.find("bitcast<f32>(0x") == std::string::npos, "no constant-expression float");
  rejects([&] { generate(x * tensor(2.0f), {genType::WGSL, "_"}); }, "kernel name '_'");
  // WGSL rejects a bitcast of a negative abstract integer, which a padded read
  // at a constant coordinate would make, so every bitcast<u32> takes a name.
  auto corner = unchecked_kernel(slice(pad(tensor({1}, {42}), {{1, 0}}, -1.0f), 0, 0, 1), "constant-coordinate pad");
  size_t bitcasts = 0;
  for (size_t at = corner.source.find("bitcast<u32>("); at != std::string::npos;
       at = corner.source.find("bitcast<u32>(", at + 1), bitcasts++) {
    const char next = corner.source[at + std::string("bitcast<u32>(").size()];
    check(std::isalpha(static_cast<unsigned char>(next)) || next == '_',
          "a pad bound bitcasts a named i32, not a constant expression");
  }
  check(bitcasts > 0, "the constant-coordinate pad tests its bound");
}

static void helpers() {
  auto x = tensor({4}, {-2, -0.5f, 0.5f, 2});
  auto g = unchecked_kernel(erf(x) + sin(x) + cos(x) + tanh(x) + pow(x, tensor(3.0f)), "helpers");
  for (const char *helper : {"fn erf_f32(", "fn trig_f32(", "fn pow_f32(",
                             "fn f32_bits("})
    check(g.source.find(helper) != std::string::npos, std::string("defines ") + helper);
  auto plain = unchecked_kernel(x * tensor(2.0f), "no helpers");
  check(plain.source.find("fn erf_f32(") == std::string::npos, "unused helpers are omitted");
}

static void narrow_loads() {
  auto w = tensor({3}, StorageType::BF16, {0x3F80, 0x4000, 0xC040});
  auto h = tensor({3}, StorageType::F16, {0x3C00, 0x4000, 0xC200});
  auto x = tensor({3}, {1, 2, 3});
  const auto both = unchecked_kernel(w * x + h, "bf16 and f16 inputs").source;
  check(count(both, ": array<u32>;") == 2 && count(both, ": array<f32>;") == 2,
        "each narrow input binds as packed u32 words, the others as f32");
  check(count(both, "fn widen_bf16(") == 1 && count(both, "fn widen_f16(") == 1, "each widening is defined once");
  const auto bf16 = unchecked_kernel(w * x, "a bf16 input").source;
  check(bf16.find("fn s0_buf0_at(i: u32) -> f32 { return widen_bf16(s0_buf0[i >> 1u], i); }") != std::string::npos,
        "a bf16 binding gets one reader:\n" + bf16);
  check(bf16.find("s0_buf0_at(u32(") != std::string::npos, "loads go through the reader");
  check(bf16.find("fn widen_f16(") == std::string::npos, "an unused widening is omitted");
  const auto plain = unchecked_kernel(widen(w) * x, "a widened bf16 input").source;
  check(plain.find("array<u32>") == std::string::npos && plain.find("widen_") == std::string::npos &&
            plain.find("_at(") == std::string::npos,
        "a float32 kernel declares and calls no widening");

  const auto filters = tensor({64, 64, 3, 3}, StorageType::F16, std::vector<std::uint16_t>(64 * 64 * 9, 0x3C00));
  const auto image = tensor({1, 64, 32, 32}, std::vector<float>(64 * 32 * 32, 0.5f));
  const auto conv = unchecked_kernel(nn::conv2d(image, filters, nullptr, 1, 1), "an f16 convolution");
  const auto wide_conv = unchecked_kernel(nn::conv2d(image, widen(filters), nullptr, 1, 1), "a widened convolution");
  check(conv.launches.size() == wide_conv.launches.size(), "the f16 conv runs the f32 conv's stages");
  const auto &tiled = conv.launches.back().source;
  const size_t fill = tiled.find("workgroupBarrier();"), body = tiled.find("workgroupBarrier();", fill + 1);
  check(tiled.find("var<workgroup> ") != std::string::npos && fill != std::string::npos && body != std::string::npos,
        "the conv widens its f16 filter into workgroup memory between two barriers:\n" + tiled);
  check(tiled.find("_at(u32(", body) == std::string::npos && tiled.find("_tile0[", body) != std::string::npos,
        "the conv's terms read the widened filter from workgroup memory:\n" + tiled);
  check(tiled.find("return;") == std::string::npos && tiled.find("if (in_range) {") != std::string::npos,
        "every invocation reaches the barriers, and only those of an output store");
  check(wide_conv.launches.back().source.find("var<workgroup>") == std::string::npos,
        "a float32 filter is read in place");

  std::vector<std::shared_ptr<Tensor>> scales;
  for (int i = 0; i < 3; ++i)
    scales.push_back(tensor({4096, 1}, StorageType::F16, std::vector<std::uint16_t>(4096, 0x3C00)));
  const auto activations = zeros({4096, 64});
  const auto scaled = unchecked_kernel(sum(activations * scales[0] * scales[1] * scales[2], {0}), "three f16 scales").source;
  size_t workgroup_bytes = 0, tiles = 0;
  std::istringstream lines(scaled);
  for (std::string line; std::getline(lines, line);)
    if (line.rfind("var<workgroup> ", 0) == 0 && line.find("_tile") != std::string::npos) {
      workgroup_bytes += (std::stoul(line.substr(line.find("array<f32, ") + 11)) * 4 + 15) / 16 * 16;
      ++tiles;
    }
  check(tiles == 3 && workgroup_bytes <= 16384,
        "three tiles fit WebGPU's 16 KiB of workgroup memory once each rounds up to 16 bytes:\n" + scaled);

  const auto right = tensor({64, 256}, StorageType::F16, std::vector<std::uint16_t>(64 * 256, 0x3C00));
  const auto left = tensor({512, 64}, std::vector<float>(512 * 64, 0.5f));
  const auto product = unchecked_kernel(matmul(left, right), "an f16 matmul").source;
  const auto wide_product = unchecked_kernel(matmul(left, widen(right)), "a widened matmul").source;
  const std::string reader = "s0_buf1_at(u32(";
  std::set<std::string> indices;
  for (size_t at = product.find(reader); at != std::string::npos; at = product.find(reader, at + 1))
    check(indices.insert(product.substr(at, product.find(')', at) - at)).second,
          "an f16 element that several output lanes read is widened once:\n" + product);
  check(indices.size() > 1 && indices.size() < count(wide_product, "s0_buf1["),
        "the f32 matmul reads its right operand more often than the f16 matmul widens it");

  const auto rows = tensor({64, 256}, StorageType::F16, std::vector<std::uint16_t>(64 * 256, 0x3C00));
  const auto matvec = unchecked_kernel(sum(rows * tensor({256}, std::vector<float>(256, 1)), {1}), "an f16 mat-vec");
  check(matvec.launches.size() == 1 && matvec.launches[0].source.find("s0_buf0_at(u32(") != std::string::npos &&
            matvec.source.find("_tile") == std::string::npos,
        "a mat-vec widens its f16 weights as it loads them:\n" + matvec.source);
}

static void grouping_locale() {
  std::vector<float> ids(64);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<float>(i * 31 % 2000);
  auto q = filled({2, 64, 64}), k = filled({2, 64, 64}), v = filled({2, 64, 64});
  const auto attention = matmul(nn::softmax(matmul(q, transpose(k)) * tensor(0.125f)), v);
  std::vector<std::shared_ptr<Tensor>> scales;
  for (int i = 0; i < 3; ++i)
    scales.push_back(tensor({4096, 1}, StorageType::F16, std::vector<std::uint16_t>(4096, 0x3C00)));
  const auto small_tiled = sum(zeros({4096, 64}) * scales[0] * scales[1] * scales[2], {0});
  const std::tuple<std::string, TensorPtr, std::function<bool(const GeneratedKernel &)>> cases[] = {
      {"5000-row scalar stage", ones({3, 5000}) * full({3, 5000}, 2.0f),
       [](const GeneratedKernel &g) { return g.launches.at(0).grid_x * wgsl_workgroup_size >= 15000; }},
      {"tree reduction", sum(ones({3, 5000}), {1}),
       [](const GeneratedKernel &g) { return groups_steps(g.launches.at(0).schedule); }},
      {"small tiled f16 stage", small_tiled,
       [](const GeneratedKernel &g) {
         return g.launches.back().block_x == wgsl_workgroup_size / 2 &&
                g.launches.back().source.find("var<workgroup> ") != std::string::npos;
       }},
      {"fused attention", attention,
       [](const GeneratedKernel &g) {
         return g.launches.size() == 1 && g.launches[0].schedule.kind == ScheduleKind::WgslAttention &&
                g.launches[0].source.find("array<vec4<f32>, 512>") != std::string::npos;
       }},
      {"2000-row gather", gather(full({2000, 4}, 1.5f), tensor({64}, ids), 0),
       [](const GeneratedKernel &g) { return g.source.find("< f32_bits(0x44fa0000u)") != std::string::npos; }},
      {"2000-column pad", pad(ones({3, 2000}), {{0, 0}, {5, 5}}),
       [](const GeneratedKernel &g) { return g.source.find(") < 2000u);") != std::string::npos; }},
  };
  for (const auto &[name, out, reaches] : cases) {
    const auto [classic, grouped] = classic_and_grouped([&] { return generate(out, {genType::WGSL}); });
    check(reaches(classic), name + " reaches its stage kind:\n" + classic.source);
    check(classic.source == grouped.source, name + " source ignores the global locale:\n" + grouped.source);
    check(classic.launches.size() == grouped.launches.size(), name + " launch count ignores the global locale");
    for (size_t i = 0; i < classic.launches.size(); ++i)
      check(classic.launches[i].source == grouped.launches[i].source,
            name + " launch " + std::to_string(i) + " ignores the global locale");
    compiled_by_dawn.emplace_back(name + " under a grouping locale", grouped);
  }
}

static void devices() {
  CompileOptions c_on_webgpu{Device::webgpu()};
  c_on_webgpu.backend = Backend::C;
  rejects<std::invalid_argument>([&] { Kernel::compile(tensor({1}, {1}) * tensor(2.0f), c_on_webgpu); },
                                 "C on a WebGPU device");
}

// Dawn's Null backend validates WGSL and pipelines as a GPU adapter does, and
// needs no GPU. A device that requests no limits gets WebGPU's defaults, which
// every adapter supports.
static std::shared_ptr<webgpu_detail::DeviceState> null_device() {
  using namespace webgpu_detail;
  const Procs &p = procs();
  WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
  options.backendType = WGPUBackendType_Null;
  WGPUAdapter adapter = nullptr;
  WGPURequestAdapterCallbackInfo found = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
  found.mode = WGPUCallbackMode_WaitAnyOnly;
  found.callback = [](WGPURequestAdapterStatus status, WGPUAdapter a, WGPUStringView, void *out, void *) {
    if (status == WGPURequestAdapterStatus_Success) *static_cast<WGPUAdapter *>(out) = a;
  };
  found.userdata1 = &adapter;
  wait(p.InstanceRequestAdapter(instance(), &options, found));
  if (!adapter) return nullptr;
  const Ref<WGPUAdapter> owned(adapter, p.AdapterRelease);
  WGPUDevice device = nullptr;
  WGPURequestDeviceCallbackInfo made = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
  made.mode = WGPUCallbackMode_WaitAnyOnly;
  made.callback = [](WGPURequestDeviceStatus status, WGPUDevice d, WGPUStringView, void *out, void *) {
    if (status == WGPURequestDeviceStatus_Success) *static_cast<WGPUDevice *>(out) = d;
  };
  made.userdata1 = &device;
  const WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
  wait(p.AdapterRequestDevice(adapter, &descriptor, made));
  if (!device) return nullptr;
  auto state = std::make_shared<DeviceState>();
  state->name = "Dawn's Null device";
  state->device = Ref<WGPUDevice>(device, p.DeviceRelease);
  return state;
}

static std::string compile_error(webgpu_detail::DeviceState &state, const GeneratedKernel &g) {
  using namespace webgpu_detail;
  std::lock_guard lock(state.mutex);
  try {
    scoped(lock, state, "compiling " + g.kernel_name, [&] {
      std::vector<Ref<WGPUBuffer>> buffers;
      for (const auto &b : g.bindings) buffers.push_back(create_buffer(state, b.byte_size, WGPUBufferUsage_Storage));
      for (const auto &launch : g.launches) {
        std::vector<WGPUBuffer> bound;
        std::vector<size_t> bytes;
        for (size_t b : wgsl_stage_bindings(launch)) {
          bound.push_back(buffers.at(b).get());
          bytes.push_back(g.bindings.at(b).byte_size);
        }
        create_dispatch(state, launch, bound, bytes);
      }
    });
  } catch (const std::exception &e) {
    return e.what();
  }
  return {};
}

static size_t front_end(webgpu_detail::DeviceState &state) {
  size_t launches = 0;
  for (const auto &[name, g] : compiled_by_dawn) {
    const auto error = compile_error(state, g);
    check(error.empty(), name + " compiles: " + error);
    launches += g.launches.size();
  }
  check(launches > 1000, "the front end compiled " + std::to_string(launches) + " modules");

  auto mutated = [&](GeneratedKernel g, const std::string &what, auto mutate) {
    mutate(g.launches.at(0).source);
    const auto error = compile_error(state, g);
    check(!error.empty(), "the front end rejects " + what);
    return error;
  };
  auto replace = [](const std::string &from, const std::string &to) {
    return [=](std::string &source) {
      const size_t at = source.find(from);
      check(at != std::string::npos, "the module holds " + from);
      source.replace(at, from.size(), to);
    };
  };
  auto first_line = [](const std::string &statement) {
    return [=](std::string &source) { source.insert(source.find("let tid"), statement + "\n  "); };
  };
  const auto constants = unchecked_kernel(maximum(tensor({3}, {1, 2, 3}), tensor(-std::numeric_limits<float>::infinity())) + tensor(0.5f), "rejections");
  mutated(constants, "a constant-expression infinity",
          replace("f32_bits(0xff800000u)", "bitcast<f32>(0xff800000u)"));
  mutated(constants, "a written binding declared read-only", replace("read_write>", "read>"));
  mutated(constants, "a missing semicolon", replace("return; }", "return }"));
  mutated(constants, "a call of an undefined function", replace("f32_bits(0x3f000000u)", "f32_from(0x3f000000u)"));
  check(compile_error(state, constants).empty(), "the unmutated kernel compiles");
  auto with_tile = [&](int floats) {
    return [=](std::string &source) {
      source.insert(0, "var<workgroup> tile: array<f32, " + std::to_string(floats) + ">;\n");
      first_line("tile[lid] = 0.0;")(source);
    };
  };
  auto fits = constants;
  with_tile(4096)(fits.launches.at(0).source);
  check(compile_error(state, fits).empty(), "16 KiB of workgroup storage compiles");
  mutated(constants, "4 bytes of workgroup storage past 16 KiB", with_tile(4097));
  auto nine = constants;
  nine.launches.at(0).read_buffers.assign(8, 0);
  const auto error = compile_error(state, nine);
  check(error.find("storage buffers (9) in the Compute stage exceeds") != std::string::npos,
        "the front end rejects a ninth storage binding: " + error);
  return launches;
}

int main(int argc, char **argv) {
  const bool dawn = argc > 1 && std::strcmp(argv[1], "--dawn") == 0;
  const bool require = argc > 2 && std::strcmp(argv[2], "--require") == 0;
  try {
    numeric_corpus();
    tree_schedules();
    block_schedules();
    reread_values();
    binding_limit();
    block_plans();
    tree_plans();
    attention_sources();
    constants();
    helpers();
    narrow_loads();
    grouping_locale();
    devices();
    if (dawn) {
      const auto library = webgpu_library();
      const auto device = library.loaded ? null_device() : nullptr;
      if (!device) {
        std::cerr << "webgpu: " << (library.loaded ? "Dawn has no Null adapter" : library.error) << '\n';
        return require ? 1 : 77;
      }
      std::cout << "Dawn's WGSL front end compiled " << front_end(*device) << " modules\n";
    }
    std::cout << "webgpu source tests passed: " << checks << " checks\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
