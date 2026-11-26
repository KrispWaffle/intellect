#include "support/check.hpp"
#include "support/schedule_cases.hpp"
#include "support/strict_sums.hpp"
#include "support/cuda_poison.hpp"
#include "frontend/autograd.hpp"
#include "runtime/jit.hpp"
#include "frontend/nn.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/program_plan.hpp"
#include "backends/cuda/jit.hpp"
#include <filesystem>
#include <iostream>
#include <set>

namespace {
class PrologueTests {
  struct Case {
    std::string name;
    TensorPtr root;
    bool exact_default = false;
    bool nan_bits = false;
  };

  static TensorPtr input(std::vector<int> shape) {
    std::vector<float> values(checked_numel(shape));
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 16.0f;
    return tensor(std::move(shape), std::move(values));
  }

  static TensorPtr shared_by_two_stages(const TensorPtr &m) { return m - sum(m * m, {1}, true); }

  static GenerateOptions options(genType backend, ScheduleMode mode, bool optimize = true) {
    GenerateOptions result{backend};
    result.schedule = mode;
    result.optimize = optimize;
    return result;
  }

  static CudaJitOptions jit() {
    CudaJitOptions result;
    result.context = poison_allocations_and_share_context();
    return result;
  }

  static size_t scratch_bytes(const KernelPlan &plan) {
    size_t bytes = 0;
    for (const auto &buffer : plan.buffer_specs)
      if (buffer.role == BufferRole::Scratch)
        bytes += checked_numel(buffer.shape) * sizeof(float);
    return bytes;
  }

  static KernelPlan plan(const TensorPtr &value, genType backend, ScheduleMode mode, bool optimize) {
    ComputationGraph graph;
    auto root = graph.lower(value);
    if (optimize) graph.optimize(root);
    return plan_stages(root, backend, mode);
  }

  static GeneratedKernel unfused_kernel(const TensorPtr &root, genType backend, bool optimize) {
    const auto go = options(backend, ScheduleMode::Baseline, optimize);
    return kernel_detail::render_plan(unfused(generate(root, go).plan, backend), go);
  }

  static bool materialized(const KernelPlan &plan, const IOpPtr &value) {
    return std::any_of(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                       [&](const auto &buffer) { return buffer.source == value; });
  }

  static void same(const std::vector<float> &actual, const std::vector<float> &expected,
                   const std::string &name, bool exact = true, bool nan_bits = false) {
    check(actual.size() == expected.size(), name + " size");
    for (size_t i = 0; i < actual.size(); ++i) {
      const bool bits = std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]);
      const bool nan = !nan_bits && std::isnan(actual[i]) && std::isnan(expected[i]);
      check(bits || nan || (!exact && std::isfinite(actual[i]) && std::isfinite(expected[i]) &&
                           std::fabs(actual[i] - expected[i]) <= 3e-5f * (1 + std::fabs(expected[i]))),
            name + " element " + std::to_string(i));
    }
  }

  static std::vector<Case> workloads(bool with_gradients) {
    auto x = input({3, 65}), gain = input({65}), bias = input({65});
    auto centered = x - mean(x, {1}, true);
    auto norm = centered / sqrt(mean(centered * centered, {1}, true) + tensor(1e-5f)) * gain + bias;
    auto log_probs = nn::log_softmax(x);
    std::vector<Case> result{{"norm", norm}, {"log_softmax", log_probs},
      {"softmax", exp(log_probs)},
      {"sparse_ce", nn::sparse_categorical_crossentropy(x, tensor({3}, {0, 31, 64}))}};
    if (with_gradients) {
      const size_t forwards = result.size();
      auto weights = input({3, 65});
      for (size_t i = 0; i < forwards; ++i) {
        auto loss = result[i].root->shape.empty() ? result[i].root : sum(result[i].root * weights);
        const auto parameters = i == 0 ? Tensors{x, gain, bias} : Tensors{x};
        auto grads = gradients(loss, parameters);
        for (size_t j = 0; j < grads.size(); ++j)
          result.push_back({result[i].name + "_gradient_" + std::to_string(j), grads[j]});
      }
    }
    return result;
  }

  static std::vector<Case> edge_cases() {
    auto x = input({3, 65}), bias = input({65}), rows = input({3, 1});
    auto cube = input({3, 7, 5});
    auto empty_output = input({0, 65}), empty_domain = input({3, 0});
    auto columns = input({7, 1025});
    auto shared = exp(x);
    std::vector<Case> result{
      {"broadcast", sum((x - rows) * (bias + tensor(0.25f)), {1})},
      {"nonadjacent_axes", sum(exp(cube), {0, 2}, true)},
      {"prefix_axis", mean(cube * cube, {0}, true)},
      {"many_output_columns", sum(columns * columns, {0})},
      {"empty_output", sum(exp(empty_output), {1}), true},
      {"empty_sum", sum(exp(empty_domain), {1}), true},
      {"empty_mean", mean(exp(empty_domain), {1}), true},
      {"expand", sum(expand(rows, {3, 65}) * bias, {1})},
      {"identity_reduction", sum(reduce(exp(x), ReduceKind::Sum, std::vector<int>{}), {1})},
      {"nested_epilogue", sum(sqrt(sum(x * x, {1}) + tensor(0.25f)))},
      {"deep_epilogue", sum(sqrt(sum(x * x, {1})) * exp(input({3})))},
      {"deep_shared", sum((shared + rows) * (shared - bias), {1}, true) + sum(shared, {1}, true)},
      {"reshape_prologue", sum(reshape(x * x, {5, 39}), {1})},
      {"permute_prologue", sum(transpose(x * x), {1})},
      {"reread_math_operand", sum(input({16, 40}) * (nn::silu(input({1, 40})) * input({1, 40})), {1})},
      {"reread_product", sum(input({16, 40}) * (input({1, 40}) * input({1, 40}) + tensor(0.5f)), {1})},
      {"reread_math_slice", sum(input({4, 40}) * slice(exp(input({1, 400})), 1, 0, 40), {1})},
      {"reread_product_of_stored_pad",
       sum(input({2, 40}) * (pad(exp(input({1, 38})), {{0, 0}, {1, 1}}) * input({1, 40})), {1})},
      {"recomputed_by_two_stages", shared_by_two_stages(x * tensor(3.0f))},
      {"stored_for_two_stages", shared_by_two_stages(x * bias + rows * x)},
    };
    std::vector<float> special(6 * 65, 0.0f);
    special[64] = -0.0f;
    std::fill_n(special.begin() + 65, 65, -0.0f);
    special[129] = 0.0f;
    special[2 * 65 + 31] = std::bit_cast<float>(0x7fc00031u);
    special[2 * 65 + 32] = std::bit_cast<float>(0x7fc00032u);
    special[3 * 65 + 32] = std::bit_cast<float>(0x7fc00042u);
    special[3 * 65 + 64] = std::bit_cast<float>(0x7fc00064u);
    special[4 * 65] = std::numeric_limits<float>::infinity();
    special[4 * 65 + 64] = -std::numeric_limits<float>::infinity();
    std::fill_n(special.begin() + 5 * 65, 65, 2.0f);
    auto values = tensor({6, 65}, std::move(special));
    result.push_back({"min_specials", (min)(-values, {1}), true, true});
    result.push_back({"max_specials", (max)(-values, {1}), true, true});
    result.push_back({"sum_nan", sum(-values, {1})});
    for (auto &c : convolutions())
      result.push_back(std::move(c));
    return result;
  }

  struct GatherLoad {
    std::string name;
    TensorPtr root;
    HostTensor expected;
    size_t loads;
    std::optional<size_t> default_loads = std::nullopt;
  };

  static TensorPtr leaf(const HostTensor &h) { return tensor(h.shape, h.values); }

  // Reductions over gathered rows, with strict sums from the host, and how
  // many of each graph's gathers no stage stores, under Default when that
  // differs.
  static std::vector<GatherLoad> gather_loads() {
    HostRandom rng(20261125);
    const auto table = host_random(rng, {9, 5, 40}), scales = host_random(rng, {9, 5, 8});
    const auto x = host_random(rng, {40});
    const HostTensor ids{{4}, {3, 0, 8, 3}}, strays{{4}, {3, -1, 9, 2.5f}}, none{{0}, {}};
    const HostTensor columns{{3}, {4, 0, 2}}, no_rows{{0, 5, 40}, {}}, one{{}, {1.0f}};
    const auto t = leaf(table), s = leaf(scales), v = leaf(x), i = leaf(ids);
    const auto total = [](const HostTensor &h, std::vector<int> axes) {
      return host_reduce(h, ReduceKind::Sum, axes, false);
    };
    const auto rows = host_gather(table, ids, 0);
    const auto g = gather(t, i);
    const auto product = g * v;
    auto grouped = host_binary('*', HostTensor{{4, 5, 8, 5}, rows.values},
                               HostTensor{{4, 5, 8, 1}, host_gather(scales, ids, 0).values});
    grouped.shape = {4, 5, 40};
    const auto host_product = host_binary('*', rows, x);
    const auto row_sums = total(host_product, {2});
    // Default ends the matmul's epilogue at the sum with the gathered bias,
    // whose stage then reads a stored gather. Baseline has no such stage.
    const auto a = host_random(rng, {4, 3}), b = host_random(rng, {3, 5}), z = host_random(rng, {10});
    const auto biases = host_random(rng, {9, 5});
    auto biased = host_binary('+', host_matmul(a, b), host_gather(biases, ids, 0));
    biased.shape = {2, 10};
    return {
        {"product", sum(product, {2}), row_sums, 1},
        {"operand", sum(g, {2}), total(rows, {2}), 1},
        {"max", (max)(g, {2}), host_reduce(rows, ReduceKind::Max, {2}, false), 1},
        {"strays", sum(gather(t, leaf(strays)) * v, {2}),
         total(host_binary('*', host_gather(table, strays, 0), x), {2}), 1},
        {"computed_ids", sum(gather(t, i * leaf(one)) * v, {2}), row_sums, 1},
        {"over_ids", sum(product, {0}), total(host_product, {0}), 1},
        {"axis", sum(gather(t, leaf(columns), 1) * v, {2}),
         total(host_binary('*', host_gather(table, columns, 1), x), {2}), 1},
        {"grouped_scales",
         sum(reshape(reshape(g, {4, 5, 8, 5}) * reshape(gather(s, i), {4, 5, 8, 1}), {4, 5, 40}) * v, {2}),
         total(host_binary('*', grouped, x), {2}), 2},
        {"no_ids", sum(gather(t, leaf(none)) * v, {2}), HostTensor{{0, 5}, {}}, 1},
        {"no_rows", sum(gather(leaf(no_rows), i) * v, {2}),
         total(host_binary('*', host_gather(no_rows, ids, 0), x), {2}), 1},
        {"two_readers", sum(product, {2}) + sum(g, {2}), host_binary('+', row_sums, total(rows, {2})), 0},
        {"reader_of_two_stages", sum(shared_by_two_stages(reshape(product, {20, 40})), {1}),
         [&] {
           HostTensor m{{20, 40}, host_product.values};
           return total(host_binary('-', m, host_reduce(host_binary('*', m, m), ReduceKind::Sum, {1}, true)), {1});
         }(), 0},
        {"elementwise_reader", product, host_product, 0},
        {"matmul_epilogue_reader",
         sum(reshape(matmul(leaf(a), leaf(b)) + gather(leaf(biases), i), {2, 10}) * leaf(z), {1}),
         total(host_binary('*', biased, z), {1}), 1, 0},
    };
  }

  static size_t stored_gathers(const KernelPlan &plan) {
    return static_cast<size_t>(std::count_if(plan.stages.begin(), plan.stages.end(), [](const StagePlan &stage) {
      return stage.value->op == Op::GATHER;
    }));
  }

  static size_t gathers(const IOpPtr &root) {
    std::set<const IOp *> seen;
    std::vector<const IOp *> pending{root.get()};
    size_t count = 0;
    while (!pending.empty()) {
      const IOp *node = pending.back();
      pending.pop_back();
      if (!seen.insert(node).second) continue;
      count += node->op == Op::GATHER;
      for (const auto &source : node->src) pending.push_back(source.get());
    }
    return count;
  }

  static void gather_load_plans() {
    for (const auto &c : gather_loads())
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
        for (bool optimize : {false, true})
          for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
            const auto p = plan(c.root, backend, mode, optimize);
            const auto name = c.name + ", backend " + std::to_string(static_cast<int>(backend)) + ", schedule " +
                              std::to_string(static_cast<int>(mode)) + (optimize ? ", optimized" : "");
            const size_t loads = mode == ScheduleMode::Default ? c.default_loads.value_or(c.loads) : c.loads;
            check(gathers(p.root) - stored_gathers(p) == loads,
                  name + ": " + std::to_string(loads) + " gathers are loads of the reduction");
          }
    // A square reads its operand twice. A walk that follows both reads visits the first of 40 squares 2^40 times.
    auto squares = leaf(HostTensor{{4, 8}, std::vector<float>(32, 1.0f)});
    for (int i = 0; i < 40; ++i) squares = squares * squares;
    check(stored_gathers(plan(sum(squares, {1}), genType::C, ScheduleMode::Default, false)) == 0,
          "a sum of 40 squares is planned");
  }

  static void gather_load_runs(const JitOptions &cc, const JitOptions &clang) {
    for (const auto &c : gather_loads())
      for (auto backend : {genType::C, genType::LLVM}) {
        const auto &compiler = backend == genType::C ? cc : clang;
        if (compiler.compiler.empty()) continue;
        for (bool optimize : {false, true})
          for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
            const auto name = "gather load " + c.name + " native backend=" + std::to_string(static_cast<int>(backend)) +
                              " mode=" + std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : "");
            auto kernel = JitKernel::compile(c.root, options(backend, mode, optimize), compiler);
            same(run_poisoned(JitKernel::compile(strict_sums(kernel.generated()), compiler), name + " strict sums"),
                 c.expected.values, name + " strict sums");
            same(run_poisoned(kernel, name), c.expected.values, name, false);
          }
      }
  }

  static TensorPtr window_sum(const TensorPtr &x, const TensorPtr &w) {
    auto unfold = [](TensorPtr t, int a) {
      const int length = t->shape[a];
      auto one = t->shape, copies = t->shape, flat = t->shape, rows = t->shape;
      one.insert(one.begin() + a, 1);
      copies.insert(copies.begin() + a, 4);
      flat[a] = 4 * length;
      rows[a] = length + 1;
      rows.insert(rows.begin() + a, 3);
      t = slice(reshape(expand(reshape(t, one), copies), flat), a, 0, 3 * (length + 1));
      return slice(reshape(t, rows), a + 1, 0, length - 2);
    };
    const auto &s = x->shape;
    auto windows = unfold(unfold(pad(x, {{0, 0}, {0, 0}, {1, 1}, {1, 1}}), 2), 4);
    return sum(reshape(windows, {s[0], 1, s[1], 3, s[2], 3, s[3]}) *
                   reshape(w, {1, w->shape[0], s[1], 3, 1, 3, 1}),
               {2, 3, 5});
  }

  static std::vector<Case> convolutions() {
    auto x = input({2, 3, 6, 6}), w = input({4, 3, 3, 3}), b = input({4});
    auto nhwc = permute(input({2, 6, 6, 3}), {0, 3, 1, 2});
    auto depthwise = permute(input({1, 8, 8, 4}), {0, 3, 1, 2});
    return {{"conv2d", nn::conv2d(x, w, b, 1, 1)},
            {"window_sum", window_sum(x, w) + reshape(b, {4, 1, 1})},
            {"conv2d_dropout_unpadded", nn::conv2d(nn::dropout(x, 0.5f), w, b)},
            {"conv2d_random_unpadded", nn::conv2d(stateless_uniform(tensor({1}, {3.0f}), {2, 3, 6, 6}, 5), w, b)},
            {"conv2d_permuted_unpadded", nn::conv2d(nhwc, w, b)},
            {"conv2d_permuted_depthwise_stride", nn::conv2d(depthwise, input({4, 1, 3, 3}), nullptr, 3, 1, 1, 4)}};
  }

public:
  static void structure() {
    auto x = input({1025, 65}), bias = input({65});
    const Tensors roots{sum(x * x, {1}), sum(exp(x - bias), {1}),
      sum(expand(input({1025, 1}), {1025, 65}) * bias, {1}),
      sum(reduce(exp(x), ReduceKind::Sum, std::vector<int>{}), {1})};
    for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA})
      for (bool optimize : {false, true}) {
        for (const auto &root : roots) {
          auto stored = unfused(plan(root, backend, ScheduleMode::Baseline, optimize), backend);
          check(stored.stages.size() == 2, "the unfused plan stores the producer");
          for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
            auto fused = plan(root, backend, mode, optimize);
            check(fused.stages.size() == 1, "prologue removes one stage");
            const auto &stage = fused.stages.front();
            check(stage.compute->op == Op::REDUCE && !materialized(fused, stage.compute->src[0]),
                  "reduction computes its producer without a buffer");
            check(scratch_bytes(stored) - scratch_bytes(fused) == 1025 * 65 * sizeof(float),
                  "prologue removes one full-size intermediate");
            if (backend == genType::CUDA)
              check(generate_cuda(fused, "fused").launches.size() + 1 ==
                    generate_cuda(stored, "stored").launches.size(), "prologue removes one launch");
          }
        }
        for (const auto &c : workloads(false)) {
          auto stored = unfused(plan(c.root, backend, ScheduleMode::Baseline, optimize), backend);
          for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
            auto fused = plan(c.root, backend, mode, optimize);
            check(fused.stages.size() < stored.stages.size(), c.name + " stage budget");
            check(scratch_bytes(fused) < scratch_bytes(stored), c.name + " scratch budget");
          check(std::any_of(fused.stages.begin(), fused.stages.end(), [&](const auto &stage) {
                    return stage.schedule.kind == ScheduleKind::CudaTreeRow ||
                           (stage.compute && stage.compute->op == Op::REDUCE &&
                            !materialized(fused, stage.compute->src[0]));
                  }), c.name + " short reduction prologue policy");
          }
        }
      }

    for (auto backend : {genType::C, genType::LLVM, genType::CUDA}) {
      const auto schedules = backend == genType::CUDA
          ? std::vector<TestSchedule>{cuda_reduction_tile()}
          : std::vector<TestSchedule>{cpu_block_schedule(4), cpu_block_schedule(8)};
      for (const auto &schedule : schedules) {
        auto generated = generate(roots.front(), options(backend, ScheduleMode::Default));
        generated.plan.stages.front().schedule = schedule.of(generated.plan.stages.front());
        if (backend != genType::CUDA) {
          validate_plan(generated.plan, backend);
          render_test_plan(generated);
          continue;
        }
        rejects([&] { validate_plan(generated.plan, backend); }, "blocked prologue validation");
        rejects([&] { render_test_plan(generated); }, "blocked prologue rendering");
      }
    }

    for (auto backend : {genType::C, genType::CUDA}) {
      ComputationGraph graph;
      auto producer = x * x;
      auto shared = graph.lower(reshape(sum(producer, {1}), {1025, 1}) + producer);
      auto plan = plan_stages(shared, backend, ScheduleMode::Default);
      check(materialized(plan, graph.lower(producer)), "multiple-consumer producer stays materialized");

      auto nested = graph.lower(sum(sqrt(sum(x, {1}) + tensor(0.25f))));
      auto inner = nested->src[0]->src[0]->src[0];
      auto nested_plan = plan_stages(nested, backend, ScheduleMode::Default);
      check(nested_plan.stages.size() == 2 && materialized(nested_plan, inner) &&
            !materialized(nested_plan, nested->src[0]),
            "the outer reduction takes the nested epilogue as its prologue");

      auto mat = graph.lower(sum(matmul(input({3, 4}), input({4, 65})), {1}));
      check(materialized(plan_stages(mat, backend, ScheduleMode::Default), mat->src[0]), "matmul boundary preserved");
      auto biased = matmul(input({1025, 4}), input({4, 65})) + bias;
      for (const auto &operand : {biased, exp(biased)}) {
        auto retained = plan_stages(graph.lower(sum(operand, {1})), backend, ScheduleMode::Default);
        check(retained.stages.size() == 2 && retained.stages[0].value == graph.lower(operand) &&
              retained.stages[0].compute->op == Op::MATMUL,
              "a matmul epilogue keeps the reduction's operand instead of a prologue");
      }
      for (const auto &root : {sum(reshape(x * x, {65, 1025}), {1}), sum(transpose(x * x), {1})}) {
        auto remapped = graph.lower(root);
        auto remap_plan = plan_stages(remapped, backend, ScheduleMode::Default);
        check(remap_plan.stages.size() == 1 && !materialized(remap_plan, remapped->src[0]) &&
              !materialized(remap_plan, remapped->src[0]->src[0]),
              "index remap reads its producer without a copy");
      }

      auto forest = program_detail::plan_program({sum(producer, {1}), producer, producer}, options(backend, ScheduleMode::Default));
      program_detail::validate_program(forest);
      check(forest.stages.size() == 2 && forest.results[0] != forest.results[1] &&
            forest.results[1] == forest.results[2], "requested producer remains a shared forest result");
      check(forest.stages[1].kernel.bindings[0].role == BufferRole::Input &&
            forest.stages[1].binding_values[0] == forest.results[1],
            "forest reduction reads the exposed producer");
    }
    gather_load_plans();
    cost_policy();
    permute_policy();
    nested_ownership();
    convolution_plans();
    unstored_product_plans();
    store_or_recompute_plans();
  }

  static void store_or_recompute_plans() {
    auto g = input({1, 40}), u = input({1, 40});
    auto x = input({3, 65}), bias = input({65}), rows = input({3, 1});
    struct Expected {
      std::string what;
      TensorPtr root;
      size_t stages, cuda_stages, cuda_row_group_stages;
    };
    const Expected cases[] = {
        {"silu(g) * u read 16 times is stored", sum(input({16, 40}) * (nn::silu(g) * u), {1}), 2, 2, 2},
        {"g * u read 16 times is stored off CUDA", sum(input({16, 40}) * (g * u), {1}), 2, 1, 1},
        {"g * u read twice is evaluated in the sum", sum(input({2, 40}) * (g * u), {1}), 1, 1, 1},
        {"x * 3 that two stages read is evaluated in both", shared_by_two_stages(x * tensor(3.0f)), 2, 2, 1},
        {"x * bias + rows * x that two stages read is stored", shared_by_two_stages(x * bias + rows * x), 3, 3, 1},
        {"a slice of exp(x) read 4 times is stored off CUDA, not exp(x)",
         sum(input({4, 40}) * slice(exp(input({1, 400})), 1, 0, 40), {1}), 2, 1, 1},
        {"a product of a stored pad read twice is evaluated in the sum",
         sum(input({2, 40}) * (pad(exp(input({1, 38})), {{0, 0}, {1, 1}}) * u), {1}), 2, 2, 2}};
    for (const auto &[what, root, stages, cuda_stages, cuda_row_group_stages] : cases)
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA, genType::WGSL})
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          const auto p = plan(root, backend, mode, true);
          const size_t expected = backend != genType::CUDA ? stages
                                  : mode == ScheduleMode::Default ? cuda_row_group_stages
                                                                  : cuda_stages;
          check(p.stages.size() == expected, what + ", backend " + std::to_string(static_cast<int>(backend)) +
                                                 ", schedule " + std::to_string(static_cast<int>(mode)));
          if (what.starts_with("a slice") && backend != genType::CUDA)
            check(p.stages[0].value->op == Op::SLICE && p.stages[0].value->shape == std::vector<int>{1, 40},
                  what + ": the stored value is the slice");
        }
    auto f = exp(g);
    for (auto backend : {genType::C, genType::LLVM, genType::ASM})
      check(plan(sum(input({2, 40}) * (f * f + f), {1}), backend, ScheduleMode::Baseline, true).stages.size() == 2,
            "f * f + f read twice is stored: the sum evaluates exp(g) for both readers");
    auto spread = expand(g * u, {2, 40}), reshaped = spread;
    for (int i = 0; i < 10; i++)
      reshaped = reshape(reshaped, i % 2 ? std::vector<int>{2, 40} : std::vector<int>{4, 20});
    for (const auto &m : {spread * tensor(3.0f), reshaped * tensor(3.0f)}) {
      const auto twice = plan(shared_by_two_stages(m), genType::C, ScheduleMode::Baseline, true);
      check(twice.stages.size() == 3 && twice.stages[0].value->shape == std::vector<int>{1, 40},
            "g * u under a value two stages evaluate, each reading it twice per element, is stored");
    }
    for (bool math : {false, true}) {
      auto halves = input({2, 2});
      for (int i = 0; i < 40; i++) {
        auto both = slice(halves, 0, 0, 1) + slice(halves, 0, 1, 2);
        halves = expand(math ? sin(both) : both, {2, 2});
      }
      for (auto backend : {genType::C, genType::CUDA, genType::WGSL})
        check(generate(halves, options(backend, ScheduleMode::Baseline, false)).source.size() < 1'000'000,
              "40 values that each read the one below through two slices stay linear in the source");
    }
    auto y = g * u, x8 = y + input({2, 40}) + input({2, 40}) + input({2, 40}) + input({2, 40}) + input({2, 40});
    for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
      try {
        generate(sum(x8 + (y + input({2, 40})), {1}), options(genType::WGSL, mode));
      } catch (const std::exception &e) {
        check(false, std::string("a WGSL split that stores a re-read value plans what validation accepts: ") +
                         e.what());
      }
    auto padded = pad(expand(input({1, 1, 1}), {1, 65536, 32766}), {{0, 0}, {0, 0}, {1, 1}});
    try {
      check(plan(sum(padded * input({2, 1, 1}), {1}), genType::C, ScheduleMode::Baseline, false).stages.size() == 1,
            "a re-read pad of more than INT_MAX elements stays fused");
    } catch (const std::exception &e) {
      check(false, std::string("a re-read pad of more than INT_MAX elements: ") + e.what());
    }
    auto huge = exp(expand(input({1, 1}), {65536, 32768}));
    const auto too_large = sum(reshape(huge, {1, 65536, 32768}) * input({2, 1, 1}), {1});
    for (auto backend : {genType::C, genType::LLVM, genType::ASM})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default})
        try {
          check(plan(too_large, backend, mode, false).stages.size() == 1,
                "a re-read math value of more than INT_MAX elements stays fused");
        } catch (const std::exception &e) {
          check(false, std::string("a re-read math value of more than INT_MAX elements: ") + e.what());
        }
  }

  static void unstored_product_plans() {
    auto y = window_sum(input({64, 512, 28, 28}), input({512, 512, 3, 3}));
    for (auto backend : {genType::C, genType::CUDA})
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto plan = generate(y, options(backend, mode)).plan;
        check(plan.stages.size() == 2 && plan.stages[0].value->op == Op::PAD &&
                  plan.stages[1].compute->op == Op::REDUCE && plan.buffer_specs.size() == 4,
              "the ResNet window sum is one reduction stage that reads only the padded x and w");
      }
  }

  static void unstored_product_runs(const JitOptions &cc, const JitOptions &clang) {
    auto conv = window_sum(full({2, 512, 28, 28}, 0.125f), full({512, 512, 3, 3}, 0.125f));
    std::vector<float> conv_expected(2 * 512 * 28 * 28);
    for (size_t i = 0; i < conv_expected.size(); ++i) {
      const size_t row = i / 28 % 28, col = i % 28;
      conv_expected[i] = 8.0f * float(3 - (row == 0) - (row == 27)) * float(3 - (col == 0) - (col == 27));
    }
    std::vector<float> columns(65536), depth(65536);
    columns[65535] = 5;
    depth[65534] = 7;
    depth[65535] = 11;
    auto product = tensor({3, 1, 1}, {1, 2, 3}) * tensor({1, 65536, 1}, columns) *
                   tensor({1, 1, 65536}, depth);
    auto corner = slice(slice(product, 1, 65535, 65536), 2, 65534, 65536);
    const std::vector<float> corner_expected{35, 55, 70, 110, 105, 165};
    for (auto backend : {genType::C, genType::LLVM}) {
      const auto &compiler = backend == genType::C ? cc : clang;
      if (compiler.compiler.empty()) continue;
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        const auto name = " backend=" + std::to_string(static_cast<int>(backend)) +
                          " mode=" + std::to_string(static_cast<int>(mode));
        same(run_poisoned(JitKernel::compile(conv, options(backend, mode), compiler),
                          "unstored conv products" + name),
             conv_expected, "unstored conv products" + name);
        same(run_poisoned(JitKernel::compile(corner, options(backend, mode), compiler),
                          "unstored product stride 2^32" + name),
             corner_expected, "unstored product stride 2^32" + name);
      }
    }
  }

  static void convolution_plans() {
    for (const auto &c : convolutions())
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA}) {
        auto baseline = generate(c.root, options(backend, ScheduleMode::Baseline)).plan;
        for (const auto &buffer : baseline.buffer_specs)
          check(buffer.role == BufferRole::Input || checked_numel(buffer.shape) <= 384,
                c.name + " Baseline stores no products");
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          const auto plan = generate(c.root, options(backend, mode)).plan;
          for (const auto &stage : plan.stages)
            check(!stage.compute || stage.compute->op != Op::REDUCE ||
                      !materialized(plan, stage.compute->src[0]),
                  c.name + " stores no reduction's operand");
        }
        check(scratch_bytes(baseline) ==
              scratch_bytes(generate(c.root, options(backend, ScheduleMode::Default)).plan),
              c.name + " Baseline stores what Default stores");
      }
  }

  static void permute_policy() {
    auto spread = input({2048, 64}), adjacent = input({16, 2048});
    auto copied = generate(sum(transpose(spread * spread), {0}), options(genType::CUDA, ScheduleMode::Default));
    check(copied.plan.stages.size() == 2 && !groups_steps(copied.plan.stages.back().schedule) &&
          materialized(copied.plan, copied.plan.stages.back().compute->src[0]),
          "untiled CUDA reduction copies a permute that spreads neighboring outputs");
    auto fused = generate(sum(transpose(adjacent * adjacent), {1}), options(genType::CUDA, ScheduleMode::Default));
    check(fused.plan.stages.size() == 1 && !groups_steps(fused.plan.stages[0].schedule),
          "untiled CUDA reduction fuses a permute that keeps neighboring outputs adjacent");
    auto narrow = input({256, 16384});
    auto columns = sum(transpose(narrow * narrow), {0});
    auto tall = input({8192, 64}), wide = input({64, 8192});
    auto baseline = options(genType::CUDA, ScheduleMode::Baseline);
    check(generate(sum(transpose(tall * tall), {0}), baseline).plan.stages.size() == 2,
          "Baseline copies a permute that spreads neighboring outputs");
    check(generate(sum(transpose(wide * wide), {1}), baseline).plan.stages.size() == 1,
          "Baseline fuses a permute that keeps neighboring outputs adjacent");
    auto tree = generate(columns, options(genType::CUDA, ScheduleMode::Default));
    check(tree.plan.stages.size() == 1 &&
          groups_steps(tree.plan.stages[0].schedule),
          "CUDA tree reduction fuses a spreading permute");
    check(generate(columns, options(genType::C, ScheduleMode::Default)).plan.stages.size() == 1,
          "CPU reductions fuse permutes");
  }

  static void cost_policy() {
    auto p = input({64, 65536}), target = input({64, 65536});
    auto difference = p - target;
    for (const auto &root : {mean(difference * difference), sum(p * target, {1})})
      for (bool optimize : {false, true}) {
        auto baseline = generate(root, options(genType::CUDA, ScheduleMode::Baseline, optimize));
        check(baseline.plan.stages.size() == 2 &&
              materialized(baseline.plan, baseline.plan.stages.back().compute->src[0]),
              "large few-output Baseline reduction retains its producer stage");
        auto selected = generate(root, options(genType::CUDA, ScheduleMode::Default, optimize));
        check(selected.plan.stages.size() == 1 &&
              groups_steps(selected.plan.stages.front().schedule) &&
              !materialized(selected.plan, selected.plan.stages.front().compute->src[0]),
              "Default fuses large few-output tree reductions");
      }
    auto nonadjacent = input({3, 1, 4099});
    for (const auto &root : {mean((input({100}) - input({100})) * input({100})),
                             sum(nonadjacent * nonadjacent, {0, 2}, true)}) {
      auto selected = generate(root, options(genType::CUDA, ScheduleMode::Default));
      const auto &stage = selected.plan.stages.back();
      check(selected.plan.stages.size() == 1 && !materialized(selected.plan, stage.compute->src[0]) &&
            groups_steps(stage.schedule), "Default fuses a one-output producer into its tree");
      selected.plan.stages.back().schedule = cuda_tile_transforms(checked_numel(stage.value->shape));
      rejects([&] { validate_plan(selected.plan, genType::CUDA); }, "the tile rejects a fused producer");
    }
    auto columns = generate(sum(p * target, {0}), options(genType::CUDA, ScheduleMode::Default));
    check(columns.plan.stages.size() == 1 && columns.plan.stages[0].schedule.kind == ScheduleKind::Scalar,
          "Default keeps coalesced column prologues with many outputs");
    for (const auto &root : {(min)(p * target, {1}), (max)(p * target, {1})}) {
      auto tree = generate(root, options(genType::CUDA, ScheduleMode::Default));
      check(tree.plan.stages.size() == 1 && groups_steps(tree.plan.stages[0].schedule),
            "Default keeps exact min/max tree prologues with few outputs");
    }
    for (int axis : {0, 1}) for (int terms : {64, 255, 256, 257})
      for (int outputs : {4095, 4096, 4097, 8192}) for (auto kind : {ReduceKind::Sum, ReduceKind::Mean}) {
        const auto shape = axis == 0 ? std::vector<int>{terms, outputs}
                                     : std::vector<int>{outputs, terms};
        auto value = input(shape);
        auto root = sqrt(reduce(value * value, kind, std::vector<int>{axis}, true) + tensor(0.25f));
        auto selected = generate(root, options(genType::CUDA, ScheduleMode::Default, false));
        const auto &stage = selected.plan.stages.back();
        check(selected.plan.stages.size() == 1 && !materialized(selected.plan, stage.compute->src[0]) &&
              stage.compute != stage.value,
              "Default fuses every sum's producer, retaining the epilogue");
        check(stage.schedule == (axis == 1 ? tree_reduction_schedule(32) : StageSchedule{}) &&
              selected.launches.back().block_x == 256,
              "trailing sums are trees and a fused scalar sum keeps 256-thread blocks");
        check(scratch_bytes(selected.plan) == 0, "fusion removes the producer scratch buffer");
      }
    for (int axis : {0, 1}) for (int terms : {255, 256})
      for (int outputs : {4096, 4097}) for (auto kind : {ReduceKind::Sum, ReduceKind::Max}) {
        const auto shape = axis == 0 ? std::vector<int>{terms, outputs}
                                     : std::vector<int>{outputs, terms};
        auto value = input(shape);
        auto baseline = generate(reduce(value * value, kind, std::vector<int>{axis}),
                                 options(genType::CUDA, ScheduleMode::Baseline));
        const bool keep = terms >= 256 && axis == 1 && outputs <= 4096;
        check(baseline.plan.stages.size() == (keep ? 2u : 1u),
              "Baseline stores long producers of contiguous runs with at most 4096 outputs");
      }
    auto rows = input({6, 39});
    for (const auto &draw : {stateless_uniform(tensor({1}, {3.0f}), {6, 39}, 5), nn::dropout(rows, 0.5f)})
      for (auto kind : {ReduceKind::Sum, ReduceKind::Min})
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto root = reduce(draw, kind, std::vector<int>{1});
          check(generate(root, options(genType::CUDA, mode)).plan.stages.size() == 2,
                "CUDA stores a random draw before reducing it");
          check(generate(root, options(genType::C, mode)).plan.stages.size() == 1,
                "C fuses a random draw");
        }
    for (int outputs : {1024, 1025}) for (auto kind : {ReduceKind::Min, ReduceKind::Max}) {
      auto value = input({outputs, 16});
      auto selected = generate(reduce(value * value, kind, std::vector<int>{1}),
                               options(genType::CUDA, ScheduleMode::Default));
      check(selected.plan.stages.size() == (outputs == 1024 ? 2u : 1u) &&
            selected.launches.back().block_x == 256,
            "short min/max retains its separate scalar prologue cutoff");
    }
  }

  static void nested_ownership() {
    auto x = input({1025, 7}), y = input({1025});
    auto inner = sum(x * x, {1});
    auto deep_epilogue = sum(sqrt(inner) * exp(y));
    auto main_style = sum(sqrt(inner + tensor(0.25f)));
    auto shared = exp(x);
    auto deep_shared = sum((shared + tensor(0.25f)) * (shared - tensor(0.5f)), {1}, true) +
                       sum(shared, {1}, true);
    for (auto backend : {genType::C, genType::LLVM, genType::CUDA}) {
      ComputationGraph graph;
      for (const auto &root : {deep_epilogue, main_style, deep_shared}) {
        auto lowered = graph.lower(root);
        auto selected = plan_stages(lowered, backend, ScheduleMode::Default);
        validate_plan(selected, backend);
        Linearizer lin;
        lin.linearize(selected, backend);
        validate_stages(lin, "nested_prologue");
        check(std::count_if(selected.stages.begin(), selected.stages.end(), [](const auto &stage) {
                return stage.compute && stage.compute->op == Op::REDUCE;
              }) == 2, "nested expressions retain two separate reduction stages");
        if (root == deep_shared) {
          auto lowered_shared = graph.lower(shared);
          check(materialized(selected, lowered_shared), "shared node deep in a prologue stays materialized");
          check(std::count_if(selected.stages.begin(), selected.stages.end(), [&](const auto &stage) {
                  return stage.value == lowered_shared;
                }) == 1, "shared prologue dependency is computed once");
        }
        if (backend == genType::CUDA) generate_cuda(selected, "nested_prologue");
        auto forest = program_detail::plan_program({root}, options(backend == genType::LLVM ? genType::C : backend, ScheduleMode::Default));
        program_detail::validate_program(forest);
      }
    }
  }

  static void native(const JitOptions &cc, const JitOptions &clang) {
    auto cases = edge_cases();
    auto training = workloads(true);
    cases.insert(cases.end(), training.begin(), training.end());
    size_t backends = 0, splits = 0;
    for (auto backend : {genType::C, genType::LLVM}) {
      const auto &compiler = backend == genType::C ? cc : clang;
      if (compiler.compiler.empty()) continue;
      ++backends;
      for (bool optimize : {false, true}) for (const auto &c : cases) {
        auto reference = run_poisoned(
            JitKernel::compile(unfused_kernel(c.root, backend, optimize), compiler),
            c.name + " native unfused");
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          auto kernel = JitKernel::compile(c.root, options(backend, mode, optimize), compiler);
          const auto &stages = kernel.generated().plan.stages;
          const bool split = std::any_of(stages.begin(), stages.end(), [](const auto &stage) {
            return loop_nest(stage).partials() > 1;
          });
          splits += split;
          const auto name = c.name + " native backend=" + std::to_string(static_cast<int>(backend)) +
                            " mode=" + std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : " unoptimized");
          same(run_poisoned(kernel, name), reference, name, c.exact_default || !split, c.nan_bits);
        }
      }
    }
    check(splits == backends * 46, "native kernels with split sums: " + std::to_string(splits));
    unstored_product_runs(cc, clang);
    gather_load_runs(cc, clang);
  }

  static int cuda(bool required) {
    const auto available = CudaJitKernel::availability();
    if (!available.available) {
      std::cout << available.reason << '\n';
      return required ? 1 : 77;
    }
    struct FusionCase { int outputs, terms, axis; bool keep; };
    const FusionCase boundaries[] = {
      {4096, 256, 1, true}, {4097, 256, 1, false}, {8192, 256, 1, false},
      {4096, 255, 1, false}, {4096, 64, 1, false}, {4096, 256, 0, false},
    };
    HostRandom rng(20261030);
    for (const auto &c : boundaries) for (auto kind : {ReduceKind::Sum, ReduceKind::Mean}) {
      const auto shape = c.axis == 0 ? std::vector<int>{c.terms, c.outputs}
                                     : std::vector<int>{c.outputs, c.terms};
      auto values = host_random(rng, shape);
      auto x = tensor(values.shape, values.values);
      const std::vector<int> axes{c.axis};
      auto root = reduce(x + x, kind, axes, true) + tensor(0.25f);
      auto expected = host_binary('+', host_reduce(host_binary('+', values, values), kind, axes, true),
                                  host_scalar(0.25f));
      const auto name = "fusion boundary " + std::to_string(c.outputs) + "/" +
                        std::to_string(c.terms) + "/axis" + std::to_string(c.axis);
      auto strict = CudaJitKernel::compile(root, options(genType::CUDA, ScheduleMode::Baseline), jit());
      check(strict.generated().plan.stages.size() == (c.keep ? 3u : 2u),
            name + " Baseline producer and reduction launches");
      auto baseline = strict.run();
      same(baseline, expected.values, name + " Baseline host reference");
      auto kernel = CudaJitKernel::compile(root, options(genType::CUDA, ScheduleMode::Default), jit());
      const bool tree = c.axis == 1;
      check(kernel.generated().plan.stages.size() == 1 &&
                kernel.generated().plan.stages[0].schedule ==
                    (tree ? tree_reduction_schedule(32) : StageSchedule{}),
            name + " Default fuses the producer");
      auto first = kernel.run();
      if (tree) {
        auto magnitude = host_binary('+', values, values);
        for (float &v : magnitude.values) v = std::fabs(v);
        const auto total = host_reduce(magnitude, ReduceKind::Sum, axes, true);
        const double scale = 2.0 * 0x1p-24 * (kind == ReduceKind::Mean ? 1.0 : double(c.terms));
        check(first.size() == baseline.size() && total.values.size() == baseline.size(), name + " size");
        for (size_t i = 0; i < first.size(); ++i)
          check(std::fabs(double(first[i]) - baseline[i]) <=
                    scale * total.values[i] + 4 * 0x1p-24 * std::fabs(double(baseline[i])),
                name + " Default within its reordering bound of Baseline at " + std::to_string(i));
        same(CudaJitKernel::compile(strict_sums(kernel.generated()), jit()).run(), baseline,
             name + " Default with strict sums");
      } else {
        same(first, baseline, name + " Default against Baseline");
      }
      same(kernel.run(), first, name + " Default repeat bits");
    }
    auto cases = edge_cases();
    auto training = workloads(true);
    cases.insert(cases.end(), training.begin(), training.end());
    for (bool optimize : {false, true}) for (const auto &c : cases) {
      const auto reference = run_cuda_poisoned(
          CudaJitKernel::compile(unfused_kernel(c.root, genType::CUDA, optimize), jit()),
          c.name + " CUDA unfused");
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        auto kernel = CudaJitKernel::compile(c.root, options(genType::CUDA, mode, optimize), jit());
        if (mode != ScheduleMode::Baseline && (c.name == "min_specials" || c.name == "max_specials"))
          check(kernel.generated().plan.stages.size() == 1 &&
                groups_steps(kernel.generated().plan.stages[0].schedule),
                c.name + " automatically selects a tree with its prologue");
        const auto name = c.name + " CUDA mode=" + std::to_string(static_cast<int>(mode)) +
                          (optimize ? " optimized" : " unoptimized");
        same(run_cuda_poisoned(kernel, name), reference, name,
             mode == ScheduleMode::Baseline || c.exact_default, c.nan_bits);
        const auto &stages = kernel.generated().plan.stages;
        if (std::none_of(stages.begin(), stages.end(), [](const StagePlan &stage) {
              return stage.schedule.kind == ScheduleKind::CudaTreeRow;
            }))
          same(run_cuda_poisoned(CudaJitKernel::compile(strict_sums(kernel.generated()), jit()), name + " strict sums"),
               reference, name + " strict sums", true, c.nan_bits);
      }
    }
    for (const auto &c : gather_loads())
      for (bool optimize : {false, true})
        for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          const auto name = "gather load " + c.name + " CUDA mode=" + std::to_string(static_cast<int>(mode)) +
                            (optimize ? " optimized" : "");
          auto kernel = CudaJitKernel::compile(c.root, options(genType::CUDA, mode, optimize), jit());
          const auto &stages = kernel.generated().plan.stages;
          if (std::none_of(stages.begin(), stages.end(), [](const StagePlan &stage) {
                return stage.schedule.kind == ScheduleKind::CudaTreeRow;
              }))
            same(run_cuda_poisoned(CudaJitKernel::compile(strict_sums(kernel.generated()), jit()),
                                   name + " strict sums"),
                 c.expected.values, name + " strict sums");
          same(run_cuda_poisoned(kernel, name), c.expected.values, name, false);
        }
    const std::set<std::string> unforced{"empty_output", "empty_sum", "empty_mean"};
    for (const auto &c : edge_cases()) {
      if (c.root->op != Op::REDUCE || c.name == "sum_nan") continue;
      const auto baseline = run_cuda_poisoned(CudaJitKernel::compile(c.root,
          options(genType::CUDA, ScheduleMode::Baseline), jit()), c.name + " CUDA Baseline");
      for (const auto &schedule : {tree_reduction_schedule(32), tree_reduction_schedule(64),
                                   tree_reduction_schedule(128, 4)}) {
        auto generated = generate(c.root, options(genType::CUDA, ScheduleMode::Default));
        const bool forced = force_test_schedule(generated, schedule) != 0;
        check(forced != unforced.count(c.name), c.name + " forced CUDA tree");
        if (!forced) continue;
        auto kernel = CudaJitKernel::compile(std::move(generated), jit());
        const auto first = run_cuda_poisoned(kernel, c.name + " forced CUDA");
        same(first, baseline, c.name + " forced CUDA baseline",
             c.exact_default, c.nan_bits);
        same(kernel.run(), first, c.name + " forced CUDA repeat", true, true);
      }
    }
    auto large = input({4, 65536});
    auto large_sum = sum(large * large, {1});
    auto generated = generate(large_sum, options(genType::CUDA, ScheduleMode::Default));
    check(generated.plan.stages.size() == 1 && cuda_tree(generated.plan.stages[0].schedule).value_or(CudaTree{}).blocks > 1,
          "automatic split keeps the prologue in its single stage");
    auto baseline = CudaJitKernel::compile(large_sum,
        options(genType::CUDA, ScheduleMode::Baseline), jit()).run();
    auto kernel = CudaJitKernel::compile(std::move(generated), jit());
    auto first = kernel.run();
    same(first, baseline, "automatic split baseline");
    same(kernel.run(), first, "automatic split repeat");
    return 0;
  }
};
}

int main(int argc, char **argv) {
  try {
    bool native = false, cuda = false, required = false, require_llvm = false;
    JitOptions cc, clang;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--native") native = true;
      else if (arg == "--cuda") cuda = true;
      else if (arg == "--require") required = true;
      else if (arg == "--require-llvm") require_llvm = true;
      else if (i + 1 < argc && arg == "--cc") cc.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--clang") clang.compiler = argv[++i];
      else if (i + 1 < argc && arg == "--work-root") cc.work_root = clang.work_root = argv[++i];
      else throw std::runtime_error("unknown argument: " + arg);
    }
    if (cuda) {
      const int result = PrologueTests::cuda(required);
      if (result) return result;
    } else if (native) {
      check(!cc.compiler.empty() && !cc.work_root.empty(), "native mode requires --cc and --work-root");
      check(!require_llvm || !clang.compiler.empty(), "required LLVM compiler present");
      std::filesystem::create_directories(cc.work_root);
      PrologueTests::native(cc, clang);
    } else {
      PrologueTests::structure();
    }
    std::cout << "Reduction prologues: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Reduction prologue failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
