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
    bool exact_fast = false;
    bool nan_bits = false;
  };

  static TensorPtr input(std::vector<int> shape) {
    std::vector<float> values(checked_numel(shape));
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 16.0f;
    return tensor(std::move(shape), std::move(values));
  }

  static GenerateOptions options(genType backend, ScheduleMode mode, bool optimize = true) {
    GenerateOptions result{backend};
    result.schedule = mode;
    result.optimize = optimize;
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

  // The Baseline kernel with every prologue operand stored by its own stage.
  static GeneratedKernel unfused_kernel(const TensorPtr &root, genType backend, bool optimize) {
    const auto go = options(backend, ScheduleMode::Baseline, optimize);
    return kernel_detail::render_plan(unfused(generate(root, go).plan, backend), go);
  }

  static bool materialized(const KernelPlan &plan, const IOpPtr &value) {
    return std::any_of(plan.buffer_specs.begin(), plan.buffer_specs.end(),
                       [&](const auto &buffer) { return buffer.source == value; });
  }

  // exact = false admits a sum added in another order. The cases compared
  // that way add at most 65 terms of magnitude up to 2, which two orders
  // round within 2 n u = 7.7e-6 of the magnitudes' sum apart; 3e-5 leaves a
  // factor of 4 for the norms and softmaxes that divide by such a sum.
  static void same(const std::vector<float> &actual, const std::vector<float> &expected,
                   const std::string &name, bool exact = true, bool nan_bits = false) {
    check(actual.size() == expected.size(), name + " size");
    for (size_t i = 0; i < actual.size(); ++i) {
      const bool bits = std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]);
      // docs/operations.md excludes arithmetic NaN payloads/signs from exact
      // comparisons. Min/max order cases additionally require the selected bits.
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
    };
    // NaNs straddle lane/chunk boundaries. First NaN wins; the last equal value
    // wins finite ties, including opposite zero signs. Negation is the prologue.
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

  // A 3x3 convolution of x [N, C, H, W] with padding 1, as one sum over
  // (C, kH, kW) of a window view of the padded input times w [OC, C, 3, 3].
  static TensorPtr window_sum(const TensorPtr &x, const TensorPtr &w) {
    // Axis a of length L becomes [3, L - 2]: element (i, o) reads t[i + o].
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

  // nn::conv2d, and the same convolution as a window sum.
  static std::vector<Case> convolutions() {
    auto x = input({2, 3, 6, 6}), w = input({4, 3, 3, 3}), b = input({4});
    return {{"conv2d", nn::conv2d(x, w, b, 1, 1)},
            {"window_sum", window_sum(x, w) + reshape(b, {4, 1, 1})}};
  }

public:
  static void structure() {
    // Short suffix reductions fuse their producers regardless of output count.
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
            // On CUDA a row group also evaluates its reductions' producers in place.
          check(std::any_of(fused.stages.begin(), fused.stages.end(), [&](const auto &stage) {
                    return stage.schedule.kind == ScheduleKind::CudaTreeRow ||
                           (stage.compute && stage.compute->op == Op::REDUCE &&
                            !materialized(fused, stage.compute->src[0]));
                  }), c.name + " short reduction prologue policy");
          }
        }
      }

    // The CUDA reduction tile copies its operand from a buffer, so it takes
    // no fused producer. The lanes of a C or LLVM output block evaluate one
    // per term.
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
      // A flat sum: a keepdims row sum and its consumer would form a CUDA
      // row group, which evaluates the producer in place.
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
    cost_policy();
    permute_policy();
    nested_ownership();
    convolution_plans();
    unstored_product_plans();
  }

  // The ResNet layer's window sum multiplies [64, 512, 512, 3, 28, 3, 28],
  // 1.18e11 products, past INT_MAX. No plan stores them. Each first stores the
  // padded input, which the sum reads once per kernel tap and output channel.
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

  // With x = w = 1/8, an output of a batch-2 ResNet window sum adds 3.7e9
  // products in all: 72 inside, 48 on an edge and 32 at a corner, exactly. The
  // slice reads a [3, 65536, 65536] product whose outer stride is 2^32.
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

  // The padded input has 384 elements and the output 288. The products of
  // both have 7776.
  static void convolution_plans() {
    for (const auto &c : convolutions())
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::CUDA}) {
        auto baseline = generate(c.root, options(backend, ScheduleMode::Baseline)).plan;
        for (const auto &buffer : baseline.buffer_specs)
          check(buffer.role == BufferRole::Input || checked_numel(buffer.shape) <= 384,
                c.name + " Baseline stores no products");
        check(scratch_bytes(baseline) ==
              scratch_bytes(generate(c.root, options(backend, ScheduleMode::Default)).plan),
              c.name + " Baseline stores what Default stores");
      }
  }

  static void permute_policy() {
    // 2,048 sums over the leading axis, and sums of 16 terms, keep the scalar path.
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
    // Baseline stores long producers anyway, so 64 terms isolate its permute rule.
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
    // Both inputs contain 4M elements, but only one or 64 CUDA threads would
    // evaluate their producers in Baseline's sequential reductions. A tree's
    // lanes evaluate them in parallel.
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
    // One-output producers, short or over nonadjacent axes, fuse into a tree too.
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
        // Over the leading axis these sums have more outputs than a tree takes.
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
    // The CUDA sources of these fused draws compile to an infinite loop; see draws_random.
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
          // Split sums reassociate, as CUDA tree sums do.
          const bool split = std::any_of(stages.begin(), stages.end(), [](const auto &stage) {
            return loop_nest(stage).partials() > 1;
          });
          splits += split;
          const auto name = c.name + " native backend=" + std::to_string(static_cast<int>(backend)) +
                            " mode=" + std::to_string(static_cast<int>(mode)) + (optimize ? " optimized" : " unoptimized");
          same(run_poisoned(kernel, name), reference, name, c.exact_fast || !split, c.nan_bits);
        }
      }
    }
    // Exact inventory: a case that stops splitting its sums fails here.
    check(splits == backends * 28, "native kernels with split sums: " + std::to_string(splits));
    unstored_product_runs(cc, clang);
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
      // Baseline stores the producer of a sum over trailing axes of at least
      // 256 terms and at most 4,096 outputs and fuses it elsewhere; the
      // reduction and its epilogue are a stage each.
      auto strict = CudaJitKernel::compile(root, options(genType::CUDA, ScheduleMode::Baseline));
      check(strict.generated().plan.stages.size() == (c.keep ? 3u : 2u),
            name + " Baseline producer and reduction launches");
      auto baseline = strict.run();
      same(baseline, expected.values, name + " Baseline host reference");
      // Default fuses every producer: over the trailing axis into a 32-lane
      // tree, and over the leading one, past 1,024 outputs, into the scalar
      // path, which keeps Baseline's order.
      auto kernel = CudaJitKernel::compile(root, options(genType::CUDA, ScheduleMode::Default));
      const bool tree = c.axis == 1;
      check(kernel.generated().plan.stages.size() == 1 &&
                kernel.generated().plan.stages[0].schedule ==
                    (tree ? tree_reduction_schedule(32) : StageSchedule{}),
            name + " Default fuses the producer");
      auto first = kernel.run();
      if (tree) {
        // Two orders of n terms x + x round within 2 n u of the sum of their
        // magnitudes apart, u = 2^-24; a mean divides that by n. 4 ulp cover
        // the division and the + 0.25 on the moved sum.
        auto magnitude = host_binary('+', values, values);
        for (float &v : magnitude.values) v = std::fabs(v);
        const auto total = host_reduce(magnitude, ReduceKind::Sum, axes, true);
        const double scale = 2.0 * 0x1p-24 * (kind == ReduceKind::Mean ? 1.0 : double(c.terms));
        check(first.size() == baseline.size() && total.values.size() == baseline.size(), name + " size");
        for (size_t i = 0; i < first.size(); ++i)
          check(std::fabs(double(first[i]) - baseline[i]) <=
                    scale * total.values[i] + 4 * 0x1p-24 * std::fabs(double(baseline[i])),
                name + " Default within its reordering bound of Baseline at " + std::to_string(i));
        same(CudaJitKernel::compile(strict_sums(kernel.generated())).run(), baseline,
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
          CudaJitKernel::compile(unfused_kernel(c.root, genType::CUDA, optimize)),
          c.name + " CUDA unfused");
      for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        auto kernel = CudaJitKernel::compile(c.root, options(genType::CUDA, mode, optimize));
        if (mode != ScheduleMode::Baseline && (c.name == "min_specials" || c.name == "max_specials"))
          check(kernel.generated().plan.stages.size() == 1 &&
                groups_steps(kernel.generated().plan.stages[0].schedule),
                c.name + " automatically selects a tree with its prologue");
        const auto name = c.name + " CUDA mode=" + std::to_string(static_cast<int>(mode)) +
                          (optimize ? " optimized" : " unoptimized");
        same(run_cuda_poisoned(kernel, name), reference, name,
             mode == ScheduleMode::Baseline || c.exact_fast, c.nan_bits);
        // Without a row group, a plan's sums go back on the scalar schedule
        // and it keeps the unfused kernel's bits.
        const auto &stages = kernel.generated().plan.stages;
        if (std::none_of(stages.begin(), stages.end(), [](const StagePlan &stage) {
              return stage.schedule.kind == ScheduleKind::CudaTreeRow;
            }))
          same(run_cuda_poisoned(CudaJitKernel::compile(strict_sums(kernel.generated())), name + " strict sums"),
               reference, name + " strict sums", true, c.nan_bits);
      }
    }
    // Exercise the prologue inside one-warp, multi-warp and split tree loops.
    // Repeated split launches prove that completion counters are rearmed.
    // Trees reject empty outputs and domains; every other reduction must force.
    const std::set<std::string> unforced{"empty_output", "empty_sum", "empty_mean"};
    for (const auto &c : edge_cases()) {
      if (c.root->op != Op::REDUCE || c.name == "sum_nan") continue;
      const auto baseline = run_cuda_poisoned(CudaJitKernel::compile(c.root,
          options(genType::CUDA, ScheduleMode::Baseline)), c.name + " CUDA Baseline");
      for (const auto &schedule : {tree_reduction_schedule(32), tree_reduction_schedule(64),
                                   tree_reduction_schedule(128, 4)}) {
        auto generated = generate(c.root, options(genType::CUDA, ScheduleMode::Default));
        const bool forced = force_test_schedule(generated, schedule) != 0;
        check(forced != unforced.count(c.name), c.name + " forced CUDA tree");
        if (!forced) continue;
        auto kernel = CudaJitKernel::compile(std::move(generated));
        const auto first = run_cuda_poisoned(kernel, c.name + " forced CUDA");
        same(first, baseline, c.name + " forced CUDA baseline",
             c.exact_fast, c.nan_bits);
        same(kernel.run(), first, c.name + " forced CUDA repeat", true, true);
      }
    }
    auto large = input({4, 65536});
    // Squared dyadic values keep this long sum exact under either association.
    auto large_sum = sum(large * large, {1});
    auto generated = generate(large_sum, options(genType::CUDA, ScheduleMode::Default));
    check(generated.plan.stages.size() == 1 && cuda_tree(generated.plan.stages[0].schedule).value_or(CudaTree{}).blocks > 1,
          "automatic split keeps the prologue in its single stage");
    auto baseline = CudaJitKernel::compile(large_sum,
        options(genType::CUDA, ScheduleMode::Baseline)).run();
    auto kernel = CudaJitKernel::compile(std::move(generated));
    auto first = kernel.run();
    same(first, baseline, "automatic split baseline");
    same(kernel.run(), first, "automatic split repeat");
    return 0;
  }
};
} // namespace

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
