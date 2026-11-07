// Small performance contracts expressed as stage/scratch budgets, independent
// of generated text and machine timing. Improvements below a budget are fine.
#include "intellect.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <functional>
#include <iostream>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
struct Budget { size_t stages, scratch_bytes; };
struct Case {
  const char *name;
  std::function<TensorPtr()> build;
  Budget baseline, scheduled;
  Op shared_producer;
};

TensorPtr input(std::vector<int> shape) {
  auto count = checked_numel(shape);
  return std::make_shared<Tensor>(shape, std::vector<float>(count, 0.5f));
}

void within_budget(const GeneratedKernel &kernel, Budget budget, const std::string &context) {
  size_t scratch = 0;
  for (const auto &binding : kernel.bindings)
    if (binding.role == BufferRole::Scratch) scratch += binding.byte_size;
  check(kernel.plan.stages.size() <= budget.stages, context + ": stage budget exceeded: " +
        std::to_string(kernel.plan.stages.size()) + " > " + std::to_string(budget.stages));
  check(scratch <= budget.scratch_bytes, context + ": scratch budget exceeded: " +
        std::to_string(scratch) + " > " + std::to_string(budget.scratch_bytes));
  if (kernel.backend == genType::CUDA) {
    check(kernel.launches.size() == kernel.plan.stages.size(), context + ": one launch per nonempty stage");
    check(kernel.launches.size() <= budget.stages, context + ": CUDA launch budget exceeded");
  }
}
} // namespace

int main() {
  try {
    const Case cases[] = {
      {"elementwise_chain", [] {
        auto a = input({2, 3}), b = input({3});
        return (a + b) * (a - b);
      }, {1, 0}, {1, 0}, Op::ARRAY},
      {"matmul_bias", [] { return matmul(input({2, 4}), input({4, 3})) + input({3}); },
       {2, 24}, {1, 0}, Op::ARRAY},
      {"shared_matmul", [] {
        auto m = matmul(input({2, 4}), input({4, 3})), bias = input({3});
        return (m + bias) + (m - bias);
      }, {2, 24}, {2, 24}, Op::MATMUL},
      {"shared_reduction", [] {
        auto r = sum(input({2, 3}), {1});
        return r + r;
      }, {2, 8}, {2, 8}, Op::REDUCE},
      // The upstream gradient and scatter's +0 values are broadcast constants,
      // which a gather or scatter stage reads without a buffer.
      {"scatter_table_gradient", [] {
        auto table = input({4, 3});
        return gradients(sum(scatter(table, input({2}), input({2, 3}))), {table})[0];
      }, {1, 0}, {1, 0}, Op::ARRAY},
      {"gather_table_gradient", [] {
        auto table = input({4, 3});
        return gradients(sum(gather(table, input({2}))), {table})[0];
      }, {1, 0}, {1, 0}, Op::ARRAY},
    };
    for (const auto &c : cases) {
      for (auto backend : {genType::C, genType::ASM, genType::LLVM, genType::CUDA}) {
        for (bool optimize : {false, true}) {
          for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
            GenerateOptions go;
            go.backend = backend; go.optimize = optimize; go.schedule = schedule;
            auto generated = generate(c.build(), go);
            const std::string context = std::string(c.name) + " backend=" + std::to_string(static_cast<int>(backend)) +
                (optimize ? " optimized" : " unoptimized") +
                (schedule == ScheduleMode::Baseline ? " baseline" : " default");
            within_budget(generated, schedule == ScheduleMode::Baseline ? c.baseline : c.scheduled, context);
            if (c.shared_producer != Op::ARRAY) {
              auto producers = std::count_if(generated.plan.stages.begin(), generated.plan.stages.end(),
                  [&](const auto &stage) { return stage.compute && stage.compute->op == c.shared_producer; });
              check(producers == 1, context + ": shared producer must be computed once");
            }
          }
        }
      }
    }
    for (auto backend : {genType::C, genType::ASM, genType::LLVM, genType::CUDA}) {
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default, ScheduleMode::Fast}) {
        GenerateOptions options{backend};
        options.schedule = schedule;
        const std::string context = "division by one backend=" +
            std::to_string(static_cast<int>(backend)) + " schedule=" +
            std::to_string(static_cast<int>(schedule));
        within_budget(generate(matmul(input({2, 4}), input({4, 3})) / tensor(1.0f), options),
                      {1, 0}, context);
        auto x = input({3, 1}), weights = input({3});
        auto mean_gradient = gradients(sum(mean(x, {1}) * weights), {x})[0];
        auto sum_gradient = gradients(sum(sum(x, {1}) * weights), {x})[0];
        check(generate(mean_gradient, options).plan.stages.size() ==
                  generate(sum_gradient, options).plan.stages.size(),
              context + ": singleton mean gradient adds no division stage");
      }
    }
    // 2^24 + 1 classes is the largest count whose float class IDs are all
    // distinct, so its loss still sums each row before the batch.
    for (const auto &[rows, classes] :
         std::vector<std::pair<int, int>>{{64, 512}, {512, 7}, {2, (1 << 24) + 1}}) {
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        GenerateOptions options{genType::CUDA};
        options.schedule = schedule;
        const auto loss = nn::sparse_categorical_crossentropy(input({rows, classes}), input({rows}));
        const std::string context = "cross-entropy [" + std::to_string(rows) + ", " +
            std::to_string(classes) + "] schedule=" + std::to_string(static_cast<int>(schedule));
        for (const auto &stage : generate(loss, options).plan.stages) {
          const auto &compute = stage.compute ? stage.compute : stage.value;
          if (compute->op != Op::REDUCE) continue;
          const size_t terms = checked_numel(compute->src[0]->shape) / checked_numel(compute->shape);
          check(terms <= static_cast<size_t>(std::max(rows, classes)),
                context + ": a stage folds " + std::to_string(terms) + " terms into one output");
        }
      }
    }
    // Causal attention computes its [L,S] mask from two index vectors inside
    // the [H,L,S] row group. The budgets are the plan from before the mask was
    // computed, when it was a dense [L,S] input.
    {
      constexpr int L = 512, E = 64, H = 4;
      nn::MultiheadAttention mha(E, H);
      auto q = input({L, E});
      const auto causal = mha.forward(q, q, q, nullptr, true), open = mha.forward(q, q, q, nullptr, false);
      for (auto schedule : {ScheduleMode::Default, ScheduleMode::Fast}) {
        GenerateOptions options{genType::CUDA};
        options.schedule = schedule;
        const auto context = std::string("causal attention schedule=") + std::to_string(static_cast<int>(schedule));
        const auto generated = generate(causal, options);
        within_budget(generated, {19, 9537024}, context);
        check(std::any_of(generated.plan.stages.begin(), generated.plan.stages.end(), [&](const StagePlan &s) {
                return is_row_kind(s.schedule.kind) && s.value->shape == std::vector<int>{H, L, L};
              }), context + ": the [H,L,S] attention weights are a row group");
        // The mask's only inputs are the two index vectors.
        std::vector<std::shared_ptr<const Tensor>> open_inputs;
        for (const auto &b : generate(open, options).bindings)
          if (b.role == BufferRole::Input) open_inputs.push_back(b.input);
        std::vector<std::vector<float>> extra;
        for (const auto &b : generated.bindings)
          if (b.role == BufferRole::Input &&
              std::find(open_inputs.begin(), open_inputs.end(), b.input) == open_inputs.end()) {
            const float *values = std::get<float *>(b.input->data);
            extra.emplace_back(values, values + b.numel);
          }
        std::vector<float> positions(L);
        for (int i = 0; i < L; ++i) positions[i] = static_cast<float>(i);
        check(extra == std::vector<std::vector<float>>{positions, positions},
              context + ": the mask reads two index vectors, not a dense mask");
      }
    }
    // Check that the budgets actually reject both kinds of regression.
    auto kernel = generate(cases[2].build());
    auto extra_stage = kernel;
    extra_stage.plan.stages.push_back(extra_stage.plan.stages.back());
    rejects([&] { within_budget(extra_stage, {2, 24}, "negative control"); }, "extra stage detected");
    auto extra_scratch = kernel;
    for (auto &b : extra_scratch.bindings) if (b.role == BufferRole::Scratch) b.byte_size += 4;
    rejects([&] { within_budget(extra_scratch, {2, 24}, "negative control"); }, "extra scratch detected");
    std::cout << "Compiler structure: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Compiler structure failure: " << e.what() << '\n';
    return 1;
  }
}
