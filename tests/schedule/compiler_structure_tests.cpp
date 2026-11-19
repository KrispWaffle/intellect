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
}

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
      for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
        GenerateOptions options{backend};
        options.schedule = schedule;
        const std::string context = "backend=" +
            std::to_string(static_cast<int>(backend)) + " schedule=" +
            std::to_string(static_cast<int>(schedule));
        auto x = input({3, 1}), weights = input({3});
        auto mean_gradient = gradients(sum(mean(x, {1}) * weights), {x})[0];
        auto sum_gradient = gradients(sum(sum(x, {1}) * weights), {x})[0];
        check(generate(mean_gradient, options).plan.stages.size() ==
                  generate(sum_gradient, options).plan.stages.size(),
              context + ": singleton mean gradient adds no division stage");
      }
    }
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
    {
      constexpr int L = 512, E = 64, H = 4;
      nn::MultiheadAttention mha(E, H);
      auto q = input({L, E});
      const auto causal = mha.forward(q, q, q, nullptr, true), open = mha.forward(q, q, q, nullptr, false);
      const GenerateOptions options{genType::CUDA};
      const std::string context = "causal attention";
      const auto generated = generate(causal, options);
      within_budget(generated, {19, 9537024}, context);
      check(std::any_of(generated.plan.stages.begin(), generated.plan.stages.end(), [&](const StagePlan &s) {
              return s.schedule.kind == ScheduleKind::CudaTreeRow && s.value->shape == std::vector<int>{H, L, L};
            }), context + ": the [H,L,S] attention weights are a row group");
      std::vector<std::shared_ptr<const Tensor>> open_inputs;
      for (const auto &b : generate(open, options).bindings)
        if (b.role == BufferRole::Input) open_inputs.push_back(b.input);
      size_t mask_input_bytes = 0;
      for (const auto &b : generated.bindings)
        if (b.role == BufferRole::Input &&
            std::find(open_inputs.begin(), open_inputs.end(), b.input) == open_inputs.end())
          mask_input_bytes += b.byte_size;
      check(mask_input_bytes <= 2 * L * sizeof(float),
            context + ": mask input bytes exceed the index-vector budget");
    }
    {
      constexpr int V = 2000, D = 64, N = 256;
      auto table = input({V, D});
      const auto grad = gradients(sum(gather(table, input({N})) * input({N, D})), {table})[0];
      const double budget = 16.0 * (double(V) * D + double(N) * D);
      auto work = [](const CCode &code) {
        double total = 0;
        for (const auto &stage : code.stages) total += stage.work;
        return total;
      };
      for (auto backend : {genType::C, genType::ASM, genType::LLVM, genType::CUDA}) {
        for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          GenerateOptions options{backend};
          options.schedule = schedule;
          const auto generated = generate(grad, options);
          const std::string context = "embedding backward backend=" +
              std::to_string(static_cast<int>(backend)) + " schedule=" +
              std::to_string(static_cast<int>(schedule));
          const auto expected = backend == genType::CUDA ? ScheduleKind::CudaScatter : ScheduleKind::CpuScatter;
          size_t scatters = 0;
          for (const auto &stage : generated.plan.stages)
            if (stage.compute && stage.compute->op == Op::SCATTER_ADD) {
              ++scatters;
              check(stage.schedule.kind == expected, context + ": scatter schedule");
            }
          check(scatters == 1, context + ": one scatter stage");
          if (backend == genType::CUDA)
            check(generated.launches.back().grid_x == (V + 7) / 8 &&
                      generated.launches.back().block_x == 256,
                  context + ": one warp per table row");
          if (backend == genType::C)
            check(work(generate_c(generated.plan, "k")) <= budget, context + ": scatter work exceeds V*D + N*D budget");
        }
      }
      auto scalar = generate(grad, GenerateOptions{genType::C}).plan;
      for (auto &stage : scalar.stages) stage.schedule = {};
      check(work(generate_c(scalar, "k")) > budget, "embedding backward: scalar scatter exceeds the budget");
      for (auto backend : {genType::CUDA, genType::WGSL}) {
        auto forced = scalar;
        for (auto &stage : forced.stages)
          if (stage.compute && stage.compute->op == Op::SCATTER_ADD) stage.schedule = {ScheduleKind::CpuScatter};
        const auto message = rejects_exactly<std::invalid_argument>(
            [&] { validate_plan(forced, backend); }, "GPU backend rejects a CPU scatter");
        check(message.find("CPU scatter needs the C, LLVM or assembly backend") != std::string::npos,
              "CPU scatter rejection names the backends: " + message);
      }
      for (auto backend : {genType::C, genType::LLVM, genType::ASM, genType::WGSL}) {
        auto forced = scalar;
        for (auto &stage : forced.stages)
          if (stage.compute && stage.compute->op == Op::SCATTER_ADD) stage.schedule = {ScheduleKind::CudaScatter};
        const auto message = rejects_exactly<std::invalid_argument>(
            [&] { validate_plan(forced, backend); }, "non-CUDA backend rejects a CUDA scatter");
        check(message.find("CUDA scatter needs the CUDA backend") != std::string::npos,
              "CUDA scatter rejection names the backend: " + message);
      }
    }
    {
      enum Kind { Scalar, Rows, Walk };
      struct Boundary { std::vector<int> table; int axis, ids; Kind kind; };
      const Boundary boundaries[] = {
          {{64}, 0, 1024, Scalar},          {{64, 1}, 0, 1024, Scalar},
          {{64, 2}, 0, 127, Scalar},        {{64, 2}, 0, 128, Rows},
          {{64, 4}, 0, 63, Scalar},         {{64, 4}, 0, 64, Rows},
          {{64, 7}, 0, 36, Scalar},         {{64, 7}, 0, 37, Rows},
          {{64, 8}, 0, 1, Rows},            {{3, 9, 2}, 1, 127, Scalar},
          {{3, 9, 2}, 1, 128, Rows},        {{3, 9, 4, 2}, 1, 1, Rows},
          {{262144}, 0, 16, Walk},          {{131072}, 0, 16, Scalar},
          {{131072, 1}, 0, 15, Scalar},     {{128256, 1}, 0, 64, Walk},
          {{65536, 1}, 0, 64, Scalar},      {{128256, 1}, 0, 100, Walk},
          {{1048576, 1}, 0, 4, Scalar},     {{1048576, 8}, 0, 4, Walk},
          {{1048576, 8}, 0, 3, Rows},       {{1048576, 1}, 0, 4096, Walk},
          {{1048576, 1}, 0, 4097, Scalar},  {{16384, 8}, 0, 10, Rows},
          {{32000, 8}, 0, 10, Walk},        {{8388608, 1}, 0, 64, Walk},
          {{8388608, 2}, 0, 64, Scalar},    {{1048576, 9}, 0, 1024, Rows},
          {{524288, 12}, 0, 1024, Walk},    {{7103567, 1}, 0, 64, Walk},
          {{7099468, 1}, 0, 64, Scalar},    {{131071, 1}, 0, 64, Scalar},
          {{131072, 2}, 0, 1024, Walk},     {{131072, 2}, 0, 1025, Walk},
          {{65536, 2}, 0, 256, Rows},       {{65536, 4}, 0, 64, Walk},
          {{131072, 5}, 0, 64, Walk},       {{262144, 8}, 0, 64, Walk},
          {{524288, 9}, 0, 64, Rows},       {{2097152, 4}, 0, 64, Walk},
          {{196608, 2}, 0, 64, Walk},       {{524288, 2, 4}, 0, 64, Walk},
          {{131072, 3}, 0, 64, Walk},       {{135061, 1}, 0, 16, Scalar},
          {{135061, 2}, 0, 1024, Walk},     {{2, 131072, 2}, 1, 64, Walk},
          {{8, 50257}, 1, 256, Walk},       {{8, 16384}, 1, 256, Scalar},
          {{2, 262144}, 1, 16, Walk},       {{2, 131072}, 1, 16, Scalar},
          {{8, 65536, 1}, 1, 2048, Scalar}, {{8, 65536, 1}, 1, 15, Scalar},
          {{128, 32768}, 1, 1024, Walk},    {{256, 32768}, 1, 1024, Scalar},
          {{8, 65536, 3}, 1, 1024, Rows},   {{1, 128256, 2}, 1, 1024, Walk},
          {{2, 65536, 16}, 1, 512, Rows},   {{1, 8192, 8}, 1, 4, Walk},
          {{4, 32, 131072}, 2, 1024, Scalar},
      };
      for (const auto &b : boundaries) {
        auto values_shape = b.table;
        values_shape[b.axis] = b.ids;
        auto output = scatter_add(expand(tensor(0.0f), b.table), input({b.ids}), input(values_shape), b.axis);
        std::string name = "scatter boundary";
        for (int d : b.table) name += " " + std::to_string(d);
        name += " axis " + std::to_string(b.axis) + " ids " + std::to_string(b.ids);
        for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
          for (auto backend : {genType::CUDA, genType::C}) {
            GenerateOptions options{backend};
            options.schedule = schedule;
            const auto generated = generate(output, options);
            const auto &stage = generated.plan.stages.back();
            const ScheduleKind cuda[] = {ScheduleKind::Scalar, ScheduleKind::CudaScatter, ScheduleKind::CudaWalk};
            const char *reasons[] = {"scalar scatter: rows below the CUDA scatter threshold",
                                     "CUDA scatter by table row", "CUDA walk by id position"};
            const auto expected = backend == genType::C ? ScheduleKind::CpuScatter : cuda[b.kind];
            check(stage.schedule.kind == expected, name + ": " + schedule_name(stage.schedule.kind));
            if (backend == genType::CUDA)
              check(stage.reason == reasons[b.kind], name + ": reason " + stage.reason);
          }
        }
      }
    }
    GenerateOptions baseline;
    baseline.schedule = ScheduleMode::Baseline;
    auto kernel = generate(cases[2].build(), baseline);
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
