#include "intellect.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <unordered_set>

namespace fs = std::filesystem;
using nn::TensorPtr;

namespace {
struct DetachTests {
  struct Counts {
    size_t nodes = 0, equalities = 0, sums = 0, divides = 0;
  };

  template <class Ptr> static Counts count(const Ptr &root) {
    Counts result;
    std::unordered_set<const void *> seen;
    std::vector<Ptr> pending{root};
    while (!pending.empty()) {
      auto node = std::move(pending.back());
      pending.pop_back();
      if (!seen.insert(node.get()).second) continue;
      ++result.nodes;
      result.equalities += node->op == Op::CMPEQ;
      result.sums += node->op == Op::REDUCE && node->reduction.kind == ReduceKind::Sum;
      result.divides += node->op == Op::DIV;
      pending.insert(pending.end(), node->src.begin(), node->src.end());
    }
    return result;
  }

  static void equal_bits(const std::vector<float> &got, const std::vector<float> &want,
                         const std::string &what) {
    check(got.size() == want.size(), what + ": size");
    for (size_t i = 0; i < got.size(); ++i)
      check(std::bit_cast<uint32_t>(got[i]) == std::bit_cast<uint32_t>(want[i]),
            what + ": element " + std::to_string(i));
  }

  static TensorPtr original_log_softmax(const TensorPtr &x, int axis) {
    auto shifted = x - max(x, {axis}, true);
    return shifted - log(sum(exp(shifted), {axis}, true));
  }

  static TensorPtr original_crossentropy(const TensorPtr &logits, const TensorPtr &labels) {
    const int rows = logits->shape[0], classes = logits->shape[1];
    std::vector<float> indices(classes);
    for (int c = 0; c < classes; ++c) indices[c] = static_cast<float>(c);
    auto one_hot = equal(reshape(labels, {rows, 1}), tensor({classes}, indices));
    return sum(sum(where(one_hot, original_log_softmax(logits, 1), tensor(0.0f)), {1}, true)) /
           tensor(-static_cast<float>(rows));
  }

  static std::vector<float> run(const TensorPtr &value, const CompileOptions &options) {
    return Kernel::compile(value, options).run();
  }

  static void identity(const CompileOptions &options) {
    const std::vector<float> bits{0.0f, -0.0f, std::bit_cast<float>(uint32_t{0x7fc01234}),
                                  std::bit_cast<float>(uint32_t{0x7f800000})};
    auto input = tensor({2, 2}, bits);
    auto detached = detach(input);
    check(detached != input && detached->op == Op::DETACH && detached->src.size() == 1 &&
              detached->src[0] == input && detached->shape == input->shape,
          "detach makes an identity node retaining its source and shape");
    ComputationGraph graph;
    check(graph.lower(detached) == graph.lower(input), "detach lowers to the same IOp");
    equal_bits(run(detached, options), bits, "detach preserves every input bit");
    equal_bits(run(tensor(-0.0f)->detach(), options), {-0.0f}, "scalar member detach");
    equal_bits(run(detach(zeros({0, 2})), options), {}, "empty detach");

    auto x = tensor({2, 2}, {1, -2, 3, -4});
    auto expression = transpose(x * tensor(2.0f));
    auto kernel = Kernel::compile(expression->detach(), options);
    equal_bits(kernel.run(), {2, 6, -4, -8}, "detach of a shape expression");
    x->values()[0] = 5;
    x->values()[3] = -7;
    equal_bits(kernel.run(), {10, 6, -4, -14}, "detach reads fresh source data");

    auto square = x * x;
    auto leaf = square->detach();
    auto grads = gradients(sum(leaf * x), {x, square, leaf});
    equal_bits(run(grads[0], options), {25, 4, 9, 49}, "shared source retains its live branch");
    equal_bits(run(grads[1], options), {0, 0, 0, 0}, "detach blocks its expression source");
    equal_bits(run(grads[2], options), {5, -2, 3, -7}, "detached result is a gradient leaf");
    equal_bits(run(gradients(sum(detach(x)), {x})[0], options), {0, 0, 0, 0},
               "fully detached source has exact zero gradient");
    equal_bits(run(gradients(sum(x + detach(x)), {x})[0], options), {1, 1, 1, 1},
               "source visited before its detach keeps only the live gradient");
    equal_bits(run(gradients(sum(detach(x) + x), {x})[0], options), {1, 1, 1, 1},
               "source visited after its detach keeps only the live gradient");
    auto scalar = tensor(3.0f), scalar_leaf = scalar->detach();
    auto scalar_grads = gradients(scalar_leaf, {scalar, scalar_leaf});
    equal_bits(run(scalar_grads[0], options), {0}, "scalar detach blocks source");
    equal_bits(run(scalar_grads[1], options), {1}, "detached output differentiates as a leaf");
    rejects([&] { detach(TensorPtr{}); }, "null detach");
  }

  static void malformed() {
    auto x = tensor({2}, {1, 2});
    auto missing = detach(x);
    missing->src.clear();
    rejects_exactly<std::invalid_argument>([&] { generate(missing); },
                                          "detach missing source", "DETACH");
    auto extra = detach(x);
    extra->src.push_back(x);
    rejects_exactly<std::invalid_argument>([&] { generate(extra); },
                                          "detach extra source", "DETACH");
    auto null = detach(x);
    null->src[0].reset();
    rejects_exactly<std::invalid_argument>([&] { generate(null); },
                                          "detach null source", "DETACH");
    auto wrong_shape = detach(x);
    wrong_shape->shape = {1, 2};
    rejects_exactly<std::invalid_argument>([&] { generate(wrong_shape); },
                                          "detach wrong shape", "DETACH");
  }

  static void forward(const CompileOptions &base) {
    // Maxima tie in both axes, with large magnitudes exercising stable shifting.
    auto x = tensor({3, 4}, {1000, 1000, -1000, 999, 1000, -1000, -1000, 998,
                            -1000, -1000, -1000, -1000});
    auto labels = tensor({3}, {1, 0, 2});
    for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
      auto options = base;
      options.graph = GraphCompileOptions{};
      options.graph->schedule = schedule;
      for (int axis : {-1, 0}) {
        auto current = nn::log_softmax(x, axis);
        equal_bits(run(current, options), run(original_log_softmax(x, axis), options),
                   "log_softmax forward bits axis " + std::to_string(axis));
        auto shift = current->src[0]->src[1];
        check(shift->op == Op::DETACH && shift->src.size() == 1 &&
                  shift->src[0]->op == Op::REDUCE &&
                  shift->src[0]->reduction.kind == ReduceKind::Max,
              "log_softmax explicitly detaches its stabilizing max");
        auto max_source = shift->src[0];
        auto max_grad = gradients(sum(current), {max_source})[0];
        equal_bits(run(max_grad, options), std::vector<float>(max_source->numel, 0),
                   "log_softmax max-path gradient is exactly positive zero");
        check(count(max_grad).equalities == 0, "zero max gradient does not build a tie mask");
      }
      equal_bits(run(nn::sparse_categorical_crossentropy(x, labels), options),
                 run(original_crossentropy(x, labels), options), "cross-entropy forward bits");
    }
    // Cover WHERE-based masking on CUDA too, including bit parity.
    auto masked = tensor({1, 3}, {1, 1, std::bit_cast<float>(uint32_t{0xff800000})});
    for (int label : {0, 2}) {
      auto target = tensor({1}, {static_cast<float>(label)});
      auto loss = nn::sparse_categorical_crossentropy(masked, target);
      equal_bits(run(loss, base), run(original_crossentropy(masked, target), base),
                 "cross-entropy masked -inf forward bits label " + std::to_string(label));
      const std::vector<float> expected = label == 0 ? std::vector<float>{-0.5f, 0.5f, 0}
                                                     : std::vector<float>{0.5f, 0.5f, -1};
      check(run(gradients(loss, {masked})[0], base) == expected,
            "cross-entropy masked -inf gradients label " + std::to_string(label));
    }
  }

  static void gradcheck(const TensorPtr &input, const TensorPtr &loss,
                        const CompileOptions &options, const std::string &what) {
    auto analytic = run(gradients(loss, {input})[0], options);
    auto kernel = Kernel::compile(loss, options);
    auto values = input->values();
    for (size_t i = 0; i < values.size(); ++i) {
      const float keep = values[i], h = 1e-2f;
      values[i] = keep + h;
      const float up = kernel.run()[0];
      values[i] = keep - h;
      const float down = kernel.run()[0];
      values[i] = keep;
      const float numeric = (up - down) / (2 * h);
      // Same step size and tolerance as nn_tests.cpp, including tied maxima.
      check(std::fabs(numeric - analytic[i]) <= 2e-2f * std::max(1.0f, std::fabs(numeric)),
            what + " gradient " + std::to_string(i) + ": analytic " +
                std::to_string(analytic[i]) + ", numeric " + std::to_string(numeric));
    }
  }

  static void gradients_at_ties(const CompileOptions &options) {
    auto x = tensor({2, 3}, {0.5f, 0.5f, -0.3f, 0.5f, -0.4f, -0.4f});
    auto weights = tensor({2, 3}, {0.2f, -0.7f, 1.1f, -0.3f, 0.8f, 0.4f});
    // Nonuniform upstream gradients avoid the identically-zero sum(softmax) case.
    for (int axis : {-1, 0})
      gradcheck(x, sum(nn::log_softmax(x, axis) * weights), options,
                "log_softmax axis " + std::to_string(axis));
    gradcheck(x, nn::sparse_categorical_crossentropy(x, tensor({2}, {1, 2})), options,
              "cross-entropy");
  }

  static void structure() {
    auto x = tensor({2, 3}, {0.5f, 0.5f, -0.3f, 0.5f, -0.4f, -0.4f});
    auto weights = tensor({2, 3}, {0.2f, -0.7f, 1.1f, -0.3f, 0.8f, 0.4f});
    auto labels = tensor({2}, {1, 2});
    for (bool crossentropy : {false, true}) {
      auto original = crossentropy ? original_crossentropy(x, labels)
                                   : sum(original_log_softmax(x, 1) * weights);
      auto current = crossentropy ? nn::sparse_categorical_crossentropy(x, labels)
                                  : sum(nn::log_softmax(x, 1) * weights);
      auto before = gradients(original, {x})[0], after = gradients(current, {x})[0];
      const std::string name = crossentropy ? "cross-entropy" : "log_softmax";
      auto old_counts = count(before), counts = count(after);
      check(counts.equalities == (crossentropy ? 1u : 0u), name + ": no max tie mask");
      check(old_counts.equalities == counts.equalities + 1, name + ": reference has a tie mask");
      check(counts.nodes < old_counts.nodes, name + ": fewer backward Tensor nodes");
      check(counts.sums + 2 == old_counts.sums, name + ": no max-gradient or tie-count sum");
      check(counts.divides + 1 == old_counts.divides, name + ": no tie-count divide");
      for (auto backend : {genType::C, genType::LLVM, genType::CUDA}) {
        for (bool optimize : {false, true}) {
          for (auto schedule : {ScheduleMode::Baseline, ScheduleMode::Default}) {
            GenerateOptions options;
            options.backend = backend;
            options.optimize = optimize;
            options.schedule = schedule;
            auto old_kernel = generate(before, options), kernel = generate(after, options);
            const std::string context = name + " backend=" + std::to_string(static_cast<int>(backend)) +
                " optimize=" + std::to_string(optimize) + " schedule=" +
                std::to_string(static_cast<int>(schedule));
            auto lowered_counts = count(kernel.plan.root);
            check(lowered_counts.equalities == counts.equalities, context + ": no lowered tie mask");
            const auto old_lowered_counts = count(old_kernel.plan.root);
            check(lowered_counts.nodes + 7 == old_lowered_counts.nodes,
                  context + ": exactly seven fewer lowered nodes");
            check(kernel.plan.stages.size() < old_kernel.plan.stages.size(),
                  context + ": fewer backward stages");
            // Fixed budgets also catch regressions shared by both expressions.
            // CE includes the constant zero for WHERE's false branch and the view
            // that broadcasts its row sums' gradient.
            const size_t node_budget = crossentropy ? (optimize ? 21u : 23u) : 16u;
            check(lowered_counts.nodes <= node_budget, context + ": backward node budget: " +
                  std::to_string(old_lowered_counts.nodes) + " -> " +
                  std::to_string(lowered_counts.nodes) + ", budget " + std::to_string(node_budget));
            check(kernel.plan.stages.size() <= (crossentropy ? 8u : 7u),
                  context + ": backward stage budget");
            if (backend == genType::CUDA)
              check(kernel.launches.size() == kernel.plan.stages.size(),
                    context + ": one CUDA launch per stage");
            if (backend == genType::C && optimize && schedule == ScheduleMode::Baseline)
              std::cout << name << ": lowered nodes " << count(old_kernel.plan.root).nodes
                        << " -> " << lowered_counts.nodes << ", stages "
                        << old_kernel.plan.stages.size() << " -> " << kernel.plan.stages.size() << '\n';
          }
        }
      }
    }
  }

  static void runtime(const CompileOptions &options) {
    identity(options);
    forward(options);
    gradients_at_ties(options);
  }
};
} // namespace

int main(int argc, char **argv) {
  fs::path root = fs::temp_directory_path() / "intellect-detach-tests";
  std::string cc, clang;
  bool cuda = false, required = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 < argc && arg == "--work-root") root = argv[++i];
    else if (i + 1 < argc && arg == "--cc") cc = argv[++i];
    else if (i + 1 < argc && arg == "--clang") clang = argv[++i];
    else if (arg == "--cuda") cuda = true;
    else if (arg == "--require") required = true;
    else {
      std::cerr << "usage: intellect_detach_tests [--work-root DIR] [--cc CC] [--clang CLANG]"
                   " [--cuda] [--require]\n";
      return 2;
    }
  }
  try {
    if (cuda) {
      const auto available = CudaJitKernel::availability();
      if (!available.available) {
        std::cout << available.reason << '\n';
        return required ? 1 : 77;
      }
      DetachTests::runtime(CompileOptions{Device::cuda()});
    } else {
      fs::create_directories(root);
      DetachTests::malformed();
      DetachTests::structure();
      CompileOptions options{Device::cpu()};
      options.native.work_root = root;
      options.native.compiler = cc;
      options.backend = Backend::C;
      DetachTests::runtime(options);
      if (!clang.empty()) {
        options.native.compiler = clang;
        options.backend = Backend::LLVM;
        DetachTests::runtime(options);
      } else {
        std::cout << "LLVM checks skipped (no --clang)\n";
      }
    }
    std::cout << "Detach: " << checks << " checks passed (" << (cuda ? "CUDA" : "CPU") << ")\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Detach failure: " << e.what() << '\n';
    return 1;
  }
}
