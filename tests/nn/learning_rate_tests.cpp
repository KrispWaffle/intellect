#include "frontend/resident_training.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "support/check.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace fs = std::filesystem;
using nn::TensorPtr;

namespace {
// Independent reference for the old constant-LR graphs, with one rate per
// parameter. Recompiling changes only the LR constants; the same moments and
// correction arrays retain history.
class ConstantOptimizer : public nn::Optimizer {
public:
  ConstantOptimizer(std::vector<TensorPtr> parameters, bool adam, std::vector<float> rates)
      : Optimizer(std::move(parameters)), lr(std::move(rates)), adam(adam) {
    for (const auto &parameter : this->parameters()) {
      m.push_back(zeros(parameter->shape));
      v.push_back(zeros(parameter->shape));
    }
  }

  std::vector<TensorPtr> targets() const {
    std::vector<TensorPtr> result;
    for (size_t i = 0; i < parameters().size(); ++i) {
      if (adam) {
        result.push_back(m[i]);
        result.push_back(v[i]);
      }
      result.push_back(parameters()[i]);
    }
    return result;
  }

  std::vector<float> lr;

protected:
  std::vector<Assignment> assignments(const TensorPtr &parameter,
                                      const TensorPtr &gradient) override {
    const auto &ps = parameters();
    const size_t i = std::find(ps.begin(), ps.end(), parameter) - ps.begin();
    if (!adam) return {{parameter, parameter - gradient * tensor(lr[i])}};
    auto next_m = m[i] * tensor(b1) + gradient * tensor(1.0f - b1);
    auto next_v = v[i] * tensor(b2) + gradient * gradient * tensor(1.0f - b2);
    auto next_p = parameter - tensor(lr[i]) * (next_m * correction1) /
                                  (sqrt(next_v * correction2) + tensor(eps));
    return {{m[i], next_m}, {v[i], next_v}, {parameter, next_p}};
  }

  void before_update() override {
    if (!adam) return;
    ++steps;
    correction1->values()[0] = static_cast<float>(1.0 / (1.0 - std::pow(double(b1), steps)));
    correction2->values()[0] = static_cast<float>(1.0 / (1.0 - std::pow(double(b2), steps)));
  }

private:
  static TensorPtr scalar(float value) { return tensor(std::vector<int>{}, {value}); }
  bool adam;
  int steps = 0;
  const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
  TensorPtr correction1 = scalar(1), correction2 = scalar(1);
  std::vector<TensorPtr> m, v;
};

struct Model {
  TensorPtr p = tensor({4}, {0.5f, -1.25f, 2.0f, -0.125f});
  TensorPtr q = tensor({2}, {-0.75f, 1.5f});
  TensorPtr loss = sum(p * p) + sum(q * q);
  std::vector<TensorPtr> parameters() const { return {p, q}; }
};

class LearningRateTests {
public:
  LearningRateTests(CompileOptions options, fs::path root, bool cuda)
      : options(std::move(options)), root(std::move(root)), cuda(cuda) {
    if (cuda) probe = std::make_unique<cuda_detail::test::ScopedDriverProbe>();
  }

  void run() {
    const std::vector<float> fixed{0.03f, 0.03f, 0.03f};
    // Initial zero must remain an input; unit/zero/repeated rates must not
    // specialize the compiled graph. The final edit is made before destruction.
    const std::vector<float> schedule{0, 0.03125f, 0.03125f, 0, 1, 0.0078125f};
    for (bool resident : {false, true}) {
      parity<nn::SGD>(resident, fixed, false, false);
      parity<nn::Adam>(resident, fixed, false, false);
      parity<nn::SGD>(resident, schedule, true, false);
      parity<nn::Adam>(resident, schedule, true, false);
      // p and q as two groups, q on the schedule reversed.
      parity<nn::SGD>(resident, schedule, true, true);
      parity<nn::Adam>(resident, schedule, true, true);
    }
  }

private:
  struct CompileCount {
    size_t native_modules = 0;
    uint64_t cuda_compiles = 0, cuda_modules = 0;
    bool operator==(const CompileCount &) const = default;
  };

  CompileCount compile_count(const fs::path &work) const {
    CompileCount result;
    if (cuda) {
      const auto counters = probe->counters();
      result.cuda_compiles = counters.calls[static_cast<size_t>(cuda_detail::test::DriverCall::Compile)];
      result.cuda_modules = counters.calls[static_cast<size_t>(cuda_detail::test::DriverCall::ModuleLoad)];
    } else if (fs::exists(work)) {
      for (const auto &entry : fs::directory_iterator(work))
        if (entry.is_directory()) ++result.native_modules;
    }
    return result;
  }

  static void equal_bits(float actual, float expected, const std::string &what) {
    check(std::bit_cast<uint32_t>(actual) == std::bit_cast<uint32_t>(expected), what);
  }

  static void equal_bits(std::span<const float> actual, std::span<const float> expected,
                         const std::string &what) {
    check(actual.size() == expected.size(), what + " size");
    for (size_t i = 0; i < actual.size(); ++i)
      equal_bits(actual[i], expected[i], what + " element " + std::to_string(i));
  }

  template <class Optimizer>
  void parity(bool resident, std::span<const float> rates, bool retire_owner, bool grouped) {
    constexpr bool adam = std::is_same_v<Optimizer, nn::Adam>;
    const std::string name = std::string(adam ? "Adam " : "SGD ") +
                             (resident ? "resident " : "host ") +
                             (retire_owner ? "scheduled" : "fixed") + (grouped ? " groups" : "");
    // Each parameter's rate per step: p, then q.
    const std::vector<float> reversed(rates.rbegin(), rates.rend());
    auto rates_at = [&](size_t step) {
      return std::vector<float>{rates[step], grouped ? reversed[step] : rates[step]};
    };
    Model actual, reference;
    auto owner = grouped ? std::make_unique<Optimizer>(
                               std::vector<std::vector<TensorPtr>>{{actual.p}, {actual.q}},
                               std::vector<float>{rates.front(), reversed.front()})
                         : std::make_unique<Optimizer>(actual.parameters(), rates.front());
    ConstantOptimizer oracle(reference.parameters(), adam, rates_at(0));
    const auto recipe = nn::detail::prepare_recipe(*owner, actual.loss, false);
    const size_t groups = grouped ? 2 : 1;
    check(recipe.step_inputs.size() == (adam ? 2 : 0) + groups, name + " scalar step inputs");
    const std::vector rate_inputs(recipe.step_inputs.end() - groups, recipe.step_inputs.end());
    for (const auto &rate_input : rate_inputs)
      check(rate_input->op == Op::ARRAY && rate_input->shape.empty() && rate_input->numel() == 1,
            name + " LR is a scalar ARRAY");
    const auto repeated = nn::detail::prepare_recipe(*owner, actual.loss, true);
    check(repeated.step_inputs == recipe.step_inputs, name + " persistent step input identities");

    auto actual_options = options, oracle_options = options;
    const auto work = root / ("actual-" + std::to_string(cases++));
    if (!cuda) {
      actual_options.native.work_root = work;
      actual_options.native.keep_artifacts = true;
      oracle_options.native.work_root = root / "oracle";
    }
    const auto before_compile = compile_count(work);
    std::optional<nn::TrainStep> host;
    std::optional<nn::ResidentTrainStep> session;
    if (resident) session.emplace(nn::compile_resident(*owner, actual.loss, actual_options));
    else host.emplace(owner->compile(actual.loss, actual_options));
    check(!(compile_count(work) == before_compile), name + " observes initial compilation");

    std::optional<nn::TrainStep> expected;
    const auto expected_targets = oracle.targets();
    check(recipe.updates.size() == expected_targets.size(), name + " state target count");
    for (size_t step = 0; step < rates.size(); ++step) {
      owner->lr = rates[step];
      if (grouped) owner->lrs()[1] = reversed[step];
      if (!expected || oracle.lr != rates_at(step)) {
        oracle.lr = rates_at(step);
        expected.emplace(oracle.compile(reference.loss, oracle_options));
      }
      if (retire_owner && step + 1 == rates.size()) owner.reset();
      const auto compiled = compile_count(work);
      const float loss = resident ? (*session)() : (*host)();
      if (resident) session->download_state();
      check(compile_count(work) == compiled, name + " no step compilation or specialization");
      for (size_t g = 0; g < groups; ++g)
        equal_bits(rate_inputs[g]->values()[0], rates_at(step)[g],
                   name + " refreshes LR input " + std::to_string(g));
      equal_bits(loss, (*expected)(), name + " pre-update loss step " + std::to_string(step));
      for (size_t i = 0; i < recipe.updates.size(); ++i)
        equal_bits(recipe.updates[i].target->values(), expected_targets[i]->values(),
                   name + " target " + std::to_string(i) + " step " + std::to_string(step));
      if constexpr (adam)
        if (owner) check(owner->steps() == static_cast<int>(step + 1), name + " moment history advances");
    }
    if (cuda && resident) {
      const auto &graphs = session->cuda_graphs();
      check(graphs.captures == (options.cuda.graphs ? 2u : 0u), name + " graph capture count");
      check(graphs.replays == (options.cuda.graphs ? rates.size() : 0u), name + " graph replay count");
    }
  }

  CompileOptions options;
  fs::path root;
  bool cuda;
  size_t cases = 0;
  std::unique_ptr<cuda_detail::test::ScopedDriverProbe> probe;
};
} // namespace

int main(int argc, char **argv) {
  try {
    fs::path root;
    std::string compiler;
    bool cuda = false, graphs = false, required = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--work-root" && i + 1 < argc) root = argv[++i];
      else if (arg == "--cc" && i + 1 < argc) compiler = argv[++i];
      else if (arg == "--cuda") cuda = true;
      else if (arg == "--graphs") graphs = true;
      else if (arg == "--require") required = true;
      else throw std::invalid_argument("unknown/incomplete argument: " + arg);
    }
    CompileOptions options{cuda ? Device::cuda() : Device::cpu()};
    if (cuda) {
      const auto available = CudaJitKernel::availability();
      if (!available.available) {
        std::cout << available.reason << '\n';
        return required ? 1 : 77;
      }
      options.cuda.graphs = graphs;
    } else {
      check(!graphs && !root.empty() && !compiler.empty(), "required CPU arguments");
      root = fs::absolute(root);
      fs::create_directories(root);
      check(fs::is_empty(root), "test work root starts empty");
      options.native.compiler = compiler;
    }
    LearningRateTests(options, root, cuda).run();
    if (!cuda) fs::remove_all(root);
    std::cout << "Learning rate: " << checks << " checks passed ("
              << (cuda ? "CUDA" : "CPU") << (graphs ? ", graphs" : "") << ")\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Learning rate failure after " << checks << " checks: " << error.what() << '\n';
    return 1;
  }
}
