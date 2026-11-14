// Writes viz traces for test_viz.py to validate, after in-process checks.
// Usage: intellect_viz_tests --out DIR [--work-root DIR --cc CC]
//        intellect_viz_tests --exit-serve   (run with VIZ=1)
//        intellect_viz_tests --serve        (calls viz::serve())
//        intellect_viz_tests --live GATE [EVERY]   (run with VIZ=1 and VIZ_RELAY)
// With --cc it also compiles and runs a kernel, so the trace has run events.
#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>

namespace fs = std::filesystem;

namespace {
int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    failures++;
    std::printf("FAIL %s\n", what.c_str());
  }
}

// Two softmaxes of one shape: the same stages twice, on other buffers.
std::vector<std::shared_ptr<Tensor>> layers() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({2, 3}, {6, 5, 4, 3, 2, 1});
  return {nn::softmax(a, 1), nn::softmax(b, 1)};
}

std::string read(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

std::shared_ptr<Tensor> two_const_folds() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  auto bias = tensor({2}, {10, 20});
  return sum(matmul(a, b) * (tensor(0.5f) + tensor(0.5f)) +
                 bias * (tensor(1.5f) + tensor(0.5f)),
             std::vector<int>{1});
}
} // namespace

int main(int argc, char **argv) {
  // With VIZ=1 in the environment: generate one kernel and return, leaving
  // the exit-time server to test_viz.py.
  if (argc == 2 && std::string(argv[1]) == "--exit-serve") {
    generate(two_const_folds());
    return viz::enabled() ? 0 : 1;
  }
  // A live run: one kernel, then a second once the file GATE exists, so the
  // test can look at the relay while the run is still going. With EVERY, the
  // run sends a checkpoint after that many chunks, and stays until GATE.end
  // exists, so the test can wait for one.
  if ((argc == 3 || argc == 4) && std::string(argv[1]) == "--live") {
    auto wait_for = [](const fs::path &gate) {
      for (int i = 0; i < 1200 && !fs::exists(gate); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      return fs::exists(gate);
    };
    if (argc == 4)
      viz::checkpoint_every(static_cast<size_t>(std::stoul(argv[3])));
    generate(two_const_folds());
    viz::metric("progress", 1);
    bool opened = wait_for(argv[2]);
    generate(two_const_folds());
    viz::metric("progress", 2);
    // A value that is not finite, which the run's summary must name.
    const std::vector<float> probe{1, std::numeric_limits<float>::quiet_NaN()};
    viz::check("probe", probe);
    if (argc == 4)
      opened = wait_for(std::string(argv[2]) + ".end") && opened;
    return viz::enabled() && opened ? 0 : 1;
  }
  if (argc == 2 && std::string(argv[1]) == "--serve") {
    viz::enable();
    generate(two_const_folds());
    viz::serve(0, false);
    return 0;
  }
  fs::path out, work_root;
  std::string cc;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (i + 1 < argc && a == "--out")
      out = argv[++i];
    else if (i + 1 < argc && a == "--work-root")
      work_root = argv[++i];
    else if (i + 1 < argc && a == "--cc")
      cc = argv[++i];
    else {
      std::fprintf(stderr, "usage: intellect_viz_tests --out DIR [--work-root DIR --cc CC]\n");
      return 2;
    }
  }
  if (out.empty()) {
    std::fprintf(stderr, "intellect_viz_tests: --out is required\n");
    return 2;
  }
  try {
    fs::create_directories(out);

    // Off unless enabled: nothing is stamped or recorded.
    check(!viz::enabled(), "tracing is off by default");
    check(generate(two_const_folds()).viz_id == 0, "untraced kernel has no viz id");
    viz::save(out / "empty.json");
    check(read(out / "empty.json").find("\"kernels\":[]") != std::string::npos,
          "an untraced run saves no kernels");

    viz::enable();
    check(viz::enabled(), "enable() turns tracing on");
    {
      viz::Scope outer("</script><b>\"quoted\"");
      viz::Scope inner("inner");
      auto first = generate(two_const_folds());
      auto second = generate(two_const_folds());
      check(first.viz_id != 0 && second.viz_id != 0 &&
                first.viz_id != second.viz_id,
            "each traced kernel gets its own viz id");
      auto expr = two_const_folds();
      std::string traced = generate(expr).source;
      viz::enable(false);
      std::string untraced = generate(expr).source;
      viz::enable();
      check(traced == untraced, "tracing does not change the generated source");
    }
    {
      viz::Scope scope("cuda");
      GenerateOptions options;
      options.backend = genType::CUDA;
      options.schedule = ScheduleMode::Default;
      generate(matmul(nn::rand({512, 512}), nn::rand({512, 512})) + nn::rand({512}),
               options);
    }
    {
      // WGSL source needs no Dawn or GPU.
      viz::Scope scope("wgsl");
      GenerateOptions options;
      options.backend = genType::WGSL;
      generate(matmul(nn::rand({64, 64}), nn::rand({64, 64})) + nn::rand({64}), options);
    }
    {
      // 520x517 outputs are no whole tiles, so this matmul's tile pads its rows and columns.
      viz::Scope scope("cuda ragged");
      GenerateOptions options;
      options.backend = genType::CUDA;
      generate(matmul(nn::rand({520, 500}), nn::rand({500, 517})), options);
    }
    {
      // A CUDA row sum is a tree: groups whose fold only the renderer writes.
      viz::Scope scope("cuda tree");
      GenerateOptions options;
      options.backend = genType::CUDA;
      generate(sum(nn::rand({4, 2048}), {1}), options);
    }
    {
      // A Tensor whose metadata no longer matches its data fails to lower.
      viz::Scope scope("failing");
      auto broken = tensor({2}, {1, 2});
      broken->shape = {3};
      bool threw = false;
      try {
        generate(broken * tensor(2.0f));
      } catch (const std::exception &) {
        threw = true;
      }
      check(threw, "the broken tensor still fails to generate");
    }
    {
      viz::Scope scope("layers");
      auto both = layers();
      generate(both[0] + both[1]);
    }
    {
      viz::Scope scope("nan payloads");
      auto x = tensor({2}, {1, 2});
      generate(x * tensor(std::bit_cast<float>(0x7fc00001u)) +
               x * tensor(std::bit_cast<float>(0x7fc00002u)));
    }
    {
      // A program viz::program records without running it: CUDA source needs
      // no GPU.
      viz::Scope scope("program cuda");
      GenerateOptions options;
      options.backend = genType::CUDA;
      auto plan = program_detail::plan_program(layers(), options);
      check(viz::program(plan, options) != 0, "a traced program gets an entry");
      std::vector<std::uint64_t> ids;
      for (const auto &stage : plan.stages)
        ids.push_back(stage.kernel.viz_id);
      std::sort(ids.begin(), ids.end());
      check(!ids.empty() && ids.front() != 0 &&
                std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
            "each program stage gets its own viz id");
    }
    {
      // Unoptimized under Baseline, the empty [0,4] value stays a stage of its
      // own between others: a matmul operand, unlike a reduction's input, is
      // never fused.
      viz::Scope scope("empty stage");
      auto a = tensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
      auto empty = sum(a, std::vector<int>{0}, true) + tensor({0, 4}, {});
      GenerateOptions options;
      options.optimize = false;
      options.schedule = ScheduleMode::Baseline;
      generate(matmul(tensor({1, 0}, {}), empty) + sum(a, std::vector<int>{0}, true), options);
    }
    {
      // Lowering gives the detach its operand's node and the second matmul
      // the first one's.
      viz::Scope scope("lowering");
      auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
      auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
      auto product = matmul(a, b);
      generate(detach(product) + matmul(a, b));
    }
    {
      // The planner starts from a stage for the matmul and one for the rest,
      // and fuses them.
      viz::Scope scope("fusion");
      generate(maximum(matmul(nn::rand({8, 4}), nn::rand({4, 2})) + nn::rand({2}), tensor(0.0f)));
    }
    {
      // Thousands of rewrites: snapshots stop at the size budget.
      viz::Scope scope("deep");
      auto chain = tensor(0.0f);
      for (int i = 0; i < 3000; i++)
        chain = chain + tensor(1.0f);
      generate(tensor({4}, {1, 2, 3, 4}) + chain);
    }
    if (!cc.empty()) {
      viz::Scope scope("jit");
      CompileOptions options{Device::cpu()};
      options.native.compiler = cc;
      options.native.work_root = work_root.empty() ? out / "jit" : work_root;
      auto kernel = Kernel::compile(two_const_folds(), options);
      check(kernel.generated().viz_id != 0, "Kernel::compile stamps the viz id");
      // sum(a @ b + 2 * bias, 1) on the host. The NaN fill fails a kernel
      // that writes nothing, since NaN never compares equal.
      const std::vector<float> expected{110, 173};
      check(kernel.run() == expected, "traced run computes");
      std::vector<float> into(expected.size(), std::numeric_limits<float>::quiet_NaN());
      kernel.run_into(into);
      check(into == expected, "traced run_into computes");
      viz::Scope program("program");
      auto f = jit([](const TensorList &in) -> TensorList {
        return {nn::softmax(in.at(0), 1), nn::softmax(in.at(1), 1), sum(in.at(0))};
      }, options);
      auto out = f({tensor({2, 3}, {1, 2, 3, 4, 5, 6}), tensor({2, 3}, {6, 5, 4, 3, 2, 1})});
      check(out.size() == 3 && out[2]->values().size() == 1 && out[2]->values()[0] == 21,
            "the traced program computes");
    } else {
      std::puts("JIT checks skipped (no --cc)");
    }

    viz::param("lr", 0.01f);
    viz::param("steps", 123456789);
    viz::param("optimizer", "adam");
    viz::param("optimizer", "sgd");
    viz::save(out / "trace.json");
    viz::save(out / "trace.html");
    std::string page = read(out / "trace.html");
    check(page.find("__INTELLECT_VIZ_TRACE__") == std::string::npos,
          "the trace replaces the viewer's placeholder");
    check(page.find("<html lang=\"en\" data-source=\"file\">") != std::string::npos,
          "a saved viewer is labeled as a file");
    check(page.find("</script><b>") == std::string::npos,
          "names cannot close the trace's script tag");
    check(page.find("\\u003c/script>\\u003cb>") != std::string::npos,
          "names are escaped inside the page");

    viz::clear();
    viz::save(out / "cleared.json");
    check(read(out / "cleared.json").find("\"kernels\":[]") != std::string::npos,
          "clear() drops recorded kernels");
    {
      // Metrics: named points, a value JSON has no number for, one too small
      // for three decimals, and a training step's own loss.
      viz::metric("accuracy", 0.25);
      viz::metric("accuracy", std::numeric_limits<double>::quiet_NaN());
      viz::metric("accuracy", 0.75);
      viz::metric("tiny", 1.25e-6);
      if (!cc.empty()) {
        CompileOptions options{Device::cpu()};
        options.native.compiler = cc;
        options.native.work_root = work_root.empty() ? out / "jit" : work_root;
        // loss = |w|^2 with w = (1, 2): each SGD step at 0.1 scales w by 0.8,
        // so the losses are 5, 3.2 and 2.048.
        auto w = tensor({2}, {1, 2});
        nn::SGD optim({w}, 0.1f);
        auto step = optim.compile(sum(w * w), options);
        viz::check_values(true);
        const float losses[]{step(), step(), step()};
        check(std::abs(losses[0] - 5.0f) < 1e-4f && std::abs(losses[2] - 2.048f) < 1e-4f,
              "the traced training step computes");
        // A step that goes wrong: at 5.0 the weights turn negative after one
        // update, and the logarithm of a negative number is NaN. The log
        // stage is then the first whose output is not finite.
        auto bad = tensor({4}, {1, 2, 3, 4});
        nn::SGD diverging({bad}, 5.0f);
        auto scaled = bad * tensor(2.0f);
        auto wrong = diverging.compile(sum(log(scaled) * scaled), options);
        const float went[]{wrong(), wrong(), wrong()};
        check(std::isfinite(went[0]) && std::isnan(went[1]), "the diverging step turns NaN at its second call");
        viz::check_values(false);
        // A schedule search, for the viewer's list of the plans it measured.
        GenerateOptions baseline{Backend::C};
        baseline.schedule = ScheduleMode::Baseline;
        auto left = nn::uniform({48, 48}, -1.0f, 1.0f), right = nn::uniform({48, 48}, -1.0f, 1.0f);
        ScheduleSearchOptions search;
        search.budget = std::chrono::seconds(20);
        search.cache_directory.clear();
        const ScheduleSearch searched = search_schedule(generate(sum(matmul(left, right), {1}), baseline), options, search);
        check(searched.measured > 1 && !searched.cache_hit, "the traced schedule search measured plans");
        std::ofstream(out / "search.txt") << searched.measured << ' ' << searched.rejected << ' ' << searched.rounds << ' '
                                          << searched.requested_ms << ' ' << searched.selected_ms << ' '
                                          << searched.complete << '\n';
      }
      const std::vector<float> some{1, std::numeric_limits<float>::quiet_NaN(), 3,
                                    std::numeric_limits<float>::infinity()};
      viz::check("some values", some);
      viz::check("some values", std::vector<float>{-4, 0});
      viz::save(out / "metrics.json");
      viz::clear();
      viz::save(out / "cleared.json");
      check(read(out / "cleared.json").find("\"metrics\"") == std::string::npos,
            "clear() drops recorded metrics");
    }
    {
      // A long run: more events of one kind than are kept one by one, beside
      // a rare kind, and more steps of a metric than it has buckets.
      for (int i = 0; i < 1200; i++)
        viz::Scope tick("tick");
      for (int i = 0; i < 3; i++)
        viz::Scope rare("rare");
      for (int i = 0; i < 10000; i++)
        viz::metric("ramp", i);
      viz::save(out / "long.json");
      viz::clear();
      viz::save(out / "cleared.json");
      const std::string cleared = read(out / "cleared.json");
      check(cleared.find("\"rollups\":[]") != std::string::npos &&
                cleared.find("\"event_count\":0") != std::string::npos,
            "clear() drops the rollups");
    }
    {
      // 2,000 entries are kept (docs/viz.md). Programs of 9 entries fill
      // 1,998; the next keeps its entry and one stage, the one after nothing.
      GenerateOptions options;
      options.backend = genType::CUDA;
      auto plan = program_detail::plan_program(layers(), options);
      check(plan.stages.size() == 8, "the limit case has 8 stages");
      for (int i = 0; i < 222; i++)
        viz::program(plan, options);
      check(viz::program(plan, options) != 0, "a program at the limit keeps its entry");
      for (const auto &stage : plan.stages)
        viz::compiled(stage.kernel, 1, "");
      check(viz::program(plan, options) == 0, "a program past the limit records nothing");
      for (const auto &stage : plan.stages)
        viz::compiled(stage.kernel, 2, "");
      viz::save(out / "limit.json");
      viz::clear();
    }
    bool rejected = false;
    try {
      viz::save(out / "missing-directory" / "trace.json");
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    check(rejected, "save() reports an unwritable path");
  } catch (const std::exception &e) {
    std::printf("FAIL unexpected exception: %s\n", e.what());
    failures++;
  }
  std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
  return failures != 0;
}
