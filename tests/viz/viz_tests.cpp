#include "intellect.hpp"
#include "compiler/program_plan.hpp"
#include "runtime/schedule_search_internal.hpp"
#include "viz/server.hpp"
#include "viz/trace.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
}

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--exit-serve") {
    generate(two_const_folds());
    return viz::enabled() ? 0 : 1;
  }
  if (argc == 2 && std::string(argv[1]) == "--exit-serve-large") {
    generate(two_const_folds());
    viz::param("blob", std::string(30u << 20, 'x'));
    return viz::enabled() ? 0 : 1;
  }
  if (argc == 3 && std::string(argv[1]) == "--exit-serve-spawn") {
    std::thread([gate = fs::path(argv[2])] {
      for (int i = 0; i < 1200 && !fs::exists(gate); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      const std::string pid = gate.string() + ".pid";
      std::system(("sleep 60 </dev/null >/dev/null 2>&1 & echo $! > '" + pid + "'").c_str());
    }).detach();
    generate(two_const_folds());
    return viz::enabled() ? 0 : 1;
  }
  if ((argc == 3 || argc == 4) && (std::string(argv[1]) == "--live" || std::string(argv[1]) == "--live-clear")) {
    auto wait_for = [](const fs::path &gate) {
      for (int i = 0; i < 1200 && !fs::exists(gate); i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      return fs::exists(gate);
    };
    auto searched = [](const GeneratedKernel &kernel, const std::string &line) {
      viz::search_batch(viz::search_begin(kernel.viz_id), 1, 0,
                        {viz::SearchPlan{{"scalar"}, 1.0, true, "void k() {\n" + line + "\n}\n"}});
    };
    if (argc == 4)
      viz::checkpoint_every(static_cast<size_t>(std::stoul(argv[3])));
    searched(generate(two_const_folds()), "  a;");
    viz::metric("progress", 1);
    bool opened = wait_for(argv[2]);
    if (std::string(argv[1]) == "--live-clear")
      viz::clear();
    searched(generate(two_const_folds()), "  b;");
    viz::metric("progress", 2);
    const std::vector<float> probe{1, std::numeric_limits<float>::quiet_NaN()};
    viz::check("probe", probe);
    opened = wait_for(std::string(argv[2]) + ".end") && opened;
    return viz::enabled() && opened ? 0 : 1;
  }
  if (argc == 3 && std::string(argv[1]) == "--open") {
    viz::open_url(argv[2]);
    return 0;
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
      const auto a = nn::rand({512, 512}), b = nn::rand({512, 512}), bias = nn::rand({512});
      generate(matmul(a, b) + bias, options);
    }
    {
      viz::Scope scope("wgsl");
      GenerateOptions options;
      options.backend = genType::WGSL;
      const auto a = nn::rand({64, 64}), b = nn::rand({64, 64}), bias = nn::rand({64});
      generate(matmul(a, b) + bias, options);
    }
    {
      viz::Scope scope("cuda ragged");
      GenerateOptions options;
      options.backend = genType::CUDA;
      const auto a = nn::rand({520, 500}), b = nn::rand({500, 517});
      generate(matmul(a, b), options);
    }
    {
      viz::Scope scope("cuda tree");
      GenerateOptions options;
      options.backend = genType::CUDA;
      generate(sum(nn::rand({4, 2048}), {1}), options);
    }
    {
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
      viz::Scope scope("empty stage");
      auto a = tensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
      auto empty = sum(a, std::vector<int>{0}, true) + tensor({0, 4}, {});
      GenerateOptions options;
      options.optimize = false;
      options.schedule = ScheduleMode::Baseline;
      generate(matmul(tensor({1, 0}, {}), empty) + sum(a, std::vector<int>{0}, true), options);
    }
    {
      viz::Scope scope("lowering");
      auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
      auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
      auto product = matmul(a, b);
      generate(detach(product) + matmul(a, b));
    }
    {
      viz::Scope scope("fusion");
      const auto a = nn::rand({8, 4}), b = nn::rand({4, 2}), bias = nn::rand({2});
      generate(maximum(matmul(a, b) + bias, tensor(0.0f)));
    }
    {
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
    check(viz::page_of("{\"note\":\"</script><b>\"}", "file").find("</script><b>") ==
              std::string::npos,
          "a trace read from a file cannot close the page's script tag");

    viz::clear();
    viz::save(out / "cleared.json");
    check(read(out / "cleared.json").find("\"kernels\":[]") != std::string::npos,
          "clear() drops recorded kernels");
    {
      const std::uint64_t stale = viz::search_begin(1);
      viz::clear();
      const std::uint64_t fresh = viz::search_begin(1);
      viz::search_batch(stale, 1, 0, {viz::SearchPlan{{"stale"}, 1.0, true}});
      viz::search_end(stale, 9, 9, 9, 9, 9, false, true);
      viz::save(out / "searches.json");
      const std::string searches = read(out / "searches.json");
      check(fresh != stale && searches.find("\"stale\"") == std::string::npos &&
                searches.find("\"measured\":9") == std::string::npos,
            "a search begun before clear() cannot write into a later search");
      viz::clear();
    }
    {
      viz::metric("accuracy", 0.25);
      viz::metric("accuracy", std::numeric_limits<double>::quiet_NaN());
      viz::metric("accuracy", 0.75);
      viz::metric("tiny", 1.25e-6);
      if (!cc.empty()) {
        CompileOptions options{Device::cpu()};
        options.native.compiler = cc;
        options.native.work_root = work_root.empty() ? out / "jit" : work_root;
        auto w = tensor({2}, {1, 2});
        nn::SGD optim({w}, 0.1f);
        auto step = optim.compile(sum(w * w), options);
        viz::check_values(true);
        const float losses[]{step(), step(), step()};
        check(std::abs(losses[0] - 5.0f) < 1e-4f && std::abs(losses[2] - 2.048f) < 1e-4f,
              "the traced training step computes");
        auto bad = tensor({4}, {1, 2, 3, 4});
        nn::SGD diverging({bad}, 5.0f);
        auto scaled = bad * tensor(2.0f);
        auto wrong = diverging.compile(sum(log(scaled) * scaled), options);
        const float went[]{wrong(), wrong(), wrong()};
        check(std::isfinite(went[0]) && std::isnan(went[1]), "the diverging step turns NaN at its second call");
        viz::check_values(false);
        GenerateOptions baseline{Backend::C};
        baseline.schedule = ScheduleMode::Baseline;
        // Large enough on one thread that lanes beat the scalar matmul beyond
        // noise, so the search confirms a selection.
        auto left = nn::uniform({128, 128}, -1.0f, 1.0f), right = nn::uniform({128, 128}, -1.0f, 1.0f);
        ScheduleSearchOptions search;
        search.budget = std::chrono::seconds(20);
        search.cache_directory.clear();
        set_cpu_threads(1);
        const ScheduleSearch searched = search_schedule(generate(sum(matmul(left, right), {1}), baseline), options, search);
        set_cpu_threads(0);
        check(searched.measured > 1 && !searched.cache_hit, "the traced schedule search measured plans");
        std::ofstream(out / "search.txt") << searched.measured << ' ' << searched.rejected << ' ' << searched.rounds << ' '
                                          << searched.requested_ms << ' ' << searched.selected_ms << ' '
                                          << searched.complete << '\n';
        std::ofstream(out / "search.c") << searched.kernel.source;
        search.budget = std::chrono::seconds(5);
        set_compile_search(search);
        const CompileSearchTally before = compile_search_tally();
        const Kernel staged = Kernel::compile(nn::softmax(matmul(left, right)), options);
        const CompileSearchTally after = compile_search_tally();
        set_compile_search(std::nullopt);
        check(staged.generated().plan.stages.size() > 1 && after.searched > before.searched,
              "the compile search searched a kernel of several stages a stage at a time");
        std::ofstream(out / "staged.txt") << staged.generated().viz_id << ' ' << after.searched - before.searched
                                          << ' ' << after.measured - before.measured << '\n';
        std::ofstream(out / "staged.c") << staged.generated().source;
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
    if (!cc.empty()) {
      CompileOptions options{Device::cpu()};
      options.native.compiler = cc;
      options.native.work_root = work_root.empty() ? out / "jit" : work_root;
      options.native.compile_cache_directory.clear();
      GenerateOptions baseline{Backend::C};
      baseline.schedule = ScheduleMode::Baseline;
      ScheduleSearchOptions search;
      search.budget = std::chrono::seconds(20);
      search.cache_directory.clear();
      search.compile_timeout = std::chrono::milliseconds(1);
      auto left = nn::uniform({16, 16}, -1.0f, 1.0f), right = nn::uniform({16, 16}, -1.0f, 1.0f);
      const ScheduleSearch searched = search_schedule(generate(matmul(left, right), baseline), options, search);
      check(searched.measured == 1 && searched.rejected > 0, "a search whose trial compiles all time out rejects every moved plan");
      std::ofstream(out / "timeouts.txt") << searched.rejected << '\n';
      viz::save(out / "timeouts.json");
      viz::clear();

      const GeneratedKernel asked = generate(matmul(left, right), baseline);
      const auto moved = [&](const KernelPlan &plan) {
        for (size_t i = 0; i < plan.stages.size(); ++i)
          if (schedule_text(plan.stages[i].schedule) != schedule_text(asked.plan.stages[i].schedule))
            return true;
        return false;
      };
      search.budget = std::chrono::seconds(5);
      search.compile_timeout = ScheduleSearchOptions{}.compile_timeout;
      bool slept = false;
      schedule_search_detail::test_time = [&](const KernelPlan &plan) {
        if (!slept && moved(plan)) {
          slept = true;
          std::this_thread::sleep_for(*search.budget);
        }
        return 1.0;
      };
      const ScheduleSearch ended = search_schedule(asked, options, search);
      schedule_search_detail::test_time = nullptr;
      check(slept && !ended.complete && ended.rounds == 0 && ended.measured + ended.rejected > 1,
            "a search whose budget ends its first batch has compiled its plans and timed none");
      std::ofstream(out / "interrupted.txt") << ended.measured << ' ' << ended.rejected << '\n';
      viz::save(out / "interrupted.json");
      viz::clear();
    }
    {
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
      check(generate(two_const_folds()).viz_id != 0, "a kernel past the limit is numbered");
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
