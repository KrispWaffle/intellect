// Writes viz traces for test_viz.py to validate, after in-process checks.
// Usage: intellect_viz_tests --out DIR [--work-root DIR --cc CC]
//        intellect_viz_tests --exit-serve   (run with VIZ=1)
// With --cc it also compiles and runs a kernel, so the trace has run events.
#include "intellect.hpp"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

namespace fs = std::filesystem;

namespace {
int failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    failures++;
    std::printf("FAIL %s\n", what.c_str());
  }
}

std::string read(const fs::path &path) {
  std::ifstream file(path, std::ios::binary);
  std::ostringstream text;
  text << file.rdbuf();
  return text.str();
}

// (0.5 + 0.5) folds, * 1 disappears and * 2 becomes an add: three rewrites.
std::shared_ptr<Tensor> rewritten() {
  auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
  auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
  auto bias = tensor({2}, {10, 20});
  return sum(matmul(a, b) * (tensor(0.5f) + tensor(0.5f)) + bias * tensor(2.0f),
             std::vector<int>{1});
}
} // namespace

int main(int argc, char **argv) {
  // With VIZ=1 in the environment: generate one kernel and return, leaving
  // the exit-time server to test_viz.py.
  if (argc == 2 && std::string(argv[1]) == "--exit-serve") {
    generate(rewritten());
    return viz::enabled() ? 0 : 1;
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
    check(generate(rewritten()).viz_id == 0, "untraced kernel has no viz id");
    viz::save(out / "empty.json");
    check(read(out / "empty.json").find("\"kernels\":[]") != std::string::npos,
          "an untraced run saves no kernels");

    viz::enable();
    check(viz::enabled(), "enable() turns tracing on");
    {
      viz::Scope outer("</script><b>\"quoted\"");
      viz::Scope inner("inner");
      auto first = generate(rewritten());
      auto second = generate(rewritten());
      check(first.viz_id != 0 && second.viz_id != 0 &&
                first.viz_id != second.viz_id,
            "each traced kernel gets its own viz id");
      auto expr = rewritten();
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
      // Unoptimized, the [0,4] sum stays a stage of its own between others.
      viz::Scope scope("empty stage");
      auto a = tensor({2, 4}, {1, 2, 3, 4, 5, 6, 7, 8});
      auto empty = sum(a, std::vector<int>{0}, true) + tensor({0, 4}, {});
      GenerateOptions options;
      options.optimize = false;
      generate(sum(empty, std::vector<int>{0}, true) + sum(a, std::vector<int>{0}, true),
               options);
    }
    {
      // Thousands of rewrites: snapshots stop at the size budget.
      viz::Scope scope("deep");
      auto x = tensor({4}, {1, 2, 3, 4});
      auto chain = x;
      for (int i = 0; i < 3000; i++)
        chain = chain * tensor(1.0f);
      generate(chain + tensor(1.0f));
    }
    if (!cc.empty()) {
      viz::Scope scope("jit");
      CompileOptions options{Device::cpu()};
      options.native.compiler = cc;
      options.native.work_root = work_root.empty() ? out / "jit" : work_root;
      auto kernel = Kernel::compile(rewritten(), options);
      check(kernel.generated().viz_id != 0, "Kernel::compile stamps the viz id");
      // sum(a @ b + 2 * bias, 1) on the host. The NaN fill fails a kernel
      // that writes nothing, since NaN never compares equal.
      const std::vector<float> expected{110, 173};
      check(kernel.run() == expected, "traced run computes");
      std::vector<float> into(expected.size(), std::numeric_limits<float>::quiet_NaN());
      kernel.run_into(into);
      check(into == expected, "traced run_into computes");
    } else {
      std::puts("JIT checks skipped (no --cc)");
    }

    viz::save(out / "trace.json");
    viz::save(out / "trace.html");
    std::string page = read(out / "trace.html");
    check(page.find("__INTELLECT_VIZ_TRACE__") == std::string::npos,
          "the trace replaces the viewer's placeholder");
    check(page.find("</script><b>") == std::string::npos,
          "names cannot close the trace's script tag");
    check(page.find("\\u003c/script>\\u003cb>") != std::string::npos,
          "names are escaped inside the page");

    viz::clear();
    viz::save(out / "cleared.json");
    check(read(out / "cleared.json").find("\"kernels\":[]") != std::string::npos,
          "clear() drops recorded kernels");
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
