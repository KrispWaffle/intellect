// later_run.cpp: where a later run of a searched compile spends the time it
// adds, on GPT-2's logits kernel of worth_it.cpp on C. Run it with the
// XDG_CACHE_HOME of a worth_it "gpt2 c on" row, so every stage's selection
// and the module are cached:
//   XDG_CACHE_HOME=DIR intellect later_run.cpp
// It prints, in milliseconds, the median of 5 rounds of: generate (the
// requested kernel), kernel_program (each stage rendered as a kernel of its
// own, which the stages' cache keys hash), render (the kernel with the
// selections), and Kernel::compile with the search off and on.
#include "intellect.hpp"
#include "compiler/kernel_internal.hpp"
#include "compiler/program_plan.hpp"
#include "../../examples/webgpu/gpt2.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>

namespace {
using Clock = std::chrono::steady_clock;

nn::StateDict gpt2_weights() {
  const int vocab = 50257, positions = 1024, width = 768, layers = 12;
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = nn::normal(std::move(shape), mean, std);
  };
  normal("wte.weight", {vocab, width});
  normal("wpe.weight", {positions, width});
  auto norm = [&](const std::string &name) {
    normal(name + ".weight", {width}, 1, 0.1f);
    normal(name + ".bias", {width});
  };
  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "h." + std::to_string(layer) + ".";
    norm(p + "ln_1");
    normal(p + "attn.c_attn.weight", {width, 3 * width});
    normal(p + "attn.c_attn.bias", {3 * width});
    normal(p + "attn.c_proj.weight", {width, width});
    normal(p + "attn.c_proj.bias", {width});
    norm(p + "ln_2");
    normal(p + "mlp.c_fc.weight", {width, 4 * width});
    normal(p + "mlp.c_fc.bias", {4 * width});
    normal(p + "mlp.c_proj.weight", {4 * width, width});
    normal(p + "mlp.c_proj.bias", {width});
  }
  norm("ln_f");
  return w;
}

template <class F> double median_ms(F &&f) {
  std::vector<double> times;
  for (int i = 0; i < 5; ++i) {
    const auto start = Clock::now();
    f();
    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
  }
  std::sort(times.begin(), times.end());
  return times[2];
}
} // namespace

int main() try {
  nn::manual_seed(0);
  constexpr int context = 64;
  const auto w = gpt2_weights();
  auto tokens = zeros({context}), last = zeros({1});
  tokens->values()[0] = 0;
  const auto expression = nn::softmax(gpt2::logits(w, tokens, last, context));
  GenerateOptions generate{Backend::C};
  GeneratedKernel kernel;
  const double generating = median_ms([&] { kernel = ::generate(expression, generate); });
  generate.kernel_name = kernel.kernel_name;
  const double staging = median_ms([&] { (void)program_detail::kernel_program(kernel.plan, generate); });
  const double rendering = median_ms([&] { (void)kernel_detail::render_plan(kernel.plan, generate); });
  set_compile_search(std::nullopt);
  const double off = median_ms([&] { (void)Kernel::compile(expression); });
  set_compile_search(ScheduleSearchOptions{});
  const double on = median_ms([&] { (void)Kernel::compile(expression); });
  const auto tally = compile_search_tally();
  std::cout << "stages " << kernel.plan.stages.size() << ", generate " << generating << " ms, kernel_program "
            << staging << " ms, render " << rendering << " ms, compile off " << off << " ms, compile on " << on
            << " ms, searched " << tally.searched << ", cache hits " << tally.cache_hits << ", measured "
            << tally.measured << '\n';
  return tally.measured == 0 ? 0 : 1;
} catch (const std::exception &e) {
  std::cerr << "later_run: " << e.what() << '\n';
  return 1;
}
