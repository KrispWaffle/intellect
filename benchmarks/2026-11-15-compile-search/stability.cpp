// Searches the transformer example's two single kernels (--layers 1: 49 and
// 55 stages) with the switch on, twice, each time with fresh caches, and
// prints each stage's selected schedule to stderr: "run kernel stage schedule".
//   intellect stability.cpp <work-dir> 2> stability.txt
#include "intellect.hpp"
#include <chrono>
#include <iostream>
#include <numeric>
namespace {
using T = std::shared_ptr<Tensor>;
#include "transformer_model.inc"
}
int main(int argc, char **argv) {
  const std::string root = argv[1];
  nn::manual_seed(7);
  constexpr int vocab = 24, context = 16;
  Transformer model(vocab, context, 32, 2, 1);
  std::vector<float> ids(context), next(context);
  for (int t = 0; t < context; ++t) { ids[t] = float((t * 5) % vocab); next[t] = float((t * 5 + 5) % vocab); }
  auto x = tensor({context}, ids), y = tensor({context}, next);
  auto logits = model.forward(x);
  auto loss = nn::sparse_categorical_crossentropy(logits, y);
  for (int run = 1; run <= 2; ++run) {
    for (auto [name, out] : {std::pair{"predict", logits}, std::pair{"loss", loss}}) {
      ScheduleSearchOptions search;
      search.cache_directory = root + "/schedules-" + std::to_string(run) + "-" + name;
      set_compile_search(search);
      CompileOptions options = Device::cpu();
      options.native.compile_cache_directory = root + "/jit-" + std::to_string(run) + "-" + name;
      const auto before = compile_search_tally();
      const auto start = std::chrono::steady_clock::now();
      Kernel k = Kernel::compile(out, options);
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      const auto after = compile_search_tally();
      size_t moved = 0;
      for (const auto &st : k.generated().plan.stages) moved += st.reason == "schedule search";
      for (size_t i = 0; i < k.generated().plan.stages.size(); ++i)
        std::cerr << run << ' ' << name << ' ' << i << ' ' << schedule_text(k.generated().plan.stages[i].schedule) << '\n';
      std::cout << "run " << run << " " << name << ": " << k.generated().plan.stages.size() << " stages, " << s
                << " s, searched " << after.searched - before.searched << ", measured " << after.measured - before.measured
                << ", stages moved " << moved << std::endl;
    }
  }
}
