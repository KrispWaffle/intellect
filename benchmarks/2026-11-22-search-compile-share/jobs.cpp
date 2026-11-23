// The cases of search_share.cpp searched with a given compile_jobs (#170),
// to compare one job with four on one build.
//   intellect jobs.cpp c-gcc|c-clang|llvm matmul|transformer <jobs> <jit-cache-dir>
// <jit-cache-dir> should be empty, so every trial starts a compiler, as in a
// first search. Prints one CSV row: backend, case, jobs, the seconds the
// search or the compiles took, the plans measured and rejected.
#include "../../examples/training/transformer.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const std::vector<std::string> backends{"c-gcc", "c-clang", "llvm"};
  if (args.size() != 4 || std::find(backends.begin(), backends.end(), args[0]) == backends.end() ||
      (args[1] != "matmul" && args[1] != "transformer")) {
    std::cerr << "usage: jobs c-gcc|c-clang|llvm matmul|transformer <jobs> <jit-cache-dir>\n";
    return 2;
  }
  const Backend backend = args[0] == "llvm" ? Backend::LLVM : Backend::C;
  CompileOptions options{Device::cpu()};
  options.backend = backend;
  if (args[0] == "c-gcc")
    options.native.compiler = "gcc";
  if (args[0] == "c-clang")
    options.native.compiler = "clang";
  options.native.compile_cache_directory = args[3];
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  search.compile_jobs = std::stoi(args[2]);
  nn::manual_seed(7);
  double seconds = 0;
  size_t measured = 0, rejected = 0;
  using Clock = std::chrono::steady_clock;
  if (args[1] == "matmul") {
    const GenerateOptions plain{backend};
    const auto requested = generate(matmul(nn::uniform({256, 256}, -1, 1), nn::uniform({256, 256}, -1, 1)), plain);
    const auto start = Clock::now();
    const auto found = search_schedule(requested, options, search);
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
    measured = found.measured;
    rejected = found.rejected;
  } else {
    using namespace transformer;
    std::string vocabulary = corpus;
    std::sort(vocabulary.begin(), vocabulary.end());
    vocabulary.erase(std::unique(vocabulary.begin(), vocabulary.end()), vocabulary.end());
    const Config config;
    std::vector<float> ids(config.context), next(config.context);
    for (int t = 0; t < config.context; ++t) {
      ids[t] = float(vocabulary.find(corpus[t]));
      next[t] = float(vocabulary.find(corpus[t + 1]));
    }
    Transformer model(int(vocabulary.size()), config);
    auto logits = model.forward(tensor({config.context}, ids));
    auto loss = nn::sparse_categorical_crossentropy(logits, tensor({config.context}, next));
    set_compile_search(search);
    const auto start = Clock::now();
    auto predict = Kernel::compile(logits, options);
    auto measure = Kernel::compile(loss, options);
    nn::Adam optimizer(model.parameters(), 0.002f);
    auto step = optimizer.compile(loss, options);
    step();
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
    measured = compile_search_tally().measured;
  }
  std::cout << args[0] << ',' << args[1] << ',' << search.compile_jobs << ',' << seconds << ',' << measured
            << ',' << rejected << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "jobs: " << e.what() << '\n';
  return 1;
}
