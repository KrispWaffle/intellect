// How a schedule search's time divides between compiling its plans and
// checking and timing them (#170). One process per row: a 1-stage 256^3
// matmul searched with search_schedule, or the compiles of
// examples/training/transformer.cpp (its prediction and loss kernels and its
// Adam step, at the example's default size) under set_compile_search with
// beam 2. The schedule cache is off, so every search measures.
//   intellect search_share.cpp c-gcc|c-clang|llvm|cuda matmul|transformer <jit-cache-dir>|none
// <jit-cache-dir> is the JIT's module cache (the C and LLVM objects or CUDA's
// PTX); none disables it, so every trial starts a compiler or NVRTC. Prints
// one CSV row: backend, case, cache, the seconds the search or the compiles
// took, and the plans measured. Built with phases.patch, the library adds
// the search-phases line on stderr at exit.
#include "../../examples/training/transformer.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const std::vector<std::string> backends{"c-gcc", "c-clang", "llvm", "cuda"};
  if (args.size() != 3 || std::find(backends.begin(), backends.end(), args[0]) == backends.end() ||
      (args[1] != "matmul" && args[1] != "transformer")) {
    std::cerr << "usage: search_share c-gcc|c-clang|llvm|cuda matmul|transformer <jit-cache-dir>|none\n";
    return 2;
  }
  const bool cuda = args[0] == "cuda";
  const Backend backend = cuda ? Backend::CUDA : args[0] == "llvm" ? Backend::LLVM : Backend::C;
  const std::filesystem::path cache = args[2] == "none" ? std::filesystem::path{} : std::filesystem::path(args[2]);
  CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
  options.backend = backend;
  if (cuda)
    options.cuda.context = CudaContext::create(0);
  if (args[0] == "c-gcc")
    options.native.compiler = "gcc";
  if (args[0] == "c-clang")
    options.native.compiler = "clang";
  if (cuda)
    options.cuda.compile_cache_directory = cache;
  else
    options.native.compile_cache_directory = cache;
  ScheduleSearchOptions search;
  search.cache_directory.clear();
  nn::manual_seed(7);
  double seconds = 0;
  size_t measured = 0;
  using Clock = std::chrono::steady_clock;
  if (args[1] == "matmul") {
    const GenerateOptions plain{backend};
    const auto requested = generate(matmul(nn::uniform({256, 256}, -1, 1), nn::uniform({256, 256}, -1, 1)), plain);
    if (requested.plan.stages.size() != 1)
      throw std::runtime_error("expected a 1-stage matmul, got " + std::to_string(requested.plan.stages.size()));
    const auto start = Clock::now();
    const auto found = search_schedule(requested, options, search);
    seconds = std::chrono::duration<double>(Clock::now() - start).count();
    measured = found.measured;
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
  std::cout << args[0] << ',' << args[1] << ',' << (cache.empty() ? "none" : "dir") << ',' << seconds << ','
            << measured << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "search_share: " << e.what() << '\n';
  return 1;
}
