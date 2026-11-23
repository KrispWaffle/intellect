// Peak memory of the clang processes the JIT starts for a CPU transformer's
// kernels, to check the default JitOptions::compile_memory_limit (half the
// machine's memory, at most 16 GiB, sized on GCC 13.3 compiling a 96-layer
// training step in 9 GiB, benchmarks/2026-11-19-compiler-memory) now that the
// JIT runs clang on several files at once (#169).
//
// Builds the model examples/training/transformer.cpp builds with
// --context 64 --width 256 --heads 8 --layers N, compiles its prediction,
// loss and training step on the CPU with the C backend, as that program does,
// and runs one step. Every compile goes through a wrapper around clang that
// appends a line per clang process to LOG:
//   start_s end_s peak_kib seconds exit kernel source...
// where exit is clang's status as the wrapper saw it.
// GNU time's peak covers clang's driver and the cc1 it waits for. The JIT
// cache is off, so every kernel compiles.
//   intellect compile_memory.cpp --layers 96 --log clang.log
//   intellect compile_memory.cpp --layers 2 --log clang.log --limit-gib 4
#include "../../../examples/training/transformer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <unistd.h>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

fs::path write_wrapper(const fs::path &dir, const fs::path &log) {
  const fs::path file = dir / "clang";
  std::ofstream(file) << "#!/bin/sh\n"
                         "t=$(mktemp)\n"
                         "start=$(date +%s.%N)\n"
                         "/usr/bin/time -o \"$t\" -f '%M %e' /usr/bin/clang \"$@\"\n"
                         "rc=$?\n"
                         "end=$(date +%s.%N)\n"
                         "peak=$(tail -1 \"$t\"); rm -f \"$t\"\n"
                         "src=; for a in \"$@\"; do case $a in *.c) src=\"$src $a\";; esac; done\n"
                         "echo \"$start $end $peak $rc ${CLANG_MEMORY_KERNEL:-none}$src\" >> '"
                      << log.string() << "'\nexit $rc\n";
  fs::permissions(file, fs::perms::owner_all);
  return file;
}
} // namespace

int main(int argc, char **argv) try {
  using namespace transformer;
  Config config{64, 256, 8, 96};
  fs::path log;
  double limit_gib = 0, timeout_s = 1800;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--layers") config.layers = std::stoi(argv[i + 1]);
    else if (o == "--log") log = fs::absolute(argv[i + 1]);
    else if (o == "--limit-gib") limit_gib = std::stod(argv[i + 1]);
    else if (o == "--timeout-s") timeout_s = std::stod(argv[i + 1]);
    else throw std::invalid_argument("unknown option " + o);
  }
  if (argc % 2 == 0) throw std::invalid_argument(std::string("option ") + argv[argc - 1] + " has no value");
  if (log.empty()) throw std::invalid_argument("--log LOG is required");

  const fs::path tools = fs::temp_directory_path() / ("compile-memory-" + std::to_string(::getpid()));
  fs::create_directories(tools);
  struct Cleanup { fs::path dir; ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); } } cleanup{tools};

  nn::manual_seed(7);
  std::string vocabulary = corpus;
  std::sort(vocabulary.begin(), vocabulary.end());
  vocabulary.erase(std::unique(vocabulary.begin(), vocabulary.end()), vocabulary.end());
  const int vocab = int(vocabulary.size()), context = config.context, windows = int(corpus.size());
  auto x = zeros({1, context}), y = zeros({1, context});
  for (int t = 0; t < context; ++t) {
    x->values()[t] = float(vocabulary.find(corpus[t % windows]));
    y->values()[t] = float(vocabulary.find(corpus[(t + 1) % windows]));
  }
  Transformer model(vocab, config);
  auto logits = model.forward(reshape(x, {context}));
  auto loss = nn::sparse_categorical_crossentropy(logits, reshape(y, {context}));

  CompileOptions options{Device::cpu()};
  options.backend = Backend::C;
  options.native.compiler = write_wrapper(tools, log);
  options.native.compile_cache_directory.clear();
  options.native.compile_timeout = std::chrono::milliseconds(std::int64_t(timeout_s * 1000));
  if (limit_gib > 0) options.native.compile_memory_limit = std::uint64_t(limit_gib * double(1ull << 30));
  std::cout << "layers " << config.layers << ", " << nn::parameter_count(model.parameters()) << " parameters, limit "
            << double(options.native.compile_memory_limit) / double(1ull << 30) << " GiB, timeout " << timeout_s
            << " s, threads " << cpu_threads() << std::endl;

  auto compiled = [&](const char *name, auto compile) {
    ::setenv("CLANG_MEMORY_KERNEL", name, 1);
    const auto start = Clock::now();
    auto result = compile();
    std::cout << name << " compiled in " << seconds_since(start) << " s" << std::endl;
    return result;
  };
  auto predict = compiled("predict", [&] { return Kernel::compile(logits, options); });
  auto measure = compiled("loss", [&] { return Kernel::compile(loss, options); });
  nn::Adam optimizer(model.parameters(), 0.002f);
  std::vector<float> before;
  for (const auto &p : model.parameters())
    for (float v : std::as_const(*p).values()) before.push_back(v);
  auto train = compiled("train", [&] { return optimizer.compile(loss, options); });
  const float value = train();
  std::vector<float> after;
  for (const auto &p : model.parameters())
    for (float v : std::as_const(*p).values()) after.push_back(v);
  if (!std::isfinite(value) || after == before) throw std::runtime_error("the training step did not train");
  const float predicted = predict.run().at(0), measured = measure.run().at(0);
  if (!std::isfinite(predicted) || !std::isfinite(measured)) throw std::runtime_error("a kernel gave a nonfinite value");
  std::cout << "step loss " << value << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "compile_memory: " << e.what() << '\n';
  return 1;
}
