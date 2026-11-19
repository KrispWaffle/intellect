// What a CPU JIT cache miss and hit cost, on main and with in-memory loading.
//
//   intellect jit_latency.cpp --label NAME --compiler PATH --rounds N --cache DIR
//
// Each round runs every workload twice, first with the module cache off (a
// miss) and then with DIR, which the warm-up round fills (a hit):
//   layer   the first call of jit() on layer norm then log-softmax, card #53's input
//   kernel  JitKernel::compile of a transformer's forward logits, generated beforehand
//   train   Adam::compile of a transformer's training step, which runs one step
// "module" is the time from the start of a CPU program's module build to the
// first kernel loaded from it; "total" is the whole call. Every result must
// match the first round's bits; layer must also match a host reference, kernel
// must overwrite an output poisoned with NaN, and train must change a parameter.
#include "intellect.hpp"
#include "runtime/capture_hooks.hpp"
#include "../../examples/training/transformer.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#if __has_include("runtime/elf_loader.hpp")
#include "runtime/elf_loader.hpp"
#include "runtime/jit_internal.hpp"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
double since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Clock::time_point module_start;
bool module_pending = false;
double module_ms = 0;

void module_begins(const char *) {
  module_start = Clock::now();
  module_pending = true;
}

std::uint64_t kernel_loaded(const GeneratedKernel &) {
  if (module_pending) module_ms += since(module_start);
  module_pending = false;
  return 0;
}

std::vector<std::uint32_t> bits(const std::vector<float> &values) {
  std::vector<std::uint32_t> out;
  for (float v : values) out.push_back(std::bit_cast<std::uint32_t>(v));
  return out;
}

std::shared_ptr<Tensor> batch(std::vector<int> shape, float seed) {
  std::vector<float> v(static_cast<size_t>(checked_numel(shape)));
  for (size_t i = 0; i < v.size(); ++i) v[i] = std::sin(seed * static_cast<float>(i + 1));
  return tensor(std::move(shape), std::move(v));
}

TensorList layer(const TensorList &in, const std::shared_ptr<Tensor> &gain) {
  auto x = in.at(0);
  auto centered = x - mean(x, {-1}, true);
  auto norm = centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f));
  return {nn::log_softmax(norm * gain)};
}

void check_layer(std::span<const float> out, std::span<const float> x, std::span<const float> gain) {
  for (int row = 0; row < 4; ++row) {
    double m = 0, var = 0, z[16], top = -1e300, total = 0;
    for (int i = 0; i < 16; ++i) m += x[row * 16 + i] / 16.0;
    for (int i = 0; i < 16; ++i) var += (x[row * 16 + i] - m) * (x[row * 16 + i] - m) / 16.0;
    for (int i = 0; i < 16; ++i) top = std::max(top, z[i] = (x[row * 16 + i] - m) / std::sqrt(var + 1e-5) * gain[i]);
    for (int i = 0; i < 16; ++i) total += std::exp(z[i] - top);
    for (int i = 0; i < 16; ++i)
      if (!(std::abs(out[row * 16 + i] - (z[i] - top - std::log(total))) < 1e-4))
        throw std::runtime_error("layer differs from the host reference at " + std::to_string(row * 16 + i));
  }
}

struct Workload {
  std::string name;
  std::function<std::vector<float>(const CompileOptions &)> run;
};

std::vector<float> run_layer(const CompileOptions &options) {
  auto gain = batch({16}, 0.25f), x = batch({4, 16}, 0.5f);
  auto f = jit([&](const TensorList &in) { return layer(in, gain); }, options);
  const auto result = f({x});
  const auto values = result[0]->values();
  check_layer(values, x->values(), gain->values());
  return {values.begin(), values.end()};
}

struct Model {
  transformer::Config config;
  std::shared_ptr<Tensor> x = zeros({1, 16}), y = zeros({1, 16});
  std::unique_ptr<transformer::Transformer> model;
  std::shared_ptr<Tensor> logits, loss;
  Model() {
    nn::manual_seed(7);
    model = std::make_unique<transformer::Transformer>(30, config);
    for (int t = 0; t < 16; ++t) {
      x->values()[t] = float((t * 7) % 30);
      y->values()[t] = float((t * 7 + 3) % 30);
    }
    logits = model->forward(reshape(x, {16}));
    loss = nn::sparse_categorical_crossentropy(logits, reshape(y, {16}));
  }
};

std::vector<float> run_train(const CompileOptions &options) {
  Model m;
  std::vector<float> before;
  for (const auto &p : m.model->parameters()) before.push_back(p->values()[0]);
  nn::Adam optimizer(m.model->parameters(), 0.002f);
  auto step = optimizer.compile(m.loss, options);
  const float loss = step();
  if (!std::isfinite(loss)) throw std::runtime_error("the training step's loss is not finite");
  std::vector<float> out{loss};
  bool updated = false;
  for (size_t i = 0; i < m.model->parameters().size(); ++i) {
    const float value = m.model->parameters()[i]->values()[0];
    updated |= value != before[i];
    out.push_back(value);
  }
  if (!updated) throw std::runtime_error("the training step changed no parameter");
  return out;
}
}

int main(int argc, char **argv) {
  try {
    std::string label, compiler;
    fs::path cache;
    int rounds = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string flag = argv[i], value = argv[i + 1];
      if (flag == "--label") label = value;
      else if (flag == "--compiler") compiler = value;
      else if (flag == "--cache") cache = value;
      else if (flag == "--rounds") rounds = std::stoi(value);
      else throw std::runtime_error("unknown flag " + flag);
    }
    if (label.empty() || compiler.empty() || cache.empty() || rounds < 1)
      throw std::runtime_error("usage: jit_latency --label NAME --compiler PATH --rounds N --cache DIR");
    fs::remove_all(cache);
    source_capture::on_unsupported = module_begins;
    source_capture::on_compile = kernel_loaded;

    Model forward;
    const auto logits = generate(forward.logits);
    std::vector<Workload> workloads{
        {"layer", run_layer},
        {"kernel",
         [&](const CompileOptions &options) {
           std::vector<float> out(logits.bindings.back().numel, std::nanf(""));
           JitKernel::compile(logits, options.native).run_into(out);
           for (float v : out)
             if (!std::isfinite(v)) throw std::runtime_error("the kernel left an output unwritten");
           return out;
         }},
        {"train", run_train}};
    std::map<std::string, std::vector<std::uint32_t>> expected;
    std::cout << "label,compiler,round,workload,cache,total_ms,module_ms\n";
    for (int round = 0; round <= rounds; ++round)
      for (const auto &w : workloads)
        for (bool hit : {false, true}) {
          CompileOptions options{Device::cpu()};
          options.native.compiler = compiler;
          options.native.compile_cache_directory = hit ? cache : fs::path();
          module_ms = 0;
          module_pending = false;
          const auto start = Clock::now();
          const auto out = w.run(options);
          const double total = since(start);
          const auto [held, first] = expected.try_emplace(w.name, bits(out));
          if (!first && held->second != bits(out))
            throw std::runtime_error(w.name + " differs from the first round's bits");
          if (round > 0)
            std::cout << label << ',' << compiler << ',' << round << ',' << w.name << ','
                      << (hit ? "hit" : "miss") << ',' << total << ',' << module_ms << '\n';
        }
#if __has_include("runtime/elf_loader.hpp")
    if (elf_loader::supported && jit_detail::loader_fallbacks() != 0)
      throw std::runtime_error("a module fell back to the system loader");
#endif
    fs::remove_all(cache);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "jit_latency: " << e.what() << '\n';
    return 1;
  }
}
