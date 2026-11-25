#include "smollm.hpp"
#include "runtime/capture_hooks.hpp"
#include "support/check.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <utility>

namespace {
constexpr int vocab = 40, context = 24;
const smollm::Config config{64, 4, 4, 2, 16, 1e-5f, 10000.0f};

nn::StateDict random_weights() {
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 0.3f);
  nn::StateDict w;
  auto add = [&](const std::string &name, std::vector<int> shape, float base = 0.0f) {
    std::vector<float> values(static_cast<size_t>(checked_numel(shape)));
    for (float &v : values) v = base + normal(rng);
    w[name] = tensor(std::move(shape), std::move(values));
  };
  const int width = config.width, d = config.head_dim, inner = 96;
  add("model.embed_tokens.weight", {vocab, width});
  add("model.norm.weight", {width}, 1.0f);
  for (int layer = 0; layer < config.layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    add(p + "input_layernorm.weight", {width}, 1.0f);
    add(p + "post_attention_layernorm.weight", {width}, 1.0f);
    add(p + "self_attn.q_proj.weight", {config.heads * d, width});
    add(p + "self_attn.k_proj.weight", {config.kv_heads * d, width});
    add(p + "self_attn.v_proj.weight", {config.kv_heads * d, width});
    add(p + "self_attn.o_proj.weight", {width, config.heads * d});
    add(p + "mlp.gate_proj.weight", {inner, width});
    add(p + "mlp.up_proj.weight", {inner, width});
    add(p + "mlp.down_proj.weight", {width, inner});
  }
  return w;
}

int argmax(const std::vector<float> &v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

void same_logits(const std::vector<float> &cached, const std::vector<float> &full, const std::string &what) {
  check(cached.size() == full.size() && full.size() == vocab, what + ": logits size");
  for (size_t i = 0; i < full.size(); ++i)
    check(std::isfinite(cached[i]) && std::fabs(cached[i] - full[i]) <= 1e-3f + 1e-3f * std::fabs(full[i]),
          what + ": logit " + std::to_string(i) + " is " + std::to_string(cached[i]) + ", expected " +
              std::to_string(full[i]));
  auto sorted = full;
  std::sort(sorted.begin(), sorted.end(), std::greater<>());
  if (sorted[0] - sorted[1] > 1e-2f) check(argmax(cached) == argmax(full), what + ": greedy token");
}

// The kernels compiled since the last reset: those for the CPU, and the
// scatter stages that rewrite a cache in place or copy their table.
struct Compiled {
  int cpu = 0, in_place = 0, copying = 0;
} compiled;

std::uint64_t count_kernel(const GeneratedKernel &kernel) {
  for (const auto &stage : kernel.plan.stages)
    if (stage.compute && (stage.compute->op == Op::SCATTER || stage.compute->op == Op::SCATTER_ADD))
      ++(stage.schedule.kind == ScheduleKind::ScatterInPlace ? compiled.in_place : compiled.copying);
  return compiled.cpu += kernel.backend == genType::C;
}

bool row_is_zero(const Tensor &cache, int position) {
  const auto values = cache.values();
  for (int h = 0; h < config.kv_heads; ++h)
    for (int i = 0; i < config.head_dim; ++i)
      if (values[(static_cast<size_t>(h) * context + position) * config.head_dim + i] != 0.0f) return false;
  return true;
}
}

int main(int argc, char **argv) {
  bool require = false, cuda = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--require") == 0) require = true;
    else if (std::strcmp(argv[i], "--cuda") == 0) cuda = true;
    else {
      std::cerr << "usage: smollm_cache_tests [--cuda] [--require]\n";
      return 2;
    }
  }
  std::string device = "CUDA";
  if (cuda) {
    if (const auto available = CudaJitKernel::availability(); !available.available) {
      std::cerr << "cuda: " << available.reason << '\n';
      return require ? 1 : 77;
    }
  } else {
    const auto available = webgpu_availability();
    if (!available.available) {
      std::cerr << "webgpu: " << available.reason << '\n';
      return require ? 1 : 77;
    }
    device = available.reason;
  }
  try {
    const auto weights = random_weights();
    const smollm::Model model(weights, config, context);
    CompileOptions options{cuda ? Device::cuda() : Device::webgpu()};
    smollm::Recompute full(model, context, options);
    source_capture::on_compile = count_kernel;
    smollm::Cached cached(model, context, options);
    const Compiled on_device = std::exchange(compiled, {});
    smollm::Cached host(model, context, CompileOptions{Device::cpu()});
    const Compiled on_host = std::exchange(compiled, {});
    const auto placed = random_weights();
    smollm::place_layers(placed, smollm::parse_gpu_layers("1:3", config.layers), *options.device);
    const smollm::Model placed_model(placed, config, context);
    smollm::Cached split(placed_model, context, CompileOptions{Device::cpu()});
    source_capture::on_compile = nullptr;
    check(0 < compiled.cpu && compiled.cpu < on_host.cpu,
          "the split compiles some layers for the CPU and not all: " + std::to_string(compiled.cpu) + " of " +
              std::to_string(on_host.cpu) + " kernels");
    // A CPU program writes each cache's row in place, and a CUDA program
    // keeps the copy unless asked. A WebGPU program's stages do not reach the
    // compile hook, so the split counts the four caches of the two layers it
    // leaves on the CPU, and on CUDA the other four as copies.
    const int caches = 2 * config.layers;
    auto in_place = [](const Compiled &c) {
      return std::to_string(c.in_place) + " scatters in place and " + std::to_string(c.copying) + " that copy";
    };
    check(on_host.in_place == caches && on_host.copying == 0,
          "the CPU's step writes every cache's row in place: " + in_place(on_host));
    check(!cuda || (on_device.in_place == 0 && on_device.copying == caches),
          "CUDA's step copies each cache by default: " + in_place(on_device));
    check(compiled.in_place >= caches / 2 && compiled.copying == (cuda ? caches / 2 : 0),
          "the split step writes the CPU's caches in place: " + in_place(compiled));

    auto same_next = [&](const std::vector<int> &ids, const std::string &what) {
      const auto logits = cached.next(ids);
      same_logits(logits, full.next(ids), what);
      same_logits(split.next(ids), host.next(ids), "split across devices, " + what);
      return logits;
    };
    std::vector<int> ids{3, 17, 5, 29, 11};
    for (int step = 0; step < 8; ++step)
      ids.push_back(argmax(same_next(ids, "generated token " + std::to_string(step))));
    const auto reference = host.download();
    for (const auto &caches : {cached.download(), split.download()}) {
      check(caches.size() == size_t(2 * config.layers), "a key and a value cache per layer");
      for (size_t i = 0; i < caches.size(); ++i) {
        for (int position = 0; position < context; ++position)
          check(row_is_zero(*caches[i], position) == (position >= int(ids.size()) - 1),
                "cache row " + std::to_string(position) + (position < int(ids.size()) - 1 ? " written" : " unwritten"));
        const auto values = std::as_const(*caches[i]).values(), expected = std::as_const(*reference[i]).values();
        for (size_t at = 0; at < expected.size(); ++at)
          check(std::fabs(values[at] - expected[at]) <= 1e-3f + 1e-3f * std::fabs(expected[at]),
                "cache " + std::to_string(i) + " holds the CPU's keys or values");
      }
    }

    ids.erase(ids.begin() + 2, ids.begin() + 6);
    same_next(ids, "after the transcript lost a turn");
    same_next(ids, "the same transcript again");
    while (ids.size() < size_t(context))
      ids.push_back(argmax(same_next(ids, "position " + std::to_string(ids.size() - 1))));
    same_next(ids, "a full context");
    std::cout << "smollm cache tests passed: " << checks << " checks on " << device << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
