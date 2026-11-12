// smollm_chat's key and value cache against its whole-context pass, on a
// small random model with SmolLM2's layout (examples/webgpu/smollm.hpp).
#include "smollm.hpp"
#include "support/check.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace {
constexpr int vocab = 40, context = 24;
const smollm::Config config{64, 2, 4, 2, 16, 1e-5f, 10000.0f};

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

// The cached logits match the whole-context pass's, and so does the greedy
// token wherever the pass's top two logits are not nearly tied.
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

// Row `position` of a cache [kv_heads, context, head_dim] for every head.
bool row_is_zero(const Tensor &cache, int position) {
  const auto values = cache.values();
  for (int h = 0; h < config.kv_heads; ++h)
    for (int i = 0; i < config.head_dim; ++i)
      if (values[(static_cast<size_t>(h) * context + position) * config.head_dim + i] != 0.0f) return false;
  return true;
}
} // namespace

int main(int argc, char **argv) {
  const bool require = argc > 1 && std::strcmp(argv[1], "--require") == 0;
  const auto available = webgpu_availability();
  if (!available.available) {
    std::cerr << "webgpu: " << available.reason << '\n';
    return require ? 1 : 77;
  }
  try {
    const auto weights = random_weights();
    const smollm::Model model(weights, config, context);
    CompileOptions options{Device::webgpu()};
    smollm::Recompute full(model, context, options);
    smollm::Cached cached(model, context, options);

    // A prompt, then greedy tokens: the cache runs the prompt one token at a
    // time and then one token per call.
    std::vector<int> ids{3, 17, 5, 29, 11};
    for (int step = 0; step < 8; ++step) {
      const auto logits = cached.next(ids);
      same_logits(logits, full.next(ids), "generated token " + std::to_string(step));
      ids.push_back(argmax(logits));
    }
    // The cache holds exactly the positions it ran.
    const auto caches = cached.download();
    check(caches.size() == size_t(2 * config.layers), "a key and a value cache per layer");
    for (const auto &cache : caches)
      for (int position = 0; position < context; ++position)
        check(row_is_zero(*cache, position) == (position >= int(ids.size()) - 1),
              "cache row " + std::to_string(position) + (position < int(ids.size()) - 1 ? " written" : " unwritten"));

    // Dropping a turn keeps only the shared prefix; the rest runs again.
    ids.erase(ids.begin() + 2, ids.begin() + 6);
    same_logits(cached.next(ids), full.next(ids), "after the transcript lost a turn");
    // The same ids again run only the last one; the context's last position too.
    same_logits(cached.next(ids), full.next(ids), "the same transcript again");
    while (ids.size() < size_t(context)) {
      const auto logits = cached.next(ids);
      same_logits(logits, full.next(ids), "position " + std::to_string(ids.size() - 1));
      ids.push_back(argmax(logits));
    }
    same_logits(cached.next(ids), full.next(ids), "a full context");
    std::cout << "smollm cache tests passed: " << checks << " checks on " << available.reason << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
