// The GPU time of each kind of stage of a cached decode of SmolLM2-360M's
// shape at context 512 on CUDA, the graph of the suite's smollm2-360m-decode
// workload with random bf16 weights: 100 tokens after 5 warm-ups, every
// launch timed with events.
//   intellect smollm_stages.cpp [--in-place 0|1]
#include "../../examples/webgpu/smollm.hpp"
#include "runtime/program.hpp"
#include <bit>
#include <cstdio>
#include <map>
#include <string>

namespace {
std::shared_ptr<Tensor> bf16(const std::shared_ptr<Tensor> &t) {
  const auto values = t->values();
  std::vector<std::uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const auto u = std::bit_cast<std::uint32_t>(values[i]);
    bits[i] = std::uint16_t((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
  }
  return tensor(t->shape, StorageType::BF16, std::move(bits));
}

// False in a build whose FunctionOptions has no in_place_states.
template <class Options> bool set_in_place(Options &options, bool in_place) {
  if constexpr (requires { options.in_place_states = in_place; }) {
    options.in_place_states = in_place;
    return true;
  }
  return false;
}
}

int main(int argc, char **argv) {
  constexpr int context = 512, vocab = 49152, intermediate = 2560, warmup = 5, calls = 100;
  const smollm::Config c{960, 32, 15, 5, 64, 1e-5f, 100000.0f};
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float deviation = 0.02f) {
    w[name] = bf16(nn::normal(std::move(shape), mean, deviation));
  };
  normal("model.embed_tokens.weight", {vocab, c.width});
  for (int layer = 0; layer < c.layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    normal(p + "input_layernorm.weight", {c.width}, 1, 0.1f);
    normal(p + "self_attn.q_proj.weight", {c.heads * c.head_dim, c.width});
    normal(p + "self_attn.k_proj.weight", {c.kv_heads * c.head_dim, c.width});
    normal(p + "self_attn.v_proj.weight", {c.kv_heads * c.head_dim, c.width});
    normal(p + "self_attn.o_proj.weight", {c.width, c.heads * c.head_dim});
    normal(p + "post_attention_layernorm.weight", {c.width}, 1, 0.1f);
    normal(p + "mlp.gate_proj.weight", {intermediate, c.width});
    normal(p + "mlp.up_proj.weight", {intermediate, c.width});
    normal(p + "mlp.down_proj.weight", {c.width, intermediate});
  }
  normal("model.norm.weight", {c.width}, 1, 0.1f);
  const smollm::Model model(w, c, context);
  const TensorList caches = model.caches();
  FunctionOptions options = Device::cuda();
  options.write_back = caches;
  options.resident = true;
  options.compile.cuda.stage_timing = true;
  if (argc == 3 && std::string(argv[1]) == "--in-place") {
    if (!set_in_place(options, std::stoi(argv[2]) != 0)) {
      std::fprintf(stderr, "this build has no in_place_states\n");
      return 2;
    }
  } else if (argc != 1) {
    std::fprintf(stderr, "usage: smollm_stages [--in-place 0|1]\n");
    return 2;
  }
  auto step = jit([&](const TensorList &in) { return model.step(in[0], in[1], caches); }, options);
  std::map<std::string, std::pair<int, double>> stage_ms;
  const std::vector<std::vector<int>> shapes{{1}, {1}};
  double total = 0;
  for (int call = 0; call < warmup + calls; ++call) {
    step({tensor({1}, {float(call * 7919 % vocab)}), tensor({1}, {float(call)})});
    if (call < warmup) continue;
    const auto &times = step.cuda_timings(shapes)->stage_ms;
    size_t launch = 0;
    for (const auto &stage : FunctionAccess::plan(step, shapes)->stages) {
      // kernel_stage_<n>_<operation>_<shape>
      const std::string &name = stage.kernel.kernel_name;
      auto &[count, sum] = stage_ms[name.substr(name.find('_', name.find("stage_") + 6) + 1)];
      for (size_t l = 0; l < stage.kernel.launches.size(); ++l, ++count, ++launch) {
        sum += times.at(launch);
        total += times.at(launch);
      }
    }
  }
  for (const auto &[name, timed] : stage_ms)
    std::printf("stage %s launches_per_call=%d ms_per_call=%.4f\n", name.c_str(), timed.first / calls,
                timed.second / calls);
  std::printf("total ms_per_call=%.4f\n", total / calls);
}
