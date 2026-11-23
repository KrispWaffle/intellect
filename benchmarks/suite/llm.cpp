#include "bench.hpp"
#include "../../examples/webgpu/smollm.hpp"
#include <numbers>

namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Vector = std::vector<double>;

TensorPtr bf16(const TensorPtr &t) {
  const auto values = t->values();
  std::vector<std::uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const auto u = std::bit_cast<std::uint32_t>(values[i]);
    bits[i] = std::uint16_t((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
  }
  return tensor(t->shape, StorageType::BF16, std::move(bits));
}

std::vector<float> floats(const TensorPtr &t) {
  const auto wide = t->storage_type() == StorageType::F32 ? t : widen(t);
  const auto values = wide->values();
  return {values.begin(), values.end()};
}

Vector project_in_out(const Vector &x, const std::vector<float> &w, size_t out) {
  Vector y(out, 0.0);
  for (size_t o = 0; o < out; ++o)
    for (size_t i = 0; i < x.size(); ++i) y[o] += x[i] * w[i * out + o];
  return y;
}

Vector project_out_in(const Vector &x, const std::vector<float> &w, size_t out) {
  Vector y(out, 0.0);
  for (size_t o = 0; o < out; ++o)
    for (size_t i = 0; i < x.size(); ++i) y[o] += x[i] * w[o * x.size() + i];
  return y;
}

Vector add(Vector a, const Vector &b) {
  for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
  return a;
}

Vector add(Vector a, const std::vector<float> &b) {
  for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
  return a;
}

Vector softmax(Vector x) {
  const double top = *std::max_element(x.begin(), x.end());
  double total = 0;
  for (double &v : x) total += v = std::exp(v - top);
  for (double &v : x) v /= total;
  return x;
}

Vector attend(const Vector &q, const std::vector<Vector> &k, const std::vector<Vector> &v, int heads, int kv_heads,
              int d) {
  Vector out(size_t(heads) * d, 0.0);
  for (int h = 0; h < heads; ++h) {
    const int kv = h / (heads / kv_heads);
    Vector scores(k.size());
    for (size_t t = 0; t < k.size(); ++t) {
      for (int c = 0; c < d; ++c) scores[t] += q[size_t(h) * d + c] * k[t][size_t(kv) * d + c];
      scores[t] /= std::sqrt(double(d));
    }
    scores = softmax(scores);
    for (size_t t = 0; t < k.size(); ++t)
      for (int c = 0; c < d; ++c) out[size_t(h) * d + c] += scores[t] * v[t][size_t(kv) * d + c];
  }
  return out;
}

struct Gpt2Shape {
  int vocab, positions, width, layers;
};

nn::StateDict gpt2_weights(const Gpt2Shape &s) {
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = nn::normal(std::move(shape), mean, std);
  };
  normal("wte.weight", {s.vocab, s.width});
  normal("wpe.weight", {s.positions, s.width});
  auto norm = [&](const std::string &name) {
    normal(name + ".weight", {s.width}, 1, 0.1f);
    normal(name + ".bias", {s.width});
  };
  for (int layer = 0; layer < s.layers; ++layer) {
    const std::string p = "h." + std::to_string(layer) + ".";
    norm(p + "ln_1");
    normal(p + "attn.c_attn.weight", {s.width, 3 * s.width});
    normal(p + "attn.c_attn.bias", {3 * s.width});
    normal(p + "attn.c_proj.weight", {s.width, s.width});
    normal(p + "attn.c_proj.bias", {s.width});
    norm(p + "ln_2");
    normal(p + "mlp.c_fc.weight", {s.width, 4 * s.width});
    normal(p + "mlp.c_fc.bias", {4 * s.width});
    normal(p + "mlp.c_proj.weight", {4 * s.width, s.width});
    normal(p + "mlp.c_proj.bias", {s.width});
  }
  norm("ln_f");
  return w;
}

Vector layer_norm(const Vector &x, const nn::StateDict &w, const std::string &name) {
  const auto scale = floats(w.at(name + ".weight")), shift = floats(w.at(name + ".bias"));
  double mean = 0, variance = 0;
  for (double v : x) mean += v / double(x.size());
  for (double v : x) variance += (v - mean) * (v - mean) / double(x.size());
  Vector y(x.size());
  for (size_t c = 0; c < x.size(); ++c) y[c] = (x[c] - mean) / std::sqrt(variance + 1e-5) * scale[c] + shift[c];
  return y;
}

Vector host_gpt2(const nn::StateDict &w, const std::vector<int> &tokens, int last) {
  const auto wte = floats(w.at("wte.weight")), wpe = floats(w.at("wpe.weight"));
  const size_t width = w.at("wte.weight")->shape[1], vocab = w.at("wte.weight")->shape[0];
  const int heads = int(width) / 64;
  std::vector<Vector> h;
  for (int t = 0; t <= last; ++t) {
    Vector x(width);
    for (size_t c = 0; c < width; ++c) x[c] = double(wte[tokens[t] * width + c]) + wpe[t * width + c];
    h.push_back(x);
  }
  for (int layer = 0; w.contains("h." + std::to_string(layer) + ".ln_1.weight"); ++layer) {
    const std::string p = "h." + std::to_string(layer) + ".";
    auto linear = [&](const Vector &x, const std::string &name) {
      const auto bias = floats(w.at(name + ".bias"));
      return add(project_in_out(x, floats(w.at(name + ".weight")), bias.size()), bias);
    };
    std::vector<Vector> q, k, v;
    for (const auto &x : h) {
      const auto qkv = linear(layer_norm(x, w, p + "ln_1"), p + "attn.c_attn");
      q.emplace_back(qkv.begin(), qkv.begin() + width);
      k.emplace_back(qkv.begin() + width, qkv.begin() + 2 * width);
      v.emplace_back(qkv.begin() + 2 * width, qkv.end());
    }
    for (int t = 0; t <= last; ++t) {
      const std::vector<Vector> keys(k.begin(), k.begin() + t + 1), values(v.begin(), v.begin() + t + 1);
      h[t] = add(h[t], linear(attend(q[t], keys, values, heads, heads, 64), p + "attn.c_proj"));
      auto m = linear(layer_norm(h[t], w, p + "ln_2"), p + "mlp.c_fc");
      for (double &x : m) x = 0.5 * x * (1 + std::tanh(std::sqrt(2 / std::numbers::pi) * (x + 0.044715 * x * x * x)));
      h[t] = add(h[t], linear(m, p + "mlp.c_proj"));
    }
  }
  return softmax(project_out_in(layer_norm(h[last], w, "ln_f"), wte, vocab));
}

std::vector<float> narrow(const Vector &x) { return {x.begin(), x.end()}; }

double gpt2_decode(bench::Run &run) {
  {
    const auto w = gpt2_weights({50, 8, 128, 2});
    const std::vector<int> ids{3, 41, 7, 19};
    auto tokens = tensor({4}, {3, 41, 7, 19}), last = tensor({1}, {2});
    const auto kernel = Kernel::compile(nn::softmax(gpt2::logits(w, tokens, last, 4)), run.device());
    run.check("gpt2-2-layers", [&](std::span<float> out) { kernel.run_into(out); }, narrow(host_gpt2(w, ids, 2)),
              1e-4f);
  }
  constexpr int context = 64;
  const auto w = gpt2_weights({50257, 1024, 768, 12});
  auto tokens = zeros({context}), last = zeros({1});
  const auto kernel = Kernel::compile(nn::softmax(gpt2::logits(w, tokens, last, context)), run.device());
  std::vector<float> out(50257);
  int length = 0;
  return 1 / run.seconds(out, [&](std::span<float> o) {
    tokens->values()[length % context] = float(length * 7919 % 50257);
    last->values()[0] = float(length++ % context);
    kernel.run_into(o);
  });
}

nn::StateDict smollm_weights(const smollm::Config &c, int intermediate, int vocab) {
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = bf16(nn::normal(std::move(shape), mean, std));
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
  return w;
}

// Every matrix of w quantized as MLX's affine mode does, to 4-bit codes in
// groups of group along each row, each group's codes spanning its minimum to
// its maximum in 15 steps: the packed weights, under MLX's names, and their
// dequantized float32 values for a host reference.
std::pair<nn::StateDict, nn::StateDict> quantize(const nn::StateDict &w, int group) {
  nn::StateDict codes, dequantized;
  for (const auto &[name, t] : w) {
    if (t->shape.size() != 2) {
      codes[name] = dequantized[name] = t;
      continue;
    }
    const auto values = floats(t);
    std::vector<std::uint8_t> bytes(values.size() / 2);
    std::vector<float> scales, biases, wide(values.size());
    for (size_t first = 0; first < values.size(); first += size_t(group)) {
      const auto [low, high] = std::minmax_element(values.begin() + first, values.begin() + first + group);
      const float scale = std::max((*high - *low) / 15, 1e-7f), bias = *low;
      scales.push_back(scale);
      biases.push_back(bias);
      for (size_t i = first; i < first + size_t(group); ++i) {
        const int q = std::clamp(int(std::lround((values[i] - bias) / scale)), 0, 15);
        bytes[i / 2] = std::uint8_t(bytes[i / 2] | q << (i % 2 * 4));
        wide[i] = float(q) * scale + bias;
      }
    }
    const auto stem = name.substr(0, name.size() - std::string("weight").size());
    const std::vector<int> grouped{t->shape[0], t->shape[1] / group};
    codes[name] = packed(t->shape, StorageType::U4, std::move(bytes));
    codes[stem + "scales"] = tensor(grouped, scales);
    codes[stem + "biases"] = tensor(grouped, biases);
    dequantized[name] = tensor(t->shape, wide);
  }
  return {codes, dequantized};
}

std::vector<Vector> host_smollm(const nn::StateDict &w, const smollm::Config &c, const std::vector<int> &tokens) {
  const auto embed = floats(w.at("model.embed_tokens.weight"));
  const size_t width = c.width, vocab = embed.size() / width;
  const int d = c.head_dim, half = d / 2;
  auto norm = [&](const Vector &x, const std::string &name) {
    const auto scale = floats(w.at(name));
    double square = 0;
    for (double v : x) square += v * v / double(x.size());
    Vector y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] / std::sqrt(square + c.eps) * scale[i];
    return y;
  };
  auto linear = [&](const Vector &x, const std::string &name) {
    const auto &weight = w.at(name);
    return project_out_in(x, floats(weight), weight->shape[0]);
  };
  auto rotate = [&](Vector x, int position) {
    for (size_t head = 0; head < x.size() / d; ++head)
      for (int i = 0; i < half; ++i) {
        const double angle = position * (1.0 / std::pow(double(c.theta), 2.0 * i / d));
        double &a = x[head * d + i], &b = x[head * d + i + half];
        const double first = a * std::cos(angle) - b * std::sin(angle);
        b = b * std::cos(angle) + a * std::sin(angle);
        a = first;
      }
    return x;
  };
  std::vector<std::vector<Vector>> keys(c.layers), values(c.layers);
  std::vector<Vector> logits;
  for (int position = 0; position < int(tokens.size()); ++position) {
    Vector h(embed.begin() + tokens[position] * width, embed.begin() + (tokens[position] + 1) * width);
    for (int layer = 0; layer < c.layers; ++layer) {
      const std::string p = "model.layers." + std::to_string(layer) + ".";
      const auto x = norm(h, p + "input_layernorm.weight");
      keys[layer].push_back(rotate(linear(x, p + "self_attn.k_proj.weight"), position));
      values[layer].push_back(linear(x, p + "self_attn.v_proj.weight"));
      const auto q = rotate(linear(x, p + "self_attn.q_proj.weight"), position);
      h = add(h, linear(attend(q, keys[layer], values[layer], c.heads, c.kv_heads, d), p + "self_attn.o_proj.weight"));
      const auto m = norm(h, p + "post_attention_layernorm.weight");
      auto gate = linear(m, p + "mlp.gate_proj.weight");
      const auto up = linear(m, p + "mlp.up_proj.weight");
      for (size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
      h = add(h, linear(gate, p + "mlp.down_proj.weight"));
    }
    logits.push_back(project_out_in(norm(h, "model.norm.weight"), embed, vocab));
  }
  return logits;
}

double smollm_decode(bench::Run &run) {
  {
    const smollm::Config config{64, 2, 4, 2, 16, 1e-5f, 100000.0f};
    const auto w = smollm_weights(config, 96, 40);
    const smollm::Model model(w, config, 8);
    const std::vector<int> ids{5, 31, 2};
    const auto want = host_smollm(w, config, ids);
    bench::PoisonedOutputs poison;
    smollm::Cached cached(model, 8, run.device());
    for (size_t n = 1; n <= ids.size(); ++n) {
      const auto got = cached.next({ids.begin(), ids.begin() + n});
      run.compare("smollm-2-layers token " + std::to_string(n), got, narrow(want[n - 1]), 1e-4f);
    }
    const auto [codes, dequantized] = quantize(w, 32);
    const smollm::Model quantized(codes, config, 8);
    const auto want_u4 = host_smollm(dequantized, config, ids);
    smollm::Cached cached_u4(quantized, 8, run.device());
    for (size_t n = 1; n <= ids.size(); ++n) {
      const auto got = cached_u4.next({ids.begin(), ids.begin() + n});
      run.compare("smollm-2-layers u4 token " + std::to_string(n), got, narrow(want_u4[n - 1]), 1e-4f);
    }
  }
  constexpr int context = 512, vocab = 49152;
  const smollm::Config smollm2_360m{960, 32, 15, 5, 64, 1e-5f, 100000.0f};
  const auto w = smollm_weights(smollm2_360m, 2560, vocab);
  const smollm::Model model(w, smollm2_360m, context);
  smollm::Cached cached(model, context, run.device());
  std::vector<int> ids;
  std::vector<float> out(vocab), logits, previous(vocab, 0.0f);
  return 1 / run.seconds(
                 out,
                 [&] {
                   ids.push_back(int(ids.size() * 7919 % vocab));
                   logits = cached.next(ids);
                 },
                 [&](std::span<float> o) {
                   if (logits == previous || !std::all_of(logits.begin(), logits.end(),
                                                          [](float v) { return std::isfinite(v); }))
                     throw std::runtime_error("token " + std::to_string(ids.size()) +
                                              "'s logits are not finite or repeat the previous ones");
                   std::copy(logits.begin(), logits.end(), o.begin());
                   previous = logits;
                 },
                 {});
}

constexpr bench::Workload workloads[]{
    {"gpt2-124m-decode", "tok/s", bench::Better::higher, gpt2_decode},
    {"smollm2-360m-decode", "tok/s", bench::Better::higher, smollm_decode},
};
}

int main(int argc, char **argv) { return bench::main("llm", workloads, argc, argv); }
