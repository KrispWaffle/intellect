#ifndef INTELLECT_EXAMPLES_SMOLLM_HPP
#define INTELLECT_EXAMPLES_SMOLLM_HPP
#include "gpt2.hpp"

namespace smollm
{
  using gpt2::T;
  using gpt2::weight;

  struct Config
  {
    int width, layers, heads, kv_heads, head_dim;
    float eps, theta;
  };

  inline Config read_config(const std::filesystem::path &dir)
  {
    const auto file = json::parse(gpt2::read_file(dir / "config.json"));
    auto number = [&](const char *name)
    {
      for (const auto &m : file.members)
        if (m.name == name)
          return m.value.number;
      throw std::runtime_error(std::string("config.json has no ") + name);
    };
    Config c{int(number("hidden_size")), int(number("num_hidden_layers")), int(number("num_attention_heads")),
             int(number("num_key_value_heads")), 0, float(number("rms_norm_eps")), float(number("rope_theta"))};
    c.head_dim = c.width / c.heads;
    return c;
  }

  // GPT-2's byte-level BPE after SmolLM2's first pre-tokenizer, which makes
  // every digit its own piece.
  inline std::vector<int> encode(gpt2::Tokenizer &tokenizer, const std::string &text)
  {
    std::vector<int> ids;
    size_t begin = 0;
    auto flush = [&](size_t end)
    {
      for (int id : tokenizer.encode(text.substr(begin, end - begin)))
        ids.push_back(id);
      begin = end;
    };
    for (size_t i = 0; i < text.size(); ++i)
      if (text[i] >= '0' && text[i] <= '9')
        flush(i), flush(i + 1);
    flush(text.size());
    return ids;
  }

  class Model
  {
  public:
    Model(const nn::StateDict &weights, const Config &config, int context)
        : w(weights), c(config), context(context)
    {
      const int d = c.head_dim, half = d / 2;
      // Rotary positions as in Hugging Face's Llama: pair dimension i with
      // i + d/2 and turn them by position * theta^(-2i/d).
      std::vector<float> cos(size_t(context) * d), sin(size_t(context) * d);
      for (int p = 0; p < context; ++p)
        for (int i = 0; i < half; ++i)
        {
          const float angle = float(p) * float(1.0 / std::pow(double(c.theta), 2.0 * i / d));
          cos[size_t(p) * d + i] = cos[size_t(p) * d + i + half] = std::cos(angle);
          sin[size_t(p) * d + i] = sin[size_t(p) * d + i + half] = std::sin(angle);
        }
      rope_cos = tensor({context, d}, cos), rope_sin = tensor({context, d}, sin);
      std::vector<float> mask(size_t(context) * context, 0.0f);
      for (int i = 0; i < context; ++i)
        for (int j = i + 1; j < context; ++j)
          mask[size_t(i) * context + j] = -std::numeric_limits<float>::infinity();
      causal = tensor({context, context}, std::move(mask));
      scale = tensor(1.0f / std::sqrt(float(d)));
    }

    T logits(const T &tokens, const T &last) const
    {
      const int d = c.head_dim, group = c.heads / c.kv_heads;
      const auto rows = std::as_const(*causal).values();
      std::vector<float> grouped(size_t(group) * rows.size());
      for (int g = 0; g < group; ++g)
        std::copy(rows.begin(), rows.end(), grouped.begin() + size_t(g) * rows.size());
      const auto grouped_causal = tensor({group * context, context}, std::move(grouped));
      auto h = dequantized("model.embed_tokens.weight", tokens);
      for (int layer = 0; layer < c.layers; ++layer)
      {
        const std::string p = prefix(layer);
        auto x = norm(h, p + "input_layernorm.weight");
        auto q = reshape(rotate(linear(x, p + "self_attn.q_proj.weight"), c.heads, rope_cos, rope_sin),
                         {c.kv_heads, group * context, d});
        auto k = rotate(linear(x, p + "self_attn.k_proj.weight"), c.kv_heads, rope_cos, rope_sin);
        auto v = heads(linear(x, p + "self_attn.v_proj.weight"), c.kv_heads);
        auto attention = nn::softmax(matmul(q, transpose(k)) * scale + grouped_causal);
        auto o = reshape(permute(reshape(matmul(attention, v), {c.heads, context, d}), {1, 0, 2}),
                         {context, c.heads * d});
        h = mlp(h + linear(o, p + "self_attn.o_proj.weight"), p, &Model::linear);
      }
      return output(gather(norm(h, "model.norm.weight"), last));
    }

    TensorList caches() const
    {
      TensorList result;
      for (int i = 0; i < 2 * c.layers; ++i)
      {
        result.push_back(zeros({c.kv_heads, context, c.head_dim}));
        if (const auto device = weight(w, prefix(i % c.layers) + "self_attn.k_proj.weight")->device)
          place(result.back(), *device);
      }
      return result;
    }

    TensorList step(const T &token, const T &position, const TensorList &caches) const
    {
      const int d = c.head_dim, group = c.heads / c.kv_heads;
      auto cos = gather(rope_cos, position), sin = gather(rope_sin, position);
      auto h = dequantized("model.embed_tokens.weight", token);
      TensorList result{nullptr}, written_values;
      for (int layer = 0; layer < c.layers; ++layer)
      {
        const std::string p = prefix(layer);
        auto x = norm(h, p + "input_layernorm.weight");
        auto q = reshape(rotate(row(x, p + "self_attn.q_proj.weight"), c.heads, cos, sin), {c.kv_heads, group, d});
        auto k = scatter(caches[layer], position,
                         rotate(row(x, p + "self_attn.k_proj.weight"), c.kv_heads, cos, sin), 1);
        auto v = scatter(caches[c.layers + layer], position,
                         heads(row(x, p + "self_attn.v_proj.weight"), c.kv_heads), 1);
        auto scores = matmul(q, transpose(k)) * scale + gather(causal, position);
        auto o = reshape(matmul(nn::softmax(scores), v), {1, c.heads * d});
        h = mlp(h + row(o, p + "self_attn.o_proj.weight"), p, &Model::row);
        result.push_back(k);
        written_values.push_back(v);
      }
      result[0] = row(norm(h, "model.norm.weight"), "model.embed_tokens.weight");
      result.insert(result.end(), written_values.begin(), written_values.end());
      return result;
    }

    const Config &config() const { return c; }
    int vocab() const { return weight(w, "model.embed_tokens.weight")->shape[0]; }

  private:
    const nn::StateDict &w;
    Config c;
    int context;
    T rope_cos, rope_sin, causal, scale;

    static std::string prefix(int layer) { return "model.layers." + std::to_string(layer) + "."; }
    T norm(const T &x, const std::string &name) const { return nn::rms_norm(x, {c.width}, weight(w, name), c.eps); }
    T dequantized(const std::string &name, const T &ids = nullptr) const
    {
      auto pick = [&](const T &t) { return ids ? gather(t, ids) : t; };
      const auto codes = weight(w, name);
      const auto stem = name.substr(0, name.size() - std::string("weight").size());
      if (!w.contains(stem + "scales"))
        return pick(codes);
      const auto scales = weight(w, stem + "scales");
      const auto biases = w.contains(stem + "biases") ? pick(weight(w, stem + "biases")) : nullptr;
      return nn::dequantize(pick(codes), pick(scales), biases, codes->shape.back() / scales->shape.back());
    }
    // Hugging Face stores a linear layer's weight as [out, in].
    T linear(const T &x, const std::string &name) const { return matmul(x, transpose(dequantized(name))); }
    T row(const T &x, const std::string &name) const
    {
      auto weights = dequantized(name);
      return reshape(sum(weights * x, {1}), {1, weights->shape[0]});
    }
    T heads(const T &x, int count) const
    {
      return permute(reshape(x, {x->shape[0], count, c.head_dim}), {1, 0, 2});
    }
    T rotate(const T &x, int count, const T &cos, const T &sin) const
    {
      const int d = c.head_dim, half = d / 2;
      auto h = heads(x, count);
      auto turned = concat({tensor(-1.0f) * slice(h, 2, half, d), slice(h, 2, 0, half)}, 2);
      return h * cos + turned * sin;
    }
    using Linear = T (Model::*)(const T &, const std::string &) const;
    T mlp(const T &h, const std::string &p, Linear linear) const
    {
      auto x = norm(h, p + "post_attention_layernorm.weight");
      auto m = nn::silu((this->*linear)(x, p + "mlp.gate_proj.weight")) * (this->*linear)(x, p + "mlp.up_proj.weight");
      return h + (this->*linear)(m, p + "mlp.down_proj.weight");
    }
    // SmolLM2 ties the output projection to the token embedding.
    T output(const T &x) const { return matmul(x, transpose(dequantized("model.embed_tokens.weight"))); }
  };

  struct LayerRange
  {
    int begin, end;
  };

  // "N" is the last N layers, as llama.cpp's --n-gpu-layers, and "BEGIN:END"
  // is layers BEGIN up to END - 1.
  inline LayerRange parse_gpu_layers(const std::string &text, int layers)
  {
    const size_t colon = text.find(':');
    const int first = std::stoi(text);
    const LayerRange range = colon == std::string::npos ? LayerRange{layers - first, layers}
                                                        : LayerRange{first, std::stoi(text.substr(colon + 1))};
    if (range.begin < 0 || range.begin >= range.end || range.end > layers)
      throw std::invalid_argument("smollm: GPU layers N or BEGIN:END must name layers of the model's " +
                                  std::to_string(layers));
    return range;
  }

  inline void place_layers(const nn::StateDict &weights, LayerRange range, Device device)
  {
    const std::string prefix = "model.layers.";
    for (const auto &[name, tensor] : weights)
      if (name.starts_with(prefix))
        if (const int layer = std::stoi(name.substr(prefix.size())); layer >= range.begin && layer < range.end)
          place(tensor, device);
  }

  class Recompute
  {
  public:
    Recompute(const Model &model, int context, const CompileOptions &options)
        : tokens(zeros({context})), last(zeros({1})),
          kernel(Kernel::compile(model.logits(tokens, last), options))
    {
    }

    std::vector<float> next(const std::vector<int> &ids)
    {
      if (ids.empty() || ids.size() > size_t(tokens->shape[0]))
        throw std::invalid_argument("smollm: the transcript is empty or outgrows the context");
      auto values = tokens->values();
      std::fill(values.begin(), values.end(), 0.0f);
      std::copy(ids.begin(), ids.end(), values.begin());
      last->values()[0] = float(ids.size() - 1);
      return kernel.run();
    }

  private:
    T tokens, last;
    Kernel kernel;
  };

  class Cached
  {
  public:
    Cached(const Model &model, int context, const CompileOptions &options)
        : context(context), step(make_step(model, options)), logits(zeros({1, model.vocab()}))
    {
      step.compile({{1}, {1}});
    }

    std::vector<float> next(const std::vector<int> &ids)
    {
      if (ids.empty() || ids.size() > size_t(context))
        throw std::invalid_argument("smollm: the transcript is empty or outgrows the context");
      size_t kept = 0;
      while (kept < cached.size() && kept < ids.size() && cached[kept] == ids[kept])
        ++kept;
      kept = std::min(kept, ids.size() - 1);
      cached.resize(kept);
      for (size_t at = kept; at < ids.size(); ++at)
      {
        step.call_into({tensor({1}, {float(ids[at])}), tensor({1}, {float(at)})}, {logits});
        cached.push_back(ids[at]);
      }
      auto values = logits->values();
      return {values.begin(), values.end()};
    }

    TensorList download()
    {
      step.download_state();
      return caches;
    }

  private:
    int context;
    TensorList caches;
    CompiledFunction step;
    T logits;
    std::vector<int> cached;

    CompiledFunction make_step(const Model &model, const CompileOptions &options)
    {
      caches = model.caches();
      FunctionOptions function = options;
      function.write_back = caches;
      function.resident = true;
      return jit([&model, caches = caches](const TensorList &in) { return model.step(in[0], in[1], caches); },
                 function);
    }
  };
}

#endif
