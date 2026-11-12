// SmolLM2's forward pass, shared by smollm_chat.cpp and its test.
//
// SmolLM2 is a Llama model (RMSNorm, rotary positions, grouped-query
// attention, SwiGLU). Two runners turn a transcript of token ids into the
// logits after its last token:
//
//   Recompute  compiles one pass over a fixed context and runs every position
//              again for each token.
//   Cached     keeps each layer's keys and values in a resident jit() function,
//              on the device, and runs only the tokens the cache lacks.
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

  // The model's expressions over a context of `context` positions.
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
      causal = tensor({context, context}, mask);
      scale = tensor(1.0f / std::sqrt(float(d)));
    }

    // Logits [1, vocab] after token `last` of `tokens` [context].
    T logits(const T &tokens, const T &last) const
    {
      const int d = c.head_dim, group = c.heads / c.kv_heads;
      auto h = gather(weight(w, "model.embed_tokens.weight"), tokens);
      for (int layer = 0; layer < c.layers; ++layer)
      {
        const std::string p = prefix(layer);
        auto x = norm(h, p + "input_layernorm.weight");
        // Each key and value head serves `group` query heads: lay those query
        // heads end to end so one batched matmul per key head covers them.
        auto q = reshape(rotate(linear(x, p + "self_attn.q_proj.weight"), c.heads, rope_cos, rope_sin),
                         {c.kv_heads, group * context, d});
        auto k = rotate(linear(x, p + "self_attn.k_proj.weight"), c.kv_heads, rope_cos, rope_sin);
        auto v = heads(linear(x, p + "self_attn.v_proj.weight"), c.kv_heads);
        auto scores = reshape(matmul(q, transpose(k)) * scale, {c.kv_heads, group, context, context}) + causal;
        auto attention = reshape(nn::softmax(scores), {c.kv_heads, group * context, context});
        auto o = reshape(permute(reshape(matmul(attention, v), {c.heads, context, d}), {1, 0, 2}),
                         {context, c.heads * d});
        h = mlp(h + linear(o, p + "self_attn.o_proj.weight"), p, &Model::linear);
      }
      return output(gather(norm(h, "model.norm.weight"), last));
    }

    // One token [1] at `position` [1]. keys and values hold each layer's
    // cache, [kv_heads, context, head_dim]. Returns the logits [1, vocab],
    // then each layer's keys and values with this position's written in.
    TensorList step(const T &token, const T &position, const TensorList &keys, const TensorList &values) const
    {
      const int d = c.head_dim, group = c.heads / c.kv_heads;
      auto cos = gather(rope_cos, position), sin = gather(rope_sin, position);
      auto h = gather(weight(w, "model.embed_tokens.weight"), token);
      TensorList result{nullptr}, written_values;
      for (int layer = 0; layer < c.layers; ++layer)
      {
        const std::string p = prefix(layer);
        auto x = norm(h, p + "input_layernorm.weight");
        auto q = reshape(rotate(row(x, p + "self_attn.q_proj.weight"), c.heads, cos, sin), {c.kv_heads, group, d});
        auto k = scatter(keys[layer], position,
                         rotate(row(x, p + "self_attn.k_proj.weight"), c.kv_heads, cos, sin), 1);
        auto v = scatter(values[layer], position, heads(row(x, p + "self_attn.v_proj.weight"), c.kv_heads), 1);
        // Positions after this one are masked, so the cache past it is never read.
        auto scores = matmul(q, transpose(k)) * scale + gather(causal, position);
        auto o = reshape(matmul(nn::softmax(scores), v), {1, c.heads * d});
        h = mlp(h + row(o, p + "self_attn.o_proj.weight"), p, &Model::row);
        result.push_back(k);
        written_values.push_back(v);
      }
      result[0] = row(norm(h, "model.norm.weight"), "model.embed_tokens.weight");
      result.insert(result.end(), written_values.begin(), written_values.end());
      // Keys of every layer, then values, as Cached lists its write_back tensors.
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
    // Hugging Face stores a linear layer's weight as [out, in].
    T linear(const T &x, const std::string &name) const { return matmul(x, transpose(weight(w, name))); }
    // linear for x [1, in], as a sum over each weight row's products, which
    // reads the weight in place. matmul with its transpose stored a transposed
    // copy of every weight on every token, and a 2048x8192 product took
    // 0.83 ms against 0.25 ms this way (WGSL, RTX 5070).
    T row(const T &x, const std::string &name) const
    {
      auto weights = weight(w, name);
      return reshape(sum(weights * x, {1}), {1, weights->shape[0]});
    }
    // [n, count * d] -> [count, n, d].
    T heads(const T &x, int count) const
    {
      return permute(reshape(x, {x->shape[0], count, c.head_dim}), {1, 0, 2});
    }
    // heads(x), each position turned by its row of cos and sin.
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
    T output(const T &x) const { return matmul(x, transpose(weight(w, "model.embed_tokens.weight"))); }
  };

  // Runs the whole context for each call.
  class Recompute
  {
  public:
    Recompute(const Model &model, int context, const CompileOptions &options)
        : tokens(zeros({context})), last(zeros({1})),
          kernel(Kernel::compile(model.logits(tokens, last), options))
    {
    }

    // The logits after the last of ids, which fit the context.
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

  // Runs one token per call and keeps every layer's keys and values on the
  // device between calls. The model must outlive it.
  class Cached
  {
  public:
    Cached(const Model &model, int context, const CompileOptions &options)
        : context(context), step(make_step(model, context, options)), logits(zeros({1, model.vocab()}))
    {
      step.compile({{1}, {1}});
    }

    // The logits after the last of ids, which fit the context. Runs the ids
    // after the longest prefix the cache already holds, one at a time.
    std::vector<float> next(const std::vector<int> &ids)
    {
      if (ids.empty() || ids.size() > size_t(context))
        throw std::invalid_argument("smollm: the transcript is empty or outgrows the context");
      size_t kept = 0;
      while (kept < cached.size() && kept < ids.size() && cached[kept] == ids[kept])
        ++kept;
      // The last id runs even when the cache holds it, to give its logits.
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

    // Each layer's keys, then each layer's values, as the last call left them.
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
    std::vector<int> cached; // the ids at positions 0, 1, ... of the cache

    CompiledFunction make_step(const Model &model, int context, const CompileOptions &options)
    {
      const Config &c = model.config();
      TensorList keys, values;
      for (int layer = 0; layer < c.layers; ++layer)
      {
        keys.push_back(zeros({c.kv_heads, context, c.head_dim}));
        values.push_back(zeros({c.kv_heads, context, c.head_dim}));
      }
      caches = keys;
      caches.insert(caches.end(), values.begin(), values.end());
      FunctionOptions function = options;
      function.write_back = caches;
      function.resident = true;
      return jit([&model, keys, values](const TensorList &in) { return model.step(in[0], in[1], keys, values); },
                 function);
    }
  };
} // namespace smollm

#endif
