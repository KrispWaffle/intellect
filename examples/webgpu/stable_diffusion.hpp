#ifndef INTELLECT_EXAMPLES_STABLE_DIFFUSION_HPP
#define INTELLECT_EXAMPLES_STABLE_DIFFUSION_HPP
#include "intellect.hpp"
#include <cmath>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stable_diffusion
{
  using T = std::shared_ptr<Tensor>;

  class Weights
  {
  public:
    explicit Weights(const std::filesystem::path &file)
        : state(nn::load(file, nn::HalfFloats::Widen)), source(file.filename().string())
    {
    }
    Weights(nn::StateDict state, std::string source) : state(std::move(state)), source(std::move(source)) {}
    T operator()(const std::string &tensor) const
    {
      auto it = state.find(tensor);
      if (it == state.end())
        throw std::runtime_error(source + " has no " + tensor);
      return it->second;
    }
    bool contains(const std::string &tensor) const { return state.contains(tensor); }

  private:
    nn::StateDict state;
    std::string source;
  };

  // x [..., in] times a PyTorch Linear weight [out, in], plus its bias.
  inline T linear(const Weights &w, const std::string &name, const T &x, bool bias = true)
  {
    const auto weight = w(name + ".weight");
    std::vector<int> shape = x->shape;
    const int in = shape.back(), out = weight->shape[0];
    auto y = matmul(reshape(x, {int(x->numel() / in), in}), transpose(weight));
    if (bias)
      y = y + w(name + ".bias");
    shape.back() = out;
    return reshape(y, shape);
  }

  inline T conv(const Weights &w, const std::string &name, const T &x, int stride = 1)
  {
    const auto weight = w(name + ".weight");
    return nn::conv2d(x, weight, w(name + ".bias"), stride, weight->shape[2] / 2);
  }

  inline T group_norm(const Weights &w, const std::string &name, const T &x, float eps, int groups = 32)
  {
    const int n = x->shape[0], c = x->shape[1];
    auto g = reshape(x, {n, groups, int(x->numel() / n / groups)});
    auto centered = g - mean(g, {2}, true);
    auto normalized = centered / sqrt(mean(centered * centered, {2}, true) + tensor(eps));
    return reshape(normalized, x->shape) * reshape(w(name + ".weight"), {c, 1, 1}) +
           reshape(w(name + ".bias"), {c, 1, 1});
  }

  inline T layer_norm(const Weights &w, const std::string &name, const T &x, float eps = 1e-5f)
  {
    return nn::layer_norm(x, {x->shape.back()}, w(name + ".weight"), w(name + ".bias"), eps);
  }

  inline T upsample(const T &x)
  {
    const int n = x->shape[0], c = x->shape[1], h = x->shape[2], wd = x->shape[3];
    return reshape(expand(reshape(x, {n, c, h, 1, wd, 1}), {n, c, h, 2, wd, 2}), {n, c, 2 * h, 2 * wd});
  }

  inline T attention(const T &q, const T &k, const T &v, int heads, const T &mask = nullptr)
  {
    const int b = q->shape[0], tq = q->shape[1], tk = k->shape[1], c = q->shape[2], d = c / heads;
    auto split = [&](const T &x, int t) { return permute(reshape(x, {b, t, heads, d}), {0, 2, 1, 3}); };
    auto scores = matmul(split(q, tq), permute(split(k, tk), {0, 1, 3, 2})) * tensor(1.0f / std::sqrt(float(d)));
    if (mask)
      scores = scores + mask;
    auto out = matmul(nn::softmax(scores), split(v, tk));
    return reshape(permute(out, {0, 2, 1, 3}), {b, tq, c});
  }

  inline T text_model(const Weights &w, const T &ids)
  {
    const std::string p = "text_model.";
    const int length = ids->shape[0];
    std::vector<float> mask(size_t(length) * length, 0.0f);
    for (int i = 0; i < length; ++i)
      for (int j = i + 1; j < length; ++j)
        mask[size_t(i) * length + j] = -std::numeric_limits<float>::infinity();
    auto causal = tensor({length, length}, mask);
    auto x = gather(w(p + "embeddings.token_embedding.weight"), ids) + w(p + "embeddings.position_embedding.weight");
    x = reshape(x, {1, length, x->shape.back()});
    for (int layer = 0; w.contains(p + "encoder.layers." + std::to_string(layer) + ".layer_norm1.weight"); ++layer)
    {
      const std::string l = p + "encoder.layers." + std::to_string(layer) + ".";
      auto h = layer_norm(w, l + "layer_norm1", x);
      auto a = attention(linear(w, l + "self_attn.q_proj", h), linear(w, l + "self_attn.k_proj", h),
                         linear(w, l + "self_attn.v_proj", h), 12, causal);
      x = x + linear(w, l + "self_attn.out_proj", a);
      h = linear(w, l + "mlp.fc1", layer_norm(w, l + "layer_norm2", x));
      h = h * nn::sigmoid(h * tensor(1.702f));
      x = x + linear(w, l + "mlp.fc2", h);
    }
    return layer_norm(w, p + "final_layer_norm", x);
  }

  inline T resnet(const Weights &w, const std::string &p, const T &x, const T &time, float eps)
  {
    auto h = conv(w, p + "conv1", nn::silu(group_norm(w, p + "norm1", x, eps)));
    if (time)
    {
      auto t = linear(w, p + "time_emb_proj", nn::silu(time));
      h = h + reshape(t, {t->shape[0], t->shape[1], 1, 1});
    }
    h = conv(w, p + "conv2", nn::silu(group_norm(w, p + "norm2", h, eps)));
    return (w.contains(p + "conv_shortcut.weight") ? conv(w, p + "conv_shortcut", x) : x) + h;
  }

  inline T transformer(const Weights &w, const std::string &p, const T &x, const T &context)
  {
    const int b = x->shape[0], c = x->shape[1], h = x->shape[2], wd = x->shape[3], heads = 8;
    auto t = conv(w, p + "proj_in", group_norm(w, p + "norm", x, 1e-6f));
    t = permute(reshape(t, {b, c, h * wd}), {0, 2, 1});
    const std::string block = p + "transformer_blocks.0.";
    auto n = layer_norm(w, block + "norm1", t);
    t = t + linear(w, block + "attn1.to_out.0",
                   attention(linear(w, block + "attn1.to_q", n, false), linear(w, block + "attn1.to_k", n, false),
                             linear(w, block + "attn1.to_v", n, false), heads));
    n = layer_norm(w, block + "norm2", t);
    t = t + linear(w, block + "attn2.to_out.0",
                   attention(linear(w, block + "attn2.to_q", n, false),
                             linear(w, block + "attn2.to_k", context, false),
                             linear(w, block + "attn2.to_v", context, false), heads));
    auto projected = linear(w, block + "ff.net.0.proj", layer_norm(w, block + "norm3", t));
    const int inner = projected->shape.back() / 2;
    auto geglu = slice(projected, 2, 0, inner) * nn::gelu(slice(projected, 2, inner, 2 * inner));
    t = t + linear(w, block + "ff.net.2", geglu);
    t = reshape(permute(t, {0, 2, 1}), {b, c, h, wd});
    return conv(w, p + "proj_out", t) + x;
  }

  inline T unet(const Weights &w, const T &latents, const T &t, const T &context)
  {
    const int half = 160;
    std::vector<float> frequencies(half);
    for (int i = 0; i < half; ++i)
      frequencies[i] = float(std::exp(-std::log(10000.0) * i / half));
    auto args = t * tensor({half}, frequencies);
    auto time = reshape(concat({cos(args), sin(args)}), {1, 2 * half});
    time = linear(w, "time_embedding.linear_2", nn::silu(linear(w, "time_embedding.linear_1", time)));

    auto x = conv(w, "conv_in", latents);
    std::vector<T> skips{x};
    for (int i = 0; i < 4; ++i)
    {
      const std::string p = "down_blocks." + std::to_string(i) + ".";
      for (int j = 0; j < 2; ++j)
      {
        x = resnet(w, p + "resnets." + std::to_string(j) + ".", x, time, 1e-5f);
        if (w.contains(p + "attentions." + std::to_string(j) + ".norm.weight"))
          x = transformer(w, p + "attentions." + std::to_string(j) + ".", x, context);
        skips.push_back(x);
      }
      if (w.contains(p + "downsamplers.0.conv.weight"))
      {
        x = conv(w, p + "downsamplers.0.conv", x, 2);
        skips.push_back(x);
      }
    }
    x = resnet(w, "mid_block.resnets.0.", x, time, 1e-5f);
    x = transformer(w, "mid_block.attentions.0.", x, context);
    x = resnet(w, "mid_block.resnets.1.", x, time, 1e-5f);
    for (int i = 0; i < 4; ++i)
    {
      const std::string p = "up_blocks." + std::to_string(i) + ".";
      for (int j = 0; j < 3; ++j)
      {
        x = concat({x, skips.back()}, 1);
        skips.pop_back();
        x = resnet(w, p + "resnets." + std::to_string(j) + ".", x, time, 1e-5f);
        if (w.contains(p + "attentions." + std::to_string(j) + ".norm.weight"))
          x = transformer(w, p + "attentions." + std::to_string(j) + ".", x, context);
      }
      if (w.contains(p + "upsamplers.0.conv.weight"))
        x = conv(w, p + "upsamplers.0.conv", upsample(x));
    }
    return conv(w, "conv_out", nn::silu(group_norm(w, "conv_norm_out", x, 1e-5f)));
  }

  inline T diffusor(const Weights &w, const T &latent, const T &t, const T &contexts, const T &alpha,
             const T &alpha_prev, const T &guidance)
  {
    auto noise = unet(w, expand(latent, {2, latent->shape[1], latent->shape[2], latent->shape[3]}), t, contexts);
    auto unconditional = slice(noise, 0, 0, 1), conditional = slice(noise, 0, 1, 2);
    auto e = unconditional + guidance * (conditional - unconditional);
    auto x0 = (latent - sqrt(tensor(1.0f) - alpha) * e) / sqrt(alpha);
    return sqrt(alpha_prev) * x0 + sqrt(tensor(1.0f) - alpha_prev) * e;
  }

  inline T vae_attention(const Weights &w, const std::string &p, const T &x)
  {
    const int b = x->shape[0], c = x->shape[1], h = x->shape[2], wd = x->shape[3];
    auto t = permute(reshape(group_norm(w, p + "group_norm", x, 1e-6f), {b, c, h * wd}), {0, 2, 1});
    // The full-precision VAE file keeps diffusers' older names for these layers.
    const bool old = w.contains(p + "query.weight");
    auto a = attention(linear(w, p + (old ? "query" : "to_q"), t), linear(w, p + (old ? "key" : "to_k"), t),
                       linear(w, p + (old ? "value" : "to_v"), t), 1);
    auto out = linear(w, p + (old ? "proj_attn" : "to_out.0"), a);
    return reshape(permute(out, {0, 2, 1}), {b, c, h, wd}) + x;
  }

  inline T decoder(const Weights &w, const T &latent)
  {
    auto x = conv(w, "post_quant_conv", latent * tensor(1.0f / 0.18215f));
    x = conv(w, "decoder.conv_in", x);
    x = resnet(w, "decoder.mid_block.resnets.0.", x, nullptr, 1e-6f);
    x = vae_attention(w, "decoder.mid_block.attentions.0.", x);
    x = resnet(w, "decoder.mid_block.resnets.1.", x, nullptr, 1e-6f);
    for (int i = 0; i < 4; ++i)
    {
      const std::string p = "decoder.up_blocks." + std::to_string(i) + ".";
      for (int j = 0; j < 3; ++j)
        x = resnet(w, p + "resnets." + std::to_string(j) + ".", x, nullptr, 1e-6f);
      if (w.contains(p + "upsamplers.0.conv.weight"))
        x = conv(w, p + "upsamplers.0.conv", upsample(x));
    }
    x = conv(w, "decoder.conv_out", nn::silu(group_norm(w, "decoder.conv_norm_out", x, 1e-6f)));
    return reshape(clamp(x * tensor(0.5f) + tensor(0.5f), 0.0f, 1.0f), {3, 512, 512});
  }
}

#endif
