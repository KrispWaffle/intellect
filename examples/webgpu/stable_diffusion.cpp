// Generate a 512x512 image with Stable Diffusion 1.5.
//
// stable_diffusion MODEL_DIR PROMPT... [-o FILE.png] [--steps N] [--guidance G]
//                  [--seed S] [--cpu|--cuda|--webgpu]
//
// MODEL_DIR has the diffusers layout of
// https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5:
// text_encoder/, unet/ and vae/ with their (fp16 or full) safetensors, and
// tokenizer/vocab.json and tokenizer/merges.txt. Float16 weights widen to
// float32 on load; everything runs in float32.
//
// Three fixed-shape kernels run it, with the host driving the loop:
//   text_model  77 token ids -> CLIP's text embedding [1, 77, 768], run for
//               the prompt and for the empty prompt;
//   diffusor    one DDIM step: the UNet at batch 2 on both embeddings,
//               classifier-free guidance, and the update to the next latent
//               [1, 4, 64, 64];
//   decoder     the VAE decoder, latent -> image [3, 512, 512] in [0, 1],
//               which the host writes as a PNG.
// Without a device flag it uses WebGPU when Dawn loads, else CUDA when
// available, else the CPU.
//
// `intellect export examples/webgpu/stable_diffusion.cpp MODEL_DIR -o examples/webgpu/out/sd-web`
// writes the three kernels for the browser instead, with the page in
// examples/webgpu/stable_diffusion/; serve the folder (python -m http.server)
// and open it to type a prompt and watch the image render.
#include "intellect.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using T = std::shared_ptr<Tensor>;

namespace
{
  std::string read_file(const fs::path &path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
  }

  // The first of the diffusers file names that exists in dir.
  fs::path weights_file(const fs::path &dir, const std::string &stem)
  {
    for (const char *suffix : {".safetensors", ".fp16.safetensors"})
      if (fs::exists(dir / (stem + suffix)))
        return dir / (stem + suffix);
    throw std::runtime_error("no " + (dir / (stem + ".safetensors")).string());
  }

  class Weights
  {
  public:
    explicit Weights(const fs::path &file) : state(nn::load(file)), file(file) {}
    T operator()(const std::string &name) const
    {
      auto it = state.find(name);
      if (it == state.end())
        throw std::runtime_error(file.filename().string() + " has no " + name);
      return it->second;
    }
    bool contains(const std::string &name) const { return state.contains(name); }

  private:
    nn::StateDict state;
    fs::path file;
  };

  // --- Layers, composed from intellect's operations -------------------------

  // x [..., in] times a PyTorch Linear weight [out, in], plus its bias.
  T linear(const Weights &w, const std::string &name, const T &x, bool bias = true)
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

  T conv(const Weights &w, const std::string &name, const T &x, int stride = 1)
  {
    const auto weight = w(name + ".weight");
    return nn::conv2d(x, weight, w(name + ".bias"), stride, weight->shape[2] / 2);
  }

  // torch.nn.GroupNorm over x [N, C, H, W].
  T group_norm(const Weights &w, const std::string &name, const T &x, float eps, int groups = 32)
  {
    const int n = x->shape[0], c = x->shape[1];
    auto g = reshape(x, {n, groups, int(x->numel() / n / groups)});
    auto centered = g - mean(g, {2}, true);
    auto normalized = centered / sqrt(mean(centered * centered, {2}, true) + tensor(eps));
    return reshape(normalized, x->shape) * reshape(w(name + ".weight"), {c, 1, 1}) +
           reshape(w(name + ".bias"), {c, 1, 1});
  }

  T layer_norm(const Weights &w, const std::string &name, const T &x, float eps = 1e-5f)
  {
    return nn::layer_norm(x, {x->shape.back()}, w(name + ".weight"), w(name + ".bias"), eps);
  }

  // Nearest-neighbor 2x upsampling of [N, C, H, W].
  T upsample(const T &x)
  {
    const int n = x->shape[0], c = x->shape[1], h = x->shape[2], wd = x->shape[3];
    return reshape(expand(reshape(x, {n, c, h, 1, wd, 1}), {n, c, h, 2, wd, 2}), {n, c, 2 * h, 2 * wd});
  }

  // Multi-head attention of q [B, Tq, C] against keys and values [B, Tk, C],
  // already projected; mask is added to the scores when not null.
  T attention(const T &q, const T &k, const T &v, int heads, const T &mask = nullptr)
  {
    const int b = q->shape[0], tq = q->shape[1], tk = k->shape[1], c = q->shape[2], d = c / heads;
    auto split = [&](const T &x, int t) { return permute(reshape(x, {b, t, heads, d}), {0, 2, 1, 3}); };
    auto scores = matmul(split(q, tq), permute(split(k, tk), {0, 1, 3, 2})) * tensor(1.0f / std::sqrt(float(d)));
    if (mask)
      scores = scores + mask;
    auto out = matmul(nn::softmax(scores), split(v, tk));
    return reshape(permute(out, {0, 2, 1, 3}), {b, tq, c});
  }

  // --- CLIP text encoder ----------------------------------------------------

  void append_utf8(std::string &out, int c)
  {
    if (c < 0x80)
      out += char(c);
    else if (c < 0x800)
      out += char(0xC0 | c >> 6), out += char(0x80 | (c & 0x3F));
    else
      out += char(0xE0 | c >> 12), out += char(0x80 | (c >> 6 & 0x3F)), out += char(0x80 | (c & 0x3F));
  }

  // CLIP's byte-level BPE: lowercased words, each ending in "</w>". Like
  // gpt2.hpp's, it counts every non-ASCII byte as a letter.
  class ClipTokenizer
  {
  public:
    static constexpr int start = 49406, end = 49407, length = 77;

    explicit ClipTokenizer(const fs::path &dir)
    {
      for (int b = 0, next = 256; b < 256; ++b)
      {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        append_utf8(byte_symbol[b], printable ? b : next++);
      }
      auto vocab = json::parse(read_file(dir / "vocab.json"));
      for (const auto &m : vocab.members)
        encoder[m.name] = int(m.value.number);
      std::istringstream merges(read_file(dir / "merges.txt"));
      int rank = 0;
      for (std::string line; std::getline(merges, line);)
      {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        if (!line.empty() && !line.starts_with("#version"))
          ranks[line] = rank++;
      }
    }

    // start, the prompt's tokens (at most 75), end, then end as padding.
    std::vector<float> encode(const std::string &text) const
    {
      std::vector<float> ids{float(start)};
      for (const auto &word : words(text))
        for (int id : bpe(word))
          if (ids.size() < length - 1)
            ids.push_back(float(id));
      ids.resize(length, float(end));
      return ids;
    }

  private:
    std::string byte_symbol[256];
    std::unordered_map<std::string, int> encoder, ranks;

    static bool space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
    static bool digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool letter(unsigned char c) { return std::isalpha(c) || c >= 0x80; }

    // CLIP's pattern after lowercasing: 's|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+
    static std::vector<std::string> words(std::string s)
    {
      for (auto &c : s)
        c = char(std::tolower(static_cast<unsigned char>(c)));
      std::vector<std::string> out;
      for (size_t i = 0; i < s.size();)
      {
        unsigned char c = s[i];
        size_t j = i + 1;
        bool contraction = false;
        for (const char *suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
          if (s.compare(i, std::strlen(suffix), suffix) == 0)
          {
            j = i + std::strlen(suffix), contraction = true;
            break;
          }
        if (!contraction)
        {
          if (space(c))
          {
            ++i;
            continue;
          }
          if (letter(c))
            while (j < s.size() && letter(s[j]))
              ++j;
          else if (!digit(c))
            while (j < s.size() && !space(s[j]) && !letter(s[j]) && !digit(s[j]))
              ++j;
        }
        out.push_back(s.substr(i, j - i));
        i = j;
      }
      return out;
    }

    std::vector<int> bpe(const std::string &word) const
    {
      std::vector<std::string> parts;
      for (unsigned char b : word)
        parts.push_back(byte_symbol[b]);
      parts.back() += "</w>";
      while (parts.size() > 1)
      {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < parts.size(); ++i)
          if (auto r = ranks.find(parts[i] + ' ' + parts[i + 1]); r != ranks.end() && r->second < best)
            best = r->second, at = i;
        if (best == INT_MAX)
          break;
        std::string first = parts[at], second = parts[at + 1];
        std::vector<std::string> merged;
        for (size_t i = 0; i < parts.size(); ++i)
          if (i + 1 < parts.size() && parts[i] == first && parts[i + 1] == second)
            merged.push_back(first + second), ++i;
          else
            merged.push_back(parts[i]);
        parts = std::move(merged);
      }
      std::vector<int> ids;
      for (const auto &p : parts)
        ids.push_back(encoder.at(p));
      return ids;
    }
  };

  // CLIP ViT-L/14's text transformer: ids [77] -> [1, 77, 768].
  T text_model(const Weights &w, const T &ids)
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
      h = h * nn::sigmoid(h * tensor(1.702f)); // quick GELU
      x = x + linear(w, l + "mlp.fc2", h);
    }
    return layer_norm(w, p + "final_layer_norm", x);
  }

  // --- UNet -----------------------------------------------------------------

  T resnet(const Weights &w, const std::string &p, const T &x, const T &time, float eps)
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

  // Transformer2DModel with one BasicTransformerBlock: self-attention,
  // cross-attention to context [B, 77, 768], and a GEGLU feed-forward.
  T transformer(const Weights &w, const std::string &p, const T &x, const T &context)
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

  // UNet2DConditionModel's noise prediction for latents [B, 4, 64, 64] at
  // timestep t [1], attending to context [B, 77, 768].
  T unet(const Weights &w, const T &latents, const T &t, const T &context)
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

  // One DDIM step (eta 0) with classifier-free guidance. contexts holds the
  // empty prompt's embedding, then the prompt's.
  T diffusor(const Weights &w, const T &latent, const T &t, const T &contexts, const T &alpha,
             const T &alpha_prev, const T &guidance)
  {
    auto noise = unet(w, expand(latent, {2, 4, 64, 64}), t, contexts);
    auto unconditional = slice(noise, 0, 0, 1), conditional = slice(noise, 0, 1, 2);
    auto e = unconditional + guidance * (conditional - unconditional);
    auto x0 = (latent - sqrt(tensor(1.0f) - alpha) * e) / sqrt(alpha);
    return sqrt(alpha_prev) * x0 + sqrt(tensor(1.0f) - alpha_prev) * e;
  }

  // --- VAE decoder ----------------------------------------------------------

  // The VAE's mid-block attention: one head over the 64x64 positions.
  T vae_attention(const Weights &w, const std::string &p, const T &x)
  {
    const int b = x->shape[0], c = x->shape[1], h = x->shape[2], wd = x->shape[3];
    auto t = permute(reshape(group_norm(w, p + "group_norm", x, 1e-6f), {b, c, h * wd}), {0, 2, 1});
    auto a = attention(linear(w, p + "to_q", t), linear(w, p + "to_k", t), linear(w, p + "to_v", t), 1);
    auto out = linear(w, p + "to_out.0", a);
    return reshape(permute(out, {0, 2, 1}), {b, c, h, wd}) + x;
  }

  // AutoencoderKL's decoder: latent [1, 4, 64, 64] -> image [3, 512, 512] in [0, 1].
  T decoder(const Weights &w, const T &latent)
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

  // --- PNG ------------------------------------------------------------------

  std::uint32_t crc32(const std::string &bytes)
  {
    static const auto table = []
    {
      std::array<std::uint32_t, 256> t{};
      for (std::uint32_t n = 0; n < 256; ++n)
      {
        std::uint32_t c = n;
        for (int k = 0; k < 8; ++k)
          c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        t[n] = c;
      }
      return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (unsigned char b : bytes)
      c = table[(c ^ b) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
  }

  // An 8-bit RGB PNG of planes [3, height, width] in [0, 1], stored without
  // compression so no zlib is needed.
  void write_png(const fs::path &path, const std::vector<float> &planes, int height, int width)
  {
    auto be32 = [](std::uint32_t v) {
      return std::string{char(v >> 24), char(v >> 16), char(v >> 8), char(v)};
    };
    std::string raw;
    for (int y = 0; y < height; ++y)
    {
      raw += '\0'; // filter: none
      for (int x = 0; x < width; ++x)
        for (int c = 0; c < 3; ++c)
          raw += char(std::lround(255 * planes[(size_t(c) * height + y) * width + x]));
    }
    std::string deflate{char(0x78), char(0x01)};
    std::uint32_t a = 1, b = 0;
    for (unsigned char v : raw)
      a = (a + v) % 65521, b = (b + a) % 65521;
    for (size_t at = 0; at < raw.size(); at += 65535)
    {
      const size_t n = std::min<size_t>(65535, raw.size() - at);
      deflate += char(at + n == raw.size());
      deflate += char(n & 0xFF), deflate += char(n >> 8), deflate += char(~n & 0xFF), deflate += char((~n >> 8) & 0xFF);
      deflate.append(raw, at, n);
    }
    deflate += be32(b << 16 | a);
    auto chunk = [&](const std::string &type, const std::string &data) {
      return be32(std::uint32_t(data.size())) + type + data + be32(crc32(type + data));
    };
    std::ofstream out(path, std::ios::binary);
    out << "\x89PNG\r\n\x1A\n"
        << chunk("IHDR", be32(width) + be32(height) + std::string{8, 2, 0, 0, 0})
        << chunk("IDAT", deflate) << chunk("IEND", "");
    if (!out)
      throw std::runtime_error("cannot write " + path.string());
  }

  double seconds_since(std::chrono::steady_clock::time_point start)
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
} // namespace

int main(int argc, char **argv)
{
  // Progress lines appear as they happen even when output is redirected.
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try
  {
    const char *usage = "usage: stable_diffusion MODEL_DIR PROMPT... [-o FILE.png] [--steps N] [--guidance G] "
                        "[--seed S] [--cpu|--cuda|--webgpu]";
    Device device = webgpu_availability().available        ? Device::webgpu()
                    : CudaJitKernel::availability().available ? Device::cuda()
                                                              : Device::cpu();
    fs::path dir, output = "image.png";
    std::string prompt;
    int steps = 20;
    float guidance_scale = 7.5f;
    unsigned seed = 0;
    auto value = [&](int &i) {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(argv[i]) + " needs a value");
      return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i)
    {
      std::string arg = argv[i];
      if (arg == "-o" || arg == "--output")
        output = value(i);
      else if (arg == "--steps")
        steps = std::stoi(value(i));
      else if (arg == "--guidance")
        guidance_scale = std::stof(value(i));
      else if (arg == "--seed")
        seed = unsigned(std::stoul(value(i)));
      else if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--help")
      {
        std::cout << usage << '\n';
        return 0;
      }
      else if (dir.empty())
        dir = arg;
      else
        prompt += (prompt.empty() ? "" : " ") + arg;
    }
    if (const auto out = webgpu_export_directory(); !out.empty())
    {
      if (dir.empty())
        throw std::runtime_error(usage);
      using Inputs = std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>>;
      auto save = [&](const T &expression, const char *name, const Inputs &inputs) {
        GenerateOptions options{genType::WGSL, name};
        options.schedule = ScheduleMode::Default;
        export_webgpu(generate(expression, options), out, inputs);
        std::printf("exported %s\n", name);
      };
      // One model at a time, so only one set of float32 weights is in memory.
      {
        Weights w(weights_file(dir / "text_encoder", "model"));
        auto ids = zeros({ClipTokenizer::length});
        save(text_model(w, ids), "text_model", {{"ids", ids}});
      }
      auto latent = zeros({1, 4, 64, 64});
      {
        Weights w(weights_file(dir / "unet", "diffusion_pytorch_model"));
        auto t = zeros({1}), alpha = zeros({1}), alpha_prev = zeros({1}), guidance = zeros({1});
        auto context = zeros({2, 77, 768});
        save(diffusor(w, latent, t, context, alpha, alpha_prev, guidance), "diffusor",
             {{"latent", latent}, {"t", t}, {"context", context}, {"alpha", alpha},
              {"alpha_prev", alpha_prev}, {"guidance", guidance}});
      }
      {
        Weights w(weights_file(dir / "vae", "diffusion_pytorch_model"));
        save(decoder(w, latent), "decoder", {{"latent", latent}});
      }
      for (const auto &page : fs::directory_iterator(fs::path(__FILE__).parent_path() / "stable_diffusion"))
        fs::copy_file(page.path(), out / page.path().filename(), fs::copy_options::overwrite_existing);
      for (const char *file : {"vocab.json", "merges.txt"})
        fs::copy_file(dir / "tokenizer" / file, out / file, fs::copy_options::overwrite_existing);
      return 0;
    }
    if (dir.empty() || prompt.empty() || steps < 1 || steps > 999)
      throw std::runtime_error(usage);

    auto compile = [&](const T &expression, const char *name) {
      GenerateOptions options{default_backend(device), name};
      options.schedule = ScheduleMode::Default;
      auto start = std::chrono::steady_clock::now();
      auto generated = generate(expression, options);
      std::printf("generated %s: %zu stages in %.1f s\n", name, generated.plan.stages.size(), seconds_since(start));
      start = std::chrono::steady_clock::now();
      auto kernel = Kernel::compile(std::move(generated), device);
      std::printf("compiled %s in %.1f s\n", name, seconds_since(start));
      return kernel;
    };
    const char *target = device.kind() == Device::Kind::CUDA     ? "CUDA"
                         : device.kind() == Device::Kind::WebGPU ? "WebGPU"
                                                                 : "the CPU";
    std::printf("Stable Diffusion on %s: \"%s\", %d steps, guidance %.1f, seed %u\n", target, prompt.c_str(),
                steps, guidance_scale, seed);

    // Text embeddings of the empty prompt and the prompt, as the UNet's batch.
    std::vector<float> contexts;
    {
      ClipTokenizer tokenizer(dir / "tokenizer");
      Weights w(weights_file(dir / "text_encoder", "model"));
      auto ids = zeros({ClipTokenizer::length});
      auto text = compile(text_model(w, ids), "text_model");
      for (const std::string &p : {std::string(), prompt})
      {
        const auto encoded = tokenizer.encode(p);
        std::copy(encoded.begin(), encoded.end(), ids->values().begin());
        const auto embedding = text.run();
        contexts.insert(contexts.end(), embedding.begin(), embedding.end());
      }
    }

    std::vector<float> noise(4 * 64 * 64);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    for (float &v : noise)
      v = normal(rng);
    auto latent = tensor({1, 4, 64, 64}, noise);
    {
      auto start = std::chrono::steady_clock::now();
      Weights w(weights_file(dir / "unet", "diffusion_pytorch_model"));
      std::printf("loaded the UNet in %.1f s\n", seconds_since(start));
      auto t = zeros({1}), alpha = zeros({1}), alpha_prev = zeros({1});
      auto context = tensor({2, 77, 768}, contexts);
      auto guidance = tensor({1}, {guidance_scale});
      start = std::chrono::steady_clock::now();
      auto graph = diffusor(w, latent, t, context, alpha, alpha_prev, guidance);
      std::printf("built the diffusor graph in %.1f s\n", seconds_since(start));
      auto step = compile(graph, "diffusor");

      // Scaled-linear betas from 0.00085 to 0.012 over 1000 steps, sampled at
      // steps timesteps 1, 1 + 1000 / steps, ..., the last at most 999.
      std::vector<double> cumulative(1000);
      double product = 1;
      for (int i = 0; i < 1000; ++i)
      {
        const double beta = std::pow(std::sqrt(0.00085) + (std::sqrt(0.012) - std::sqrt(0.00085)) * i / 999, 2);
        cumulative[i] = product *= 1 - beta;
      }
      std::vector<int> timesteps;
      for (int i = 0; i < steps; ++i)
        timesteps.push_back(1 + i * (1000 / steps));
      for (int i = int(timesteps.size()) - 1; i >= 0; --i)
      {
        const auto start = std::chrono::steady_clock::now();
        t->values()[0] = float(timesteps[i]);
        alpha->values()[0] = float(cumulative[timesteps[i]]);
        alpha_prev->values()[0] = i ? float(cumulative[timesteps[i - 1]]) : 1.0f;
        const auto next = step.run();
        std::copy(next.begin(), next.end(), latent->values().begin());
        std::printf("step %zu/%zu (t = %d): %.2f s\n", timesteps.size() - i, timesteps.size(), timesteps[i],
                    seconds_since(start));
      }
    }

    Weights w(weights_file(dir / "vae", "diffusion_pytorch_model"));
    auto decode = compile(decoder(w, latent), "decoder");
    const auto start = std::chrono::steady_clock::now();
    const auto image = decode.run();
    std::printf("decoded in %.2f s\n", seconds_since(start));
    write_png(output, image, 512, 512);
    std::printf("wrote %s\n", output.string().c_str());
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "stable_diffusion: " << e.what() << '\n';
    return 1;
  }
}
