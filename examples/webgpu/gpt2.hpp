#ifndef INTELLECT_EXAMPLES_GPT2_HPP
#define INTELLECT_EXAMPLES_GPT2_HPP
#include "intellect.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpt2
{
  using T = std::shared_ptr<Tensor>;

  inline std::string read_file(const std::filesystem::path &path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
  }

  inline void append_utf8(std::string &out, int c)
  {
    if (c < 0x80)
      out += char(c);
    else if (c < 0x800)
      out += char(0xC0 | c >> 6), out += char(0x80 | (c & 0x3F));
    else
      out += char(0xE0 | c >> 12), out += char(0x80 | (c >> 6 & 0x3F)),
          out += char(0x80 | (c & 0x3F));
  }

  // GPT-2's byte-level BPE (openai/gpt-2 src/encoder.py).
  class Tokenizer
  {
  public:
    explicit Tokenizer(const std::filesystem::path &dir)
    {
      int next = 256;
      for (int b = 0; b < 256; ++b)
      {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        byte_symbol[b].clear();
        append_utf8(byte_symbol[b], printable ? b : next++);
        symbol_byte[byte_symbol[b]] = char(b);
      }
      auto vocab = json::parse(read_file(dir / "vocab.json"));
      if (!vocab.is(json::Value::Kind::Object))
        throw std::runtime_error("vocab.json is not an object");
      for (const auto &m : vocab.members)
      {
        int id = int(m.value.number);
        encoder[m.name] = id;
        if (id >= int(decoder.size()))
          decoder.resize(id + 1);
        decoder[id] = m.name;
      }
      std::istringstream merges(read_file(dir / "merges.txt"));
      std::string line;
      int rank = 0;
      while (std::getline(merges, line))
      {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        if (line.empty() || line.starts_with("#version"))
          continue;
        ranks[line] = rank++;
      }
    }

    std::vector<int> encode(const std::string &text)
    {
      std::vector<int> ids;
      for (const auto &piece : pretokenize(text))
        for (int id : bpe(piece))
          ids.push_back(id);
      return ids;
    }

    std::string decode(int id) const
    {
      std::string bytes;
      const std::string &symbols = decoder.at(id);
      for (size_t i = 0; i < symbols.size();)
      {
        size_t n = (symbols[i] & 0x80) == 0 ? 1 : (symbols[i] & 0xE0) == 0xC0 ? 2 : 3;
        bytes += symbol_byte.at(symbols.substr(i, n));
        i += n;
      }
      return bytes;
    }

    int vocab_size() const { return int(decoder.size()); }

    int id(const std::string &symbol) const { return encoder.at(symbol); }

  private:
    std::string byte_symbol[256];
    std::map<std::string, char> symbol_byte;
    std::unordered_map<std::string, int> encoder, ranks;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, std::vector<int>> cache;

    static bool space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
    static bool digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool letter_or_non_ascii(unsigned char c) { return std::isalpha(c) || c >= 0x80; }

    // GPT-2's split pattern, matched by hand:
    // 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    static std::vector<std::string> pretokenize(const std::string &s)
    {
      std::vector<std::string> pieces;
      size_t i = 0;
      auto run = [&](size_t j, auto in_class)
      {
        while (j < s.size() && in_class((unsigned char)s[j]))
          ++j;
        return j;
      };
      while (i < s.size())
      {
        size_t end = 0;
        for (const char *c : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
          if (s.compare(i, std::strlen(c), c) == 0)
          {
            end = i + std::strlen(c);
            break;
          }
        if (!end)
        {
          size_t j = i + (s[i] == ' ' && i + 1 < s.size() ? 1 : 0);
          unsigned char c = s[j];
          if (letter_or_non_ascii(c))
            end = run(j, letter_or_non_ascii);
          else if (digit(c))
            end = run(j, digit);
          else if (!space(c))
            end = run(j, [](unsigned char x) { return !space(x) && !letter_or_non_ascii(x) && !digit(x); });
          else
          {
            end = run(i, space);
            if (end < s.size() && end - i > 1)
              --end;
          }
        }
        pieces.push_back(s.substr(i, end - i));
        i = end;
      }
      return pieces;
    }

    std::vector<int> bpe(const std::string &piece)
    {
      if (auto it = cache.find(piece); it != cache.end())
        return it->second;
      std::vector<std::string> parts;
      for (unsigned char b : piece)
        parts.push_back(byte_symbol[b]);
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
      return cache[piece] = ids;
    }
  };

  inline int sample(const std::vector<float> &logits, float temperature, int top_k, std::mt19937 &rng)
  {
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    const int k = std::clamp(top_k, 1, int(logits.size()));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    if (temperature <= 0)
      return order[0];
    std::vector<double> weights(k);
    for (int i = 0; i < k; ++i)
      weights[i] = std::exp((double(logits[order[i]]) - logits[order[0]]) / temperature);
    std::discrete_distribution<int> pick(weights.begin(), weights.end());
    return order[pick(rng)];
  }

  inline T weight(const nn::StateDict &state, const std::string &name)
  {
    auto it = state.find(name);
    if (it == state.end())
      throw std::runtime_error("model.safetensors has no " + name);
    return it->second;
  }

  inline T columns(const T &t, int rows, int begin, int width)
  {
    const size_t cols = size_t(t->shape.back()), size = size_t(storage_bits(t->storage_type()) / 8);
    const auto source = t->bytes();
    std::vector<std::byte> out(size_t(rows) * width * size);
    for (int r = 0; r < rows; ++r)
      std::memcpy(out.data() + size_t(r) * width * size, source.data() + (size_t(r) * cols + begin) * size, width * size);
    std::vector<int> shape = rows == 1 ? std::vector<int>{width} : std::vector<int>{rows, width};
    if (t->storage_type() != StorageType::F32)
    {
      std::vector<std::uint16_t> bits(out.size() / 2);
      std::memcpy(bits.data(), out.data(), out.size());
      return tensor(std::move(shape), t->storage_type(), std::move(bits));
    }
    std::vector<float> values(out.size() / 4);
    std::memcpy(values.data(), out.data(), out.size());
    return tensor(std::move(shape), std::move(values));
  }

  inline T logits(const nn::StateDict &w, const T &tokens, const T &last, int context)
  {
    auto wte = weight(w, "wte.weight");
    const int width = wte->shape[1], head_dim = 64, heads = width / head_dim;
    std::vector<float> ids(context), mask(size_t(context) * context, 0.0f);
    std::iota(ids.begin(), ids.end(), 0.0f);
    for (int i = 0; i < context; ++i)
      for (int j = i + 1; j < context; ++j)
        mask[size_t(i) * context + j] = -std::numeric_limits<float>::infinity();
    auto causal = tensor({context, context}, mask);
    auto scale = tensor(std::sqrt(float(head_dim)));

    auto h = gather(wte, tokens) + gather(weight(w, "wpe.weight"), tensor({context}, ids));
    auto norm = [&](const T &x, const std::string &name)
    {
      return nn::layer_norm(x, {width}, weight(w, name + ".weight"), weight(w, name + ".bias"));
    };
    auto linear = [&](const T &x, const T &weight, const T &bias)
    {
      return matmul(x, weight) + bias;
    };
    for (int layer = 0; w.contains("h." + std::to_string(layer) + ".ln_1.weight"); ++layer)
    {
      const std::string p = "h." + std::to_string(layer) + ".";
      auto a = norm(h, p + "ln_1");
      auto qkv_w = weight(w, p + "attn.c_attn.weight"), qkv_b = weight(w, p + "attn.c_attn.bias");
      auto project = [&](int i)
      {
        auto x = linear(a, columns(qkv_w, width, i * width, width), columns(qkv_b, 1, i * width, width));
        return permute(reshape(x, {context, heads, head_dim}), {1, 0, 2});
      };
      auto q = project(0), k = project(1), v = project(2);
      auto attention = nn::softmax(matmul(q, transpose(k)) / scale + causal);
      auto o = reshape(permute(matmul(attention, v), {1, 0, 2}), {context, width});
      h = h + linear(o, weight(w, p + "attn.c_proj.weight"), weight(w, p + "attn.c_proj.bias"));
      auto m = nn::gelu_tanh(linear(norm(h, p + "ln_2"), weight(w, p + "mlp.c_fc.weight"),
                                    weight(w, p + "mlp.c_fc.bias")));
      h = h + linear(m, weight(w, p + "mlp.c_proj.weight"), weight(w, p + "mlp.c_proj.bias"));
    }
    // GPT-2 ties the output projection to the token embedding.
    auto final = gather(norm(h, "ln_f"), last);
    return matmul(final, transpose(wte));
  }
}

#endif
