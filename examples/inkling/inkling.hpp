#ifndef INTELLECT_EXAMPLES_INKLING_HPP
#define INTELLECT_EXAMPLES_INKLING_HPP
// Inkling-2-Mini's text decoder (https://huggingface.co/thinkingmachines/Inkling-2-Mini),
// ported from transformers 5.24's models/inkling2_loop/modeling_inkling2_loop.py.
// It decodes one position per call, with the experts kept as the checkpoint's
// NVFP4 and MXFP8 codes. The vision encoder and the multi-token prediction
// head are left out.
#include "intellect.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling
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

  struct Config
  {
    int hidden, layers, heads, kv_heads, head_dim, d_rel, rel_extent, window, conv, block;
    int experts, top_k, intermediate, vocab, loop_begin, loop_end, passes;
    float eps, qk_clip, rel_clip, log_floor, log_alpha, gate_softcap, up_softcap, route_scale, logit_softcap;
    std::set<int> sliding;

    bool loops(int layer) const { return layer >= loop_begin && layer < loop_end; }
    // Cache layers as transformers numbers them: every layer for the first
    // pass, then the loop layers once more for each later pass.
    int cache_layers() const { return layers + (passes - 1) * (loop_end - loop_begin); }
    int cache_layer(int layer, int pass) const
    {
      return pass == 0 ? layer : layers + (pass - 1) * (loop_end - loop_begin) + layer - loop_begin;
    }

    static Config read(const std::filesystem::path &dir)
    {
      const auto file = json::parse(read_file(dir / "config.json"));
      const json::Value *text = file.find("text_config");
      if (!text)
        throw std::runtime_error("config.json has no text_config");
      auto value = [](const json::Value &object, const char *name) -> const json::Value &
      {
        if (const json::Value *v = object.find(name))
          return *v;
        throw std::runtime_error(std::string("config.json has no ") + name);
      };
      auto number = [&](const char *name) { return value(*text, name).number; };
      auto integer = [&](const char *name) { return int(number(name)); };
      const json::Value &loop = value(*text, "loop_config");
      Config c{integer("hidden_size"), integer("num_hidden_layers"), integer("num_attention_heads"),
               integer("num_key_value_heads"), integer("head_dim"), integer("d_rel"), integer("rel_extent"),
               integer("sliding_window_size"), integer("sconv_kernel_size"), integer("n_layers_per_attn_res_block"),
               integer("n_routed_experts"), integer("num_experts_per_tok"), integer("intermediate_size"),
               integer("unpadded_vocab_size"), int(value(loop, "core_start").number),
               int(value(loop, "core_end").number), int(value(loop, "num_passes").number),
               float(number("rms_norm_eps")), float(number("qk_l2_clip_threshold")),
               float(number("rel_l2_clip_threshold")), float(number("log_scaling_n_floor")),
               float(number("log_scaling_alpha")), float(number("mlp_gate_softcap")),
               float(number("mlp_up_softcap")), float(number("route_scale")),
               float(number("final_logit_softcapping")), {}};
      for (const auto &id : value(*text, "local_layer_ids").items)
        c.sliding.insert(int(id.number));
      // The port assumes what Inkling-2-Mini's config says: the same head
      // shapes in every layer, no shared experts, and relative position bias
      // as long as the sliding window.
      if (integer("swa_num_attention_heads") != c.heads || integer("swa_num_key_value_heads") != c.kv_heads ||
          integer("swa_head_dim") != c.head_dim || integer("n_shared_experts") != 0 || c.rel_extent != c.window ||
          c.heads % c.kv_heads != 0 || c.loop_begin % c.block != 0 || c.loop_end % c.block != 0 ||
          c.loop_begin <= 0 || c.loop_end > c.layers || c.passes < 1 || c.conv < 1)
        throw std::runtime_error("config.json describes a model this port does not cover");
      return c;
    }
  };

  // Byte-level BPE from tokenizer.json, with the split pattern o200k uses:
  //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
  //   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
  //   |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
  // matched by hand. ASCII is classified exactly; beyond it, category()
  // knows common punctuation, symbols, digits, spaces, combining marks and
  // the case of Latin, Greek and Cyrillic letters, and calls every other
  // character a letter of no case. A misclassified character still encodes, into other pieces.
  class Tokenizer
  {
  public:
    explicit Tokenizer(const std::filesystem::path &dir)
    {
      int next = 256;
      for (int b = 0; b < 256; ++b)
      {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        append_utf8(byte_symbol[b], printable ? b : next++);
        symbol_byte[byte_symbol[b]] = char(b);
      }
      const auto file = json::parse(read_file(dir / "tokenizer.json"));
      const json::Value *model = file.find("model");
      const json::Value *vocab = model ? model->find("vocab") : nullptr;
      const json::Value *merges = model ? model->find("merges") : nullptr;
      const json::Value *added = file.find("added_tokens");
      if (!vocab || !merges || !added || model->find("type")->text != "BPE")
        throw std::runtime_error("tokenizer.json is not a byte-level BPE tokenizer");
      for (const auto &m : vocab->members)
        name(int(m.value.number), m.name), encoder[m.name] = int(m.value.number);
      int rank = 0;
      for (const auto &pair : merges->items)
        ranks[pair.is(json::Value::Kind::Array) ? pair.items.at(0).text + ' ' + pair.items.at(1).text : pair.text] =
            rank++;
      for (const auto &token : added->items)
      {
        const int id = int(token.find("id")->number);
        name(id, token.find("content")->text);
        specials[token.find("content")->text] = id;
        special_ids.insert(id);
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

    // The text of a token: its bytes, or a special token's name.
    std::string decode(int id) const
    {
      const std::string &symbols = decoder.at(id);
      if (special_ids.contains(id))
        return symbols;
      std::string bytes;
      for (size_t i = 0; i < symbols.size();)
      {
        const size_t n = (symbols[i] & 0x80) == 0 ? 1 : (symbols[i] & 0xE0) == 0xC0 ? 2 : 3;
        bytes += symbol_byte.at(symbols.substr(i, n));
        i += n;
      }
      return bytes;
    }

    int special(const std::string &token) const { return specials.at(token); }
    bool is_special(int id) const { return special_ids.contains(id); }

  private:
    std::string byte_symbol[256];
    std::map<std::string, char> symbol_byte;
    std::unordered_map<std::string, int> encoder, ranks, specials;
    std::set<int> special_ids;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, std::vector<int>> cache;

    void name(int id, const std::string &text)
    {
      if (id >= int(decoder.size()))
        decoder.resize(id + 1);
      decoder[id] = text;
    }

    static void append_utf8(std::string &out, char32_t c)
    {
      if (c < 0x80)
        out += char(c);
      else if (c < 0x800)
        out += char(0xC0 | c >> 6), out += char(0x80 | (c & 0x3F));
      else if (c < 0x10000)
        out += char(0xE0 | c >> 12), out += char(0x80 | (c >> 6 & 0x3F)), out += char(0x80 | (c & 0x3F));
      else
        out += char(0xF0 | c >> 18), out += char(0x80 | (c >> 12 & 0x3F)), out += char(0x80 | (c >> 6 & 0x3F)),
            out += char(0x80 | (c & 0x3F));
    }

    // Mark is \p{M}: in both case classes, like Letter, but not in \p{L}.
    enum class Category { Upper, Lower, Letter, Mark, Number, Space, Other };

    static Category category(char32_t c)
    {
      using C = Category;
      auto in = [c](char32_t lo, char32_t hi) { return c >= lo && c <= hi; };
      if (c < 0x80)
      {
        if (in('A', 'Z'))
          return C::Upper;
        if (in('a', 'z'))
          return C::Lower;
        if (in('0', '9'))
          return C::Number;
        if (c == ' ' || in('\t', '\r'))
          return C::Space;
        return C::Other;
      }
      if (c == 0x85 || c == 0xA0 || c == 0x1680 || in(0x2000, 0x200A) || c == 0x2028 || c == 0x2029 ||
          c == 0x202F || c == 0x205F || c == 0x3000)
        return C::Space;
      if (c == 0xB2 || c == 0xB3 || c == 0xB9 || in(0xBC, 0xBE) || in(0x0660, 0x0669) || in(0x06F0, 0x06F9) ||
          in(0x0966, 0x096F) || c == 0x2070 || in(0x2074, 0x2079) || in(0x2080, 0x2089) || in(0x2150, 0x2189) ||
          in(0x2460, 0x249B) || in(0x24EA, 0x24FF) || in(0x2776, 0x2793) || c == 0x3007 || in(0x3021, 0x3029) ||
          in(0xFF10, 0xFF19))
        return C::Number;
      if (in(0x0300, 0x036F) || in(0x0483, 0x0489) || in(0x0591, 0x05BD) || in(0x064B, 0x065F) ||
          in(0x1AB0, 0x1AFF) || in(0x1DC0, 0x1DFF) || in(0x20D0, 0x20FF) || in(0xFE00, 0xFE0F) ||
          in(0xFE20, 0xFE2F) || in(0xE0100, 0xE01EF))
        return C::Mark;
      if (in(0xA1, 0xBF) && c != 0xAA && c != 0xB5 && c != 0xBA)
        return C::Other;
      if (c == 0xD7 || c == 0xF7 || in(0x2010, 0x2027) || in(0x2030, 0x205E) || in(0x200B, 0x200F) ||
          in(0x2060, 0x206F) || in(0x20A0, 0x20CF) || in(0x2100, 0x214F) || in(0x2190, 0x245F) ||
          in(0x2500, 0x2775) || in(0x2794, 0x2BFF) || in(0x2E00, 0x2E7F) || in(0x3001, 0x3004) ||
          in(0x3008, 0x3020) || c == 0x3030 || in(0x303D, 0x303F) || in(0xE000, 0xF8FF) || in(0xFE10, 0xFE1F) ||
          in(0xFE30, 0xFE6F) || in(0xFF01, 0xFF0F) || in(0xFF1A, 0xFF20) || in(0xFF3B, 0xFF40) ||
          in(0xFF5B, 0xFF65) || in(0xFFF0, 0xFFFF) || in(0x1F000, 0x1FAFF))
        return C::Other;
      if (in(0xC0, 0xDE))
        return C::Upper;
      if (in(0xDF, 0xFF) || c == 0xB5)
        return C::Lower;
      // Latin Extended-A pairs a capital with its small letter, but the pairs
      // start on an odd code point from U+0139 to U+0148 and from U+0179.
      if (in(0x100, 0x137) || in(0x14A, 0x177))
        return c % 2 == 0 ? C::Upper : C::Lower;
      if (in(0x139, 0x148) || in(0x179, 0x17E))
        return c % 2 == 1 ? C::Upper : C::Lower;
      if (c == 0x178)
        return C::Upper;
      if (c == 0x138 || c == 0x149 || c == 0x17F)
        return C::Lower;
      if (c == 0x386 || in(0x388, 0x38F) || in(0x391, 0x3AB) || in(0x400, 0x42F) || in(0xFF21, 0xFF3A))
        return C::Upper;
      if (in(0x3AC, 0x3CE) || in(0x430, 0x45F) || in(0xFF41, 0xFF5A))
        return C::Lower;
      if (in(0x460, 0x481) || in(0x48A, 0x4BF) || in(0x4D0, 0x52F))
        return c % 2 == 0 ? C::Upper : C::Lower;
      return C::Letter;
    }

    static std::vector<std::string> pretokenize(const std::string &s)
    {
      // Code points and the byte offset each starts at, with an end sentinel.
      std::vector<char32_t> cp;
      std::vector<size_t> at;
      for (size_t i = 0; i < s.size();)
      {
        const unsigned char b = s[i];
        const int n = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
        char32_t c = n == 1 ? b : b & (0xFF >> (n + 1));
        bool valid = i + n <= s.size();
        for (int k = 1; valid && k < n; ++k)
          valid = (static_cast<unsigned char>(s[i + k]) & 0xC0) == 0x80, c = c << 6 | (s[i + k] & 0x3F);
        at.push_back(i);
        cp.push_back(valid ? c : 0xFFFD);
        i += valid ? n : 1;
      }
      at.push_back(s.size());
      const size_t n = cp.size();
      using C = Category;
      auto cat = [&](size_t i) { return category(cp[i]); };
      auto letter = [&](size_t i) { const C k = cat(i); return k == C::Upper || k == C::Lower || k == C::Letter; };
      auto upperish = [&](size_t i) { return i < n && cat(i) != C::Lower && (letter(i) || cat(i) == C::Mark); };
      auto lowerish = [&](size_t i) { return i < n && cat(i) != C::Upper && (letter(i) || cat(i) == C::Mark); };
      auto space = [&](size_t i) { return i < n && cat(i) == C::Space; };
      auto newline = [&](size_t i) { return i < n && (cp[i] == '\r' || cp[i] == '\n'); };
      auto prefix = [&](size_t i) { return i < n && !newline(i) && !letter(i) && cat(i) != C::Number; };
      auto run = [&](size_t i, auto in_class) { while (in_class(i)) ++i; return i; };
      auto contraction = [&](size_t i)
      {
        if (i >= n || cp[i] != '\'')
          return i;
        auto lower = [&](size_t k) { return k < n && cp[k] < 0x80 ? char(std::tolower(int(cp[k]))) : '\0'; };
        for (const char *c : {"ll", "re", "ve", "s", "t", "m", "d"})
        {
          size_t k = 0;
          while (c[k] && lower(i + 1 + k) == c[k])
            ++k;
          if (!c[k])
            return i + 1 + k;
        }
        return i;
      };
      // The end of the first alternative that matches at i, or i.
      auto match = [&](size_t i) -> size_t
      {
        for (size_t start : {i + (prefix(i) ? 1 : 0), i})
        {
          // [U]*[L]+: the upper run gives back characters until a lowercase
          // one, which both classes may share, can start the lower run.
          const size_t upper = run(start, upperish);
          for (size_t k = upper + 1; k-- > start;)
            if (lowerish(k))
              return contraction(run(k, lowerish));
          if (start == i)
            break;
        }
        for (size_t start : {i + (prefix(i) ? 1 : 0), i})
        {
          if (const size_t upper = run(start, upperish); upper > start)
            return contraction(run(upper, lowerish));
          if (start == i)
            break;
        }
        if (cat(i) == C::Number)
        {
          size_t k = i;
          while (k < n && k < i + 3 && cat(k) == C::Number)
            ++k;
          return k;
        }
        auto symbol = [&](size_t k) { return k < n && !space(k) && !letter(k) && cat(k) != C::Number; };
        for (size_t start : {i + (cp[i] == ' ' ? 1 : 0), i})
        {
          if (const size_t end = run(start, symbol); end > start)
            return run(end, [&](size_t k) { return newline(k) || (k < n && cp[k] == '/'); });
          if (start == i)
            break;
        }
        const size_t end = run(i, space);
        for (size_t k = end; k-- > i;)
          if (newline(k))
            return k + 1;
        if (end == n || end - i > 1)
          return end == n ? end : end - 1;
        return end;
      };
      std::vector<std::string> pieces;
      for (size_t i = 0; i < n;)
      {
        const size_t end = std::max(match(i), i + 1);
        pieces.push_back(s.substr(at[i], at[end] - at[i]));
        i = end;
      }
      return pieces;
    }

    std::vector<int> bpe(const std::string &piece)
    {
      if (auto it = cache.find(piece); it != cache.end())
        return it->second;
      std::string symbols;
      std::vector<std::string> parts;
      for (unsigned char b : piece)
        parts.push_back(byte_symbol[b]), symbols += byte_symbol[b];
      // tokenizer.json sets ignore_merges: a piece in the vocabulary is one token.
      if (auto whole = encoder.find(symbols); whole != encoder.end())
        return cache[piece] = {whole->second};
      while (parts.size() > 1)
      {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < parts.size(); ++i)
          if (auto r = ranks.find(parts[i] + ' ' + parts[i + 1]); r != ranks.end() && r->second < best)
            best = r->second, at = i;
        if (best == INT_MAX)
          break;
        const std::string first = parts[at], second = parts[at + 1];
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

  // The checkpoint's U8 tensors: NVFP4 expert weights hold two e2m1 codes per
  // byte, and MXFP8 weight scales hold e8m0 codes.
  inline nn::StateDict load(const std::filesystem::path &dir)
  {
    return nn::load(dir / "model-00001-of-00001.safetensors", nn::HalfFloats::Keep, nn::Float32s::Keep,
                    [](const std::string &name)
                    {
                      if (name.ends_with("experts.w13_weight") || name.ends_with("experts.w2_weight"))
                        return StorageType::E2M1;
                      if (name.ends_with("_weight_scale"))
                        return StorageType::E8M0;
                      return StorageType::F32;
                    });
  }

  // "N" is the last N layers, as llama.cpp's --n-gpu-layers, and "BEGIN:END"
  // layers BEGIN up to END - 1.
  inline std::pair<int, int> parse_layers(const std::string &text, int layers)
  {
    const size_t colon = text.find(':');
    const int first = std::stoi(text);
    const auto range = colon == std::string::npos ? std::pair{layers - first, layers}
                                                  : std::pair{first, std::stoi(text.substr(colon + 1))};
    if (range.first < 0 || range.first >= range.second || range.second > layers)
      throw std::invalid_argument("inkling: GPU layers N or BEGIN:END must name layers of the model's " +
                                  std::to_string(layers));
    return range;
  }

  // Places every weight a layer in range reads: its own, the queries that mix
  // its inputs from the residual blocks, and, with the first loop layer, the
  // queries that pass messages between loop passes.
  inline void place_layers(const nn::StateDict &weights, const Config &c, std::pair<int, int> range, Device device)
  {
    auto layer_of = [&](const std::string &name) -> int
    {
      auto number = [&](const std::string &prefix, int offset)
      { return name.starts_with(prefix) ? std::stoi(name.substr(prefix.size())) + offset : -1; };
      if (name.starts_with("model.llm.middle_cycle_cross_pass_"))
        return c.loop_begin;
      for (const auto &[prefix, offset] : {std::pair<std::string, int>{"model.llm.layers.", 0},
                                           {"model.llm.attn_res.attn_queries.", 1},
                                           {"model.llm.attn_res.mlp_queries.", 0}})
        if (const int layer = number(prefix, offset); layer >= 0)
          return layer;
      return -1;
    };
    for (const auto &[name, tensor] : weights)
      if (const int layer = layer_of(name); layer >= range.first && layer < range.second)
        place(tensor, device);
  }

  // Places what turns the last layer's output into logits: the query that
  // mixes the residual blocks, the final norm and the unembedding, 0.9 GB.
  inline void place_head(const nn::StateDict &weights, Device device)
  {
    for (const char *name : {"model.llm.attn_res.output_query", "model.llm.norm.weight", "model.llm.unembed.weight"})
      place(weights.at(name), device);
  }

  class Model
  {
  public:
    // Each cache layer keeps its keys and values, [kv_heads, context,
    // head_dim] in a layer that attends to every position and [kv_heads,
    // ring(), head_dim] in a sliding layer, and for its four short
    // convolutions (keys, values, after attention and after the MLP) the last
    // conv inputs in a ring of conv slots.
    static constexpr int states_per_cache = 6;

    Model(const nn::StateDict &weights, const Config &config, int context)
        : w(weights), c(config), context(context)
    {
      if (context < 1 || context > max_gather_rows)
        throw std::invalid_argument("inkling: the context must hold at least one position");
      for (int layer = 0; layer < c.layers; ++layer)
        for (const char *matrix : {"w13", "w2"})
        {
          const std::string name = prefix(layer) + "mlp.experts." + matrix + "_weight";
          if (!w.contains(name + "_amax"))
            continue;
          // transformers divides each expert's amax by the denominator in
          // float32 on the host; a kernel division need not round correctly.
          const auto amax = std::as_const(*weight(name + "_amax")).values();
          const float denominator = std::as_const(*weight(name + "_outer_scale_denominator")).values()[0];
          std::vector<float> factors(amax.size());
          for (size_t e = 0; e < amax.size(); ++e)
            factors[e] = amax[e] / denominator;
          expert_factor[name] = tensor({int(factors.size())}, factors);
          if (const auto device = weight(name)->device)
            place(expert_factor[name], *device);
        }
    }

    // states_per_cache tensors per cache layer, in cache layer order, each on
    // the device of its layer's weights.
    TensorList state() const
    {
      TensorList result(size_t(c.cache_layers()) * states_per_cache);
      const int kv = c.kv_heads * c.head_dim;
      for (int layer = 0; layer < c.layers; ++layer)
      {
        const std::vector<int> cache{c.kv_heads, c.sliding.contains(layer) ? ring() : context, c.head_dim};
        const std::vector<std::vector<int>> shapes{cache, cache, {c.conv, kv}, {c.conv, kv}, {c.conv, c.hidden},
                                                   {c.conv, c.hidden}};
        for (int pass = 0; pass < (c.loops(layer) ? c.passes : 1); ++pass)
          for (int k = 0; k < states_per_cache; ++k)
          {
            auto &t = result[size_t(c.cache_layer(layer, pass)) * states_per_cache + k] = zeros(shapes[k]);
            if (const auto device = weight(prefix(layer) + "attn.wq_du.weight")->device)
              place(t, *device);
          }
      }
      return result;
    }

    // One position: token [1] at position [1], whose slot in a sliding
    // layer's cache is ring_slot [1], position % ring(). slots [conv] holds
    // the conv slot of this position and of each earlier one, newest first,
    // and valid [conv] is 1 for the slots of positions that exist. Returns
    // the logits [vocab], then the new value of each tensor of state.
    TensorList step(const T &token, const T &position, const T &ring_slot, const T &slots, const T &valid,
                    const TensorList &state) const
    {
      // Constants built while the function is traced live on no device, so
      // the layers placed on a GPU compute their own rather than read the CPU's.
      Step s{position, slots, reshape(valid, {c.conv, 1}), state, TensorList(state.size())};
      s.experts = arange(c.experts);
      s.ranks = reshape(arange(c.top_k), {c.top_k, 1});
      s.negative_infinity = tensor({1}, {-std::numeric_limits<float>::infinity()});
      const auto reach = [&](int length, const T &slot, const T &back, const T &holds)
      {
        return Reach{length, slot, holds, less(back, tensor(float(c.rel_extent) - 0.5f)),
                     clamp(back, 0, float(c.rel_extent - 1))};
      };
      const auto back = position - arange(context);
      s.full = reach(context, position, back, less(tensor(-0.5f), back));
      // The entry n slots behind this position's holds the position n steps
      // back, once that position exists.
      const auto behind = ring_slot - arange(ring());
      const auto steps = behind + tensor(float(ring())) * less(behind, tensor(-0.5f));
      s.sliding = reach(ring(), ring_slot, steps, less(steps, position + tensor(0.5f)));
      s.log_scale = tensor(1.0f) + tensor(c.log_alpha) *
                                       log(maximum((position + tensor(1.0f)) / tensor(c.log_floor), tensor(1.0f)));

      auto h = reshape(nn::rms_norm(gather(weight("model.llm.embed.weight"), token), {c.hidden},
                                    weight("model.llm.embed_norm.weight"), c.eps),
                       {c.hidden});
      std::vector<T> blocks;
      for (int layer = 0; layer < c.loop_begin; ++layer)
        h = decoder_layer(layer, 0, h, blocks, nullptr, s);
      const auto before_loop = h;
      const auto blocks_before_loop = blocks;
      for (int layer = c.loop_begin; layer < c.loop_end; ++layer)
        h = decoder_layer(layer, 0, h, blocks, nullptr, s);
      for (int pass = 1; pass < c.passes; ++pass)
      {
        // A later pass restarts from the state before the loop and reads
        // messages from the blocks of the pass before, less the block that
        // pass opened with, which holds the state before the loop.
        const std::vector<T> previous(blocks.begin() + blocks_before_loop.size() + 1, blocks.end());
        const auto previous_h = h;
        h = before_loop, blocks = blocks_before_loop;
        for (int layer = c.loop_begin; layer < c.loop_end; ++layer)
          h = decoder_layer(layer, pass, h, blocks,
                            mix(previous, previous_h, message_queries(layer - c.loop_begin)), s);
      }
      for (int layer = c.loop_end; layer < c.layers; ++layer)
        h = decoder_layer(layer, 0, h, blocks, nullptr, s);
      h = nn::rms_norm(reshape(mix(blocks, h, reshape(weight("model.llm.attn_res.output_query"), {1, c.hidden})),
                               {c.hidden}),
                       {c.hidden}, weight("model.llm.norm.weight"), c.eps);
      // The unembedding is padded to 201024 rows; the vocabulary is shorter.
      const auto logits = slice(row(h, "model.llm.unembed.weight"), 0, 0, c.vocab);
      TensorList result{softcap(logits, c.logit_softcap)};
      result.insert(result.end(), s.next.begin(), s.next.end());
      return result;
    }

    const Config &config() const { return c; }
    // A sliding layer attends to its last window positions, so it keeps that
    // many, position p in slot p % ring().
    int ring() const { return std::min(c.window, context); }

  private:
    const nn::StateDict &w;
    Config c;
    int context;
    std::map<std::string, T> expert_factor;

    // What a layer's attention reads of its key and value cache: the slot
    // this position is written to, which of the length entries hold a
    // position it attends to, and how far back each is, which picks its
    // relative bias up to rel_extent positions back.
    struct Reach
    {
      int length;
      T slot, holds, in_extent, back;
    };

    struct Step
    {
      T position, slots, valid;
      const TensorList &state;
      TensorList next;
      Reach full, sliding;
      T log_scale, experts, ranks, negative_infinity;
    };

    static std::string prefix(int layer) { return "model.llm.layers." + std::to_string(layer) + "."; }

    T weight(const std::string &name) const
    {
      if (auto it = w.find(name); it != w.end())
        return it->second;
      throw std::runtime_error("the checkpoint has no " + name);
    }
    // Hugging Face stores a linear layer's weight as [out, in].
    T row(const T &x, const std::string &name) const { return sum(weight(name) * x, {1}); }
    T norm(const T &x, const std::string &name) const
    {
      return nn::rms_norm(x, {c.hidden}, weight(name), c.eps);
    }
    T unweighted_norm(const T &x) const { return nn::rms_norm(x, {x->shape.back()}, nullptr, c.eps); }
    static T softcap(const T &x, float cap) { return tanh(x / tensor(cap)) * tensor(cap); }
    // Scales each row down to length threshold when it is longer.
    static T l2_clip(const T &x, float threshold)
    {
      const auto length = sqrt(sum(x * x, {int(x->shape.size()) - 1}, true));
      return x * minimum(tensor(threshold) / (length + tensor(1e-6f)), tensor(1.0f));
    }

    // Learned queries [n, hidden] attend over the normalized blocks and the
    // block in progress, as BlockAttentionResidual does: [n, hidden].
    T mix(const std::vector<T> &blocks, const T &partial, const T &queries) const
    {
      std::vector<T> all = blocks;
      all.push_back(partial);
      const auto values = unweighted_norm(stack(all, 0));
      const auto scores = matmul(queries, transpose(values)) * tensor(1.0f / std::sqrt(float(c.hidden)));
      return matmul(nn::softmax(scores, -1), values);
    }

    // The query, key, value and MLP message queries of a loop layer [4, hidden].
    T message_queries(int loop_layer) const
    {
      const auto queries = weight("model.llm.middle_cycle_cross_pass_queries");
      const auto kv = weight("model.llm.middle_cycle_cross_pass_kv_queries");
      const int i = 2 * loop_layer;
      return concat({slice(queries, 0, i, i + 1), slice(kv, 0, i, i + 2), slice(queries, 0, i + 1, i + 2)}, 0);
    }

    // (1 - forget) * h + gain * message, both gates tanh of a rank-64 map.
    T message_gate(const std::string &p, const T &h, const T &message) const
    {
      const auto g = row(concat({unweighted_norm(h), unweighted_norm(message)}, 0), p + "down_weight");
      return (tensor(1.0f) - tanh(row(g, p + "forget_weight"))) * h + tanh(row(g, p + "gain_weight")) * message;
    }

    // The conv inputs of this position and the ones before, newest first
    // [conv, n], zero before the first position. Writes x into its slot.
    T window(const T &x, int cache, int index, Step &s) const
    {
      const size_t at = size_t(cache) * states_per_cache + index;
      const int n = x->shape[0];
      s.next[at] = scatter(s.state[at], slice(s.slots, 0, 0, 1), reshape(x, {1, n}), 0);
      return gather(s.next[at], s.slots, 0) * s.valid;
    }

    // ShortConvolution: a causal depthwise convolution over the last conv
    // inputs, whose torch weight [n, 1, conv] puts the newest tap last, then
    // (convolution + x) / sqrt(conv + 1).
    T short_conv(const T &x, const std::string &name, int cache, int index, Step &s) const
    {
      const int n = x->shape[0];
      const auto taps = reshape(weight(name), {n, c.conv});
      std::vector<T> newest_first;
      for (int lag = 0; lag < c.conv; ++lag)
        newest_first.push_back(slice(taps, 1, c.conv - 1 - lag, c.conv - lag));
      const auto mixed = sum(window(x, cache, index, s) * transpose(concat(newest_first, 1)), {0});
      return (mixed + x) / tensor(std::sqrt(float(c.conv + 1)));
    }

    // DynamicShortConvolution: per-channel taps static_w [conv, n] plus taps
    // per key/value head that the layer input dynamic projects, newest first,
    // then (convolution + x) / sqrt(2 conv + 1).
    T dynamic_conv(const T &x, const T &dynamic, const std::string &p, int cache, int index, Step &s) const
    {
      const int n = x->shape[0], d = n / c.kv_heads;
      const auto per_head = reshape(row(dynamic, p + "weight_proj"), {c.kv_heads, 1, c.conv});
      const auto taps = reshape(transpose(weight(p + "static_w")), {c.kv_heads, d, c.conv}) + per_head;
      const auto inputs = reshape(transpose(window(x, cache, index, s)), {c.kv_heads, d, c.conv});
      return (reshape(sum(inputs * taps, {2}), {n}) + x) / tensor(std::sqrt(float(2 * c.conv + 1)));
    }

    T attention(int layer, int cache, const T &xq, const T &xk, const T &xv, Step &s) const
    {
      const std::string p = prefix(layer) + "attn.";
      const bool full = !c.sliding.contains(layer);
      const int d = c.head_dim, group = c.heads / c.kv_heads;
      auto q = l2_clip(reshape(row(xq, p + "wq_du.weight"), {c.heads, d}) * weight(p + "q_l2_clip.scale"), c.qk_clip);
      auto relative = l2_clip(reshape(row(xq, p + "wr_du.weight"), {c.heads, c.d_rel}) *
                                  weight(p + "rel_l2_clip.scale"),
                              c.rel_clip);
      if (full)
        q = q * s.log_scale, relative = relative * s.log_scale;
      auto project = [&](const T &x, const char *kind, int index)
      {
        const auto linear = row(x, p + "w" + kind + "_dv.weight");
        const std::string conv = p + kind + "_sconv.";
        return full ? dynamic_conv(linear, x, conv, cache, index, s) : short_conv(linear, conv + "weight", cache, index, s);
      };
      const auto k = l2_clip(reshape(project(xk, "k", 2), {c.kv_heads, 1, d}), c.qk_clip);
      const auto v = unweighted_norm(reshape(project(xv, "v", 3), {c.kv_heads, 1, d}));
      const size_t at = size_t(cache) * states_per_cache;
      const Reach &reach = full ? s.full : s.sliding;
      const auto keys = s.next[at] = scatter(s.state[at], reach.slot, k, 1);
      const auto values = s.next[at + 1] = scatter(s.state[at + 1], reach.slot, v, 1);

      const auto scores =
          reshape(matmul(reshape(q, {c.kv_heads, group, d}), transpose(keys)), {c.heads, reach.length}) *
          tensor(1.0f / std::sqrt(float(d)));
      // The bias a head's relative state picks from the profiles in proj, by
      // how far back each key is, and zero from rel_extent back.
      const auto profiles = matmul(relative, weight(p + "rel_logits_proj.proj"));
      const auto bias = gather(profiles, reach.back, 1) * reach.in_extent;
      const auto logits = where(reach.holds, scores + bias, s.negative_infinity);
      // Each head's sink is one more logit with a zero value.
      const auto sinks = reshape(row(xq, p + "attn_sink_proj.weight"), {c.heads, 1});
      const auto weights = slice(nn::softmax(concat({logits, sinks}, 1), 1), 1, 0, reach.length);
      const auto o = reshape(matmul(reshape(weights, {c.kv_heads, group, reach.length}), values), {c.heads * d});
      return row(o * nn::sigmoid(row(xq, p + "gate_attn.weight")), p + "wo_ud.weight");
    }

    // The rows of the chosen experts' weight [top_k, out, in] times x, which
    // is [in] or one row per expert [top_k, in]: [top_k, out].
    T expert_rows(const std::string &name, const T &ids, const T &x) const
    {
      const auto codes = gather(weight(name), ids), scales = gather(weight(name + "_scale"), ids);
      const auto factor = expert_factor.find(name);
      const bool nvfp4 = factor != expert_factor.end();
      const auto values = nn::dequantize(codes, scales, nullptr, nvfp4 ? 16 : 32);
      const auto rows = sum(values * (x->shape.size() == 1 ? x : reshape(x, {c.top_k, 1, x->shape[1]})), {2});
      return nvfp4 ? rows * reshape(gather(factor->second, ids), {c.top_k, 1}) : rows;
    }

    T experts(int layer, const T &x, const Step &s) const
    {
      const std::string p = prefix(layer) + "mlp.";
      const auto scores = nn::sigmoid(row(x, p + "gate.weight"));
      // torch.topk of the biased scores: an expert's rank counts the experts
      // above it, ties going to the lower index.
      const auto biased = scores + weight(p + "gate.bias");
      const auto e = reshape(biased, {c.experts, 1}), f = reshape(biased, {1, c.experts});
      const auto earlier = less(reshape(s.experts, {1, c.experts}), reshape(s.experts, {c.experts, 1}));
      const auto rank = sum(less(e, f) + equal(e, f) * earlier, {1});
      const auto ids = sum(s.experts * equal(reshape(rank, {1, c.experts}), s.ranks), {1});
      const auto chosen = gather(scores, ids);
      const auto weights = chosen / (sum(chosen) + tensor(1e-20f)) * tensor(c.route_scale);

      // The checkpoint interleaves w13's rows: gate, up, gate, up, ...
      const auto gate_up = reshape(expert_rows(p + "experts.w13_weight", ids, x), {c.top_k, c.intermediate, 2});
      const auto gate = reshape(slice(gate_up, 2, 0, 1), {c.top_k, c.intermediate});
      const auto up = reshape(slice(gate_up, 2, 1, 2), {c.top_k, c.intermediate});
      const auto activation = softcap(gate, c.gate_softcap) * nn::sigmoid(gate) * softcap(up, c.up_softcap);
      const auto down = expert_rows(p + "experts.w2_weight", ids, activation);
      return sum(down * reshape(weights, {c.top_k, 1}), {0});
    }

    // One decoder layer at one position. blocks holds the finished residual
    // blocks; h is the input, which opens a new block at a block boundary.
    // messages [4, hidden] gate the query, key, value and MLP inputs in the
    // later passes of a loop layer.
    T decoder_layer(int layer, int pass, const T &h, std::vector<T> &blocks, const T &messages, Step &s) const
    {
      const std::string p = prefix(layer);
      const int cache = c.cache_layer(layer, pass);
      auto message = [&](int i) { return reshape(slice(messages, 0, i, i + 1), {c.hidden}); };
      auto gated = [&](const char *name, int i, const T &x)
      { return messages ? message_gate(p + "controllers." + name + ".", x, message(i)) : x; };
      T xq, xk, xv;
      if (c.sliding.contains(layer))
      {
        const auto input =
            layer == 0 ? h
                       : reshape(mix(blocks, h, reshape(weight("model.llm.attn_res.attn_queries." +
                                                               std::to_string(layer - 1)),
                                                        {1, c.hidden})),
                                 {c.hidden});
        xq = norm(gated("attn", 0, input), p + "attn_norm.weight");
        xk = messages ? norm(gated("k", 1, input), p + "attn_norm.weight") : xq;
        xv = messages ? norm(gated("v", 2, input), p + "attn_norm.weight") : xq;
      }
      else
      {
        const auto inputs = mix(blocks, h, weight("model.llm.attn_res.attn_queries." + std::to_string(layer - 1)));
        auto input = [&](int i) { return reshape(slice(inputs, 0, i, i + 1), {c.hidden}); };
        xq = norm(gated("attn", 0, input(0)), p + "q_input_norm.weight");
        xk = norm(gated("k", 1, input(1)), p + "k_input_norm.weight");
        xv = norm(gated("v", 2, input(2)), p + "v_input_norm.weight");
      }
      const auto attended = short_conv(attention(layer, cache, xq, xk, xv, s), p + "attn_sconv.weight", cache, 4, s);
      T residual = attended;
      if (layer % c.block == 0)
        blocks.push_back(h);
      else
        residual = h + attended;
      const auto mlp_input = gated(
          "mlp", 3,
          reshape(mix(blocks, residual, reshape(weight("model.llm.attn_res.mlp_queries." + std::to_string(layer)),
                                                {1, c.hidden})),
                  {c.hidden}));
      const auto out = experts(layer, norm(mlp_input, p + "mlp_norm.weight"), s);
      return residual + short_conv(out, p + "mlp_sconv.weight", cache, 5, s);
    }
  };

  // Decodes a transcript one position at a time, keeping each position's keys,
  // values and conv inputs in the function's resident state. A transcript
  // that extends the last one continues from it; any other starts over, since
  // a conv slot only holds the last positions.
  class Session
  {
  public:
    Session(const Model &model, int context, const CompileOptions &options)
        : context(context), conv(model.config().conv), ring(model.ring()), step(make_step(model, options)),
          logits(zeros({model.config().vocab}))
    {
      step.compile({{1}, {1}, {1}, {conv}, {conv}});
    }

    std::vector<float> next(const std::vector<int> &ids)
    {
      if (ids.empty() || ids.size() > size_t(context))
        throw std::invalid_argument("inkling: the transcript is empty or outgrows the context");
      if (ids.size() < cached.size() || !std::equal(cached.begin(), cached.end(), ids.begin()))
        cached.clear();
      if (cached.size() == ids.size())
        return last;
      for (size_t at = cached.size(); at < ids.size(); ++at)
      {
        std::vector<float> slots(conv), valid(conv);
        for (int lag = 0; lag < conv; ++lag)
          slots[lag] = float((int(at) - lag + conv) % conv), valid[lag] = int(at) >= lag;
        step.call_into({tensor({1}, {float(ids[at])}), tensor({1}, {float(at)}), tensor({1}, {float(at % ring)}),
                        tensor({conv}, slots), tensor({conv}, valid)},
                       {logits});
        cached.push_back(ids[at]);
      }
      const auto values = std::as_const(*logits).values();
      return last = {values.begin(), values.end()};
    }

  private:
    int context, conv, ring;
    TensorList state;
    CompiledFunction step;
    T logits;
    std::vector<int> cached;
    std::vector<float> last;

    CompiledFunction make_step(const Model &model, const CompileOptions &options)
    {
      state = model.state();
      FunctionOptions function = options;
      function.write_back = state;
      function.resident = true;
      return jit([&model, state = state](const TensorList &in)
                 { return model.step(in[0], in[1], in[2], in[3], in[4], state); },
                 function);
    }
  };
}

#endif
