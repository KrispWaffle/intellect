// Show GPT-2's next-token probabilities for a prompt.
//
// gpt2 MODEL_DIR [--cpu|--cuda] [--context N] [--top K] [PROMPT...]
//
// MODEL_DIR holds model.safetensors, vocab.json and merges.txt from
// https://huggingface.co/openai-community/gpt2 (gpt2-medium, -large and -xl
// load too). Without a prompt, each line read from stdin is one prompt, until
// an empty line or the end of input.
//
// The graph is compiled once for a fixed context of N tokens (default 64). A
// shorter prompt is padded at the end, which causal attention keeps out of the
// earlier positions; a longer one keeps its last N tokens.
//
// The tokenizer is GPT-2's byte-level BPE. Its pre-tokenizer classifies ASCII
// exactly but counts every non-ASCII character as a letter, so text outside
// ASCII can split differently from GPT-2's own tokenizer.
#include "intellect.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
  using T = std::shared_ptr<Tensor>;

  std::string read_file(const std::filesystem::path &path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
  }

  void append_utf8(std::string &out, int c)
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
      // Each byte maps to one printable character: printable Latin-1 bytes to
      // themselves, the rest to 256, 257, ... in byte order.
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

  private:
    std::string byte_symbol[256];
    std::map<std::string, char> symbol_byte;
    std::unordered_map<std::string, int> encoder, ranks;
    std::vector<std::string> decoder;
    std::unordered_map<std::string, std::vector<int>> cache;

    static bool space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
    static bool digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool letter(unsigned char c) { return std::isalpha(c) || c >= 0x80; }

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
          if (letter(c))
            end = run(j, letter);
          else if (digit(c))
            end = run(j, digit);
          else if (!space(c))
            end = run(j, [](unsigned char x) { return !space(x) && !letter(x) && !digit(x); });
          else
          {
            // Whitespace: leave the last character of a run for the next word.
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
        // Merge every occurrence of the best pair, left to right.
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

  T weight(const nn::StateDict &state, const std::string &name)
  {
    auto it = state.find(name);
    if (it == state.end())
      throw std::runtime_error("model.safetensors has no " + name);
    return it->second;
  }

  // Columns [begin, begin + width) of a row-major [rows, cols] tensor, or of a
  // [cols] bias when rows is 1.
  T columns(const T &t, int rows, int begin, int width)
  {
    int cols = t->shape.back();
    auto source = t->values();
    std::vector<float> out(size_t(rows) * width);
    for (int r = 0; r < rows; ++r)
      std::copy_n(source.begin() + size_t(r) * cols + begin, width, out.begin() + size_t(r) * width);
    return rows == 1 ? tensor({width}, out) : tensor({rows, width}, out);
  }

  // GPT-2's forward pass over `tokens` [context], returning the next-token
  // probabilities after position `last` [1].
  T gpt2(const nn::StateDict &w, const T &tokens, const T &last, int context)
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
      // [context, width] -> [heads, context, head_dim]
      auto project = [&](int i)
      {
        auto x = linear(a, columns(qkv_w, width, i * width, width), columns(qkv_b, 1, i * width, width));
        return x->reshape({context, heads, head_dim})->permute({1, 0, 2});
      };
      auto q = project(0), k = project(1), v = project(2);
      auto attention = nn::softmax(matmul(q, k->transpose()) / scale + causal);
      auto o = matmul(attention, v)->permute({1, 0, 2})->reshape({context, width});
      h = h + linear(o, weight(w, p + "attn.c_proj.weight"), weight(w, p + "attn.c_proj.bias"));
      auto m = nn::gelu_tanh(linear(norm(h, p + "ln_2"), weight(w, p + "mlp.c_fc.weight"),
                                    weight(w, p + "mlp.c_fc.bias")));
      h = h + linear(m, weight(w, p + "mlp.c_proj.weight"), weight(w, p + "mlp.c_proj.bias"));
    }
    // Only the last prompt position predicts the next token; the output
    // projection is tied to the token embedding.
    auto final = gather(norm(h, "ln_f"), last);
    return nn::softmax(matmul(final, wte->transpose()));
  }

  std::string printable(const std::string &bytes)
  {
    std::string out = "\"";
    for (unsigned char c : bytes)
    {
      if (c == '\n')
        out += "\\n";
      else if (c == '"' || c == '\\')
        out += '\\', out += char(c);
      else if (c >= 0x20 && c < 0x7F)
        out += char(c);
      else
      {
        char hex[8];
        std::snprintf(hex, sizeof hex, "\\x%02X", c);
        out += hex;
      }
    }
    return out + "\"";
  }
} // namespace

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: gpt2 MODEL_DIR [--cpu|--cuda] [--context N] [--top K] [PROMPT...]";
    bool cuda = CudaJitKernel::availability().available;
    int context = 64, top = 10;
    std::filesystem::path dir;
    std::string prompt;
    auto number = [&](int &i)
    {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(argv[i]) + " needs a value");
      int n = std::stoi(argv[++i]);
      if (n < 1)
        throw std::runtime_error(std::string(argv[i - 1]) + " must be positive");
      return n;
    };
    for (int i = 1; i < argc; ++i)
    {
      std::string arg = argv[i];
      if (arg == "--cpu")
        cuda = false;
      else if (arg == "--cuda")
        cuda = true;
      else if (arg == "--context")
        context = number(i);
      else if (arg == "--top")
        top = number(i);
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
    if (dir.empty())
      throw std::runtime_error(usage);

    Tokenizer tokenizer(dir);
    auto weights = nn::load(dir / "model.safetensors");
    const int max_context = weight(weights, "wpe.weight")->shape[0];
    if (context > max_context)
      throw std::runtime_error("--context must be at most " + std::to_string(max_context));
    auto tokens = zeros({context});
    auto last = zeros({1});
    auto probabilities = gpt2(weights, tokens, last, context);
    const int vocab = probabilities->shape.back();
    if (vocab != tokenizer.vocab_size())
      throw std::runtime_error("vocab.json and model.safetensors disagree on the vocabulary size");

    CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
    // Default matches Baseline bit for bit and adds tiled matmuls and row groups.
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;
    std::cout << "Compiling GPT-2 for " << (cuda ? "CUDA" : "the CPU") << ", context "
              << context << "..." << std::endl;
    auto kernel = Kernel::compile(probabilities, options);

    auto show = [&](const std::string &text)
    {
      auto ids = tokenizer.encode(text);
      if (int(ids.size()) > context)
      {
        std::cout << "(keeping the last " << context << " of " << ids.size() << " tokens)\n";
        ids.erase(ids.begin(), ids.end() - context);
      }
      auto values = tokens->values();
      std::fill(values.begin(), values.end(), 0.0f);
      std::transform(ids.begin(), ids.end(), values.begin(), [](int id) { return float(id); });
      last->values()[0] = float(ids.size() - 1);
      auto p = kernel.run();
      std::vector<int> order(vocab);
      std::iota(order.begin(), order.end(), 0);
      int k = std::min(top, vocab);
      std::partial_sort(order.begin(), order.begin() + k, order.end(),
                        [&](int a, int b) { return p[a] > p[b]; });
      std::cout << ids.size() << " tokens:";
      for (int id : ids)
        std::cout << ' ' << printable(tokenizer.decode(id));
      std::cout << '\n';
      for (int r = 0; r < k; ++r)
      {
        int id = order[r];
        std::string name = printable(tokenizer.decode(id));
        char percent[16];
        std::snprintf(percent, sizeof percent, "%7.3f%%", 100.0 * p[id]);
        // Bars are relative to the most likely token.
        std::cout << "  " << percent << "  " << name << std::string(std::max(1, 16 - int(name.size())), ' ')
                  << std::string(size_t(std::lround(30 * p[id] / p[order[0]])), '#') << '\n';
      }
      std::cout << std::flush;
    };

    if (!prompt.empty())
      show(prompt);
    else
    {
      // An empty line quits, so the program exits normally and VIZ=1 or
      // `intellect --viz` can show the trace; Ctrl+C would kill it first.
      std::cout << "Type a prompt and press Enter; an empty line quits.\n> " << std::flush;
      for (std::string line; std::getline(std::cin, line); std::cout << "> " << std::flush)
      {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        // PowerShell starts piped text with a UTF-8 byte order mark.
        if (line.starts_with("\xEF\xBB\xBF"))
          line.erase(0, 3);
        if (line.empty())
          break;
        show(line);
      }
    }
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "gpt2: " << e.what() << '\n';
    return 1;
  }
}
