// Chat with SmolLM2-Instruct in the terminal.
//
// smollm_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T]
//                       [--top-k K] [--max-tokens N] [--seed S] [--system TEXT]
//
// MODEL_DIR holds the files of a SmolLM2 instruct model, such as
// https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct: config.json,
// model.safetensors, vocab.json and merges.txt. SmolLM2 is a Llama model
// (RMSNorm, rotary positions, grouped-query attention, SwiGLU) trained to
// follow its chat template:
//
//   <|im_start|>system\nTEXT<|im_end|>\n
//   <|im_start|>user\nMESSAGE<|im_end|>\n
//   <|im_start|>assistant\nREPLY<|im_end|>\n ...
//
// Each line you type becomes a user turn, and the reply streams one sampled
// token at a time until <|im_end|> (or <|endoftext|>) or --max-tokens. An empty line or the end
// of input quits.
//
// The forward pass is compiled once for a fixed context of N tokens (default
// 512) and returns the logits after the last real token; shorter transcripts
// are padded at the end. When a conversation outgrows the context, its oldest
// turns are dropped and the system prompt stays; a reply stops early when the
// system prompt, the message, and the reply alone fill it. Without a device flag it uses
// WebGPU when Dawn loads, else CUDA when available, else the CPU.
//
// `intellect export examples/webgpu/smollm_chat.cpp MODEL_DIR -o examples/webgpu/out/smollm-chat`
// writes the same forward pass for the browser instead, with the chat page in
// examples/webgpu/smollm_chat/; serve the folder (python -m http.server) and
// open it.
#include "gpt2.hpp"
#include <chrono>
#include <cstdio>
#include <deque>
#include <iostream>

namespace
{
  using gpt2::T;
  using gpt2::weight;

  struct Config
  {
    int width, layers, heads, kv_heads, head_dim;
    float eps, theta;
  };

  Config read_config(const std::filesystem::path &dir)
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
  std::vector<int> encode(gpt2::Tokenizer &tokenizer, const std::string &text)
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

  // Logits [1, vocab] after token `last` of `tokens` [context].
  T logits(const nn::StateDict &w, const Config &c, const T &tokens, const T &last, int context)
  {
    const int d = c.head_dim, half = d / 2, group = c.heads / c.kv_heads;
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
    auto rope_cos = tensor({context, d}, cos), rope_sin = tensor({context, d}, sin);
    std::vector<float> mask(size_t(context) * context, 0.0f);
    for (int i = 0; i < context; ++i)
      for (int j = i + 1; j < context; ++j)
        mask[size_t(i) * context + j] = -std::numeric_limits<float>::infinity();
    auto causal = tensor({context, context}, mask);
    auto scale = tensor(1.0f / std::sqrt(float(d)));

    auto norm = [&](const T &x, const std::string &name)
    { return nn::rms_norm(x, {c.width}, weight(w, name), c.eps); };
    // Hugging Face stores a linear layer's weight as [out, in].
    auto linear = [&](const T &x, const std::string &name) { return matmul(x, transpose(weight(w, name))); };
    // [context, heads * d] -> [heads, context, d], rotated.
    auto rotate = [&](const T &x, int heads)
    {
      auto h = permute(reshape(x, {context, heads, d}), {1, 0, 2});
      auto turned = concat({tensor(-1.0f) * slice(h, 2, half, d), slice(h, 2, 0, half)}, 2);
      return h * rope_cos + turned * rope_sin;
    };

    auto embed = weight(w, "model.embed_tokens.weight");
    auto h = gather(embed, tokens);
    for (int layer = 0; layer < c.layers; ++layer)
    {
      const std::string p = "model.layers." + std::to_string(layer) + ".";
      auto x = norm(h, p + "input_layernorm.weight");
      // Each key and value head serves `group` query heads: lay those query
      // heads end to end so one batched matmul per key head covers them.
      auto q = reshape(rotate(linear(x, p + "self_attn.q_proj.weight"), c.heads), {c.kv_heads, group * context, d});
      auto k = rotate(linear(x, p + "self_attn.k_proj.weight"), c.kv_heads);
      auto v = permute(reshape(linear(x, p + "self_attn.v_proj.weight"), {context, c.kv_heads, d}), {1, 0, 2});
      auto scores = reshape(matmul(q, transpose(k)) * scale, {c.kv_heads, group, context, context}) + causal;
      auto attention = reshape(nn::softmax(scores), {c.kv_heads, group * context, context});
      auto o = reshape(permute(reshape(matmul(attention, v), {c.heads, context, d}), {1, 0, 2}),
                       {context, c.heads * d});
      h = h + linear(o, p + "self_attn.o_proj.weight");
      x = norm(h, p + "post_attention_layernorm.weight");
      auto m = nn::silu(linear(x, p + "mlp.gate_proj.weight")) * linear(x, p + "mlp.up_proj.weight");
      h = h + linear(m, p + "mlp.down_proj.weight");
    }
    // SmolLM2 ties the output projection to the token embedding.
    return matmul(gather(norm(h, "model.norm.weight"), last), transpose(embed));
  }
} // namespace

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: smollm_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T] "
                        "[--top-k K] [--max-tokens N] [--seed S] [--system TEXT]";
    Device device = webgpu_availability().available        ? Device::webgpu()
                    : CudaJitKernel::availability().available ? Device::cuda()
                                                              : Device::cpu();
    // SmolLM2's model card suggests a low temperature.
    int context = 512, top_k = 40, max_tokens = 256;
    float temperature = 0.2f;
    unsigned seed = std::random_device{}();
    // The system turn SmolLM2's chat template adds when a chat has none.
    std::string system = "You are a helpful AI assistant named SmolLM, trained by Hugging Face";
    std::filesystem::path dir;
    auto value = [&](int &i)
    {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(argv[i]) + " needs a value");
      return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i)
    {
      std::string arg = argv[i];
      if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--context")
        context = std::stoi(value(i));
      else if (arg == "--temperature")
        temperature = std::stof(value(i));
      else if (arg == "--top-k")
        top_k = std::stoi(value(i));
      else if (arg == "--max-tokens")
        max_tokens = std::stoi(value(i));
      else if (arg == "--seed")
        seed = unsigned(std::stoul(value(i)));
      else if (arg == "--system")
        system = value(i);
      else if (arg == "--help")
      {
        std::cout << usage << '\n';
        return 0;
      }
      else if (dir.empty())
        dir = arg;
      else
        throw std::runtime_error(usage);
    }
    if (dir.empty() || context < 2 || top_k < 1 || max_tokens < 1 || temperature < 0)
      throw std::runtime_error(usage);

    const Config config = read_config(dir);
    gpt2::Tokenizer tokenizer(dir);
    auto weights = nn::load(dir / "model.safetensors");
    auto tokens = zeros({context});
    auto last = zeros({1});
    auto logits = ::logits(weights, config, tokens, last, context);
    if (const auto out = webgpu_export_directory(); !out.empty())
    {
      export_webgpu(generate(logits, {genType::WGSL, "smollm"}), out, {{"tokens", tokens}, {"last", last}});
      namespace fs = std::filesystem;
      const auto examples = fs::path(__FILE__).parent_path();
      for (const auto &page : fs::directory_iterator(examples / "smollm_chat"))
        fs::copy_file(page.path(), out / page.path().filename(), fs::copy_options::overwrite_existing);
      // The page runs GPT-2's tokenizer, as this program does.
      fs::copy_file(examples / "gpt2_chat" / "tokenizer.js", out / "tokenizer.js", fs::copy_options::overwrite_existing);
      for (const char *file : {"vocab.json", "merges.txt"})
        fs::copy_file(dir / file, out / file, fs::copy_options::overwrite_existing);
      std::cout << "Exported SmolLM2 for the browser, context " << context << '\n';
      return 0;
    }
    const char *target = device.kind() == Device::Kind::CUDA     ? "CUDA"
                         : device.kind() == Device::Kind::WebGPU ? "WebGPU"
                                                                 : "the CPU";
    std::cout << "Compiling SmolLM2 for " << target << ", context " << context << "..." << std::endl;
    CompileOptions options{device};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "smollm";
    auto kernel = Kernel::compile(logits, options);

    const int im_start = tokenizer.id("<|im_start|>"), im_end = tokenizer.id("<|im_end|>"),
              end_of_text = tokenizer.id("<|endoftext|>");
    auto turn = [&](const std::string &role, const std::string &text, bool closed)
    {
      std::vector<int> ids{im_start};
      for (int id : encode(tokenizer, role + "\n" + text))
        ids.push_back(id);
      if (closed)
        for (int id : std::vector<int>{im_end, encode(tokenizer, "\n")[0]})
          ids.push_back(id);
      return ids;
    };
    const std::vector<int> system_turn = turn("system", system, true);
    std::deque<std::vector<int>> turns;
    std::mt19937 rng(seed);
    std::cout << "Type a message and press Enter; an empty line quits.\n> " << std::flush;
    for (std::string line; std::getline(std::cin, line); std::cout << "> " << std::flush)
    {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      // PowerShell starts piped text with a UTF-8 byte order mark.
      if (line.starts_with("\xEF\xBB\xBF"))
        line.erase(0, 3);
      if (line.empty())
        break;
      turns.push_back(turn("user", line, true));
      turns.push_back(turn("assistant", "", false));
      const auto start = std::chrono::steady_clock::now();
      int generated = 0;
      for (; generated < max_tokens; ++generated)
      {
        auto length = [&]
        {
          size_t n = system_turn.size();
          for (const auto &t : turns)
            n += t.size();
          return n;
        };
        // Drop whole old turns, never the system prompt or the reply in progress.
        while (length() > size_t(context) && turns.size() > 2)
          turns.pop_front();
        if (length() > size_t(context))
          break;
        auto values = tokens->values();
        std::fill(values.begin(), values.end(), 0.0f);
        size_t at = 0;
        for (int id : system_turn)
          values[at++] = float(id);
        for (const auto &t : turns)
          for (int id : t)
            values[at++] = float(id);
        last->values()[0] = float(at - 1);
        const int next = gpt2::sample(kernel.run(), temperature, top_k, rng);
        if (next == im_end || next == end_of_text)
          break;
        turns.back().push_back(next);
        const std::string text = tokenizer.decode(next);
        std::cout << text << std::flush;
      }
      for (int id : std::vector<int>{im_end, encode(tokenizer, "\n")[0]})
        turns.back().push_back(id);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      char rate[64];
      std::snprintf(rate, sizeof rate, "  (%d tokens, %.1f tokens/s)", generated, generated / seconds);
      std::cout << '\n' << rate << '\n';
    }
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "smollm_chat: " << e.what() << '\n';
    return 1;
  }
}
