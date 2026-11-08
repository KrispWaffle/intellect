// Show GPT-2's next-token probabilities for a prompt.
//
// gpt2 MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--top K] [PROMPT...]
//
// MODEL_DIR holds model.safetensors, vocab.json and merges.txt from
// https://huggingface.co/openai-community/gpt2 (gpt2-medium, -large and -xl
// load too). Without a prompt, each line read from stdin is one prompt, until
// an empty line or the end of input.
//
// The graph is compiled once for a fixed context of N tokens (default 64). A
// shorter prompt is padded at the end, which causal attention keeps out of the
// earlier positions; a longer one keeps its last N tokens.
#include "gpt2.hpp"
#include <cstdio>
#include <iostream>

namespace
{
  using T = std::shared_ptr<Tensor>;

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
    const char *usage = "usage: gpt2 MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--top K] [PROMPT...]";
    Device device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();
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
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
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

    gpt2::Tokenizer tokenizer(dir);
    auto weights = nn::load(dir / "model.safetensors");
    const int max_context = gpt2::weight(weights, "wpe.weight")->shape[0];
    if (context > max_context)
      throw std::runtime_error("--context must be at most " + std::to_string(max_context));
    auto tokens = zeros({context});
    auto last = zeros({1});
    auto probabilities = nn::softmax(gpt2::logits(weights, tokens, last, context));
    const int vocab = probabilities->shape.back();
    if (vocab != tokenizer.vocab_size())
      throw std::runtime_error("vocab.json and model.safetensors disagree on the vocabulary size");

    CompileOptions options{device};
    // Default matches Baseline bit for bit and adds tiled matmuls and row groups.
    options.graph = GraphCompileOptions{};
    options.graph->schedule = ScheduleMode::Default;
    const char *target = device.kind() == Device::Kind::CUDA     ? "CUDA"
                         : device.kind() == Device::Kind::WebGPU ? "WebGPU"
                                                                 : "the CPU";
    std::cout << "Compiling GPT-2 for " << target << ", context "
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
