// Chat with GPT-2 in the terminal.
//
// gpt2_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T]
//                     [--top-k K] [--max-tokens N] [--seed S]
//
// Each line you type joins a running transcript as "User: <line>", and GPT-2
// continues it after "GPT-2:" one sampled token at a time, streaming each as
// it arrives, until it starts a new line or reaches --max-tokens. GPT-2 is a
// completion model, so this is autocomplete dressed as a chat. An empty line
// or the end of input quits.
//
// The forward pass is compiled once for a fixed context of N tokens (default
// 256) and returns the logits after the last real token; shorter transcripts
// are padded at the end and longer ones keep their last N tokens. Without a
// device flag it uses WebGPU when Dawn loads, else CUDA when available, else
// the CPU. MODEL_DIR is as for gpt2.cpp.
//
// `intellect export examples/gpt2_chat.cpp MODEL_DIR -o gpt2-chat` writes the
// same forward pass for the browser instead, with the chat page in
// examples/gpt2_chat/; serve the folder (python -m http.server) and open it.
#include "gpt2.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>

namespace
{
  // Samples from softmax(logits / temperature) restricted to the top_k most
  // likely tokens; temperature 0 picks the most likely token.
  int sample(const std::vector<float> &logits, float temperature, int top_k, std::mt19937 &rng)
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
} // namespace

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: gpt2_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T] "
                        "[--top-k K] [--max-tokens N] [--seed S]";
    Device device = webgpu_availability().available        ? Device::webgpu()
                    : CudaJitKernel::availability().available ? Device::cuda()
                                                              : Device::cpu();
    int context = 256, top_k = 40, max_tokens = 64;
    float temperature = 0.8f;
    unsigned seed = std::random_device{}();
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

    gpt2::Tokenizer tokenizer(dir);
    auto weights = nn::load(dir / "model.safetensors");
    if (context > gpt2::weight(weights, "wpe.weight")->shape[0])
      throw std::runtime_error("--context is longer than the model's positions");
    auto tokens = zeros({context});
    auto last = zeros({1});
    auto logits = gpt2::logits(weights, tokens, last, context);
    if (const auto out = webgpu_export_directory(); !out.empty())
    {
      GenerateOptions generate_options{genType::WGSL, "gpt2"};
      generate_options.schedule = ScheduleMode::Default;
      export_webgpu(generate(logits, generate_options), out, {{"tokens", tokens}, {"last", last}});
      namespace fs = std::filesystem;
      for (const auto &page : fs::directory_iterator(fs::path(__FILE__).parent_path() / "gpt2_chat"))
        fs::copy_file(page.path(), out / page.path().filename(), fs::copy_options::overwrite_existing);
      for (const char *file : {"vocab.json", "merges.txt"})
        fs::copy_file(dir / file, out / file, fs::copy_options::overwrite_existing);
      std::cout << "Exported GPT-2 for the browser, context " << context << '\n';
      return 0;
    }
    const char *target = device.kind() == Device::Kind::CUDA     ? "CUDA"
                         : device.kind() == Device::Kind::WebGPU ? "WebGPU"
                                                                 : "the CPU";
    std::cout << "Compiling GPT-2 for " << target << ", context " << context << "..." << std::endl;
    CompileOptions options{device};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "gpt2";
    options.graph->schedule = ScheduleMode::Default;
    auto kernel = Kernel::compile(logits, options);

    const int end_of_text = tokenizer.id("<|endoftext|>");
    std::mt19937 rng(seed);
    std::vector<int> transcript;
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
      for (int id : tokenizer.encode((transcript.empty() ? "" : "\n") + ("User: " + line + "\nGPT-2:")))
        transcript.push_back(id);
      std::cout << "GPT-2:" << std::flush;
      const auto start = std::chrono::steady_clock::now();
      int generated = 0;
      for (; generated < max_tokens; ++generated)
      {
        if (int(transcript.size()) > context)
          transcript.erase(transcript.begin(), transcript.end() - context);
        auto values = tokens->values();
        std::fill(values.begin(), values.end(), 0.0f);
        std::transform(transcript.begin(), transcript.end(), values.begin(), [](int id) { return float(id); });
        last->values()[0] = float(transcript.size() - 1);
        const int next = sample(kernel.run(), temperature, top_k, rng);
        const std::string text = tokenizer.decode(next);
        if (next == end_of_text || text.find('\n') != std::string::npos)
          break;
        transcript.push_back(next);
        std::cout << text << std::flush;
      }
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      char rate[64];
      std::snprintf(rate, sizeof rate, "  (%d tokens, %.1f tokens/s)", generated, generated / seconds);
      std::cout << '\n' << rate << '\n';
    }
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "gpt2_chat: " << e.what() << '\n';
    return 1;
  }
}
