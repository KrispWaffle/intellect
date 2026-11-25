// Chats with Inkling-2-Mini: intellect examples/inkling/inkling_chat.cpp MODEL_DIR
// MODEL_DIR holds https://huggingface.co/thinkingmachines/Inkling-2-Mini's
// config.json, tokenizer.json and model-00001-of-00001.safetensors (20 GB).
// The weights run from the mapped file on the CPU, or partly on a GPU with
// --cuda or --webgpu and --gpu-layers; --gpu-head puts the unembedding there
// too.
#include "inkling.hpp"
#include <chrono>
#include <cstdio>
#include <deque>
#include <iostream>
#include <numeric>
#include <random>

namespace
{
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

  // The chat template's reasoning_effort names and the numbers it writes.
  std::string effort_level(const std::string &name)
  {
    const std::map<std::string, std::string> levels{{"none", "0"},   {"minimal", "0.1"}, {"low", "0.2"},
                                                    {"medium", "0.7"}, {"high", "0.9"},    {"max", "0.99"}};
    if (auto it = levels.find(name); it != levels.end())
      return it->second;
    throw std::runtime_error("--effort is none, minimal, low, medium, high or max");
  }
}

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: inkling_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--gpu-layers N|BEGIN:END [--gpu-head]] "
                        "[--context N] [--temperature T] [--top-k K] [--max-tokens N] [--seed S] "
                        "[--effort none|minimal|low|medium|high|max] [--system TEXT] [--prompt TEXT]";
    Device device = Device::cpu();
    int context = 2048, top_k = 64, max_tokens = 1024;
    // generation_config.json samples at temperature 1.
    float temperature = 1.0f;
    unsigned seed = std::random_device{}();
    std::string effort = "none", system, prompt, gpu_layers;
    bool gpu_head = false;
    std::filesystem::path dir;
    auto value = [&](int &i)
    {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(argv[i]) + " needs a value");
      return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--gpu-layers")
        gpu_layers = value(i);
      else if (arg == "--gpu-head")
        gpu_head = true;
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
      else if (arg == "--effort")
        effort = value(i);
      else if (arg == "--system")
        system = value(i);
      else if (arg == "--prompt")
        prompt = value(i);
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
    const std::string level = effort_level(effort);

    const auto config = inkling::Config::read(dir);
    inkling::Tokenizer tokenizer(dir);
    const auto weights = inkling::load(dir);
    if (gpu_head && gpu_layers.empty())
      throw std::runtime_error("--gpu-head goes with --gpu-layers; without it, --cuda or --webgpu runs every layer there");
    if (!gpu_layers.empty())
    {
      if (device == Device::cpu())
        throw std::runtime_error("--gpu-layers needs --cuda or --webgpu");
      inkling::place_layers(weights, config, inkling::parse_layers(gpu_layers, config.layers), device);
      if (gpu_head)
        inkling::place_head(weights, device);
    }
    const inkling::Model model(weights, config, context);
    CompileOptions options{gpu_layers.empty() ? device : Device::cpu()};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "inkling";
    const char *target = device.kind() == Device::Kind::CUDA     ? "CUDA"
                         : device.kind() == Device::Kind::WebGPU ? "WebGPU"
                                                                 : "the CPU";
    std::cout << "Compiling Inkling-2-Mini for " << target;
    if (!gpu_layers.empty())
      std::cout << " (layers " << gpu_layers << " of " << config.layers << (gpu_head ? " and the output head" : "")
                << ", the rest on the CPU)";
    std::cout << ", context " << context << "..." << std::endl;
    const auto compile_start = std::chrono::steady_clock::now();
    inkling::Session session(model, context, options);
    std::printf("Compiled in %.0f s.\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - compile_start).count());

    const int user = tokenizer.special("<|message_user|>"), model_turn = tokenizer.special("<|message_model|>"),
              system_turn = tokenizer.special("<|message_system|>"), text = tokenizer.special("<|content_text|>"),
              thinking = tokenizer.special("<|content_thinking|>"), end = tokenizer.special("<|end_message|>"),
              end_of_turn = tokenizer.special("<|content_model_end_sampling|>");
    auto message = [&](int role, const std::string &content)
    {
      std::vector<int> ids{role, text};
      for (int id : tokenizer.encode(content))
        ids.push_back(id);
      ids.push_back(end);
      return ids;
    };
    // The chat template's system turns: the caller's, then the thinking
    // effort before the first other turn.
    std::vector<int> preamble;
    if (!system.empty())
      preamble = message(system_turn, system);
    for (int id : message(system_turn, "Thinking effort level: " + level))
      preamble.push_back(id);

    std::deque<std::vector<int>> turns;
    std::mt19937 rng(seed);
    auto reply = [&](const std::string &line)
    {
      turns.push_back(message(user, line));
      turns.push_back({});
      const auto start = std::chrono::steady_clock::now();
      int generated = 0;
      bool in_thinking = false;
      for (; generated < max_tokens; ++generated)
      {
        auto length = [&]
        {
          size_t n = preamble.size();
          for (const auto &t : turns)
            n += t.size();
          return n;
        };
        while (length() >= size_t(context) && turns.size() > 2)
          turns.pop_front();
        if (length() >= size_t(context))
          break;
        std::vector<int> ids = preamble;
        for (const auto &t : turns)
          ids.insert(ids.end(), t.begin(), t.end());
        const int next = sample(session.next(ids), temperature, top_k, rng);
        turns.back().push_back(next);
        if (next == end_of_turn)
          break;
        if (next == thinking)
          std::cout << "\x1b[2m", in_thinking = true;
        else if (next == text || (next == end && in_thinking))
        {
          if (in_thinking)
            std::cout << "\x1b[0m\n", in_thinking = false;
        }
        else if (!tokenizer.is_special(next))
          std::cout << tokenizer.decode(next);
        else if (next != model_turn && next != end)
          std::cout << tokenizer.decode(next);
        std::cout << std::flush;
      }
      if (turns.back().empty() || turns.back().back() != end_of_turn)
        turns.back().push_back(end_of_turn);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("%s\n  (%d tokens, %.2f tokens/s)\n", in_thinking ? "\x1b[0m" : "", generated, generated / seconds);
    };
    if (!prompt.empty())
    {
      reply(prompt);
      return 0;
    }
    std::cout << "Type a message and press Enter; /new starts a new chat and an empty line quits.\n> "
              << std::flush;
    for (std::string line; std::getline(std::cin, line); std::cout << "> " << std::flush)
    {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.empty())
        break;
      if (line == "/new")
        turns.clear();
      else
        reply(line);
    }
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "inkling_chat: " << e.what() << '\n';
    return 1;
  }
}
