// Chat with SmolLM2-Instruct in the terminal.
//
// smollm_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T]
//                       [--top-k K] [--max-tokens N] [--seed S] [--system TEXT]
//                       [--no-cache]
//
// MODEL_DIR holds the files of a SmolLM2 instruct model, such as
// https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct: config.json,
// model.safetensors, vocab.json and merges.txt. SmolLM2 is a Llama model
// (RMSNorm, rotary positions, grouped-query attention, SwiGLU; smollm.hpp)
// trained to follow its chat template:
//
//   <|im_start|>system\nTEXT<|im_end|>\n
//   <|im_start|>user\nMESSAGE<|im_end|>\n
//   <|im_start|>assistant\nREPLY<|im_end|>\n ...
//
// Each line you type becomes a user turn, and the reply streams one sampled
// token at a time until <|im_end|> (or <|endoftext|>) or --max-tokens. An empty line or the end
// of input quits.
//
// The model keeps each layer's keys and values for a fixed context of N
// tokens (default 512) on the device, so each token runs once: the prompt one
// token at a time, then each reply token as it is sampled. With --no-cache it
// instead compiles one pass over the whole context and runs it again for every
// token. When a conversation outgrows the context,
// its oldest turns are dropped and the system prompt stays, and the turns
// after it run again; a reply stops early when the system prompt, the message,
// and the reply alone fill it. Without a device flag it uses WebGPU when Dawn
// loads, else CUDA when available, else the CPU.
//
// `intellect export examples/webgpu/smollm_chat.cpp MODEL_DIR -o examples/webgpu/out/smollm-chat`
// writes the cached step for the browser instead, with the chat page in
// examples/webgpu/smollm_chat/; serve the folder (python -m http.server) and
// open it.
#include "smollm.hpp"
#include <chrono>
#include <cstdio>
#include <deque>
#include <iostream>
#include <variant>

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: smollm_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T] "
                        "[--top-k K] [--max-tokens N] [--seed S] [--system TEXT] [--no-cache]";
    Device device = webgpu_availability().available        ? Device::webgpu()
                    : CudaJitKernel::availability().available ? Device::cuda()
                                                              : Device::cpu();
    // SmolLM2's model card suggests a low temperature.
    int context = 512, top_k = 40, max_tokens = 256;
    float temperature = 0.2f;
    bool cache = true;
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
      else if (arg == "--no-cache")
        cache = false;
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
    const smollm::Model model(weights, smollm::read_config(dir), context);
    if (const auto out = webgpu_export_directory(); !out.empty())
    {
      // The page decodes with the cache too: one token per run, the caches
      // kept on the GPU between runs.
      auto token = zeros({1}), position = zeros({1});
      const auto caches = model.caches();
      const auto step = model.step(token, position, caches);
      WebGpuState state;
      for (size_t i = 0; i < caches.size(); ++i)
        state.emplace_back(caches[i], step[1 + i]);
      export_webgpu("smollm", step[0], state, out, {{"token", token}, {"position", position}});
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
    std::cout << "Compiling SmolLM2 for " << target << ", context " << context
              << (cache ? ", with a key and value cache" : ", recomputing every position") << "..." << std::endl;
    CompileOptions options{device};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "smollm";
    using Runner = std::variant<smollm::Cached, smollm::Recompute>;
    Runner runner = cache ? Runner(std::in_place_type<smollm::Cached>, model, context, options)
                          : Runner(std::in_place_type<smollm::Recompute>, model, context, options);

    const int im_start = tokenizer.id("<|im_start|>"), im_end = tokenizer.id("<|im_end|>"),
              end_of_text = tokenizer.id("<|endoftext|>");
    auto turn = [&](const std::string &role, const std::string &text, bool closed)
    {
      std::vector<int> ids{im_start};
      for (int id : smollm::encode(tokenizer, role + "\n" + text))
        ids.push_back(id);
      if (closed)
        for (int id : std::vector<int>{im_end, smollm::encode(tokenizer, "\n")[0]})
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
        std::vector<int> ids = system_turn;
        for (const auto &t : turns)
          ids.insert(ids.end(), t.begin(), t.end());
        const int next = gpt2::sample(std::visit([&](auto &r) { return r.next(ids); }, runner), temperature,
                                      top_k, rng);
        if (next == im_end || next == end_of_text)
          break;
        turns.back().push_back(next);
        const std::string text = tokenizer.decode(next);
        std::cout << text << std::flush;
      }
      for (int id : std::vector<int>{im_end, smollm::encode(tokenizer, "\n")[0]})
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
