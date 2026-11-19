#include "gpt2.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: gpt2_chat MODEL_DIR [--cpu|--cuda|--webgpu] [--context N] [--temperature T] "
                        "[--top-k K] [--max-tokens N] [--seed S] [--bf16]";
    Device device = webgpu_availability().available        ? Device::webgpu()
                    : CudaJitKernel::availability().available ? Device::cuda()
                                                              : Device::cpu();
    int context = 256, top_k = 40, max_tokens = 64;
    float temperature = 0.8f;
    unsigned seed = std::random_device{}();
    bool bf16 = false;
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
      else if (arg == "--bf16")
        bf16 = true;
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
    auto weights = bf16 ? nn::load(dir / "model.safetensors", nn::HalfFloats::Keep, nn::Float32s::RoundToBF16)
                        : nn::load(dir / "model.safetensors", nn::HalfFloats::Widen);
    if (context > gpt2::weight(weights, "wpe.weight")->shape[0])
      throw std::runtime_error("--context is longer than the model's positions");
    auto tokens = zeros({context});
    auto last = zeros({1});
    auto logits = gpt2::logits(weights, tokens, last, context);
    if (const auto out = webgpu_export_directory(); !out.empty())
    {
      export_webgpu(generate(logits, {Backend::WGSL, "gpt2"}), out, {{"tokens", tokens}, {"last", last}});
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
    auto kernel = Kernel::compile(logits, options);

    const int end_of_text = tokenizer.id("<|endoftext|>");
    std::mt19937 rng(seed);
    std::vector<int> transcript;
    std::cout << "Type a message and press Enter; an empty line quits.\n> " << std::flush;
    for (std::string line; std::getline(std::cin, line); std::cout << "> " << std::flush)
    {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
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
        const int next = gpt2::sample(kernel.run(), temperature, top_k, rng);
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
