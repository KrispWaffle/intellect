#include "../../examples/webgpu/smollm.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char **argv)
{
  try
  {
    if (argc < 3)
      throw std::runtime_error("usage: decode MODEL_DIR --cpu|--cuda|--webgpu [--gpu-layers N|BEGIN:END] [--context N] "
                               "[--tokens N] [--rounds N] [--logits FILE] [--compare FILE]");
    const std::filesystem::path dir = argv[1];
    Device device = Device::cpu();
    std::string gpu_layers, logits_file, compare_file;
    int context = 512, tokens = 32, rounds = 3;
    for (int i = 2; i < argc; ++i)
    {
      const std::string arg = argv[i];
      auto value = [&] { return i + 1 < argc ? std::stoi(argv[++i]) : throw std::runtime_error(arg + " needs a value"); };
      if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--gpu-layers" && i + 1 < argc)
        gpu_layers = argv[++i];
      else if (arg == "--logits" && i + 1 < argc)
        logits_file = argv[++i];
      else if (arg == "--compare" && i + 1 < argc)
        compare_file = argv[++i];
      else if (arg == "--context")
        context = value();
      else if (arg == "--tokens")
        tokens = value();
      else if (arg == "--rounds")
        rounds = value();
      else
        throw std::runtime_error("unknown argument " + arg);
    }
    gpt2::Tokenizer tokenizer(dir);
    const auto weights = nn::load(dir / "model.safetensors", nn::HalfFloats::Keep);
    const smollm::Config config = smollm::read_config(dir);
    const smollm::Model model(weights, config, context);
    if (!gpu_layers.empty())
    {
      if (device == Device::cpu())
        throw std::runtime_error("--gpu-layers needs --cuda or --webgpu");
      smollm::place_layers(weights, smollm::parse_gpu_layers(gpu_layers, config.layers), device);
    }
    CompileOptions options{gpu_layers.empty() ? device : Device::cpu()};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "smollm";
    smollm::Cached runner(model, context, options);

    const int im_start = tokenizer.id("<|im_start|>"), im_end = tokenizer.id("<|im_end|>");
    std::vector<int> ids{im_start};
    for (int id : smollm::encode(tokenizer, "user\nWrite a short story about a lighthouse keeper."))
      ids.push_back(id);
    ids.push_back(im_end);
    for (int id : smollm::encode(tokenizer, "\n"))
      ids.push_back(id);
    ids.push_back(im_start);
    for (int id : smollm::encode(tokenizer, "assistant\n"))
      ids.push_back(id);
    if (ids.size() + size_t(rounds + 1) * tokens > size_t(context))
      throw std::runtime_error("the prompt and tokens outgrow the context");
    const size_t vocab = size_t(model.vocab());
    std::vector<float> all;
    auto step = [&]
    {
      const auto logits = runner.next(ids);
      if (logits.size() != vocab)
        throw std::runtime_error("a step returned " + std::to_string(logits.size()) + " logits");
      all.insert(all.end(), logits.begin(), logits.end());
      ids.push_back(int(std::max_element(logits.begin(), logits.end()) - logits.begin()));
    };
    const auto prefill_start = std::chrono::steady_clock::now();
    step();
    const double prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_start).count();
    std::printf("%s", device.kind() == Device::Kind::CUDA     ? "cuda"
                      : device.kind() == Device::Kind::WebGPU ? "webgpu"
                                                              : "cpu");
    if (!gpu_layers.empty())
      std::printf(" layers %s of %d, the rest on the cpu", gpu_layers.c_str(), config.layers);
    std::printf(", context %d, prompt %zu tokens, prefill and first token %.2f s\n", context, ids.size() - 1, prefill);
    for (int warm = 1; warm < tokens; ++warm)
      step();
    for (int round = 0; round < rounds; ++round)
    {
      const auto start = std::chrono::steady_clock::now();
      for (int t = 0; t < tokens; ++t)
        step();
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("round %d: %d tokens in %.3f s, %.2f tokens/s\n", round, tokens, seconds, tokens / seconds);
    }
    std::string text;
    for (size_t i = ids.size() - size_t(rounds + 1) * tokens; i < ids.size(); ++i)
      text += tokenizer.decode(ids[i]);
    std::printf("text: %s\n", text.c_str());
    for (size_t at = 0; at < all.size(); at += vocab)
    {
      const auto row = all.begin() + at;
      if (!std::all_of(row, row + vocab, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("a logit is not finite");
      // A step that writes nothing leaves zeros or the logits of the step before.
      if (std::all_of(row, row + vocab, [](float v) { return v == 0; }) ||
          (at && std::equal(row, row + vocab, row - vocab)))
        throw std::runtime_error("position " + std::to_string(at / vocab) + " wrote no logits");
    }
    if (!logits_file.empty())
      std::ofstream(logits_file, std::ios::binary)
          .write(reinterpret_cast<const char *>(all.data()), std::streamsize(all.size() * sizeof(float)));
    if (!compare_file.empty())
    {
      std::ifstream in(compare_file, std::ios::binary);
      std::vector<float> other(all.size() + 1);
      in.read(reinterpret_cast<char *>(other.data()), std::streamsize(other.size() * sizeof(float)));
      if (size_t(in.gcount()) != all.size() * sizeof(float))
        throw std::runtime_error(compare_file + " holds another number of logits");
      double worst = 0;
      size_t other_token = 0;
      for (size_t at = 0; at < all.size(); at += vocab)
      {
        float largest = 0;
        for (size_t i = 0; i < vocab; ++i)
        {
          if (!std::isfinite(other[at + i]))
            throw std::runtime_error(compare_file + " holds a logit that is not finite");
          largest = std::max(largest, std::fabs(other[at + i]));
        }
        for (size_t i = 0; i < vocab; ++i)
          worst = std::max(worst, double(std::fabs(all[at + i] - other[at + i]) / largest));
        other_token += std::max_element(all.begin() + at, all.begin() + at + vocab) - all.begin() !=
                       std::max_element(other.begin() + at, other.begin() + at + vocab) - other.begin();
      }
      const bool same_bits = std::memcmp(all.data(), other.data(), all.size() * sizeof(float)) == 0;
      std::printf("%zu positions against %s: %s, largest logit difference %.2e of the position's largest logit, "
                  "%zu other greedy tokens\n",
                  all.size() / vocab, compare_file.c_str(), same_bits ? "the same bits" : "other bits", worst,
                  other_token);
      if (!(worst <= 1e-4) || other_token)
        throw std::runtime_error("the logits differ from " + compare_file + "'s");
    }
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "decode: " << e.what() << '\n';
    return 1;
  }
}
