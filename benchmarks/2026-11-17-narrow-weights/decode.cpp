// SmolLM2 decode with float32 or bf16 weights. Loads MODEL_DIR's checkpoint,
// prefills a fixed prompt, then decodes greedily, timing each round of
// --tokens tokens. The last line hashes every logit of every step, so a bf16
// run and an f32 run of the same checkpoint must print the same hash.
#include "../../examples/webgpu/smollm.hpp"
#include <chrono>
#include <cstdio>
#include <iostream>

int main(int argc, char **argv)
{
  try
  {
    if (argc < 3)
      throw std::runtime_error("usage: decode MODEL_DIR --cpu|--cuda|--webgpu [--f32] [--context N] [--tokens N] "
                               "[--rounds N]");
    const std::filesystem::path dir = argv[1];
    Device device = Device::cpu();
    bool f32 = false;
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
      else if (arg == "--f32")
        f32 = true;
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
    const auto weights = nn::load(dir / "model.safetensors", f32 ? nn::HalfFloats::Widen : nn::HalfFloats::Keep);
    const smollm::Model model(weights, smollm::read_config(dir), context);
    CompileOptions options{device};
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
    std::uint64_t hash = 0xcbf29ce484222325ull;
    auto step = [&]
    {
      const auto logits = runner.next(ids);
      for (float v : logits)
        hash = (hash ^ std::bit_cast<std::uint32_t>(v)) * 0x100000001b3ull;
      ids.push_back(int(std::max_element(logits.begin(), logits.end()) - logits.begin()));
    };
    const auto prefill_start = std::chrono::steady_clock::now();
    step();
    const double prefill = std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_start).count();
    std::printf("%s %s weights, context %d, prompt %zu tokens, prefill and first token %.2f s\n",
                device.kind() == Device::Kind::CUDA     ? "cuda"
                : device.kind() == Device::Kind::WebGPU ? "webgpu"
                                                        : "cpu",
                f32 ? "f32" : "bf16", context,
                ids.size() - 1, prefill);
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
    std::printf("text: %s\nlogits hash %016llx\n", text.c_str(), (unsigned long long)hash);
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "decode: " << e.what() << '\n';
    return 1;
  }
}
