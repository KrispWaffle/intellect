// SmolLM2 decode logits at every position of a fixed transcript, for
// compare.py. Loads MODEL_DIR's checkpoint with its bf16 weights kept (or
// widened with --f32), runs a chat prompt one token at a time through the
// cached step, then decodes --tokens tokens greedily. Writes OUT: the int32
// position count, vocabulary size and token ids, then each position's float32
// logits.
#include "../../examples/webgpu/smollm.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: logits MODEL_DIR OUT --cpu|--cuda|--webgpu [--f32] [--tokens N]";
    if (argc < 4)
      throw std::runtime_error(usage);
    const std::filesystem::path dir = argv[1], out = argv[2];
    Device device = Device::cpu();
    bool f32 = false;
    int tokens = 40;
    for (int i = 3; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--f32")
        f32 = true;
      else if (arg == "--tokens" && i + 1 < argc)
        tokens = std::stoi(argv[++i]);
      else
        throw std::runtime_error(usage);
    }
    gpt2::Tokenizer tokenizer(dir);
    const auto weights = nn::load(dir / "model.safetensors", f32 ? nn::HalfFloats::Widen : nn::HalfFloats::Keep);
    const int context = 128;
    const smollm::Model model(weights, smollm::read_config(dir), context);
    CompileOptions options{device};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "smollm";
    smollm::Cached runner(model, context, options);

    const int im_start = tokenizer.id("<|im_start|>"), im_end = tokenizer.id("<|im_end|>");
    std::vector<int> ids{im_start};
    for (int id : smollm::encode(tokenizer, "user\nWhy does the sea look blue? Answer in two sentences."))
      ids.push_back(id);
    ids.push_back(im_end);
    for (int id : smollm::encode(tokenizer, "\n"))
      ids.push_back(id);
    ids.push_back(im_start);
    for (int id : smollm::encode(tokenizer, "assistant\n"))
      ids.push_back(id);
    if (ids.size() + size_t(tokens) > size_t(context))
      throw std::runtime_error("the prompt and tokens outgrow the context");

    const size_t prompt = ids.size();
    std::vector<std::vector<float>> logits;
    for (size_t at = 1; at <= ids.size(); ++at)
    {
      logits.push_back(runner.next({ids.begin(), ids.begin() + std::ptrdiff_t(at)}));
      if (at == ids.size() && ids.size() < prompt + size_t(tokens))
        ids.push_back(int(std::max_element(logits.back().begin(), logits.back().end()) - logits.back().begin()));
    }
    std::string text;
    for (size_t i = ids.size() - size_t(tokens); i < ids.size(); ++i)
      text += tokenizer.decode(ids[i]);
    std::printf("%s weights, %zu positions: %s\n", f32 ? "f32" : "bf16", logits.size(), text.c_str());

    std::ofstream file(out, std::ios::binary);
    auto put = [&](std::int32_t v) { file.write(reinterpret_cast<const char *>(&v), 4); };
    put(std::int32_t(logits.size()));
    put(std::int32_t(model.vocab()));
    for (size_t i = 0; i < logits.size(); ++i)
      put(ids[i]);
    for (const auto &row : logits)
      file.write(reinterpret_cast<const char *>(row.data()), std::streamsize(row.size() * 4));
    if (!file)
      throw std::runtime_error("cannot write " + out.string());
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "logits: " << e.what() << '\n';
    return 1;
  }
}
