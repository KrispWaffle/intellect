#include "../../examples/webgpu/gpt2.hpp"
#include <cstdio>
#include <iostream>

int main(int argc, char **argv)
{
  try
  {
    if (argc < 2)
      throw std::runtime_error("usage: compare MODEL_DIR [--cpu|--cuda|--webgpu]");
    const std::filesystem::path dir = argv[1];
    Device device = Device::cpu();
    for (int i = 2; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else
        throw std::runtime_error("unknown argument " + arg);
    }
    const std::string text =
        "The lighthouse keeper climbed the spiral stairs every evening at dusk. He trimmed the wick, polished "
        "the great lens until it shone, and watched the ships pass far out on the dark water, counting each one "
        "in a worn leather book that his father had kept before him.";
    gpt2::Tokenizer tokenizer(dir);
    const auto ids = tokenizer.encode(text);
    const int context = int(ids.size());
    auto tokens = zeros({context}), last = zeros({1});
    std::transform(ids.begin(), ids.end(), tokens->values().begin(), [](int id) { return float(id); });

    const auto f32 = nn::load(dir / "model.safetensors", nn::HalfFloats::Keep, nn::Float32s::Keep);
    const auto bf16 = nn::load(dir / "model.safetensors", nn::HalfFloats::Keep, nn::Float32s::RoundToBF16);
    std::size_t f32_bytes = 0, bf16_bytes = 0;
    for (const auto &[name, t] : f32)
      f32_bytes += t->bytes().size();
    for (const auto &[name, t] : bf16)
      bf16_bytes += t->bytes().size();
    auto a = Kernel::compile(gpt2::logits(f32, tokens, last, context), device);
    auto b = Kernel::compile(gpt2::logits(bf16, tokens, last, context), device);

    std::printf("%d tokens, weights %.1f MB float32 and %.1f MB bf16\n", context, f32_bytes / 1e6, bf16_bytes / 1e6);
    std::printf("%4s %10s %10s %10s %6s %10s %10s\n", "pos", "max|dl|", "max|l|", "rel", "top1", "nll f32", "nll bf16");
    double worst = 0, total_rel = 0, nll_a = 0, nll_b = 0;
    int same_top = 0;
    auto log_softmax_at = [](const std::vector<float> &l, int id)
    {
      const double top = *std::max_element(l.begin(), l.end());
      double z = 0;
      for (float v : l)
        z += std::exp(double(v) - top);
      return double(l[size_t(id)]) - top - std::log(z);
    };
    for (int p = 0; p + 1 < context; ++p)
    {
      last->values()[0] = float(p);
      const auto la = a.run(), lb = b.run();
      double diff = 0, scale = 0;
      for (size_t i = 0; i < la.size(); ++i)
      {
        diff = std::max(diff, std::fabs(double(la[i]) - double(lb[i])));
        scale = std::max(scale, std::fabs(double(la[i])));
      }
      const auto top_a = std::max_element(la.begin(), la.end()) - la.begin();
      const auto top_b = std::max_element(lb.begin(), lb.end()) - lb.begin();
      same_top += top_a == top_b;
      const double na = -log_softmax_at(la, ids[size_t(p) + 1]), nb = -log_softmax_at(lb, ids[size_t(p) + 1]);
      nll_a += na;
      nll_b += nb;
      worst = std::max(worst, diff / scale);
      total_rel += diff / scale;
      std::printf("%4d %10.4f %10.3f %10.5f %6s %10.4f %10.4f\n", p, diff, scale, diff / scale,
                  top_a == top_b ? "same" : "DIFF", na, nb);
    }
    const int n = context - 1;
    std::printf("positions %d: the same most likely token at %d; largest logit difference %.4f of the largest "
                "logit (mean %.4f); perplexity of the text %.3f with float32, %.3f with bf16\n",
                n, same_top, worst, total_rel / n, std::exp(nll_a / n), std::exp(nll_b / n));
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "compare: " << e.what() << '\n';
    return 1;
  }
}
