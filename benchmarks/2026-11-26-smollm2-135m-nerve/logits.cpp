// SmolLM2's logits for a chat prompt and the greedy tokens after it, on one
// device, written for compare.py. A run decodes token by token through the
// cached step (examples/webgpu/smollm.hpp's Cached: a resident jit() program),
// or with --kernel recomputes the whole context in one kernel per token
// (smollm.hpp's Recompute). Every position's logits are poisoned with NaN
// before the call that writes them, and the run fails unless that call wrote
// all of them. It prints the median time of a decoded token.
//   logits MODEL_DIR OUT --cpu|--cuda|--nerve [--kernel] [--tokens N]
#include "../../examples/webgpu/smollm.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <fstream>
#include <iostream>
#include <optional>

int main(int argc, char **argv)
{
  try
  {
    const char *usage = "usage: logits MODEL_DIR OUT --cpu|--cuda|--nerve [--kernel] [--tokens N]";
    if (argc < 4)
      throw std::runtime_error(usage);
    const std::filesystem::path dir = argv[1], out = argv[2];
    Device device = Device::cpu();
    std::string device_name = "cpu";
    bool whole_kernel = false;
    int tokens = 40;
    for (int i = 3; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if (arg == "--cpu" || arg == "--cuda" || arg == "--nerve")
      {
        device_name = arg.substr(2);
        device = arg == "--cpu" ? Device::cpu() : arg == "--cuda" ? Device::cuda() : Device::nerve();
      }
      else if (arg == "--kernel")
        whole_kernel = true;
      else if (arg == "--tokens" && i + 1 < argc)
        tokens = std::stoi(argv[++i]);
      else
        throw std::runtime_error(usage);
    }
    gpt2::Tokenizer tokenizer(dir);
    const auto weights = nn::load(dir / "model.safetensors");
    for (const auto &[name, tensor] : weights)
      if (tensor->storage_type() != StorageType::BF16)
        throw std::runtime_error(name + " is stored as " + storage_name(tensor->storage_type()) + ", not bf16");
    const int context = 128;
    const smollm::Model model(weights, smollm::read_config(dir), context);
    CompileOptions options{device};
    options.graph = GraphCompileOptions{};
    options.graph->kernel_name = "smollm";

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

    const auto started = std::chrono::steady_clock::now();
    std::function<void(size_t)> call;
    gpt2::T logits = zeros({1, model.vocab()});
    std::optional<CompiledFunction> step;
    std::optional<Kernel> kernel;
    gpt2::T transcript = zeros({context}), last = zeros({1});
    if (whole_kernel)
    {
      kernel.emplace(Kernel::compile(model.logits(transcript, last), options));
      call = [&](size_t at)
      {
        auto values = transcript->values();
        std::fill(values.begin(), values.end(), 0.0f);
        for (size_t i = 0; i <= at; ++i)
          values[i] = float(ids[i]);
        last->values()[0] = float(at);
        kernel->run_into(logits->values());
      };
    }
    else
    {
      FunctionOptions function = options;
      const auto caches = model.caches();
      function.write_back = caches;
      function.resident = true;
      step.emplace(jit([&model, caches](const TensorList &in) { return model.step(in[0], in[1], caches); }, function));
      step->compile({{1}, {1}});
      call = [&](size_t at) { step->call_into({tensor({1}, {float(ids[at])}), tensor({1}, {float(at)})}, {logits}); };
    }
    const double compile_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

    const size_t prompt = ids.size();
    std::vector<std::vector<float>> rows;
    std::vector<double> decode_ms;
    for (size_t at = 0; at < ids.size(); ++at)
    {
      auto values = logits->values();
      std::fill(values.begin(), values.end(), std::nanf(""));
      const auto before = std::chrono::steady_clock::now();
      call(at);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before).count();
      values = logits->values();
      if (std::any_of(values.begin(), values.end(), [](float v) { return std::isnan(v); }))
        throw std::runtime_error("the call for position " + std::to_string(at) + " left a logit unwritten");
      rows.emplace_back(values.begin(), values.end());
      if (at + 1 == ids.size() && ids.size() < prompt + size_t(tokens))
      {
        decode_ms.push_back(ms);
        ids.push_back(int(std::max_element(rows.back().begin(), rows.back().end()) - rows.back().begin()));
      }
    }
    std::string text;
    for (size_t i = ids.size() - size_t(tokens); i < ids.size(); ++i)
      text += tokenizer.decode(ids[i]);
    std::sort(decode_ms.begin(), decode_ms.end());
    const double median = decode_ms[decode_ms.size() / 2];
    std::printf("%s %s: %zu positions, compile %.1f s, decode median %.3f ms per token (%.1f tokens/s, fastest %.3f, "
                "slowest %.3f ms) over %zu tokens: %s\n",
                device_name.c_str(), whole_kernel ? "kernel" : "cached", rows.size(), compile_s, median, 1000.0 / median,
                decode_ms.front(), decode_ms.back(), decode_ms.size(), text.c_str());

    std::ofstream file(out, std::ios::binary);
    auto put = [&](std::int32_t v) { file.write(reinterpret_cast<const char *>(&v), 4); };
    put(std::int32_t(rows.size()));
    put(std::int32_t(model.vocab()));
    for (size_t i = 0; i < rows.size(); ++i)
      put(ids[i]);
    for (const auto &row : rows)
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
