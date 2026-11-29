// examples/inkling against transformers and tokenizers, on the miniature
// checkpoint and tokenizer that inkling_tiny.py writes into TINY_DIR.
// REFERENCE is inkling_tiny_reference.txt, what they gave for those files.
// usage: inkling_tests TINY_DIR REFERENCE [--cuda|--webgpu] [--require]
#include "inkling.hpp"
#include "support/check.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
struct Reference {
  std::vector<std::vector<float>> logits;
  std::vector<std::pair<std::string, std::vector<int>>> texts;
};

Reference read_reference(const std::filesystem::path &path) {
  Reference result;
  std::ifstream in(path);
  for (std::string line; std::getline(in, line);) {
    std::istringstream words(line);
    std::string kind;
    words >> kind;
    if (kind == "logits") {
      auto &row = result.logits.emplace_back();
      for (std::string value; words >> value;)
        row.push_back(std::strtof(value.c_str(), nullptr));
    } else if (kind == "text") {
      std::string hex, text;
      words >> hex;
      for (size_t i = 0; hex != "-" && i + 1 < hex.size(); i += 2)
        text += char(std::stoi(hex.substr(i, 2), nullptr, 16));
      auto &ids = result.texts.emplace_back(text, std::vector<int>{}).second;
      for (int id; words >> id;)
        ids.push_back(id);
    }
  }
  return result;
}

// Within 1e-4 of the reference's largest logit, as benchmarks/studies/2026-11-25-inkling-logits.md
// asks of the real checkpoint, and the same top token.
void same_logits(const std::vector<float> &got, const std::vector<float> &want, const std::string &what) {
  check(got.size() == want.size() && !want.empty(), what + ": " + std::to_string(want.size()) + " logits");
  float largest = 0, worst = 0;
  size_t top = 0, want_top = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    check(std::isfinite(got[i]), what + ": logit " + std::to_string(i) + " is finite");
    largest = std::max(largest, std::fabs(want[i]));
    worst = std::max(worst, std::fabs(got[i] - want[i]));
    if (got[i] > got[top]) top = i;
    if (want[i] > want[want_top]) want_top = i;
  }
  check(worst <= 1e-4f * largest, what + ": off by " + std::to_string(worst / largest) + " of the largest logit");
  check(top == want_top, what + ": the top token");
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void tokenizer(const std::filesystem::path &dir, const Reference &reference) {
  inkling::Tokenizer tokenizer(dir);
  check(reference.texts.size() == 8, "the reference holds the ids of inkling_tiny.py's 8 texts");
  size_t tokens = 0;
  for (const auto &[text, ids] : reference.texts) {
    check(tokenizer.encode(text) == ids, "tokenizers' ids of \"" + text + "\"");
    std::string decoded;
    for (int id : ids)
      decoded += tokenizer.decode(id);
    check(decoded == text, "the ids' text is \"" + text + "\"");
    tokens += ids.size();
  }
  check(tokens > 100, "the texts hold more than 100 tokens");
  const int user = tokenizer.special("<|message_user|>");
  check(tokenizer.is_special(user) && tokenizer.decode(user) == "<|message_user|>" && !tokenizer.is_special(0),
        "a special token is known by its name");
}

void decode(const std::filesystem::path &dir, const Reference &reference, const std::optional<Device> &gpu) {
  const auto config = inkling::Config::read(dir);
  check(config.hidden == 64 && config.layers == 6 && config.window == 6 && config.loop_begin == 2 &&
            config.loop_end == 4 && config.passes == 3 && config.vocab == 96 &&
            config.sliding == std::set<int>{0, 2, 4} && config.cache_layers() == 10,
        "config.json is the miniature's");
  std::vector<int> ids;
  std::ifstream in(dir / "ids.txt");
  for (int id; in >> id;)
    ids.push_back(id);
  check(ids.size() == reference.logits.size() && ids.size() > size_t(2 * config.window),
        "the reference has a position per id, and enough to fill a sliding layer's cache twice");

  const auto weights = inkling::load(dir);
  if (gpu) {
    inkling::place_layers(weights, config, inkling::parse_layers("2:5", config.layers), *gpu);
    inkling::place_head(weights, *gpu);
    check(bool(weights.at("model.llm.unembed.weight")->device) && !weights.at("model.llm.embed.weight")->device,
          "the head is placed and the embedding is not");
  }
  const std::string where = !gpu ? "on the CPU" : "with layers 2 to 4 and the head on the GPU";
  const int context = int(ids.size());
  const inkling::Model model(weights, config, context);
  check(model.ring() == config.window, "a sliding layer keeps a window of positions");
  const auto state = model.state();
  check(state.size() == size_t(config.cache_layers()) * inkling::Model::states_per_cache, "six tensors per cache layer");
  for (int layer = 0; layer < config.layers; ++layer) {
    const auto &keys = state[size_t(layer) * inkling::Model::states_per_cache];
    check(keys->shape[1] == (config.sliding.contains(layer) ? config.window : context),
          "layer " + std::to_string(layer) + "'s keys hold its window or the context");
    check(bool(keys->device) == (gpu && layer >= 2 && layer < 5), "a cache lives where its layer's weights do");
  }

  inkling::Session session(model, context, CompileOptions{Device::cpu()});
  std::vector<std::vector<float>> first;
  for (size_t n = 1; n <= ids.size(); ++n) {
    first.push_back(session.next({ids.begin(), ids.begin() + n}));
    same_logits(first.back(), reference.logits[n - 1], "position " + std::to_string(n - 1) + " " + where);
  }
  check(first.size() == 14, "14 positions were compared with transformers");

  // Another transcript starts over in caches that still hold the last one's
  // positions, and then the first one must decode as it did.
  std::vector<int> other(ids.rbegin(), ids.rend());
  check(!same_bits(session.next(other), first.back()), "another transcript gives other logits");
  check(same_bits(session.next(ids), first.back()), "the first transcript decodes to the same bits again " + where);
  check(same_bits(session.next(ids), first.back()), "a transcript decoded already returns its logits");

  // A longer context changes the full layers' caches and no result.
  const inkling::Model longer(weights, config, context + 9);
  inkling::Session roomy(longer, context + 9, CompileOptions{Device::cpu()});
  same_logits(roomy.next(ids), reference.logits.back(), "the last position in a longer context " + where);

  if (gpu) {
    // The whole step on the GPU, from weights no layer of which is placed.
    const auto unplaced = inkling::load(dir);
    const inkling::Model whole(unplaced, config, context);
    inkling::Session on_gpu(whole, context, CompileOptions{*gpu});
    for (size_t n : {size_t(1), size_t(config.window), ids.size()})
      same_logits(on_gpu.next({ids.begin(), ids.begin() + n}), reference.logits[n - 1],
                  "position " + std::to_string(n - 1) + " with every layer on the GPU");
  }
}
}

int main(int argc, char **argv) {
  bool require = false;
  std::optional<Device> gpu;
  std::vector<std::string> paths;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--require") require = true;
    else if (arg == "--cuda") gpu = Device::cuda();
    else if (arg == "--webgpu") gpu = Device::webgpu();
    else paths.push_back(arg);
  }
  if (paths.size() != 2) {
    std::cerr << "usage: inkling_tests TINY_DIR REFERENCE [--cuda|--webgpu] [--require]\n";
    return 2;
  }
  if (gpu) {
    const bool cuda = gpu->kind() == Device::Kind::CUDA;
    const auto available = cuda ? CudaJitKernel::availability().available : webgpu_availability().available;
    const auto reason = cuda ? CudaJitKernel::availability().reason : webgpu_availability().reason;
    if (!available) {
      std::cerr << (cuda ? "cuda: " : "webgpu: ") << reason << '\n';
      return require ? 1 : 77;
    }
  }
  try {
    const auto reference = read_reference(paths[1]);
    if (!gpu)
      tokenizer(paths[0], reference);
    decode(paths[0], reference, gpu);
    std::cout << "Inkling example: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Inkling example failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
