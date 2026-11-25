#include "intellect.hpp"
#include "../../examples/webgpu/smollm.hpp"
#include <bit>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {
using Vector = std::vector<double>;
constexpr int group = 64, context = 64, decoded = 12;
const char *quantized_name = "smollm2-360m-u4.safetensors";
const std::string prompt = "The capital of France is";

std::uint16_t to_bf16(float value) {
  const auto u = std::bit_cast<std::uint32_t>(value);
  return std::uint16_t((u + 0x7fffu + (u >> 16 & 1u)) >> 16);
}

float from_bf16(std::uint16_t bits) { return std::bit_cast<float>(std::uint32_t(bits) << 16); }

std::vector<float> floats(const TensorPtr &t) {
  const auto wide = widen(t);
  return {wide->values().begin(), wide->values().end()};
}

bool quantized(const std::string &name, const TensorPtr &t) {
  return t->shape.size() == 2 && name.ends_with(".weight");
}

std::string stem(const std::string &name) { return name.substr(0, name.size() - std::string("weight").size()); }

// MLX's affine 4-bit quantization: per group of 64, scale (max - min) / 15 and
// bias min, both stored in the model's bf16, codes rounded against the stored
// ones.
nn::StateDict quantize(const nn::StateDict &model) {
  nn::StateDict out;
  for (const auto &[name, t] : model) {
    if (!quantized(name, t)) {
      out[name] = t;
      continue;
    }
    const auto values = floats(t);
    const int rows = t->shape[0], groups = t->shape[1] / group;
    std::vector<std::uint8_t> codes(values.size() / 2);
    std::vector<std::uint16_t> scales(size_t(rows) * groups), biases(scales.size());
    for (size_t g = 0; g < scales.size(); ++g) {
      const auto first = values.begin() + std::ptrdiff_t(g * group);
      const auto [low, high] = std::minmax_element(first, first + group);
      scales[g] = to_bf16(std::max((*high - *low) / 15, 1e-7f));
      biases[g] = to_bf16(*low);
      const float scale = from_bf16(scales[g]), bias = from_bf16(biases[g]);
      for (size_t i = g * group; i < (g + 1) * group; ++i) {
        const int q = std::clamp(int(std::lround((values[i] - bias) / scale)), 0, 15);
        codes[i / 2] = std::uint8_t(codes[i / 2] | q << (i % 2 * 4));
      }
    }
    out[name] = packed(t->shape, StorageType::U4, std::move(codes));
    out[stem(name) + "scales"] = tensor({rows, groups}, StorageType::BF16, std::move(scales));
    out[stem(name) + "biases"] = tensor({rows, groups}, StorageType::BF16, std::move(biases));
  }
  return out;
}

// The float32 weights nn::dequantize computes: code * scale, then + bias,
// each rounded to float32.
std::map<std::string, std::vector<float>> dequantized(const nn::StateDict &w) {
  std::map<std::string, std::vector<float>> out;
  for (const auto &[name, t] : w) {
    if (name.ends_with(".scales") || name.ends_with(".biases"))
      continue;
    auto values = floats(t);
    if (t->storage_type() == StorageType::U4) {
      const auto scales = floats(w.at(stem(name) + "scales")), biases = floats(w.at(stem(name) + "biases"));
      for (size_t i = 0; i < values.size(); ++i) {
        const float scaled = values[i] * scales[i / group];
        values[i] = scaled + biases[i / group];
      }
    }
    out[name] = std::move(values);
  }
  return out;
}

Vector project(const Vector &x, const std::vector<float> &w, size_t out) {
  Vector y(out, 0.0);
  for (size_t o = 0; o < out; ++o)
    for (size_t i = 0; i < x.size(); ++i) y[o] += x[i] * w[o * x.size() + i];
  return y;
}

// SmolLM2's forward pass in double over the given float32 weights, as the
// benchmark suite's host reference computes it; the logits at each position.
std::vector<Vector> host_logits(const std::map<std::string, std::vector<float>> &w, const smollm::Config &c,
                                const std::vector<int> &tokens) {
  const auto &embed = w.at("model.embed_tokens.weight");
  const size_t width = c.width, vocab = embed.size() / width;
  const int d = c.head_dim, half = d / 2, group_heads = c.heads / c.kv_heads;
  auto norm = [&](const Vector &x, const std::string &name) {
    const auto &scale = w.at(name);
    double square = 0;
    for (double v : x) square += v * v / double(x.size());
    Vector y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] / std::sqrt(square + c.eps) * scale[i];
    return y;
  };
  auto linear = [&](const Vector &x, const std::string &name) {
    const auto &weight = w.at(name);
    return project(x, weight, weight.size() / x.size());
  };
  auto rotate = [&](Vector x, int position) {
    for (size_t head = 0; head < x.size() / d; ++head)
      for (int i = 0; i < half; ++i) {
        const double angle = position * (1.0 / std::pow(double(c.theta), 2.0 * i / d));
        double &a = x[head * d + i], &b = x[head * d + i + half];
        const double first = a * std::cos(angle) - b * std::sin(angle);
        b = b * std::cos(angle) + a * std::sin(angle);
        a = first;
      }
    return x;
  };
  auto attend = [&](const Vector &q, const std::vector<Vector> &k, const std::vector<Vector> &v) {
    Vector out(size_t(c.heads) * d, 0.0);
    for (int h = 0; h < c.heads; ++h) {
      const int kv = h / group_heads;
      Vector scores(k.size());
      for (size_t t = 0; t < k.size(); ++t) {
        double dot = 0;
        for (int i = 0; i < d; ++i) dot += q[size_t(h) * d + i] * k[t][size_t(kv) * d + i];
        scores[t] = dot / std::sqrt(double(d));
      }
      const double top = *std::max_element(scores.begin(), scores.end());
      double total = 0;
      for (double &s : scores) total += s = std::exp(s - top);
      for (size_t t = 0; t < k.size(); ++t)
        for (int i = 0; i < d; ++i) out[size_t(h) * d + i] += scores[t] / total * v[t][size_t(kv) * d + i];
    }
    return out;
  };
  std::vector<std::vector<Vector>> keys(c.layers), values(c.layers);
  std::vector<Vector> logits;
  for (int position = 0; position < int(tokens.size()); ++position) {
    Vector h(embed.begin() + std::ptrdiff_t(tokens[position] * width),
             embed.begin() + std::ptrdiff_t((tokens[position] + 1) * width));
    for (int layer = 0; layer < c.layers; ++layer) {
      const std::string p = "model.layers." + std::to_string(layer) + ".";
      const auto x = norm(h, p + "input_layernorm.weight");
      keys[layer].push_back(rotate(linear(x, p + "self_attn.k_proj.weight"), position));
      values[layer].push_back(linear(x, p + "self_attn.v_proj.weight"));
      const auto q = rotate(linear(x, p + "self_attn.q_proj.weight"), position);
      const auto o = linear(attend(q, keys[layer], values[layer]), p + "self_attn.o_proj.weight");
      for (size_t i = 0; i < width; ++i) h[i] += o[i];
      const auto m = norm(h, p + "post_attention_layernorm.weight");
      auto gate = linear(m, p + "mlp.gate_proj.weight");
      const auto up = linear(m, p + "mlp.up_proj.weight");
      for (size_t i = 0; i < gate.size(); ++i) gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
      const auto down = linear(gate, p + "mlp.down_proj.weight");
      for (size_t i = 0; i < width; ++i) h[i] += down[i];
    }
    logits.push_back(project(norm(h, "model.norm.weight"), embed, vocab));
  }
  return logits;
}

// Pages of bytes this process holds, from /proc/self/pagemap; nullopt off Linux.
std::optional<size_t> resident_pages(std::span<const std::byte> bytes, size_t &whole) {
#ifdef __linux__
  const int map = open("/proc/self/pagemap", O_RDONLY);
  if (map < 0)
    return std::nullopt;
  const auto page = static_cast<std::uintptr_t>(sysconf(_SC_PAGESIZE));
  const auto first = reinterpret_cast<std::uintptr_t>(bytes.data());
  size_t resident = 0;
  for (std::uintptr_t at = (first + page - 1) / page; at < (first + bytes.size()) / page; ++at) {
    std::uint64_t entry = 0;
    if (pread(map, &entry, sizeof entry, off_t(at * sizeof entry)) != sizeof entry)
      break;
    ++whole;
    resident += entry >> 63;
  }
  close(map);
  return resident;
#else
  (void)bytes, (void)whole;
  return std::nullopt;
#endif
}

void print_code_pages(const nn::StateDict &w, const char *when) {
  size_t whole = 0, resident = 0;
  for (const auto &[name, t] : w)
    if (t->storage_type() == StorageType::U4)
      if (const auto pages = resident_pages(t->bytes(), whole))
        resident += *pages;
  std::printf("u4 code pages this process holds %s: %zu of %zu\n", when, resident, whole);
}

size_t top(std::span<const double> logits) {
  return size_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
}
} // namespace

int main(int argc, char **argv) {
  try {
    const char *usage = "usage: decode MODEL_DIR WORK_DIR --quantize|--cpu|--cuda|--webgpu";
    if (argc != 4)
      throw std::runtime_error(usage);
    const std::filesystem::path model_dir = argv[1], work = argv[2];
    const std::string flag = argv[3];
    if (flag == "--quantize") {
      std::filesystem::create_directories(work);
      const auto model = nn::load(model_dir / "model.safetensors");
      const auto q = quantize(model);
      nn::save(q, work / quantized_name);
      size_t codes = 0, bytes = 0;
      for (const auto &[name, t] : q) {
        bytes += t->bytes().size();
        if (t->storage_type() == StorageType::U4)
          codes += t->bytes().size();
      }
      std::printf("quantized %zu tensors: %zu bytes, %zu of them u4 codes\n", q.size(), bytes, codes);
      return 0;
    }
    Device device = Device::cpu();
    if (flag == "--cuda")
      device = Device::cuda();
    else if (flag == "--webgpu")
      device = Device::webgpu();
    else if (flag != "--cpu")
      throw std::runtime_error(usage);

    const auto w = nn::load(work / quantized_name, nn::HalfFloats::Keep, nn::Float32s::Keep,
                            [](const std::string &) { return StorageType::U4; });
    size_t codes = 0, mapped = 0, code_bytes = 0;
    for (const auto &[name, t] : w)
      if (t->storage_type() == StorageType::U4) {
        ++codes;
        code_bytes += t->bytes().size();
        mapped += tensor_detail::drops_host_pages(*t);
      }
    std::printf("loaded %zu u4 tensors, %zu bytes; %zu of them are the file's own bytes\n", codes, code_bytes, mapped);
    size_t inventory = 0, kept = 0;
    for (const auto &[name, t] : nn::load(model_dir / "model.safetensors", nn::HalfFloats::Keep))
      if (quantized(name, t)) {
        ++inventory;
        const auto it = w.find(name);
        kept += it != w.end() && it->second->storage_type() == StorageType::U4 &&
                tensor_detail::drops_host_pages(*it->second);
      }
    std::printf("%zu of the %zu weights the quantizer quantizes load as u4 codes mapped from the file\n", kept,
                inventory);
    if (!inventory || kept != inventory)
      throw std::runtime_error("every quantized weight must load as u4 codes mapped from the file");
    print_code_pages(w, "after load");

    const auto config = smollm::read_config(model_dir);
    gpt2::Tokenizer tokenizer(model_dir);
    auto ids = smollm::encode(tokenizer, prompt);
    const size_t prompt_tokens = ids.size();
    const smollm::Model model(w, config, context);
    smollm::Cached cached(model, context, device);
    std::vector<std::vector<float>> got;
    std::string text = prompt;
    for (int step = 0; step < decoded; ++step) {
      got.push_back(cached.next(ids));
      ids.push_back(int(std::max_element(got.back().begin(), got.back().end()) - got.back().begin()));
      text += tokenizer.decode(ids.back());
    }
    std::printf("%s decoded: %s\n", flag.c_str() + 2, text.c_str());
    print_code_pages(w, "after decoding");

    const auto want = host_logits(dequantized(w), config, ids);
    double worst = 0;
    int agree = 0;
    for (int step = 0; step < decoded; ++step) {
      const auto &reference = want[prompt_tokens - 1 + size_t(step)];
      double largest = 0, diff = 0;
      for (size_t i = 0; i < reference.size(); ++i) {
        largest = std::max(largest, std::abs(reference[i]));
        diff = std::max(diff, std::abs(double(got[step][i]) - reference[i]));
      }
      worst = std::max(worst, diff / largest);
      const bool same = top(reference) == size_t(ids[prompt_tokens + size_t(step)]);
      agree += same;
      std::printf("token %2d: %6d %s, worst diff %.3g of largest logit %.4g\n", step + 1,
                  ids[prompt_tokens + size_t(step)], same ? "agrees" : "DIFFERS from the reference's top", diff,
                  largest);
    }
    std::printf("%s: worst diff / largest logit %.3g, top token agrees at %d of %d\n", flag.c_str() + 2, worst, agree,
                decoded);
    return worst <= 1e-4 && agree == decoded ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << "decode: " << e.what() << '\n';
    return 1;
  }
}
