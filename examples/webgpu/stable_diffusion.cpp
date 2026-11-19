// MODEL_DIR has the diffusers layout of
// https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5:
// text_encoder/, unet/ and vae/ with their (fp16 or full) safetensors, and
// tokenizer/vocab.json and tokenizer/merges.txt.
#include "stable_diffusion.hpp"
#include "support/json.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using namespace stable_diffusion;

namespace
{
  std::string read_file(const fs::path &path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in)
      throw std::runtime_error("cannot open " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
  }

  fs::path weights_file(const fs::path &dir, const std::string &stem)
  {
    for (const char *suffix : {".safetensors", ".fp16.safetensors"})
      if (fs::exists(dir / (stem + suffix)))
        return dir / (stem + suffix);
    throw std::runtime_error("no " + (dir / (stem + ".safetensors")).string());
  }

  void append_utf8(std::string &out, int c)
  {
    if (c < 0x80)
      out += char(c);
    else if (c < 0x800)
      out += char(0xC0 | c >> 6), out += char(0x80 | (c & 0x3F));
    else
      out += char(0xE0 | c >> 12), out += char(0x80 | (c >> 6 & 0x3F)), out += char(0x80 | (c & 0x3F));
  }

  class ClipTokenizer
  {
  public:
    static constexpr int start = 49406, end = 49407, length = 77;

    explicit ClipTokenizer(const fs::path &dir)
    {
      for (int b = 0, next = 256; b < 256; ++b)
      {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        append_utf8(byte_symbol[b], printable ? b : next++);
      }
      auto vocab = json::parse(read_file(dir / "vocab.json"));
      for (const auto &m : vocab.members)
        encoder[m.name] = int(m.value.number);
      std::istringstream merges(read_file(dir / "merges.txt"));
      int rank = 0;
      for (std::string line; std::getline(merges, line);)
      {
        if (!line.empty() && line.back() == '\r')
          line.pop_back();
        if (!line.empty() && !line.starts_with("#version"))
          ranks[line] = rank++;
      }
    }

    std::vector<float> encode(const std::string &text) const
    {
      std::vector<float> ids{float(start)};
      for (const auto &word : words(text))
        for (int id : bpe(word))
          if (ids.size() < length - 1)
            ids.push_back(float(id));
      ids.resize(length, float(end));
      return ids;
    }

  private:
    std::string byte_symbol[256];
    std::unordered_map<std::string, int> encoder, ranks;

    static bool space(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
    static bool digit(unsigned char c) { return c >= '0' && c <= '9'; }
    static bool letter(unsigned char c) { return std::isalpha(c) || c >= 0x80; }

    // CLIP's pattern after lowercasing: 's|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+
    static std::vector<std::string> words(std::string s)
    {
      for (auto &c : s)
        c = char(std::tolower(static_cast<unsigned char>(c)));
      std::vector<std::string> out;
      for (size_t i = 0; i < s.size();)
      {
        unsigned char c = s[i];
        size_t j = i + 1;
        bool contraction = false;
        for (const char *suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
          if (s.compare(i, std::strlen(suffix), suffix) == 0)
          {
            j = i + std::strlen(suffix), contraction = true;
            break;
          }
        if (!contraction)
        {
          if (space(c))
          {
            ++i;
            continue;
          }
          if (letter(c))
            while (j < s.size() && letter(s[j]))
              ++j;
          else if (!digit(c))
            while (j < s.size() && !space(s[j]) && !letter(s[j]) && !digit(s[j]))
              ++j;
        }
        out.push_back(s.substr(i, j - i));
        i = j;
      }
      return out;
    }

    std::vector<int> bpe(const std::string &word) const
    {
      std::vector<std::string> parts;
      for (unsigned char b : word)
        parts.push_back(byte_symbol[b]);
      parts.back() += "</w>";
      while (parts.size() > 1)
      {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < parts.size(); ++i)
          if (auto r = ranks.find(parts[i] + ' ' + parts[i + 1]); r != ranks.end() && r->second < best)
            best = r->second, at = i;
        if (best == INT_MAX)
          break;
        std::string first = parts[at], second = parts[at + 1];
        std::vector<std::string> merged;
        for (size_t i = 0; i < parts.size(); ++i)
          if (i + 1 < parts.size() && parts[i] == first && parts[i + 1] == second)
            merged.push_back(first + second), ++i;
          else
            merged.push_back(parts[i]);
        parts = std::move(merged);
      }
      std::vector<int> ids;
      for (const auto &p : parts)
        ids.push_back(encoder.at(p));
      return ids;
    }
  };


  std::uint32_t crc32(const std::string &bytes)
  {
    static const auto table = []
    {
      std::array<std::uint32_t, 256> t{};
      for (std::uint32_t n = 0; n < 256; ++n)
      {
        std::uint32_t c = n;
        for (int k = 0; k < 8; ++k)
          c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        t[n] = c;
      }
      return t;
    }();
    std::uint32_t c = 0xFFFFFFFFu;
    for (unsigned char b : bytes)
      c = table[(c ^ b) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
  }

  void write_png(const fs::path &path, const std::vector<float> &planes, int height, int width)
  {
    auto be32 = [](std::uint32_t v) {
      return std::string{char(v >> 24), char(v >> 16), char(v >> 8), char(v)};
    };
    std::string raw;
    for (int y = 0; y < height; ++y)
    {
      raw += '\0'; // filter: none
      for (int x = 0; x < width; ++x)
        for (int c = 0; c < 3; ++c)
          raw += char(std::lround(255 * planes[(size_t(c) * height + y) * width + x]));
    }
    std::string deflate{char(0x78), char(0x01)};
    std::uint32_t a = 1, b = 0;
    for (unsigned char v : raw)
      a = (a + v) % 65521, b = (b + a) % 65521;
    for (size_t at = 0; at < raw.size(); at += 65535)
    {
      const size_t n = std::min<size_t>(65535, raw.size() - at);
      deflate += char(at + n == raw.size());
      deflate += char(n & 0xFF), deflate += char(n >> 8), deflate += char(~n & 0xFF), deflate += char((~n >> 8) & 0xFF);
      deflate.append(raw, at, n);
    }
    deflate += be32(b << 16 | a);
    auto chunk = [&](const std::string &type, const std::string &data) {
      return be32(std::uint32_t(data.size())) + type + data + be32(crc32(type + data));
    };
    std::ofstream out(path, std::ios::binary);
    out << "\x89PNG\r\n\x1A\n"
        << chunk("IHDR", be32(width) + be32(height) + std::string{8, 2, 0, 0, 0})
        << chunk("IDAT", deflate) << chunk("IEND", "");
    if (!out)
      throw std::runtime_error("cannot write " + path.string());
  }

  double seconds_since(std::chrono::steady_clock::time_point start)
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
}

int main(int argc, char **argv)
{
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  try
  {
    const char *usage = "usage: stable_diffusion MODEL_DIR PROMPT... [-o FILE.png] [--steps N] [--guidance G] "
                        "[--seed S] [--cpu|--cuda|--webgpu] [--f32]";
    Device device = webgpu_availability().available        ? Device::webgpu()
                    : CudaJitKernel::availability().available ? Device::cuda()
                                                              : Device::cpu();
    fs::path dir, output = "image.png";
    std::string prompt;
    int steps = 20;
    float guidance_scale = 7.5f;
    unsigned seed = 0;
    nn::HalfFloats halves = nn::HalfFloats::Keep;
    auto value = [&](int &i) {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(argv[i]) + " needs a value");
      return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i)
    {
      std::string arg = argv[i];
      if (arg == "-o" || arg == "--output")
        output = value(i);
      else if (arg == "--steps")
        steps = std::stoi(value(i));
      else if (arg == "--guidance")
        guidance_scale = std::stof(value(i));
      else if (arg == "--seed")
        seed = unsigned(std::stoul(value(i)));
      else if (arg == "--cpu")
        device = Device::cpu();
      else if (arg == "--cuda")
        device = Device::cuda();
      else if (arg == "--webgpu")
        device = Device::webgpu();
      else if (arg == "--f32")
        halves = nn::HalfFloats::Widen;
      else if (arg == "--help")
      {
        std::cout << usage << '\n';
        return 0;
      }
      else if (dir.empty())
        dir = arg;
      else
        prompt += (prompt.empty() ? "" : " ") + arg;
    }
    if (const auto out = webgpu_export_directory(); !out.empty())
    {
      if (dir.empty())
        throw std::runtime_error(usage);
      using Inputs = std::vector<std::pair<std::string, std::shared_ptr<const Tensor>>>;
      auto save = [&](const T &expression, const char *name, const Inputs &inputs) {
        export_webgpu(generate(expression, {Backend::WGSL, name}), out, inputs);
        std::printf("exported %s\n", name);
      };
      {
        Weights w(weights_file(dir / "text_encoder", "model"), halves);
        auto ids = zeros({ClipTokenizer::length});
        save(text_model(w, ids), "text_model", {{"ids", ids}});
      }
      auto latent = zeros({1, 4, 64, 64});
      {
        Weights w(weights_file(dir / "unet", "diffusion_pytorch_model"), halves);
        auto t = zeros({1}), alpha = zeros({1}), alpha_prev = zeros({1}), guidance = zeros({1});
        auto context = zeros({2, 77, 768});
        save(diffusor(w, latent, t, context, alpha, alpha_prev, guidance), "diffusor",
             {{"latent", latent}, {"t", t}, {"context", context}, {"alpha", alpha},
              {"alpha_prev", alpha_prev}, {"guidance", guidance}});
      }
      {
        Weights w(weights_file(dir / "vae", "diffusion_pytorch_model"), halves);
        save(decoder(w, latent), "decoder", {{"latent", latent}});
      }
      for (const auto &page : fs::directory_iterator(fs::path(__FILE__).parent_path() / "stable_diffusion"))
        fs::copy_file(page.path(), out / page.path().filename(), fs::copy_options::overwrite_existing);
      for (const char *file : {"vocab.json", "merges.txt"})
        fs::copy_file(dir / "tokenizer" / file, out / file, fs::copy_options::overwrite_existing);
      return 0;
    }
    if (dir.empty() || prompt.empty() || steps < 1 || steps > 999)
      throw std::runtime_error(usage);

    auto compile = [&](const T &expression, const char *name) {
      auto start = std::chrono::steady_clock::now();
      auto generated = generate(expression, {default_backend(device), name});
      std::printf("generated %s: %zu stages in %.1f s\n", name, generated.plan.stages.size(), seconds_since(start));
      start = std::chrono::steady_clock::now();
      auto kernel = Kernel::compile(std::move(generated), device);
      std::printf("compiled %s in %.1f s\n", name, seconds_since(start));
      return kernel;
    };
    const char *target = device.kind() == Device::Kind::CUDA     ? "CUDA"
                         : device.kind() == Device::Kind::WebGPU ? "WebGPU"
                                                                 : "the CPU";
    std::printf("Stable Diffusion on %s: \"%s\", %d steps, guidance %.1f, seed %u\n", target, prompt.c_str(),
                steps, guidance_scale, seed);

    std::vector<float> contexts;
    {
      ClipTokenizer tokenizer(dir / "tokenizer");
      Weights w(weights_file(dir / "text_encoder", "model"), halves);
      auto ids = zeros({ClipTokenizer::length});
      auto text = compile(text_model(w, ids), "text_model");
      for (const std::string &p : {std::string(), prompt})
      {
        const auto encoded = tokenizer.encode(p);
        std::copy(encoded.begin(), encoded.end(), ids->values().begin());
        const auto embedding = text.run();
        contexts.insert(contexts.end(), embedding.begin(), embedding.end());
      }
    }

    std::vector<float> noise(4 * 64 * 64);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    for (float &v : noise)
      v = normal(rng);
    auto latent = tensor({1, 4, 64, 64}, noise);
    Weights vae(weights_file(dir / "vae", "diffusion_pytorch_model"), halves);
    const auto decoded = decoder(vae, latent);
    {
      auto start = std::chrono::steady_clock::now();
      Weights w(weights_file(dir / "unet", "diffusion_pytorch_model"), halves);
      std::printf("loaded the UNet in %.1f s\n", seconds_since(start));
      auto t = zeros({1}), alpha = zeros({1}), alpha_prev = zeros({1});
      auto context = tensor({2, 77, 768}, contexts);
      auto guidance = tensor({1}, {guidance_scale});
      start = std::chrono::steady_clock::now();
      auto graph = diffusor(w, latent, t, context, alpha, alpha_prev, guidance);
      std::printf("built the diffusor graph in %.1f s\n", seconds_since(start));
      auto step = compile(graph, "diffusor");

      std::vector<double> cumulative(1000);
      double product = 1;
      for (int i = 0; i < 1000; ++i)
      {
        const double beta = std::pow(std::sqrt(0.00085) + (std::sqrt(0.012) - std::sqrt(0.00085)) * i / 999, 2);
        cumulative[i] = product *= 1 - beta;
      }
      std::vector<int> timesteps;
      for (int i = 0; i < steps; ++i)
        timesteps.push_back(1 + i * (1000 / steps));
      for (int i = int(timesteps.size()) - 1; i >= 0; --i)
      {
        const auto start = std::chrono::steady_clock::now();
        t->values()[0] = float(timesteps[i]);
        alpha->values()[0] = float(cumulative[timesteps[i]]);
        alpha_prev->values()[0] = i ? float(cumulative[timesteps[i - 1]]) : 1.0f;
        const auto next = step.run();
        std::copy(next.begin(), next.end(), latent->values().begin());
        std::printf("step %zu/%zu (t = %d): %.3f s\n", timesteps.size() - i, timesteps.size(), timesteps[i],
                    seconds_since(start));
      }
    }

    auto decode = compile(decoded, "decoder");
    const auto start = std::chrono::steady_clock::now();
    const auto image = decode.run();
    std::printf("decoded in %.3f s\n", seconds_since(start));
    write_png(output, image, 512, 512);
    std::printf("wrote %s\n", output.string().c_str());
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "stable_diffusion: " << e.what() << '\n';
    return 1;
  }
}
