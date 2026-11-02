// A small character-level transformer. No dataset download is needed.
// transformer [--cpu|--cuda] [--steps N] [--lr X] [--context N] [--width N] [--heads N]
//             [--layers N] [--inspect] [--source]
#include "intellect.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  using T = std::shared_ptr<Tensor>;
  const std::string corpus =
      "the cat sat on the mat.\n"
      "the dog sat on the log.\n"
      "a cat and a dog ran to the mat.\n"
      "the dog saw the cat on the log.\n"
      "a small cat sat by a big dog.\n";

  struct Config
  {
    int context = 16, width = 32, heads = 2, layers = 2;
  };

  void inspect_kernel(const char *name, Kernel &kernel, bool source)
  {
    // Warm up once; measure synchronous run(), including host transfers.
    kernel.run();
    constexpr int samples = 10;
    double wall_ms = 0, allocation_ms = 0, upload_ms = 0;
    double execution_ms = 0, download_ms = 0;
    const bool cuda = kernel.device().kind() == Device::Kind::CUDA;
    for (int i = 0; i < samples; ++i) {
      auto start = std::chrono::steady_clock::now();
      kernel.run();
      wall_ms += std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count();
      if (cuda) {
        const auto &t = kernel.cuda().timings();
        allocation_ms += t.allocation_ms;
        upload_ms += t.upload_ms;
        execution_ms += t.execution_ms;
        download_ms += t.download_ms;
      }
    }
    const auto &g = kernel.generated();
    size_t input_bytes = 0, scratch_bytes = 0, output_bytes = 0;
    for (const auto &b : g.bindings) {
      if (b.role == BufferRole::Input) input_bytes += b.byte_size;
      else if (b.role == BufferRole::Scratch) scratch_bytes += b.byte_size;
      else output_bytes += b.byte_size;
    }
    std::cout << "\n=== " << name << " kernel ===\n"
              << "Device: " << (cuda ? "CUDA" : "CPU")
              << "; source bytes: " << g.source.size()
              << "; buffer arguments: " << g.bindings.size() << '\n'
              << "Logical buffer bytes: inputs=" << input_bytes
              << " scratch=" << scratch_bytes << " output=" << output_bytes << '\n'
              << "Mean run() wall time over " << samples << " warm runs: "
              << wall_ms / samples << " ms (excludes compilation)\n";
    if (cuda) {
      const auto &t = kernel.cuda().timings();
      const auto &s = kernel.cuda().scratch_info();
      std::cout << "Compile timings: NVRTC=" << t.nvrtc_ms
                << " ms, module load=" << t.module_load_ms << " ms\n"
                << "Mean CUDA timings (ms): allocation=" << allocation_ms / samples
                << " upload=" << upload_ms / samples
                << " execution=" << execution_ms / samples
                << " download=" << download_ms / samples << '\n'
                << "Scratch allocation plan: logical=" << s.logical_bytes
                << " physical=" << s.physical_bytes << " bytes; allocations="
                << s.allocations << " (not total device memory)\n"
                << "CUDA launches per run: " << g.launches.size() << '\n';
      for (size_t i = 0; i < g.launches.size(); ++i) {
        const auto &l = g.launches[i];
        std::cout << "  " << i << ": " << l.entry_name
                  << " grid=" << l.grid_x << " block=" << l.block_x
                  << " outputs=" << l.output_numel
                  << " shared_bytes=" << l.shared_bytes << " reads=[";
        for (size_t j = 0; j < l.read_buffers.size(); ++j)
          std::cout << (j ? "," : "") << l.read_buffers[j];
        std::cout << "] writes=" << l.destination_buffer << '\n';
      }
    }
    std::cout << "Buffers (indices match launch reads/writes):\n";
    for (const auto &b : g.bindings)
      std::cout << "  " << b.argument_index << ' '
                << (b.role == BufferRole::Input ? "input" :
                    b.role == BufferRole::Scratch ? "scratch" : "output")
                << " shape=" << shape_to_str(b.shape)
                << " dtype=" << dtype_to_str(b.dtype)
                << " elements=" << b.numel << " bytes=" << b.byte_size << '\n';
    std::cout << pretty_print_plan(g.plan);
    if (source) std::cout << "\nGenerated source for " << name << ":\n" << g.source << '\n';
  }

  // Pre-normalization blocks with multi-head causal attention, residuals and
  // a ReLU feed-forward network. Each head has its own query, key, value and
  // output weights, which equals splitting one wide projection into heads.
  // One-hot multiplication substitutes for an embedding lookup.
  struct Transformer
  {
    struct Block
    {
      std::vector<T> q, k, v, out;
      T ff1, ff2, gain1, bias1, gain2, bias2;
    };
    Config config;
    std::vector<T> parameters;
    T embedding, position, output, gain, bias, mask;
    std::vector<Block> blocks;

    T weight(int in, int out)
    {
      float bound = std::sqrt(3.0f / in);
      auto w = nn::uniform({in, out}, -bound, bound);
      parameters.push_back(w);
      return w;
    }
    T affine(float value)
    {
      auto p = tensor({config.width}, std::vector<float>(config.width, value));
      parameters.push_back(p);
      return p;
    }
    Transformer(int vocab, Config c) : config(c)
    {
      const int width = c.width, head = c.width / c.heads;
      embedding = weight(vocab, width);
      position = weight(c.context, width);
      for (int l = 0; l < c.layers; ++l)
      {
        Block b;
        b.gain1 = affine(1);
        b.bias1 = affine(0);
        for (int h = 0; h < c.heads; ++h)
        {
          b.q.push_back(weight(width, head));
          b.k.push_back(weight(width, head));
          b.v.push_back(weight(width, head));
          b.out.push_back(weight(head, width));
        }
        b.gain2 = affine(1);
        b.bias2 = affine(0);
        b.ff1 = weight(width, 4 * width);
        b.ff2 = weight(4 * width, width);
        blocks.push_back(b);
      }
      gain = affine(1);
      bias = affine(0);
      output = weight(width, vocab);
      std::vector<float> causal(c.context * c.context, 0);
      for (int i = 0; i < c.context; ++i)
        for (int j = i + 1; j < c.context; ++j)
          causal[i * c.context + j] = -1e9f;
      mask = tensor({c.context, c.context}, causal);
    }
    T norm(const T &x, const T &g, const T &b) const
    {
      auto centered = x - mean(x, {-1}, true);
      return centered / sqrt(mean(centered * centered, {-1}, true) + tensor(1e-5f)) * g + b;
    }
    T operator()(const T &tokens) const
    {
      auto scale = tensor(std::sqrt(float(config.width / config.heads)));
      auto x = matmul(tokens, embedding) + position;
      for (const auto &b : blocks)
      {
        auto n = norm(x, b.gain1, b.bias1);
        T attended;
        for (int h = 0; h < config.heads; ++h)
        {
          auto scores = matmul(matmul(n, b.q[h]), transpose(matmul(n, b.k[h]))) / scale + mask;
          auto attention = exp(nn::log_softmax(scores, -1));
          auto head = matmul(matmul(attention, matmul(n, b.v[h])), b.out[h]);
          attended = attended ? attended + head : head;
        }
        x = x + attended;
        n = norm(x, b.gain2, b.bias2);
        x = x + matmul(relu(matmul(n, b.ff1)), b.ff2);
      }
      return matmul(norm(x, gain, bias), output);
    }
  };
} // namespace

int main(int argc, char **argv)
{
  try
  {
    // Use the GPU when CUDA is available, otherwise the CPU, unless a flag picks one.
    bool cuda = CudaJitKernel::availability().available;
    bool inspect = false, source = false;
    int steps = 2000;
    float lr = 0.002f;
    Config config;
    auto number = [&](int &i, const std::string &flag)
    {
      if (i + 1 >= argc)
        throw std::runtime_error(flag + " needs a value");
      std::string value = argv[++i];
      size_t used = 0;
      int n = std::stoi(value, &used);
      if (used != value.size() || n < 1)
        throw std::runtime_error(flag + " must be a positive integer");
      return n;
    };
    for (int i = 1; i < argc; ++i)
    {
      std::string arg = argv[i];
      if (arg == "--cpu")
        cuda = false;
      else if (arg == "--cuda")
        cuda = true;
      else if (arg == "--inspect")
        inspect = true;
      else if (arg == "--source")
        source = inspect = true;
      else if (arg == "--steps")
        steps = number(i, arg);
      else if (arg == "--context")
        config.context = number(i, arg);
      else if (arg == "--width")
        config.width = number(i, arg);
      else if (arg == "--heads")
        config.heads = number(i, arg);
      else if (arg == "--layers")
        config.layers = number(i, arg);
      else if (arg == "--lr" && i + 1 < argc)
        lr = std::stof(argv[++i]);
      else if (arg == "--help")
      {
        std::cout << "usage: transformer [--cpu|--cuda] [--steps N] [--lr X] [--context N] [--width N] [--heads N] [--layers N] [--inspect] [--source]\n"
                  << "defaults: --steps 2000 --lr 0.002 --context 16 --width 32 --heads 2 --layers 2\n"
                  << "--cpu, --cuda: choose the device; without either, CUDA when available, otherwise the CPU\n"
                  << "--inspect: report and benchmark prediction/loss kernels, then exit without training\n"
                  << "--source: also print generated source; implies --inspect\n";
        return 0;
      }
      else
        throw std::runtime_error("usage: transformer [--cpu|--cuda] [--steps N] [--lr X] [--context N] [--width N] [--heads N] [--layers N] [--inspect] [--source]");
    }
    if (config.width % config.heads)
      throw std::runtime_error("--width must be a multiple of --heads");
    if (config.context >= int(corpus.size()))
      throw std::runtime_error("--context must be shorter than the built-in text");
    const int context = config.context;
    nn::manual_seed(7);
    std::string vocabulary = corpus;
    std::sort(vocabulary.begin(), vocabulary.end());
    vocabulary.erase(std::unique(vocabulary.begin(), vocabulary.end()), vocabulary.end());
    int vocab = static_cast<int>(vocabulary.size());
    auto x = zeros({context, vocab});
    auto y = zeros({context});
    auto fill = [&](int start)
    {
      std::fill(x->values().begin(), x->values().end(), 0.0f);
      for (int t = 0; t < context; ++t)
      {
        x->values()[t * vocab + vocabulary.find(corpus[(start + t) % corpus.size()])] = 1;
        y->values()[t] = float(vocabulary.find(corpus[(start + t + 1) % corpus.size()]));
      }
    };
    Transformer model(vocab, config);
    auto logits = model(x);
    auto loss = nn::sparse_categorical_crossentropy(logits, y);
    CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
    // Share one context across loss, gradients, updates, and inference.
    if (cuda)
      options.cuda.context = CudaContext::create(0);
    std::cout << "Transformer: " << (cuda ? "CUDA" : "CPU") << ", context " << context
              << ", width " << config.width << ", " << config.heads << " heads, "
              << config.layers << " layers, vocabulary " << vocab << ", "
              << model.parameters.size() << " parameter tensors\nCompiling kernels..." << std::endl;
    auto predict = Kernel::compile(logits, options);
    auto measure = Kernel::compile(loss, options);
    // Changing the last token must not affect any earlier position.
    fill(0);
    if (inspect) {
      std::cout << "Inspecting forward prediction and loss only; optimizer/gradient kernels are excluded.\n";
      inspect_kernel("prediction", predict, source);
      inspect_kernel("loss", measure, source);
      return 0;
    }
    auto before = predict.run();
    for (int c = 0; c < vocab; ++c)
      x->values()[(context - 1) * vocab + c] = 0;
    x->values()[(context - 1) * vocab] = 1;
    auto after = predict.run();
    for (int i = 0; i < (context - 1) * vocab; ++i)
      if (!std::isfinite(before[i]) || !std::isfinite(after[i]) ||
          std::abs(before[i] - after[i]) > 1e-5f)
        throw std::runtime_error("causal attention check failed");
    std::cout << "Causal attention check passed\n"
              << std::flush;

    auto average_loss = [&]()
    {
      float total = 0;
      for (int start = 0; start < int(corpus.size()); ++start)
      {
        fill(start);
        total += measure.run().at(0);
      }
      return total / corpus.size();
    };
    float initial = average_loss();
    nn::Adam optimizer(model.parameters, lr);
    auto train = optimizer.compile(loss, options);
    for (int i = 0; i < steps; ++i)
    {
      fill(i % int(corpus.size()));
      float value = train();
      if (!std::isfinite(value))
        throw std::runtime_error("non-finite training loss");
      if (i % 50 == 0 || i == steps - 1)
        std::cout << "step " << i + 1 << '/' << steps << " loss " << value << std::endl;
    }
    float final = average_loss();
    std::cout << "Mean training loss: " << initial << " -> " << final << '\n';
    if (!std::isfinite(final) || !(final < initial))
      throw std::runtime_error("training loss did not decrease");

    // Greedy next-character generation, using a rolling context window.
    std::string generated = corpus.substr(0, context);
    for (int i = 0; i < 120; ++i)
    {
      std::fill(x->values().begin(), x->values().end(), 0.0f);
      for (int t = 0; t < context; ++t)
        x->values()[t * vocab + vocabulary.find(generated[generated.size() - context + t])] = 1;
      auto values = predict.run();
      auto last = values.begin() + (context - 1) * vocab;
      generated += vocabulary[std::max_element(last, last + vocab) - last];
    }
    std::cout << "Generated text:\n"
              << generated << '\n';
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << "transformer: " << e.what() << '\n';
    return 1;
  }
}
