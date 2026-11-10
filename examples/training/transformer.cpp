// A small character-level transformer. No dataset download is needed.
// transformer [--cpu|--cuda] [--steps N] [--lr X] [--context N] [--width N] [--heads N]
//             [--layers N] [--inspect] [--source]
#include "intellect.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <iostream>
#include <memory>
#include <numeric>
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

  struct Block : nn::Module
  {
    std::shared_ptr<nn::MultiheadAttention> self_attn;
    std::shared_ptr<nn::Linear> linear1, linear2;
    std::shared_ptr<nn::LayerNorm> norm1, norm2;
    Block(int width, int heads)
        : self_attn(register_module("self_attn", std::make_shared<nn::MultiheadAttention>(width, heads))),
          linear1(register_module("linear1", std::make_shared<nn::Linear>(width, 4 * width))),
          linear2(register_module("linear2", std::make_shared<nn::Linear>(4 * width, width))),
          norm1(register_module("norm1", std::make_shared<nn::LayerNorm>(width))),
          norm2(register_module("norm2", std::make_shared<nn::LayerNorm>(width)))
    {
    }
    T forward(const T &x) const
    {
      auto n = norm1->forward(x);
      auto attended = x + self_attn->forward(n, n, n, nullptr, true);
      return attended + linear2->forward(relu(linear1->forward(norm2->forward(attended))));
    }
  };

  struct Transformer : nn::Module
  {
    std::shared_ptr<nn::Embedding> token, position;
    std::vector<std::shared_ptr<Block>> blocks;
    std::shared_ptr<nn::LayerNorm> norm;
    std::shared_ptr<nn::Linear> output;
    T positions;
    Transformer(int vocab, const Config &c)
        : token(register_module("token", std::make_shared<nn::Embedding>(vocab, c.width))),
          position(register_module("position", std::make_shared<nn::Embedding>(c.context, c.width)))
    {
      for (int l = 0; l < c.layers; ++l)
        blocks.push_back(register_module("block" + std::to_string(l), std::make_shared<Block>(c.width, c.heads)));
      norm = register_module("norm", std::make_shared<nn::LayerNorm>(c.width));
      output = register_module("output", std::make_shared<nn::Linear>(c.width, vocab));
      std::vector<float> ids(c.context);
      std::iota(ids.begin(), ids.end(), 0.0f);
      positions = tensor({c.context}, ids);
    }
    T forward(const T &tokens) const
    {
      auto x = token->forward(tokens) + position->forward(positions);
      for (const auto &block : blocks)
        x = block->forward(x);
      return output->forward(norm->forward(x));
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
    // Window i holds the context characters from corpus[i], wrapping at the
    // end, and the character after each as its target.
    const int windows = int(corpus.size());
    std::vector<float> inputs, targets;
    for (int start = 0; start < windows; ++start)
      for (int t = 0; t < context; ++t)
      {
        inputs.push_back(float(vocabulary.find(corpus[(start + t) % windows])));
        targets.push_back(float(vocabulary.find(corpus[(start + t + 1) % windows])));
      }
    auto x = zeros({1, context});
    auto y = zeros({1, context});
    // Unshuffled, so every run of `windows` next() calls visits each window once.
    nn::Batches text({tensor({windows, context}, inputs), tensor({windows, context}, targets)},
                     {x, y}, false);
    Transformer model(vocab, config);
    auto logits = model.forward(reshape(x, {context}));
    auto loss = nn::sparse_categorical_crossentropy(logits, reshape(y, {context}));
    CompileOptions options{cuda ? Device::cuda(0) : Device::cpu()};
    // Share one context across loss, gradients, updates, and inference.
    if (cuda)
      options.cuda.context = CudaContext::create(0);
    std::cout << "Transformer: " << (cuda ? "CUDA" : "CPU") << ", context " << context
              << ", width " << config.width << ", " << config.heads << " heads, "
              << config.layers << " layers, vocabulary " << vocab << ", "
              << nn::parameter_count(model.parameters()) << " parameters\nCompiling kernels..." << std::endl;
    auto predict = Kernel::compile(logits, options);
    auto measure = Kernel::compile(loss, options);
    // Changing the last token must not affect any earlier position.
    text.next();
    if (inspect) {
      std::cout << "Inspecting forward prediction and loss only; optimizer/gradient kernels are excluded.\n";
      inspect_kernel("prediction", predict, source);
      inspect_kernel("loss", measure, source);
      return 0;
    }
    auto before = predict.run();
    x->values()[context - 1] = 0;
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
      for (int i = 0; i < windows; ++i)
      {
        text.next();
        total += measure.run().at(0);
      }
      return total / windows;
    };
    float initial = average_loss();
    nn::Adam optimizer(model.parameters(), lr);
    auto train = optimizer.compile(loss, options);
    for (int i = 0; i < steps; ++i)
    {
      text.next();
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
      for (int t = 0; t < context; ++t)
        x->values()[t] = float(vocabulary.find(generated[generated.size() - context + t]));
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
