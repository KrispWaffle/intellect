// Writes the C source of every kernel the CPU JIT compiles for each workload
// at each size, one file per kernel, for compare.py:
//   intellect dump_sources.cpp OUT_DIR
// OUT_DIR/<workload>-<size>/<NNN>.c starts with "// kernel <name>". The size is
// the batch for mlp-* and attention-forward (a causal self-attention block over
// [batch, 16, 32]), and the rows (context or prompt length) for the others.
#include "intellect.hpp"
#include "runtime/capture_hooks.hpp"
#include "../../examples/training/mnist.hpp"
#include "../../examples/training/transformer.hpp"
#include "../../examples/webgpu/smollm.hpp"
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>

namespace fs = std::filesystem;
using T = std::shared_ptr<Tensor>;

namespace {
std::vector<GeneratedKernel> captured;

std::uint64_t capture(const GeneratedKernel &kernel) {
  captured.push_back(kernel);
  return captured.size();
}

CompileOptions cpu(const fs::path &cache) {
  CompileOptions options{Device::cpu()};
  options.native.compile_cache_directory = cache;
  return options;
}

T labels(int rows, int classes) {
  std::vector<float> values(rows);
  for (int i = 0; i < rows; ++i) values[i] = float(i % classes);
  return tensor({rows}, values);
}

nn::StateDict smollm_weights(const smollm::Config &c, int intermediate, int vocab) {
  nn::StateDict w;
  auto normal = [&](const std::string &name, std::vector<int> shape, float mean = 0, float std = 0.02f) {
    w[name] = nn::normal(std::move(shape), mean, std);
  };
  normal("model.embed_tokens.weight", {vocab, c.width});
  for (int layer = 0; layer < c.layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    normal(p + "input_layernorm.weight", {c.width}, 1, 0.1f);
    normal(p + "self_attn.q_proj.weight", {c.heads * c.head_dim, c.width});
    normal(p + "self_attn.k_proj.weight", {c.kv_heads * c.head_dim, c.width});
    normal(p + "self_attn.v_proj.weight", {c.kv_heads * c.head_dim, c.width});
    normal(p + "self_attn.o_proj.weight", {c.width, c.heads * c.head_dim});
    normal(p + "post_attention_layernorm.weight", {c.width}, 1, 0.1f);
    normal(p + "mlp.gate_proj.weight", {intermediate, c.width});
    normal(p + "mlp.up_proj.weight", {intermediate, c.width});
    normal(p + "mlp.down_proj.weight", {c.width, intermediate});
  }
  normal("model.norm.weight", {c.width}, 1, 0.1f);
  return w;
}

struct Workload {
  const char *name;
  std::vector<int> sizes;
  std::function<void(int, const CompileOptions &)> run;
};
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: dump_sources.cpp OUT_DIR\n";
    return 2;
  }
  const fs::path out = argv[1];
  const fs::path cache = out / "cache";
  nn::manual_seed(7);
  nn::Sequential mlp = mnist::mlp();
  const transformer::Config small;
  const smollm::Config smollm2_135m{576, 2, 9, 3, 64, 1e-5f, 100000.0f};
  const auto smollm_w = smollm_weights(smollm2_135m, 1536, 49152);

  auto mlp_forward = jit([&](const TensorList &in) { return TensorList{mlp.forward(flatten(in[0], 1))}; },
                         cpu(cache));
  const std::vector<Workload> workloads{
      {"mlp-forward", {32, 64, 100},
       [&](int batch, const CompileOptions &) { mlp_forward({nn::rand({batch, 1, 28, 28})}); }},
      {"mlp-step", {32, 64, 100},
       [&](int batch, const CompileOptions &o) {
         nn::Adam optim{mlp.parameters(), 0.001f};
         auto loss = nn::sparse_categorical_crossentropy(mlp.forward(flatten(nn::rand({batch, 1, 28, 28}), 1)),
                                                         labels(batch, 10));
         optim.compile(loss, o)();
       }},
      {"transformer-forward", {16, 32, 24},
       [&](int context, const CompileOptions &o) {
         transformer::Config c = small;
         c.context = context;
         transformer::Transformer model(30, c);
         auto f = jit([&](const TensorList &in) { return TensorList{model.forward(in[0])}; }, o);
         f({labels(context, 30)});
       }},
      {"transformer-step", {16, 32, 24},
       [&](int context, const CompileOptions &o) {
         transformer::Config c = small;
         c.context = context;
         transformer::Transformer model(30, c);
         nn::Adam optim{model.parameters(), 0.002f};
         optim.compile(nn::sparse_categorical_crossentropy(model.forward(labels(context, 30)), labels(context, 30)),
                       o)();
       }},
      {"attention-forward", {4, 8, 6},
       [&](int batch, const CompileOptions &o) {
         nn::manual_seed(11);
         nn::MultiheadAttention attention(32, 2, 0.0f, true, true);
         nn::LayerNorm norm(32);
         nn::Linear up(32, 128), down(128, 32);
         auto f = jit([&](const TensorList &in) {
           auto n = norm.forward(in[0]);
           auto x = in[0] + attention.forward(n, n, n, nullptr, true);
           return TensorList{x + down.forward(relu(up.forward(x)))};
         }, o);
         f({nn::rand({batch, 16, 32})});
       }},
      {"smollm2-forward", {16, 32, 24},
       [&](int prompt, const CompileOptions &o) {
         const smollm::Model model(smollm_w, smollm2_135m, prompt);
         auto last = tensor({1}, {float(prompt - 1)});
         Kernel::compile(model.logits(labels(prompt, 49152), last), o).run();
       }},
  };
  source_capture::on_compile = capture;
  for (const auto &w : workloads)
    for (int size : w.sizes) {
      captured.clear();
      w.run(size, cpu(cache));
      const fs::path dir = out / (std::string(w.name) + "-" + std::to_string(size));
      fs::create_directories(dir);
      for (size_t k = 0; k < captured.size(); ++k) {
        char file[16];
        std::snprintf(file, sizeof file, "%03zu.c", k);
        std::ofstream(dir / file) << "// kernel " << captured[k].kernel_name << "\n" << captured[k].source;
      }
      std::cout << dir.filename().string() << ": " << captured.size() << " kernels\n";
    }
}
