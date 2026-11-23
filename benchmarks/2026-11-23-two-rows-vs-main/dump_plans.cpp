#include "intellect.hpp"
#include "../../examples/training/transformer.hpp"
#include <iostream>
int main() {
  auto t = [](std::vector<int> s) { return nn::uniform(s, -1.0f, 1.0f); };
  struct S { std::string name; TensorPtr out; };
  std::vector<S> shapes = {
      {"8x255 by 255x256", matmul(t({8, 255}), t({255, 256}))},
      {"8x256 by 256x256", matmul(t({8, 256}), t({256, 256}))},
      {"8x127 by 127x512", matmul(t({8, 127}), t({127, 512}))},
      {"8x128 by 128x512", matmul(t({8, 128}), t({128, 512}))},
      {"4x8x256 by 4x256x128", matmul(t({4, 8, 256}), t({4, 256, 128}))},
      {"4x8x256 by 4x256x256", matmul(t({4, 8, 256}), t({4, 256, 256}))},
      {"matmul 256^3", matmul(t({256, 256}), t({256, 256}))},
      {"matmul 512^3", matmul(t({512, 512}), t({512, 512}))},
      {"matmul 1024^3", matmul(t({1024, 1024}), t({1024, 1024}))},
      {"matmul 64x256x512", matmul(t({64, 256}), t({256, 512}))},
      {"relu(x @ w + b) 512x1024x1024", relu(matmul(t({512, 1024}), t({1024, 1024})) + t({1024}))},
      {"attention PV 12x512x512x64", matmul(t({12, 512, 512}), t({12, 512, 64}))},
      {"attention QK^T 12x512x64x512", matmul(t({12, 512, 64}), permute(t({12, 512, 64}), {0, 2, 1}))},
  };
  nn::manual_seed(7);
  transformer::Transformer model(30, transformer::Config{64, 128, 4, 2});
  TensorPtr tokens = zeros({64});
  shapes.push_back({"transformer forward", model.forward(tokens)});
  for (const auto &s : shapes) {
    const auto g = generate(s.out, GenerateOptions{genType::C});
    std::string plan;
    for (const auto &stage : g.plan.stages)
      if (stage.compute && stage.compute->op == Op::MATMUL)
        plan += (plan.empty() ? "" : "; ") + schedule_text(stage.schedule) + " [" +
                std::to_string(stage.compute->src[0]->shape.back()) + "x" + std::to_string(stage.compute->src[1]->shape.back()) +
                " m" + std::to_string(stage.compute->src[0]->shape[stage.compute->src[0]->shape.size() - 2]) + "]";
    std::cout << s.name << ": " << plan << "\n";
  }
}
