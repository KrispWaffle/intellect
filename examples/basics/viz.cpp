#include "intellect.hpp"
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  std::string path = argc > 1 ? argv[1] : "";
  viz::enable();
  try {
    auto device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();

    {
      viz::Scope scope("rewrites");
      auto a = tensor({2, 3}, {1, 2, 3, 4, 5, 6});
      auto b = tensor({3, 2}, {1, 2, 3, 4, 5, 6});
      auto bias = tensor({2}, {10, 20});
      auto expr = sum(matmul(a, b) * (tensor(0.5f) + tensor(0.5f)) +
                          bias * tensor(2.0f),
                      {1});
      auto kernel = Kernel::compile(expr, device);
      auto out = kernel.run();
      std::printf("rewrites: %g %g\n", out[0], out[1]);
    }

    {
      viz::Scope scope("cuda schedule");
      auto x = nn::rand({512, 512});
      auto w = nn::rand({512, 512});
      auto bias = nn::rand({512});
      GenerateOptions options;
      options.backend = genType::CUDA;
      options.kernel_name = "linear";
      generate(relu(matmul(x, w) + bias), options);
    }

    {
      viz::Scope scope("assembly");
      auto x = tensor({3}, {1.5f, 2.0f, 3.5f});
      auto w = tensor({3}, {0.5f, 0.1f, -0.5f});
      GenerateOptions options;
      options.backend = genType::ASM;
      generate(x * w + tensor(0.1f), options);
    }

    {
      nn::manual_seed(0);
      auto x = nn::rand({16, 8});
      auto y = tensor({16}, {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0});
      auto l1 = nn::kaiming_uniform({16, 8});
      auto l2 = nn::kaiming_uniform({3, 16});
      auto logits = matmul(relu(matmul(x, transpose(l1))), transpose(l2));
      nn::Adam optim({l1, l2}, 0.01f);
      auto step = optim.compile(nn::sparse_categorical_crossentropy(logits, y), device);
      float first = step(), last = first;
      for (int i = 0; i < 20; i++)
        last = step();
      std::printf("training: loss %.4f -> %.4f\n", first, last);
    }

    if (path.empty()) {
      std::fflush(stdout);
      viz::serve();
      return 0;
    }
    viz::save(path);
  } catch (const std::exception &e) {
    std::cerr << "viz: error: " << e.what() << "\n";
    return 1;
  }
  std::cout << "Wrote " << path << "\n";
  return 0;
}
