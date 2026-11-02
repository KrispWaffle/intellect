// Traces a few kernels and shows them in the viz viewer: step through each
// kernel's graph rewrites, stage plan, linearized IR and source, and see when
// kernels compiled and ran.
//
// viz          serve the viewer at http://127.0.0.1:8000/ until Ctrl+C
// viz FILE     write it to FILE instead (FILE.json writes the raw trace)
//
// Any program gets the same viewer at exit when run with VIZ=1.
#include "intellect.hpp"
#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  std::string path = argc > 1 ? argv[1] : "";
  viz::enable();
  try {
    // Use the GPU when CUDA is available, otherwise the CPU.
    auto device = CudaJitKernel::availability().available ? Device::cuda() : Device::cpu();

    // (0.5 + 0.5) folds to 1, the multiply by one disappears and bias * 2
    // becomes bias + bias: one rewrite step each.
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

    // Source only, so no GPU is needed: the Default schedule fuses the bias
    // into a tiled matmul.
    {
      viz::Scope scope("cuda schedule");
      auto x = nn::rand({512, 512});
      auto w = nn::rand({512, 512});
      auto bias = nn::rand({512});
      GenerateOptions options;
      options.backend = genType::CUDA;
      options.schedule = ScheduleMode::Default;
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

    // A few training steps fill the profiler with compiles and runs.
    {
      nn::manual_seed(0);
      auto x = nn::rand({16, 8});
      auto y = tensor({16}, {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0});
      auto l1 = nn::kaiming_uniform({8, 16});
      auto l2 = nn::kaiming_uniform({16, 3});
      auto logits = matmul(relu(matmul(x, l1)), l2);
      nn::Adam optim({l1, l2}, 0.01f);
      auto step = optim.compile(nn::sparse_categorical_crossentropy(logits, y), device);
      float first = step(), last = first;
      for (int i = 0; i < 20; i++)
        last = step();
      std::printf("training: loss %.4f -> %.4f\n", first, last);
    }

    if (path.empty()) {
      std::fflush(stdout);
      viz::serve(); // http://127.0.0.1:8000/ until Ctrl+C
    }
    viz::save(path);
  } catch (const std::exception &e) {
    std::cerr << "viz: error: " << e.what() << "\n";
    return 1;
  }
  std::cout << "Wrote " << path << "\n";
  return 0;
}
