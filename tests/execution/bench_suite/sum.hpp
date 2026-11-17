#include "../../../benchmarks/suite/bench.hpp"

struct Sum {
  std::shared_ptr<Tensor> x = nn::uniform({1024}, -1, 1);
  Kernel kernel;
  std::vector<float> want;
  explicit Sum(Device device) : kernel(Kernel::compile(sum(x), device)) {
    double total = 0;
    for (float v : x->values()) total += v;
    want = {float(total)};
  }
  void run_into(std::span<float> out) const { kernel.run_into(out); }
  void check(bench::Run &run) const {
    run.check("sum", [&](std::span<float> out) { run_into(out); }, want, 1e-4f);
  }
};
