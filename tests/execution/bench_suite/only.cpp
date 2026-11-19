#include "sum.hpp"

namespace {
double sum_1024(bench::Run &run) {
  const Sum sum(run.device());
  sum.check(run);
  float out[1];
  return 1e3 * run.seconds(out, [&](std::span<float> o) { sum.run_into(o); });
}
constexpr bench::Workload workloads[]{{"sum-1024", "ms", bench::Better::lower, sum_1024, "webgpu"}};
}

int main(int argc, char **argv) { return bench::main("only", workloads, argc, argv); }
