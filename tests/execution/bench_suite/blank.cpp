#include "sum.hpp"

namespace {
double sum_1024(bench::Run &run) {
  Sum(run.device()).check(run);
  float out[1];
  return 1e3 * run.seconds(out, [](std::span<float>) {});
}
constexpr bench::Workload workloads[]{{"sum-1024", "ms", bench::Better::lower, sum_1024}};
}

int main(int argc, char **argv) { return bench::main("blank", workloads, argc, argv); }
