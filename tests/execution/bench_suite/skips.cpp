#include "sum.hpp"

namespace {
double sum_1024(bench::Run &run) {
  Sum(run.device()).check(run);
  return 1.0;
}
constexpr bench::Workload workloads[]{{"sum-1024", "ms", bench::Better::lower, sum_1024}};
}

int main(int argc, char **argv) { return bench::main("skips", workloads, argc, argv); }
