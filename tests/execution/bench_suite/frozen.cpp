#include "sum.hpp"

namespace {
double step(bench::Run &run) {
  const Sum sum(run.device());
  sum.check(run);
  return 1e3 * run.step_seconds({sum.x}, [&] {
    float loss[1];
    sum.run_into(loss);
    return loss[0];
  });
}
constexpr bench::Workload workloads[]{{"step", "ms", bench::Better::lower, step}};
}

int main(int argc, char **argv) { return bench::main("frozen", workloads, argc, argv); }
