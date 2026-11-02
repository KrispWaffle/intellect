#include "tasks.hpp"
#include <iostream>

int intellect_task_simple();
int intellect_task_basic();
int intellect_task_basic_jit();
int intellect_task_backends();
int intellect_task_ir();
int intellect_task_linear_regression();
int intellect_task_spiral();
int intellect_task_emit_program(int, char **);
int intellect_task_emit_matmul(int, char **);
int intellect_task_jit(int, char **);
int intellect_task_cuda(int, char **);
int intellect_task_schedule(int, char **);
int intellect_task_cuda_tuning(int, char **);
int intellect_task_execution(int, char **);
int intellect_task_function_jit(int, char **);
int intellect_task_kernel_analysis(int, char **);
int intellect_task_mnist(int, char **);
int intellect_task_viz(int, char **);
int intellect_task_matmul_bench(int, char **);
int intellect_task_cpu_schedule_bench(int, char **);
int intellect_task_cuda_bench(int, char **);
int intellect_task_cuda_matmul_bench(int, char **);
int intellect_task_cuda_residency_bench(int, char **);
int intellect_task_pytorch_bench(int, char **);

namespace {
template <int (*Run)()>
int no_arguments(int argc, char **argv) {
  if (argc != 1) {
    std::cerr << "intellect: " << argv[0] << " takes no arguments\n";
    return 2;
  }
  return Run();
}
const Task tasks[]{
    {"simple", TaskKind::Example, no_arguments<intellect_task_simple>},
    {"basic", TaskKind::Example, no_arguments<intellect_task_basic>},
    {"basic_jit", TaskKind::Example, no_arguments<intellect_task_basic_jit>},
    {"backends", TaskKind::Example, no_arguments<intellect_task_backends>},
    {"ir", TaskKind::Example, no_arguments<intellect_task_ir>},
    {"linear_regression", TaskKind::Example, no_arguments<intellect_task_linear_regression>},
    {"spiral", TaskKind::Example, no_arguments<intellect_task_spiral>},
    {"emit_program", TaskKind::Example, intellect_task_emit_program},
    {"emit_matmul", TaskKind::Example, intellect_task_emit_matmul},
    {"jit", TaskKind::Example, intellect_task_jit},
    {"cuda", TaskKind::Example, intellect_task_cuda},
    {"schedule", TaskKind::Example, intellect_task_schedule},
    {"cuda_tuning", TaskKind::Example, intellect_task_cuda_tuning},
    {"execution", TaskKind::Example, intellect_task_execution},
    {"function_jit", TaskKind::Example, intellect_task_function_jit},
    {"kernel_analysis", TaskKind::Example, intellect_task_kernel_analysis},
    {"mnist", TaskKind::Example, intellect_task_mnist},
    {"viz", TaskKind::Example, intellect_task_viz},
    {"matmul", TaskKind::Benchmark, intellect_task_matmul_bench},
    {"cpu_schedule", TaskKind::Benchmark, intellect_task_cpu_schedule_bench},
    {"cuda", TaskKind::Benchmark, intellect_task_cuda_bench},
    {"cuda_matmul", TaskKind::Benchmark, intellect_task_cuda_matmul_bench},
    {"cuda_residency", TaskKind::Benchmark, intellect_task_cuda_residency_bench},
    {"pytorch", TaskKind::Benchmark, intellect_task_pytorch_bench},
};
} // namespace

std::span<const Task> intellect_tasks() { return tasks; }
