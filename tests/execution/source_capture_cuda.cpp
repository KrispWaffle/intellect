#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

int main() {
  auto a = tensor({64, 64}, std::vector<float>(64 * 64, 1));
  auto b = tensor({64, 64}, std::vector<float>(64 * 64, 2));
  GenerateOptions graph;
  graph.backend = genType::CUDA;
  graph.kernel_name = "tuned_capture";
  CudaJitOptions options;
  options.tune.enabled = true;
  options.tune.budget = std::chrono::milliseconds(5000);
  options.graphs = true;
  auto kernel = CudaJitKernel::compile(matmul(a, b), graph, options);
  std::vector<float> output(64 * 64, std::numeric_limits<float>::quiet_NaN());
  kernel.run_into(output);
  if (!std::all_of(output.begin(), output.end(), [](float value) { return value == 128; }))
    throw std::runtime_error("initial CUDA output");
  auto moved = std::move(kernel);
  std::fill(a->values().begin(), a->values().end(), 3);
  std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
  moved.run_into(output);
  if (!std::all_of(output.begin(), output.end(), [](float value) { return value == 384; }))
    throw std::runtime_error("moved CUDA output");
  if (moved.tuning().state != CudaTuneState::Measured)
    throw std::runtime_error("CUDA tuning did not complete");
  std::cout << "CUDA replays " << moved.graphs().replays << '\n';
}
