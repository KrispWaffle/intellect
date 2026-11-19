#include "intellect.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  const std::string_view mode = argc > 1 ? argv[1] : "";
  const bool timed = mode == "cuda-timed";
  const bool cuda = mode == "cuda" || timed;
  if (cuda) {
    const auto availability = CudaJitKernel::availability();
    if (!availability.available) {
      std::cerr << availability.reason << '\n';
      return 77;
    }
  }
  std::optional<JitKernel> standalone;
  if (mode == "mixed")
    standalone.emplace(JitKernel::compile(tensor({1}, {2}) + tensor(1.f)));
  auto w = tensor({2}, {1, 2});
  auto x = tensor({2}, {2, -1});
  auto target = tensor({2}, {1, 0});
  auto residual = w * x - target;
  nn::SGD optimizer({w}, 0.1f);
  CompileOptions options = cuda ? Device::cuda() : Device::cpu();
  if (cuda) {
    options.cuda.graphs = !timed;
    options.cuda.stage_timing = timed;
  }
  auto step = nn::compile_resident(optimizer, sum(residual * residual), options);
  std::cout << "planned stages " << step.info().stages << '\n';
  for (float expected : {5.0f, 2.6f, 1.64f}) {
    float loss = step();
    if (!(std::fabs(loss - expected) < 1e-5f))
      throw std::runtime_error("resident loss");
    std::cout << loss << ' ';
  }
  step.download_state();
  if (!(std::fabs(w->values()[0] - 0.504f) < 1e-5f) ||
      !(std::fabs(w->values()[1] - 1.024f) < 1e-5f))
    throw std::runtime_error("resident state");
  std::cout << "\nresident training ok\n";
  if (cuda && !timed) {
    if (step.cuda_graphs().replays != 3) throw std::runtime_error("resident replay count");
    std::cout << "resident CUDA replays 3\n";
  }
  if (timed) {
    const auto &stages = step.cuda_timings().stage_ms;
    if (stages.empty() || !std::all_of(stages.begin(), stages.end(), [](double ms) { return ms > 0; }))
      throw std::runtime_error("resident stage times");
    std::cout << "resident CUDA stage times " << stages.size() << '\n';
  }
  if (standalone) {
    if (standalone->run() != std::vector<float>{3}) throw std::runtime_error("standalone output");
    std::cout << "standalone output verified\n";
  }
}
