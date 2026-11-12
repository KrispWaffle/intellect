// The choices in how a shared tile's copies and steps are written, timed on
// the 64x64 register tile of a 1024x1024x1024 matmul against the handwritten
// tile (#93 step 3). Without an argument it times shared_tile(stage, 4) as
// generated; with a file it runs that CUDA source with the same launches;
// --print writes the generated source. A first argument --transposed makes
// the matmul read its right operand in place through transpose. GPU-event medians of 9 samples of 20
// calls, the two kernels alternating, the output of every call compared
// bitwise with the handwritten tile's on the other of two input sets than the
// call before. ablation.sh derives the variants and holds the GPU lock.
#include "intellect.hpp"
#include "backends/cuda/render.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

int main(int argc, char **argv) {
  const int size = 1024;
  const bool transposed = argc > 1 && std::string(argv[1]) == "--transposed";
  const std::string argument = argc > 1 + transposed ? argv[1 + transposed] : "";
  nn::manual_seed(42);
  auto a = nn::uniform({size, size}, -1.0f, 1.0f), b = nn::uniform({size, size}, -1.0f, 1.0f);
  GenerateOptions options{genType::CUDA};
  options.schedule = ScheduleMode::Baseline;
  // Default reads the view in place; Baseline would copy it first.
  if (transposed) options.schedule = ScheduleMode::Default;
  GeneratedKernel scalar = generate(matmul(a, transposed ? transpose(b) : b), options);
  if (scalar.plan.stages.size() != 1) { std::cerr << "the plan is not one matmul stage\n"; return 1; }
  scalar.plan.stages[0].schedule = {};
  auto render = [&](const StageSchedule &schedule) {
    GeneratedKernel g = scalar;
    g.plan.stages.at(0).schedule = schedule;
    auto code = generate_cuda(g.plan, g.kernel_name);
    g.source = std::move(code.source);
    g.launches = std::move(code.launches);
    return g;
  };
  GeneratedKernel recipe = render(shared_tile(scalar.plan.stages.at(0), 4));
  if (argument == "--print") {
    std::cout << recipe.source;
    return 0;
  }
  if (!argument.empty()) {
    std::ifstream file(argument);
    if (!file) { std::cerr << "cannot read " << argument << '\n'; return 2; }
    std::stringstream text;
    text << file.rdbuf();
    recipe.source = text.str();
  }
  if (!CudaJitKernel::availability(0).available) { std::cerr << "no CUDA\n"; return 77; }
  auto tile = CudaJitKernel::compile(render(StageSchedule{ScheduleKind::CudaMatmul, 64, 64, 16}));
  auto variant = CudaJitKernel::compile(recipe);
  const std::shared_ptr<const Tensor> sets[2][2] = {
      {a, b}, {nn::uniform({size, size}, -1.0f, 1.0f), nn::uniform({size, size}, -1.0f, 1.0f)}};
  auto bind = [&](CudaJitKernel &kernel, int set) {
    for (const auto &binding : scalar.bindings)
      if (binding.role == BufferRole::Input)
        kernel.bind_input(binding.argument_index, sets[set][binding.input == b]);
  };
  const size_t count = size_t(size) * size;
  std::vector<float> reference[2] = {std::vector<float>(count), std::vector<float>(count)}, output(count);
  for (int set : {0, 1}) {
    bind(tile, set);
    tile.run_into(reference[set]);
  }
  if (reference[0] == reference[1]) { std::cerr << "both input sets give the same result\n"; return 1; }
  std::vector<double> tile_ms, variant_ms;
  for (int sample = -1; sample < 9; ++sample)
    for (CudaJitKernel *kernel : {&tile, &variant}) {
      const int set = (sample + 2) % 2;
      bind(*kernel, set);
      std::fill(output.begin(), output.end(), std::numeric_limits<float>::quiet_NaN());
      kernel->run_batched_into(output, 20);
      if (std::memcmp(output.data(), reference[set].data(), count * sizeof(float)) != 0) {
        std::cerr << "MISMATCH " << (kernel == &tile ? "tile" : "variant") << '\n';
        return 1;
      }
      if (sample >= 0) (kernel == &tile ? tile_ms : variant_ms).push_back(kernel->timings().execution_ms / 20);
    }
  std::sort(tile_ms.begin(), tile_ms.end());
  std::sort(variant_ms.begin(), variant_ms.end());
  std::cout << tile_ms[4] << ',' << variant_ms[4] << '\n';
  return 0;
}
