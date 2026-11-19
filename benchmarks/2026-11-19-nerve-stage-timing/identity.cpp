// Hashes each kernel's launch descriptors, its last command slot and its result, with stage
// timing off, so two builds of Nerve can be compared byte for byte. See README.md for the build.
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <cstdio>

using nerve_detail::ProgramAccess;

static std::uint64_t fnv(const std::uint8_t *p, size_t n, std::uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

int main() {
  NerveContext context = NerveContext::create();
  auto &device = *ProgramAccess::state(context);
  NerveOptions options;
  options.context = context;
  auto in = [](std::vector<int> shape) {
    size_t n = 1;
    for (int d : shape) n *= d;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = static_cast<float>(i % 7) * 0.25f;
    return tensor(shape, v);
  };
  std::vector<std::pair<std::string, TensorPtr>> graphs = {
      {"add", in({1000}) + tensor(1.0f)},
      {"matmul", matmul(in({64, 48}), in({48, 32}))},
      {"sum of a million", sum(in({1000, 1000}) * in({1000, 1000}), {0, 1}, true)},
      {"row means", mean(in({300, 4000}), {-1}, true)},
      {"log_softmax", nn::log_softmax(in({16, 1000}))},
      {"conv", nn::conv2d(in({2, 4, 32, 32}), in({8, 4, 3, 3}), in({8}), 1, 1)},
  };
  std::vector<NerveKernel> kernels;
  for (auto &[name, graph] : graphs) {
    kernels.push_back(NerveKernel::compile(generate(graph, {genType::CUDA}), options));
    const auto bytes = ProgramAccess::dump(kernels.back());
    std::vector<float> out = kernels.back().run();
    const std::uint8_t *slot = device.compute.commands.host + (device.submitted % 64) * 128;
    std::printf("%-18s launches %zu  descriptors %016llx  commands %016llx  result %016llx\n", name.c_str(),
                kernels.back().generated().launches.size(), (unsigned long long)fnv(bytes.data(), bytes.size()),
                (unsigned long long)fnv(slot, 128),
                (unsigned long long)fnv(reinterpret_cast<const std::uint8_t *>(out.data()), out.size() * 4));
  }
  ProgramAccess::link(kernels[2], 0, &kernels[3]);
  ProgramAccess::link(kernels[3], static_cast<std::uint32_t>(ProgramAccess::stages(kernels[2]).size()), nullptr);
  for (size_t i : {2, 3}) {
    const auto bytes = ProgramAccess::dump(kernels[i]);
    std::printf("linked %zu           descriptors %016llx\n", i, (unsigned long long)fnv(bytes.data(), bytes.size()));
  }
}
