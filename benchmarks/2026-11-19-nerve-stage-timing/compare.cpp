// Runs the same kernels with stage timing on CUDA and on Nerve and prints each
// stage's median GPU time on both, after checking both outputs agree: each
// backend in a block of its own, then Nerve with a CUDA run before each run.
#include "intellect.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {
constexpr int warmup = 20, runs = 201;

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

GeneratedKernel spins(std::vector<long long> cycles) {
  const int elements = 8192;
  const size_t n = elements, count = cycles.size();
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "spins";
  for (size_t s = 0; s < count; ++s) {
    k.source += "extern \"C\" __global__ void spins_stage_" + std::to_string(s) + "(";
    for (size_t b = 0; b <= count; ++b) k.source += (b ? ", float *b" : "const float *b") + std::to_string(b);
    k.source += ") {\n  for (const long long start = clock64(); clock64() - start < " + std::to_string(cycles[s]) +
                "ll;) {}\n  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < " + std::to_string(elements) +
                "u) b" + std::to_string(s + 1) + "[i] = b" + std::to_string(s) + "[i] + 1.0f;\n}\n";
  }
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {elements}, n, n * 4, tensor({elements}, std::vector<float>(n))});
  for (size_t b = 1; b <= count; ++b)
    k.bindings.push_back({b, b < count ? BufferRole::Scratch : BufferRole::Output, Dtype::FLOAT, {elements}, n, n * 4, nullptr});
  for (size_t s = 0; s < count; ++s) {
    KernelLaunch l{};
    l.entry_name = "spins_stage_" + std::to_string(s);
    l.block_x = 256;
    l.grid_x = elements / 256;
    l.output_numel = n;
    l.destination_buffer = s + 1;
    l.read_buffers = {s};
    k.launches.push_back(l);
  }
  return k;
}

TensorPtr filled(std::vector<int> shape, float scale) {
  size_t n = 1;
  for (int d : shape) n *= d;
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = scale * std::sin(0.013f * float(i));
  return tensor(shape, v);
}

void compare(const std::string &name, const GeneratedKernel &generated) {
  CompileOptions on_cuda{Device::cuda()}, on_nerve{Device::nerve()};
  on_cuda.cuda.stage_timing = true;
  on_nerve.nerve.stage_timing = true;
  auto cuda = Kernel::compile(generated, on_cuda);
  auto nerve = Kernel::compile(generated, on_nerve);
  const auto want = cuda.run(), got = nerve.run();
  for (size_t i = 0; i < want.size(); ++i)
    if (!(std::fabs(want[i] - got[i]) <= 1e-4f * (1 + std::fabs(want[i]))))
      throw std::runtime_error(name + ": output " + std::to_string(i) + " differs");
  const size_t stages = generated.launches.size();
  std::vector<std::vector<double>> c(stages), n(stages), mixed(stages);
  std::vector<double> c_sum, n_sum;
  auto collect = [&](const Kernel &kernel, const std::vector<float> &result, std::vector<std::vector<double>> &per_stage,
                     std::vector<double> *sums, const Kernel *between) {
    for (int r = 0; r < warmup + runs; ++r) {
      if (between) between->run();
      if (kernel.run() != result) throw std::runtime_error(name + ": a sampled run returned another result");
      if (r < warmup) continue;
      const auto &ms = kernel.device() == Device::cuda() ? kernel.cuda().timings().stage_ms : kernel.nerve().timings().stage_ms;
      if (ms.size() != stages) throw std::runtime_error(name + ": missing stage times");
      double sum = 0;
      for (size_t s = 0; s < stages; ++s) {
        per_stage[s].push_back(ms[s] * 1000);
        sum += ms[s] * 1000;
      }
      if (sums) sums->push_back(sum);
    }
  };
  collect(cuda, want, c, &c_sum, nullptr);
  collect(nerve, got, n, &n_sum, nullptr);
  collect(nerve, got, mixed, nullptr, &cuda);
  std::printf("%s (%zu stages): median sum CUDA %.2f us, Nerve %.2f us\n", name.c_str(), stages, median(c_sum), median(n_sum));
  for (size_t s = 0; s < stages; ++s)
    std::printf("  %-40s CUDA %9.2f us  Nerve %9.2f us  Nerve-CUDA %+8.2f us  Nerve after a CUDA run %9.2f us\n",
                generated.launches[s].entry_name.c_str(), median(c[s]), median(n[s]), median(n[s]) - median(c[s]), median(mixed[s]));
}
}

int main() {
  try {
    compare("spins 1x 3x 1x", spins({200000, 600000, 200000}));
    compare("spins 20x short", spins(std::vector<long long>(20, 2000)));
    GenerateOptions cuda{genType::CUDA};
    cuda.schedule = ScheduleMode::Default;
    compare("log_softmax 1024x1024", generate(nn::log_softmax(filled({1024, 1024}, 3.0f)), cuda));
    compare("layer_norm 512x1024", generate(nn::layer_norm(filled({512, 1024}, 2.0f), {1024}), cuda));
    compare("matmul chain 256", generate(matmul(relu(matmul(filled({256, 256}, 1.0f), filled({256, 256}, 0.1f))),
                                                filled({256, 256}, 0.1f)), cuda));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
