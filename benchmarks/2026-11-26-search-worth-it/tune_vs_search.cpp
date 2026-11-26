// The CUDA first-run tuner (CudaTuneOptions) against the schedule search, on
// single matmul kernels: the tuner runs only on single kernels, since
// programs reject it. One process per shape:
//   intellect tune_vs_search.cpp M K N
// computes matmul(a[M,K], b[K,N]) + bias[N] under ScheduleMode::Default and
// prints
//   m,k,n,default_us,tune_state,tune_first_ms,tuned_us,search_s,searched_us,search_rounds
// default_us, tuned_us and searched_us are the median GPU time of 21 launches
// (CudaTimings::execution_ms) of the Default kernel, the tuner's selection and
// the search's selection, timed in rotation in one process. tune_first_ms is
// the tuner's first call (compile excluded), search_s the whole search. The
// caller empties XDG_CACHE_HOME so the search starts with no cached record.
// Each kernel's output is compared with the Default kernel's: bit for bit for
// the tuner, within the search's own bound for the search (its checks already
// ran), and a kernel that leaves the poisoned output unwritten fails the row.
#include "intellect.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t poison = 0x7fc0deadu;

std::vector<float> values(size_t count, int seed) {
  std::vector<float> v(count);
  for (size_t i = 0; i < count; ++i) v[i] = float(int((i * 37 + seed * 13) % 127) - 63) / 31.0f;
  return v;
}

struct Timed {
  const CudaJitKernel *kernel;
  std::vector<CudaDeviceBuffer> inputs;
  std::vector<CudaDeviceInput> bound;
  std::optional<CudaDeviceBuffer> output;
  std::vector<double> samples;

  explicit Timed(const CudaJitKernel &k) : kernel(&k) {
    const auto context = k.context();
    for (const auto &b : k.generated().bindings)
      if (b.role == BufferRole::Input) {
        inputs.push_back(context.allocate(b.shape));
        inputs.back().upload(b.input->values());
      } else if (b.role == BufferRole::Output) {
        output.emplace(context.allocate(b.shape));
      }
    size_t i = 0;
    for (const auto &b : k.generated().bindings)
      if (b.role == BufferRole::Input) bound.push_back({b.argument_index, &inputs[i++]});
  }
  std::vector<float> result() {
    std::vector<float> out(output->numel(), std::bit_cast<float>(poison));
    output->upload(out);
    kernel->run_device(bound, *output);
    output->download(out);
    for (float v : out)
      if (std::bit_cast<std::uint32_t>(v) == poison) throw std::runtime_error("a launch left an output unwritten");
    return out;
  }
  void sample() {
    kernel->run_device(bound, *output);
    samples.push_back(kernel->timings().execution_ms * 1e3);
  }
  double median() {
    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
    return samples[samples.size() / 2];
  }
};
} // namespace

int main(int argc, char **argv) try {
  if (argc != 4) {
    std::cerr << "usage: tune_vs_search M K N\n";
    return 2;
  }
  const int m = std::stoi(argv[1]), k = std::stoi(argv[2]), n = std::stoi(argv[3]);
  set_compile_search(std::nullopt);
  auto a = tensor({m, k}, values(size_t(m) * k, 1)), b = tensor({k, n}, values(size_t(k) * n, 2)),
       bias = tensor({n}, values(n, 3));
  auto out = matmul(a, b) + bias;
  GenerateOptions generation{Backend::CUDA};
  generation.schedule = ScheduleMode::Default;
  const auto context = CudaContext::create(0);
  CudaJitOptions plain;
  plain.context = context;
  const auto requested = CudaJitKernel::compile(out, generation, plain);

  CudaJitOptions tune = plain;
  tune.tune.enabled = true;
  tune.tune.budget = std::chrono::milliseconds{5000};
  const auto tuned = CudaJitKernel::compile(out, generation, tune);
  std::vector<float> first(size_t(m) * n);
  const auto tune_start = Clock::now();
  tuned.run_into(first);
  const double tune_first_ms = std::chrono::duration<double, std::milli>(Clock::now() - tune_start).count();
  const auto &info = tuned.tuning();
  const char *states[] = {"Disabled", "Pending", "Skipped", "Measured", "CacheHit", "Fallback"};

  CompileOptions options{Device::cuda(0)};
  options.cuda.context = context;
  const auto search_start = Clock::now();
  const auto found = search_schedule(generate(out, generation), options, ScheduleSearchOptions{});
  const double search_s = std::chrono::duration<double>(Clock::now() - search_start).count();
  const auto searched = CudaJitKernel::compile(found.kernel, plain);

  Timed timed[]{Timed(requested), Timed(tuned), Timed(searched)};
  const auto want = timed[0].result();
  const auto tuned_out = timed[1].result(), searched_out = timed[2].result();
  for (size_t i = 0; i < want.size(); ++i)
    if (std::bit_cast<std::uint32_t>(tuned_out[i]) != std::bit_cast<std::uint32_t>(want[i]))
      throw std::runtime_error("the tuned kernel's output " + std::to_string(i) + " differs from Default's");
  if (first != want) throw std::runtime_error("the tuner's first call differs from Default's output");
  double scale = 0;
  for (float v : want) scale = std::max(scale, double(std::abs(v)));
  for (size_t i = 0; i < want.size(); ++i)
    if (std::abs(double(searched_out[i]) - want[i]) > 1e-4 * scale)
      throw std::runtime_error("the searched kernel's output " + std::to_string(i) + " is far from Default's");
  for (int r = 0; r < 3; ++r)
    for (auto &t : timed) t.sample();
  for (auto &t : timed) t.samples.clear();
  for (int r = 0; r < 21; ++r)
    for (auto &t : timed) t.sample();
  std::cout << m << ',' << k << ',' << n << ',' << timed[0].median() << ',' << states[int(info.state)] << ','
            << tune_first_ms << ',' << timed[1].median() << ',' << search_s << ',' << timed[2].median() << ','
            << found.rounds << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "tune_vs_search: " << e.what() << '\n';
  return 1;
}
