#ifndef INTELLECT_BENCHMARKS_SUITE_BENCH_HPP
#define INTELLECT_BENCHMARKS_SUITE_BENCH_HPP
#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "../../tests/support/poison.hpp"
#include "../../tests/support/reference.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bench {
constexpr int warmups = 3, samples = 15;

using RunInto = std::function<void(std::span<float>)>;
using Parameters = std::vector<std::shared_ptr<Tensor>>;

inline std::vector<std::vector<float>> snapshot(const Parameters &parameters) {
  std::vector<std::vector<float>> values;
  for (const auto &p : parameters) values.emplace_back(p->values().begin(), p->values().end());
  return values;
}

// Fails unless every parameter is finite and differs from before, so a
// training step whose update writes nothing fails. steps names them in the
// message, as in "parameter 0 did not change in the checked step".
inline void require_updated(const std::vector<std::vector<float>> &before, const Parameters &parameters,
                            const std::string &steps) {
  for (size_t i = 0; i < parameters.size(); ++i) {
    const auto now = parameters[i]->values();
    if (!std::all_of(now.begin(), now.end(), [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("parameter " + std::to_string(i) + " is not finite after " + steps);
    if (std::equal(now.begin(), now.end(), before[i].begin()))
      throw std::runtime_error("parameter " + std::to_string(i) + " did not change in " + steps);
  }
}

class Run {
public:
  explicit Run(Device device) : device_(device) {}
  Device device() const { return device_; }

  void compare(const std::string &what, std::span<const float> got, std::span<const float> want, float tolerance) {
    if (got.size() != want.size())
      throw std::runtime_error(what + ": " + std::to_string(got.size()) + " outputs, want " +
                               std::to_string(want.size()));
    for (size_t i = 0; i < want.size(); ++i)
      if (!host_matches(got[i], want[i], tolerance))
        throw std::runtime_error(what + ": output " + std::to_string(i) + " is " + std::to_string(got[i]) +
                                 ", want " + std::to_string(want[i]));
    ++checks_;
  }

  // A small instance against its host reference. run_into fills two
  // differently poisoned outputs and must write the same bits to both; device
  // memory is poisoned too, so a device kernel that writes nothing fails.
  void check(const std::string &what, const RunInto &run_into, const std::vector<float> &want, float tolerance) {
    cuda_detail::test::PoisonedDeviceMemory poison;
    compare(what, poisoned(want.size(), what, run_into), want, tolerance);
  }

  // Median wall-clock seconds of call(out) after `warmups` calls. out is
  // poisoned before every call, outside the timer, and a call that leaves any
  // element poisoned fails the workload.
  double seconds(std::span<float> out, const RunInto &call) {
    return median_seconds(out, [] {}, [&] { call(out); }, [] {});
  }

  // Median seconds of one call of kernel, compiled for this run's device. On
  // CUDA the inputs are uploaded once and every call runs on device buffers.
  double kernel_seconds(const Kernel &kernel) {
    std::vector<float> out(output_binding(kernel.generated()).numel);
    if (device_.kind() != Device::Kind::CUDA)
      return seconds(out, [&](std::span<float> o) { kernel.run_into(o); });
    const auto &cuda = kernel.cuda();
    const auto context = cuda.context();
    std::vector<CudaDeviceBuffer> buffers;
    std::vector<size_t> arguments;
    for (const auto &binding : cuda.generated().bindings)
      if (binding.role == BufferRole::Input) {
        buffers.push_back(context.allocate(binding.shape));
        buffers.back().upload(binding.input->values());
        arguments.push_back(binding.argument_index);
      }
    std::vector<CudaDeviceInput> inputs;
    for (size_t i = 0; i < buffers.size(); ++i) inputs.push_back({arguments[i], &buffers[i]});
    auto output = context.allocate(output_binding(cuda.generated()).shape);
    return median_seconds(out, [&] { output.upload(out); }, [&] { cuda.run_device(inputs, output); },
                          [&] { output.download(out); });
  }

  // Median seconds of one training step, whose returned loss is checked as
  // seconds() checks an output. After the timed steps, outside the timer,
  // every parameter must be finite and changed.
  double step_seconds(const Parameters &parameters, const std::function<float()> &step) {
    const auto before = snapshot(parameters);
    float loss[1];
    const double median = seconds(loss, [&](std::span<float> out) { out[0] = step(); });
    require_updated(before, parameters, "the timed steps");
    return median;
  }

  int checks() const { return checks_; }
  int timings() const { return timings_; }

private:
  static const BufferBinding &output_binding(const GeneratedKernel &kernel) {
    for (const auto &binding : kernel.bindings)
      if (binding.role == BufferRole::Output) return binding;
    throw std::runtime_error("kernel has no output binding");
  }

  double median_seconds(std::span<float> out, const std::function<void()> &poison_target,
                        const std::function<void()> &call, const std::function<void()> &read_back) {
    constexpr uint32_t poison = 0x7fc0deadu;
    std::vector<double> times;
    for (int i = 0; i < warmups + samples; ++i) {
      std::fill(out.begin(), out.end(), std::bit_cast<float>(poison));
      poison_target();
      const auto start = std::chrono::steady_clock::now();
      call();
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      read_back();
      for (size_t j = 0; j < out.size(); ++j)
        if (std::bit_cast<uint32_t>(out[j]) == poison)
          throw std::runtime_error("output " + std::to_string(j) + " not written by a timed call");
      if (i >= warmups) times.push_back(elapsed.count());
    }
    std::nth_element(times.begin(), times.begin() + samples / 2, times.end());
    ++timings_;
    return times[samples / 2];
  }

  Device device_;
  int checks_ = 0, timings_ = 0;
};

enum class Better { higher, lower };

struct Workload {
  const char *name;
  const char *unit;
  Better better;
  double (*measure)(Run &);
};

inline int main(const char *program, std::span<const Workload> workloads, int argc, char **argv) {
  if (argc != 3 || std::string_view(argv[1]) != "--device") {
    std::fprintf(stderr, "usage: %s --device cpu|cuda\n", program);
    return 2;
  }
  const std::string_view name = argv[2];
  Device device = Device::cpu();
  if (name == "cuda") {
    const auto cuda = CudaJitKernel::availability();
    if (!cuda.available) {
      std::fprintf(stderr, "cuda unavailable: %s\n", cuda.reason.c_str());
      return 77;
    }
    device = Device::cuda();
  } else if (name != "cpu") {
    std::fprintf(stderr, "%s: unknown device %s\n", program, argv[2]);
    return 2;
  }
  int status = 0;
  for (const auto &workload : workloads) {
    try {
      nn::manual_seed(0);
      Run run(device);
      const double value = workload.measure(run);
      if (!run.checks()) throw std::runtime_error("never checked a small instance");
      if (!run.timings()) throw std::runtime_error("never ran a timed call");
      if (!std::isfinite(value) || value <= 0) throw std::runtime_error("measured " + std::to_string(value));
      std::printf("result %s.%s %s %.6g %s\n", program, workload.name, workload.unit, value,
                  workload.better == Better::higher ? "higher" : "lower");
      std::fflush(stdout);
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s.%s: %s\n", program, workload.name, error.what());
      status = 1;
    }
  }
  return status;
}
}

#endif
