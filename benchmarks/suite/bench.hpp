#ifndef INTELLECT_BENCHMARKS_SUITE_BENCH_HPP
#define INTELLECT_BENCHMARKS_SUITE_BENCH_HPP
#include "intellect.hpp"
#include "backends/cuda/runtime_test.hpp"
#include "backends/webgpu/runtime_test.hpp"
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
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace bench {
constexpr int warmups = 3, samples = 15;

struct Rounds {
  int warmups = bench::warmups, samples = bench::samples;
};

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

struct PoisonedOutputs {
  cuda_detail::test::PoisonedDeviceMemory cuda;
  PoisonedOutputs() noexcept { webgpu_detail::test::upload_output_before_run(true); }
  ~PoisonedOutputs() { webgpu_detail::test::upload_output_before_run(false); }
  PoisonedOutputs(const PoisonedOutputs &) = delete;
  PoisonedOutputs &operator=(const PoisonedOutputs &) = delete;
};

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
  // differently poisoned outputs and must write the same bits to both.
  void check(const std::string &what, const RunInto &run_into, const std::vector<float> &want, float tolerance) {
    PoisonedOutputs poison;
    compare(what, poisoned(want.size(), what, run_into), want, tolerance);
  }

  // Median wall-clock seconds of call(out) after `warmups` calls. out is
  // poisoned before every call, outside the timer, and a call that leaves any
  // element poisoned fails the workload.
  double seconds(std::span<float> out, const RunInto &call) {
    return median_seconds(out, [] {}, [&] { call(out); }, [] {}, {});
  }

  double seconds(std::span<float> out, const std::function<void()> &call, const RunInto &read_back, Rounds rounds) {
    return median_seconds(out, [] {}, call, [&] { read_back(out); }, rounds);
  }

  // Median seconds of one call of kernel, compiled for this run's device.
  double kernel_seconds(const Kernel &kernel) {
    switch (device_.kind()) {
    case Device::Kind::CUDA: return device_seconds<CudaDeviceInput>(kernel.cuda());
    case Device::Kind::Nerve: return device_seconds<NerveDeviceInput>(kernel.nerve());
    default: {
      std::vector<float> out(output_binding(kernel.generated()).numel);
      return seconds(out, [&](std::span<float> o) { kernel.run_into(o); });
    }
    }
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
  template <class Input, class DeviceKernel> double device_seconds(const DeviceKernel &kernel) {
    const auto context = kernel.context();
    using Buffer = decltype(context.allocate(std::vector<int>{}));
    std::vector<Buffer> buffers;
    std::vector<size_t> arguments;
    for (const auto &binding : kernel.generated().bindings)
      if (binding.role == BufferRole::Input) {
        buffers.push_back(context.allocate(binding.shape));
        buffers.back().upload(binding.input->values());
        arguments.push_back(binding.argument_index);
      }
    std::vector<Input> inputs;
    for (size_t i = 0; i < buffers.size(); ++i) inputs.push_back({arguments[i], &buffers[i]});
    const auto &result = output_binding(kernel.generated());
    std::vector<float> out(result.numel);
    auto output = context.allocate(result.shape);
    auto fence = context.allocate({1});
    float done[1] = {};
    fence.upload(done);
    return median_seconds(
        out, [&] { output.upload(out); },
        [&] {
          kernel.run_device(inputs, output);
          // Nerve's run_device returns once the launches are queued; a transfer
          // waits for them. CUDA's returns when they finish.
          if constexpr (std::is_same_v<DeviceKernel, NerveKernel>) fence.download(done);
        },
        [&] { output.download(out); }, {});
  }

  static const BufferBinding &output_binding(const GeneratedKernel &kernel) {
    for (const auto &binding : kernel.bindings)
      if (binding.role == BufferRole::Output) return binding;
    throw std::runtime_error("kernel has no output binding");
  }

  double median_seconds(std::span<float> out, const std::function<void()> &poison_target,
                        const std::function<void()> &call, const std::function<void()> &read_back, Rounds rounds) {
    constexpr uint32_t poison = 0x7fc0deadu;
    std::vector<double> times;
    for (int i = 0; i < rounds.warmups + rounds.samples; ++i) {
      std::fill(out.begin(), out.end(), std::bit_cast<float>(poison));
      poison_target();
      const auto start = std::chrono::steady_clock::now();
      call();
      const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
      read_back();
      for (size_t j = 0; j < out.size(); ++j)
        if (std::bit_cast<uint32_t>(out[j]) == poison)
          throw std::runtime_error("output " + std::to_string(j) + " not written by a timed call");
      if (i >= rounds.warmups) times.push_back(elapsed.count());
    }
    std::nth_element(times.begin(), times.begin() + rounds.samples / 2, times.end());
    ++timings_;
    return times[rounds.samples / 2];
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
  const char *only = nullptr;
};

inline std::optional<Device> open_device(std::string_view name) {
  auto unavailable = [&](const std::string &reason) {
    std::fprintf(stderr, "%.*s unavailable: %s\n", int(name.size()), name.data(), reason.c_str());
    return std::nullopt;
  };
  if (name == "cpu") return Device::cpu();
  if (name == "cuda") {
    const auto cuda = CudaJitKernel::availability();
    return cuda.available ? std::optional(Device::cuda()) : unavailable(cuda.reason);
  }
  if (name == "nerve") {
    const auto nerve = nerve_availability();
    return nerve.available ? std::optional(Device::nerve()) : unavailable(nerve.reason);
  }
  const auto webgpu = webgpu_availability();
  return webgpu.available ? std::optional(Device::webgpu()) : unavailable(webgpu.reason);
}

inline int main(const char *program, std::span<const Workload> workloads, int argc, char **argv) {
  constexpr std::string_view devices[]{"cpu", "cuda", "nerve", "webgpu"};
  if (argc != 3 || std::string_view(argv[1]) != "--device" ||
      std::find(std::begin(devices), std::end(devices), std::string_view(argv[2])) == std::end(devices)) {
    std::fprintf(stderr, "usage: %s --device cpu|cuda|nerve|webgpu\n", program);
    return 2;
  }
  const std::string_view name = argv[2];
  if (std::none_of(workloads.begin(), workloads.end(), [&](const Workload &w) { return !w.only || w.only == name; })) {
    std::printf("skip %s\n", program);
    std::fprintf(stderr, "%s: no workload runs on %s\n", program, argv[2]);
    return 0;
  }
  const auto device = open_device(name);
  if (!device) return 77;
  set_compile_search(std::nullopt);
  int status = 0;
  for (const auto &workload : workloads) {
    if (workload.only && workload.only != name) continue;
    try {
      nn::manual_seed(0);
      Run run(*device);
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
