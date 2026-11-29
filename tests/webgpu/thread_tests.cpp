#include "intellect.hpp"
#include "backends/webgpu/dawn.hpp"
#include "backends/webgpu/jit.hpp"
#include "support/check.hpp"
#include <atomic>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

// Dawn does not synchronize an instance's adapter requests, and the first
// request creates its backend's connection. Several threads making the
// process's first requests at once crashed it before intellect serialized
// them, so this runs before anything else asks for an adapter.
static std::vector<std::string> first_adapter_requests() {
  constexpr int count = 8;
  std::atomic<int> ready{0};
  std::vector<std::string> seen(count);
  std::vector<std::thread> threads;
  for (int t = 0; t < count; ++t)
    threads.emplace_back([&, t] {
      ++ready;
      while (ready < count) std::this_thread::yield();
      try {
        if (t % 2) {
          seen[t] = std::to_string(webgpu_adapters().size()) + " adapters";
        } else {
          const auto doubled = Kernel::compile(tensor({4}, {1, 2, 3, 4}) * tensor(2.0f), Device::webgpu()).run();
          seen[t] = doubled == std::vector<float>{2, 4, 6, 8} ? "ran" : "wrong result";
        }
      } catch (const std::exception &e) {
        seen[t] = e.what();
      }
    });
  for (auto &thread : threads) thread.join();
  return seen;
}

static void check_first_requests(const std::vector<std::string> &seen) {
  const int count = static_cast<int>(seen.size());
  for (int t = 0; t < count; ++t)
    check(seen[t] == (t % 2 ? seen[1] : "ran"),
          "thread " + std::to_string(t) + " of " + std::to_string(count) +
              " making the first adapter requests at once: " + seen[t]);
  check(seen[1] != "0 adapters", "the threads found an adapter");
}

// DeviceState::lost needs no lock of its own only while Dawn reports a loss
// inside the call that notices it. This loses the process's device, so it
// runs last.
static void loss_reaches_the_next_call() {
  const auto kernel = WebGpuKernel::compile(generate(tensor({4}, {1, 2, 3, 4}) * tensor(2.0f), {genType::WGSL}));
  const auto state = webgpu_detail::device(0);
  const std::string why = "forced by webgpu.threads";
  {
    std::lock_guard lock(state->mutex);
    webgpu_detail::procs().DeviceForceLoss(state->device.get(), WGPUDeviceLostReason_Unknown,
                                           webgpu_detail::view(why));
    check(state->lost.find(why) != std::string::npos,
          "Dawn reports the loss inside the call that notices it, not later: '" + state->lost + "'");
  }
  const auto message = rejects<std::runtime_error>([&] { kernel.run(); }, "a run on a lost device");
  check(message.find("device lost: " + why) != std::string::npos, "the run names the loss: " + message);
}

int main(int argc, char **argv) {
  const bool require = argc > 1 && std::strcmp(argv[1], "--require") == 0;
  if (const auto library = webgpu_library(); !library.loaded) {
    std::cerr << "webgpu: " << library.error << '\n';
    return require ? 1 : 77;
  }
  const auto seen = first_adapter_requests();
  const auto available = webgpu_availability();
  if (!available.available) {
    std::cerr << "webgpu: " << available.reason << '\n';
    return require ? 1 : 77;
  }
  try {
    check_first_requests(seen);
    loss_reaches_the_next_call();
    std::cout << "webgpu thread tests passed: " << checks << " checks on " << available.reason << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
