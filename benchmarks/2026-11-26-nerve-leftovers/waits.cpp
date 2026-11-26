// What a wait that drains every queued launch costs a download that needs
// none of them: a 4-byte download of a buffer no launch touches, with nothing
// queued and right after queuing launches that keep the GPU busy for about
// 300 us. Prints the median of each over fixed rounds, and checks every
// downloaded value and every queued launch's result.
//   waits
#include "intellect.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int rounds = 201, queued_launches = 16;
constexpr long long spin_cycles = 30000;

GeneratedKernel spin_add_one() {
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "spin";
  k.source = "extern \"C\" __global__ void spin(const float *in, float *out) {\n"
             "  for (const long long start = clock64(); clock64() - start < " + std::to_string(spin_cycles) + "ll;) {}\n"
             "  out[threadIdx.x] = in[threadIdx.x] + 1.0f;\n}\n";
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {32}, 32, 128, tensor({32}, std::vector<float>(32))});
  k.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {32}, 32, 128, nullptr});
  KernelLaunch l{};
  l.entry_name = "spin";
  l.grid_x = 1;
  l.block_x = 32;
  k.launches.push_back(l);
  return k;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}

int main() {
  try {
    auto context = NerveContext::create();
    NerveOptions options;
    options.context = context;
    // One kernel per direction, since a run_device that changes a kernel's
    // buffers waits for every queued launch first.
    auto there = NerveKernel::compile(spin_add_one(), options), back = NerveKernel::compile(spin_add_one(), options);
    NerveDeviceBuffer ping = context.allocate({32}), pong = context.allocate({32}), untouched = context.allocate({1}),
                      drains = context.allocate({1});
    ping.upload(std::vector<float>(32, 0.0f));
    untouched.upload(std::vector<float>{42.0f});
    std::vector<float> value(1), result(32);
    float expected = 0;
    auto queue = [&] {
      for (int i = 0; i < queued_launches; i += 2) {
        NerveDeviceInput from_ping[] = {{0, &ping}}, from_pong[] = {{0, &pong}};
        there.run_device(from_ping, pong);
        back.run_device(from_pong, ping);
      }
      expected += queued_launches;
    };
    auto download = [&] {
      value[0] = 0;
      const auto start = std::chrono::steady_clock::now();
      untouched.download(value);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      if (value[0] != 42.0f) throw std::runtime_error("the download read " + std::to_string(value[0]));
      return us;
    };
    // An upload drains the queue in every variant of the library this runs on.
    auto settle = [&] {
      drains.upload(std::vector<float>{0.0f});
      ping.download(result);
      if (result != std::vector<float>(32, expected)) throw std::runtime_error("a queued launch went missing");
    };
    std::vector<double> idle, behind, busy;
    for (int r = 0; r < rounds; ++r) {
      settle();
      idle.push_back(download());
      queue();
      behind.push_back(download());
      settle();
      queue();
      const auto start = std::chrono::steady_clock::now();
      settle();
      busy.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    std::printf("4-byte download, nothing queued: median %.2f us\n", median(idle));
    std::printf("4-byte download after %d queued launches: median %.2f us\n", queued_launches, median(behind));
    std::printf("waiting for %d queued launches and downloading their result: median %.2f us\n", queued_launches, median(busy));
    std::printf("%d rounds; every download read its value and every queued launch ran\n", rounds);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "waits: %s\n", e.what());
    return 1;
  }
}
