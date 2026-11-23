// What a small step input or result costs each way on Nerve, and whether a
// kernel that writes its result into pinned host memory runs slower.
// Prints each case's median.
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int rounds = 7, calls = 2000;

template <class F> double median_us(F f) {
  std::vector<double> t;
  for (int r = 0; r < rounds; ++r) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) f(i);
    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls);
  }
  std::sort(t.begin(), t.end());
  return t[rounds / 2];
}

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

GeneratedKernel chain(int stages) {
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "chain";
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {1024}, 1024, 4096, nullptr});
  for (int s = 0; s + 1 < stages; ++s) k.bindings.push_back({size_t(s + 1), BufferRole::Scratch, Dtype::FLOAT, {1024}, 1024, 4096, nullptr});
  k.bindings.push_back({size_t(stages), BufferRole::Output, Dtype::FLOAT, {1024}, 1024, 4096, nullptr});
  std::string params;
  for (int i = 0; i <= stages; ++i) params += std::string(i ? ", " : "") + "float *p" + std::to_string(i);
  for (int s = 0; s < stages; ++s) {
    const std::string name = "chain_stage_" + std::to_string(s);
    k.source += "extern \"C\" __global__ void " + name + "(" + params + ") { const int i = blockIdx.x * 128 + threadIdx.x; p" +
                std::to_string(s + 1) + "[i] = p" + std::to_string(s) + "[i] + 1.0f; }\n";
    KernelLaunch l{};
    l.entry_name = name, l.grid_x = 8, l.block_x = 128, l.output_numel = 1024, l.destination_buffer = size_t(s + 1);
    l.read_buffers = {size_t(s)};
    k.launches.push_back(l);
  }
  return k;
}
}

int main() {
  try {
    auto context = NerveContext::create();
    constexpr int adam_step_stages = 31;
    NerveOptions options;
    options.context = context;
    auto kernel = NerveKernel::compile(chain(adam_step_stages), options);
    auto device = nerve_detail::ProgramAccess::state(context);
    std::lock_guard lock(device->mutex);
    auto video = device->allocate(4096), pinned = device->allocate_pinned(4096), in = device->allocate(4096);
    auto control = device->take_control(4096, 64);
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    float value = 0, back = nan;

    const double upload = median_us([&](int i) {
      value = float(i);
      device->upload(video.address, &value, 4);
    });
    device->download(&back, video.address, 4);
    require(back == float(calls - 1), "the copy engine moved the last value up");
    value = 12345;
    device->upload(video.address, &value, 4);
    const double download = median_us([&](int) {
      back = nan;
      device->download(&back, video.address, 4);
    });
    require(back == 12345, "the copy engine moved the value down");
    const double written = median_us([&](int i) {
      value = float(i);
      device->drain();
      std::memcpy(control.host, &value, 4);
      _mm_sfence();
    });
    back = nan;
    device->download(&back, control.address, 4);
    require(back == float(calls - 1), "the GPU reads the host's last write");
    volatile float sink = nan;
    const double bar1 = median_us([&](int) {
      device->drain();
      sink = *reinterpret_cast<volatile float *>(control.host);
    });
    require(sink == float(calls - 1), "the host reads GPU memory back");
    value = 777;
    std::memcpy(pinned.host, &value, 4);
    sink = nan;
    const double host = median_us([&](int) {
      device->drain();
      sink = *reinterpret_cast<volatile float *>(pinned.host);
    });
    require(sink == 777, "the host reads pinned memory");

    device->upload(in.address, std::vector<float>(1024, 1.0f).data(), 4096);
    const std::vector<std::string> names(adam_step_stages, "chain");
    const std::string label = "chain";
    const std::vector<float> nans(1024, nan);
    auto timed = [&](std::uint64_t out, const char *where) {
      if (out == pinned.address) std::memcpy(pinned.host, nans.data(), 4096);
      else device->upload(out, nans.data(), 4096);
      nerve_detail::ProgramAccess::rewrite(kernel, 0, in.address);
      nerve_detail::ProgramAccess::rewrite(kernel, adam_step_stages, out);
      const double us = median_us([&](int) {
        nerve_detail::ProgramAccess::run(kernel, label, names);
        device->drain();
      });
      std::vector<float> result(1024);
      if (out == pinned.address) std::memcpy(result.data(), pinned.host, 4096);
      else device->download(result.data(), out, 4096);
      require(result == std::vector<float>(1024, 1.0f + adam_step_stages), std::string("the chain's result in ") + where);
      return us;
    };
    const double v1 = timed(video.address, "video memory"), p1 = timed(pinned.address, "pinned host memory");
    const double v2 = timed(video.address, "video memory"), p2 = timed(pinned.address, "pinned host memory");

    std::printf("4-byte upload through the copy engine:        %.3f us\n", upload);
    std::printf("4-byte download through the copy engine:      %.3f us\n", download);
    std::printf("4-byte host write into GPU memory:            %.3f us\n", written);
    std::printf("4-byte host read of GPU memory over BAR1:     %.3f us\n", bar1);
    std::printf("4-byte host read of pinned host memory:       %.3f us\n", host);
    std::printf("31-stage chain, result in GPU memory:         %.3f, %.3f us\n", v1, v2);
    std::printf("31-stage chain, result in pinned host memory: %.3f, %.3f us\n", p1, p2);
    device->give_control(control);
    for (auto *m : {&video, &pinned, &in}) device->release(*m);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
}
