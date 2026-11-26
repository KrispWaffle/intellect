// When a warp error reaches Nerve: runs a kernel whose launch traps or writes a
// misaligned address on its second run, under each setting given as an
// argument (the probe branch's NERVE_PROBE knobs, "default" for none). For
// each it prints whether the faulting run itself threw and, when it did not,
// how many milliseconds later a run of a good kernel on the same context first
// threw, polling every millisecond for up to two seconds.
//   trap_probe [setting...]
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {
GeneratedKernel kernel(const std::string &fault, size_t faulting, size_t launches) {
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "probe";
  for (size_t l = 0; l < launches; ++l) {
    const std::string entry = "probe_" + std::to_string(l);
    if (l == faulting) k.source += "__device__ unsigned " + entry + "_runs;\n";
    k.source += "extern \"C\" __global__ void " + entry + "(float *b0, float *b1) {\n";
    if (l == faulting)
      k.source += "  if (threadIdx.x == 0 && blockIdx.x == 0 && atomicAdd(&" + entry + "_runs, 1u) == 1u) { " + fault + " }\n";
    k.source += "}\n";
    KernelLaunch launch{};
    launch.entry_name = entry;
    launch.grid_x = 2;
    launch.block_x = 32;
    k.launches.push_back(launch);
  }
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {1}, 1, 4, tensor({1}, {1.0f})});
  k.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {1}, 1, 4, nullptr});
  return k;
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}

int main(int argc, char **argv) {
  std::vector<std::string> settings(argv + 1, argv + argc);
  if (settings.empty()) settings = {"default"};
  struct Case {
    const char *what, *fault;
    size_t faulting, launches;
  };
  const Case cases[] = {
      {"trap in the last of 3 launches", "__trap();", 2, 3},
      {"trap in the first of 3 launches", "__trap();", 0, 3},
      {"misaligned write in the last of 3 launches", "*(volatile float *)((char *)b1 + 2) = 1.0f;", 2, 3},
  };
  for (const std::string &setting : settings) {
    if (setting == "default") unsetenv("NERVE_PROBE");
    else setenv("NERVE_PROBE", setting.c_str(), 1);
    for (const Case &c : cases) {
      std::string line = setting + ", " + c.what + ": ";
      try {
        NerveOptions options;
        options.context = NerveContext::create();
        std::optional<NerveKernel> handler;
        if (setting.find("handler") != std::string::npos) {
          const std::string body = setting.find("handler-fault") != std::string::npos
                                       ? "*(volatile unsigned *)0x0ull = 1u; for (;;) {}"
                                       : "for (;;) {}";
          handler.emplace(NerveKernel::compile_source(
              {.source = "extern \"C\" __global__ void handler(float *out) { " + body + " }", .entry = "handler",
               .inputs = {}, .output = {1}, .grid = 1, .block = 32},
              options));
          const auto gpu = nerve_detail::ProgramAccess::state(*options.context);
          std::lock_guard lock(gpu->mutex);
          gpu->probe_trap_handler(nerve_detail::ProgramAccess::stages(*handler)[0].code);
        }
        auto faulty = NerveKernel::compile(kernel(c.fault, c.faulting, c.launches), options);
        auto good = NerveKernel::compile(generate(tensor({3}, {1, 2, 3}) + tensor(1.0f), {genType::CUDA}), options);
        faulty.run();
        const auto start = std::chrono::steady_clock::now();
        try {
          faulty.run();
          line += "the run returned after " + std::to_string(ms_since(start)) + " ms;";
          std::string sms;
          {
            const auto gpu = nerve_detail::ProgramAccess::state(*options.context);
            std::lock_guard lock(gpu->mutex);
            try {
              sms = gpu->warp_error(nerve_detail::Work{"nothing", {}}, 0);
            } catch (const std::exception &e) {
              sms = e.what();
            }
          }
          line += " the SMs hold " + (sms.empty() ? std::string("no warp error") : sms) + ";";
          std::string later = " no good run threw within 2 s";
          while (ms_since(start) < 2000) {
            try {
              good.run();
            } catch (const std::exception &e) {
              later = " a good run threw " + std::to_string(ms_since(start)) + " ms after the faulting run started: " + e.what();
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }
          line += later;
        } catch (const std::exception &e) {
          line += "the run threw after " + std::to_string(ms_since(start)) + " ms: " + e.what();
        }
      } catch (const std::exception &e) {
        line += std::string("setting up failed: ") + e.what();
      }
      std::printf("%s\n", line.c_str());
      std::fflush(stdout);
    }
  }
  return 0;
}
