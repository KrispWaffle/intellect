#include "source_capture.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace source_capture {
namespace {
struct Session {
  std::string path;
  int warmups = 3, samples = 15;
  size_t kernels = 0;
};

Session &session() {
  static Session value;
  return value;
}

void append(const std::string &text) {
  std::ofstream file(session().path, std::ios::binary | std::ios::app);
  file << text;
  file.close();
  if (!file) throw std::runtime_error("cannot write kernel capture report");
}

template <class F> void record(F body) {
  try {
    body();
  } catch (const std::exception &error) {
    std::ofstream(session().path + ".error") << error.what();
    throw;
  }
}

void emit(const GeneratedKernel &kernel) {
  record([&] {
    const auto prefix = kernel.backend == genType::LLVM ? "; " :
        kernel.backend == genType::ASM ? "# " : "// ";
    append(std::string(prefix) + "Captured kernel " + std::to_string(++session().kernels) +
           ": " + kernel.kernel_name + "\n" + kernel.source + "\n");
  });
}

void unsupported(const char *operation) {
  std::ofstream(session().path + ".error")
      << "program kernel capture does not support " << operation;
}

void bench(const GeneratedKernel &kernel, bool &sampled, const void *object, Run run,
           std::span<float> output) {
  // First-run CUDA tuning can replace the generated kernel during run().
  const auto name = kernel.kernel_name;
  const auto backend = kernel.backend;
  sampled = true;
  try {
    run(object, output);
  } catch (...) {
    sampled = false;
    throw;
  }
  record([&] {
    const std::vector<float> expected(output.begin(), output.end());
    auto poison = [&] {
      for (size_t i = 0; i < output.size(); ++i)
        output[i] = std::isnan(expected[i]) ? 0 : std::numeric_limits<float>::quiet_NaN();
    };
    auto check = [&] {
      for (size_t i = 0; i < output.size(); ++i)
        if (output[i] != expected[i] && !(std::isnan(output[i]) && std::isnan(expected[i])))
          throw std::runtime_error("benchmark output changed between calls");
    };
    auto &state = session();
    for (int i = 0; i < state.warmups; ++i) {
      poison();
      run(object, output);
      check();
    }
    std::vector<double> times;
    times.reserve(state.samples);
    for (int i = 0; i < state.samples; ++i) {
      poison();
      const auto start = std::chrono::steady_clock::now();
      run(object, output);
      times.push_back(std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - start).count());
      check();
    }
    std::sort(times.begin(), times.end());
    if (!state.kernels)
      append("kernel_id,kernel,backend,samples,output_elements,median_ms,min_ms,max_ms\n");
    const auto backend_name = backend == genType::C ? "c" :
        backend == genType::LLVM ? "llvm" : backend == genType::ASM ? "asm" : "cuda";
    std::ostringstream row;
    row << ++state.kernels << ',' << name << ',' << backend_name << ','
        << state.samples << ',' << output.size() << ',' << std::setprecision(9)
        << (times[(times.size() - 1) / 2] + times[times.size() / 2]) / 2 << ','
        << times.front() << ',' << times.back() << '\n';
    append(row.str());
  });
}

int count(const char *name, int minimum, int fallback) {
  const auto text = std::getenv(name);
  if (!text) return fallback;
  const std::string value(text);
  int result = 0;
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
      result < minimum || result > 10000)
    throw std::runtime_error("invalid source capture sample count");
  return result;
}
}

void initialize() {
  const auto mode = std::getenv("INTELLECT_CAPTURE_MODE");
  const auto path = std::getenv("INTELLECT_CAPTURE_REPORT");
  if (!mode || !path) return;
  auto &state = session();
  state.path = path;
  state.warmups = count("INTELLECT_CAPTURE_WARMUPS", 0, 3);
  state.samples = count("INTELLECT_CAPTURE_SAMPLES", 1, 15);
  if (std::string_view(mode) == "emit") on_compile = emit;
  else if (std::string_view(mode) == "bench") {
    on_run = bench;
    on_unsupported = unsupported;
  }
  // Child processes must not append to this process's capture report.
  for (const char *name : {"INTELLECT_CAPTURE_MODE", "INTELLECT_CAPTURE_REPORT",
                           "INTELLECT_CAPTURE_WARMUPS", "INTELLECT_CAPTURE_SAMPLES"}) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
  }
}
}
