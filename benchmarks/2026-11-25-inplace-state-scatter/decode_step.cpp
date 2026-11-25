// A decode-shaped resident step: `caches` tables of [8, context, 128], each
// of which gets one row written per call at the call's position, as a
// language model's key and value caches do. Times each call, checks every
// element of every cache against the rows a host loop wrote, and prints the
// memory the process holds.
//   intellect decode_step.cpp --device cpu|cuda|nerve|webgpu [--attention 1]
//       [--caches 16] [--context 4096] [--warmup 5] [--calls 50] [--stages 1]
//       [--in-place 0|1]
// Without --attention the step's output only reads the written rows back, so
// a call is the scatters and little else. With it, each pair of caches is a
// layer's keys and values, which an attention of one query row reads whole.
// --stages 1, on CUDA, times every launch with events and prints the GPU time
// of each kind of stage per call. --in-place sets FunctionOptions::
// in_place_states; without it the device's default applies, and a build from
// before the option, which always copies, takes no --in-place.
#include "intellect.hpp"
#include "runtime/program.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using T = std::shared_ptr<Tensor>;
constexpr int heads = 8, width = 128;

std::vector<float> row_values(int call) {
  std::vector<float> v(static_cast<size_t>(heads) * width);
  unsigned seed = 2026u + static_cast<unsigned>(call) * 7919u;
  for (float &x : v) {
    seed = seed * 1103515245u + 12345u;
    x = static_cast<float>(seed >> 8) / 16777216.0f - 0.5f;
  }
  return v;
}

int position_of(int call, int context) { return call * 37 % context; }

// False in a build whose FunctionOptions has no in_place_states.
template <class Options> bool set_in_place(Options &options, bool in_place) {
  if constexpr (requires { options.in_place_states = in_place; }) {
    options.in_place_states = in_place;
    return true;
  }
  return false;
}

long status_kb(const char *field) {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);)
    if (line.rfind(field, 0) == 0)
      return std::stol(line.substr(std::strlen(field) + 1));
  return -1;
}

// MiB, or -1 when nvidia-smi does not answer.
long nvidia_smi(const std::string &query) {
  FILE *pipe = popen(("nvidia-smi " + query + " --format=csv,noheader,nounits 2>/dev/null").c_str(), "r");
  if (!pipe)
    return -1;
  long found = -1;
  char line[256];
  const std::string pid = std::to_string(getpid()) + ",";
  while (std::fgets(line, sizeof line, pipe)) {
    const std::string text = line;
    if (query.find("compute-apps") == std::string::npos)
      found = std::stol(text);
    else if (text.rfind(pid, 0) == 0)
      found = std::stol(text.substr(pid.size()));
  }
  pclose(pipe);
  return found;
}
}

int main(int argc, char **argv) {
  std::string where = "cpu";
  int caches = 16, context = 4096, warmup = 5, calls = 50, attention = 0, stages = 0, in_place = -1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--device") where = argv[i + 1];
    else if (flag == "--caches") caches = std::stoi(argv[i + 1]);
    else if (flag == "--context") context = std::stoi(argv[i + 1]);
    else if (flag == "--warmup") warmup = std::stoi(argv[i + 1]);
    else if (flag == "--calls") calls = std::stoi(argv[i + 1]);
    else if (flag == "--attention") attention = std::stoi(argv[i + 1]);
    else if (flag == "--stages") stages = std::stoi(argv[i + 1]);
    else if (flag == "--in-place") in_place = std::stoi(argv[i + 1]);
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (caches < 2 || caches % 2 || context < 1 || calls < 1 || (stages && where != "cuda")) {
    std::fprintf(stderr, "need an even number of caches, a context and calls, and CUDA for --stages\n");
    return 2;
  }
  const Device device = where == "cuda" ? Device::cuda() : where == "nerve" ? Device::nerve()
                        : where == "webgpu" ? Device::webgpu() : Device::cpu();
  const bool gpu = where != "cpu";
  const long gpu_before = gpu ? nvidia_smi("--query-gpu=memory.used") : -1;

  const std::vector<int> shape{heads, context, width};
  const size_t table = static_cast<size_t>(heads) * context * width;
  auto first = [&](int k, size_t i) { return static_cast<float>(k) + 1e-3f * static_cast<float>(i % 997); };
  TensorList state;
  for (int k = 0; k < caches; ++k) {
    std::vector<float> v(table);
    for (size_t i = 0; i < table; ++i) v[i] = first(k, i);
    state.push_back(tensor(shape, std::move(v)));
  }
  FunctionOptions options = device;
  options.write_back = state;
  options.resident = true;
  options.compile.cuda.stage_timing = stages != 0;
  if (in_place >= 0 && !set_in_place(options, in_place != 0)) {
    std::fprintf(stderr, "this build has no in_place_states\n");
    return 2;
  }
  auto step = jit([&](const TensorList &in) -> TensorList {
    const T &position = in[0], &rows = in[1];
    TensorList next;
    for (int k = 0; k < caches; ++k)
      next.push_back(scatter(state[static_cast<size_t>(k)], position, rows * tensor(static_cast<float>(k + 1)), 1));
    T out;
    for (int layer = 0; layer < caches / 2; ++layer) {
      const T &keys = next[static_cast<size_t>(2 * layer)], &values = next[static_cast<size_t>(2 * layer + 1)];
      const T read = attention ? matmul(nn::softmax(matmul(rows, transpose(keys)) * tensor(0.01f)), values)
                               : gather(keys, position, 1) + gather(values, position, 1);
      out = out ? out + read : read;
    }
    TensorList result{out};
    result.insert(result.end(), next.begin(), next.end());
    return result;
  }, options);

  std::vector<double> ms;
  std::map<std::string, std::pair<int, double>> stage_ms;
  std::vector<float> last;
  for (int call = 0; call < warmup + calls; ++call) {
    const TensorList in{tensor({1}, {static_cast<float>(position_of(call, context))}),
                        tensor({heads, 1, width}, row_values(call))};
    const auto start = Clock::now();
    const auto out = step(in);
    const double took = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (call >= warmup) ms.push_back(took);
    const auto v = std::as_const(*out[0]).values();
    last.assign(v.begin(), v.end());
    if (!stages || call < warmup) continue;
    const std::vector<std::vector<int>> shapes{{1}, {heads, 1, width}};
    const auto &times = step.cuda_timings(shapes)->stage_ms;
    size_t launch = 0;
    for (const auto &stage : FunctionAccess::plan(step, shapes)->stages) {
      // kernel_stage_<n>_<operation>_<shape>
      const std::string &name = stage.kernel.kernel_name;
      auto &[count, total] = stage_ms[name.substr(name.find('_', name.find("stage_") + 6) + 1)];
      for (size_t l = 0; l < stage.kernel.launches.size(); ++l, ++count) total += times.at(launch++);
    }
  }
  for (const auto &[name, timed] : stage_ms)
    std::printf("stage %s launches_per_call=%d ms_per_call=%.4f\n", name.c_str(), timed.first / calls,
                timed.second / calls);
  const long gpu_after = gpu ? nvidia_smi("--query-gpu=memory.used") : -1;
  const long gpu_process = gpu ? nvidia_smi("--query-compute-apps=pid,used_memory") : -1;
  const long peak_kb = status_kb("VmHWM:");

  // The caches a host loop writes: every element of every cache must match,
  // and a step that wrote nothing would leave the rows below unchanged.
  step.download_state();
  size_t wrong = 0, written = 0;
  for (int k = 0; k < caches; ++k) {
    std::vector<float> expected(table);
    for (size_t i = 0; i < table; ++i) expected[i] = first(k, i);
    for (int call = 0; call < warmup + calls; ++call) {
      const auto rows = row_values(call);
      const size_t p = static_cast<size_t>(position_of(call, context));
      for (int h = 0; h < heads; ++h)
        for (int d = 0; d < width; ++d)
          expected[(static_cast<size_t>(h) * context + p) * width + d] =
              rows[static_cast<size_t>(h) * width + d] * static_cast<float>(k + 1);
    }
    const auto got = std::as_const(*state[static_cast<size_t>(k)]).values();
    for (size_t i = 0; i < table; ++i) {
      wrong += std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i]);
      written += std::bit_cast<std::uint32_t>(expected[i]) != std::bit_cast<std::uint32_t>(first(k, i));
    }
  }
  bool finite = !last.empty();
  for (float x : last) finite = finite && std::isfinite(x);
  if (!attention && finite) {
    const auto rows = row_values(warmup + calls - 1);
    for (size_t i = 0; i < last.size(); ++i) {
      float want = 0;
      for (int layer = 0; layer < caches / 2; ++layer)
        want += rows[i] * static_cast<float>(2 * layer + 1) + rows[i] * static_cast<float>(2 * layer + 2);
      finite = finite && std::fabs(last[i] - want) <= 1e-4f * (1.0f + std::fabs(want));
    }
  }
  const size_t rows_written = static_cast<size_t>(std::min(warmup + calls, context)) * heads * width * caches;
  if (wrong || !finite || written < rows_written / 2) {
    std::fprintf(stderr, "FAILED: %zu wrong cache elements, %zu written (at least %zu expected), output %s\n", wrong,
                 written, rows_written / 2, finite ? "ok" : "wrong");
    return 1;
  }

  std::sort(ms.begin(), ms.end());
  double sum = 0;
  for (double x : ms) sum += x;
  std::printf("device=%s attention=%d in_place=%s caches=%d context=%d table_mb=%.1f calls=%d median_ms=%.4f "
              "min_ms=%.4f mean_ms=%.4f max_ms=%.4f peak_rss_mb=%.0f gpu_process_mb=%ld gpu_used_delta_mb=%ld "
              "checked=%zu\n",
              where.c_str(), attention, in_place < 0 ? "default" : in_place ? "1" : "0", caches, context,
              static_cast<double>(table) * 4 / 1e6, calls, ms[ms.size() / 2],
              ms.front(), sum / static_cast<double>(ms.size()), ms.back(), static_cast<double>(peak_kb) / 1024.0,
              gpu_process, gpu_before < 0 || gpu_after < 0 ? -1 : gpu_after - gpu_before,
              static_cast<size_t>(caches) * table);
  return 0;
}
