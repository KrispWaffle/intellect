// flow_cost.cpp: what NVRTC's flow callback, which compile_timeout installs,
// costs a compile it does not stop, and how late it stops one it does.
//   c++ -O2 -std=c++20 flow_cost.cpp -I$CUDA/include -L$CUDA/lib64 -lnvrtc -o flow_cost
//   flow_cost LINES ROUNDS     alternate ROUNDS compiles with and without it
//   flow_cost LINES 0 LIMIT_S  one compile with a limit of LIMIT_S seconds, which
//                              fails unless NVRTC cancels it
#include <nvrtc.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;

static int flow(void *payload, void *) { return Clock::now() >= *static_cast<Clock::time_point *>(payload) ? 1 : 0; }

static double compile(const std::string &source, bool callback, double limit, nvrtcResult &result) {
  nvrtcProgram program;
  nvrtcCreateProgram(&program, source.c_str(), "k.cu", 0, nullptr, nullptr);
  const auto start = Clock::now();
  auto deadline = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(limit));
  if (callback && nvrtcSetFlowCallback(program, flow, &deadline) != NVRTC_SUCCESS) {
    result = NVRTC_ERROR_INVALID_INPUT;
    nvrtcDestroyProgram(&program);
    return 0;
  }
  const char *options[] = {"--gpu-architecture=compute_120", "--fmad=false", "--ftz=false", "--prec-div=true"};
  result = nvrtcCompileProgram(program, 4, options);
  const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
  nvrtcDestroyProgram(&program);
  return seconds;
}

int main(int argc, char **argv) {
  if (argc < 3) return 2;
  const int lines = std::stoi(argv[1]), rounds = std::stoi(argv[2]);
  std::string source = "extern \"C\" __global__ void k(float *out, const float *in) {\n  float a = in[threadIdx.x];\n";
  for (int i = 0; i < lines; ++i)
    source += "  a = a * " + std::to_string(1.0001 + i * 1e-7) + "f + in[(threadIdx.x + " + std::to_string(i) +
              ") & 255] * sinf(a);\n";
  source += "  out[threadIdx.x] = a;\n}\n";
  nvrtcResult result;
  if (rounds == 0) {
    const double limit = std::stod(argv[3]);
    const double seconds = compile(source, true, limit, result);
    std::printf("lines=%d limit_s=%g seconds=%.3f result=%s\n", lines, limit, seconds, nvrtcGetErrorString(result));
    return result == NVRTC_ERROR_CANCELLED ? 0 : 1;
  }
  std::vector<double> with, without;
  for (int r = 0; r < rounds; ++r) {
    without.push_back(compile(source, false, 0, result));
    if (result != NVRTC_SUCCESS) return 1;
    with.push_back(compile(source, true, 1e6, result));
    if (result != NVRTC_SUCCESS) return 1;
  }
  std::sort(with.begin(), with.end());
  std::sort(without.begin(), without.end());
  std::printf("lines=%d rounds=%d median_without_ms=%.2f median_with_ms=%.2f\n", lines, rounds,
              1e3 * without[rounds / 2], 1e3 * with[rounds / 2]);
}
