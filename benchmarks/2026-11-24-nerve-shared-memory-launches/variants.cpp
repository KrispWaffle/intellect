// Chains of kernels that each differ from the add-one kernel in one way, run
// on Nerve and as a libcuda graph of the same cubin in one process:
//   variants <stages> [variant...]
//   variants probe <stages> [variant...]
//   variants latency <step bytes>
// probe records each block's SM, clock64 and globaltimer at its start and end
// in the last of 200 calls of each path, or of one path alone in the process
// when VARIANTS_ALONE names it (nerve or libcuda); then, run with
// LD_PRELOAD=trace.so from the chain-barrier study, the last call is traced, and prints where the time went instead.
// Every round starts from a NaN output and a zero counter; after it Nerve's
// output must equal libcuda's bit for bit with no NaN, and each counter must
// hold the round's calls.
#include "intellect.hpp"
#include "backends/nerve/device_internal.hpp"
#include "backends/nerve/jit.hpp"
#include "backends/nerve/program_internal.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <immintrin.h>
#include <dlfcn.h>
#include <functional>
#include <limits>
#include <nvrtc.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr int rounds = 7, calls = 2000, warmup = 200, elements = 4096;

[[noreturn]] void fail(const std::string &why) { throw std::runtime_error(why); }
void cu(CUresult r, const char *what) {
  if (r == CUDA_SUCCESS) return;
  const char *name = nullptr;
  cuGetErrorName(r, &name);
  fail(std::string(what) + ": " + (name ? name : "?"));
}

struct Variant {
  const char *name;
  int block;
  std::uint32_t dynamic_shared;
  // The body of stage s, reading p<src> and writing p<dst>; p2 is a fixed input.
  std::string (*body)(const std::string &src, const std::string &dst, const std::string &b);
};

const std::string n = std::to_string(elements);
const std::string index = "  const int i = blockIdx.x * blockDim.x + threadIdx.x;\n";

std::string add(const std::string &src, const std::string &dst, const std::string &) {
  return index + "  " + dst + "[i] = " + src + "[i] + 1.0f;\n";
}
std::string add_dynamic(const std::string &src, const std::string &dst, const std::string &b) {
  return "  extern __shared__ float unused[];\n" + add(src, dst, b);
}
std::string add_shared(const std::string &src, const std::string &dst, const std::string &b) {
  return index + "  __shared__ float part[" + b + "];\n  part[threadIdx.x] = " + src + "[i];\n  __syncthreads();\n  " + dst +
         "[i] = part[(threadIdx.x + 1) % " + b + "] + 1.0f;\n";
}
std::string add_sync(const std::string &src, const std::string &dst, const std::string &) {
  return index + "  const float x = " + src + "[i];\n  __syncthreads();\n  " + dst + "[i] = x + 1.0f;\n";
}
std::string sum(const std::string &src, const std::string &dst, const std::string &b) {
  return index + "  float s = 0.0f;\n  for (int j = threadIdx.x; j < " + n + "; j += " + b + ") s += " + src + "[j];\n  " +
         dst + "[i] = (" + src + "[(i + 1) % " + n + "] - s * (1.0f / " + n + ")) + p2[i];\n";
}
std::string mean(const std::string &src, const std::string &dst, const std::string &b) {
  return "  __shared__ float part[" + b + "];\n  float s = 0.0f;\n  for (int j = threadIdx.x; j < " + n + "; j += " + b +
         ") s += " + src + "[j];\n  part[threadIdx.x] = s;\n  __syncthreads();\n  for (int w = blockDim.x / 2; w; w >>= 1) {\n"
         "    if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];\n    __syncthreads();\n  }\n"
         "  const float m = part[0] * (1.0f / " + n + ");\n" + index + "  " + dst + "[i] = (" + src + "[(i + 1) % " + n +
         "] - m) + p2[i];\n";
}
template <int steps> std::string straight(const std::string &src, const std::string &dst, const std::string &) {
  return index + "  float x = " + src + "[i];\n#pragma unroll\n  for (int k = 0; k < " + std::to_string(steps) +
         "; ++k) x = x * 0.999f + 0.001f;\n  " + dst + "[i] = x;\n";
}
// Executes one add per step and jumps over about 2 KiB of code that never
// runs, so every step starts in code the instruction cache has not seen.
template <int steps> std::string jumps(const std::string &src, const std::string &dst, const std::string &) {
  return index + "  float x = " + src + "[i];\n#pragma unroll\n  for (int b = 0; b < " + std::to_string(steps) +
         "; ++b) {\n    if (x == -12345.0f) {\n#pragma unroll\n      for (int k = 0; k < 64; ++k) x = x * 0.999f + 0.001f;\n    }\n"
         "    x = x + 1.0f;\n  }\n  " + dst + "[i] = x;\n";
}
// spin<64> with clock64 read by thread 0 into the probe's words 5 to 7
// after the first, the 64th and the last of its 128 dependent operations.
std::string marks(const std::string &src, const std::string &dst, const std::string &) {
  std::string body = index + "  float x = " + src + "[i];\n  unsigned long long m;\n";
  for (int k = 0; k < 64; ++k) {
    body += "  x = x * 0.999f;\n";
    if (k == 0) body += "  if (threadIdx.x == 0) { asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(m) : \"f\"(x)); q[5] = m; }\n";
    body += "  x = x + 0.001f;\n";
    if (k == 31) body += "  if (threadIdx.x == 0) { asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(m) : \"f\"(x)); q[6] = m; }\n";
  }
  return body + "  if (threadIdx.x == 0) { asm volatile(\"mov.u64 %0, %%clock64;\" : \"=l\"(m) : \"f\"(x)); q[7] = m; }\n  " + dst +
         "[i] = x;\n";
}
template <int steps> std::string spin(const std::string &src, const std::string &dst, const std::string &) {
  return index + "  float x = " + src + "[i];\n  for (int k = 0; k < " + std::to_string(steps) +
         "; ++k) x = x * 0.999f + 0.001f;\n  " + dst + "[i] = x;\n";
}

const Variant variants[] = {
    {"add", 128, 0, add},
    {"add_dynamic", 128, 512, add_dynamic},
    {"add_shared", 128, 0, add_shared},
    {"add_sync", 128, 0, add_sync},
    {"add_64", 64, 0, add},
    {"add_256", 256, 0, add},
    {"spin_4", 128, 0, spin<4>},
    {"spin_8", 128, 0, spin<8>},
    {"spin_16", 128, 0, spin<16>},
    {"spin_24", 128, 0, spin<24>},
    {"spin_32", 128, 0, spin<32>},
    {"spin_64", 128, 0, spin<64>},
    {"spin_128", 128, 0, spin<128>},
    {"spin", 128, 0, spin<256>},
    {"spin_512", 128, 0, spin<512>},
    {"spin_1024", 128, 0, spin<1024>},
    {"marks", 128, 0, marks},
    {"jumps_8", 128, 0, jumps<8>},
    {"jumps_32", 128, 0, jumps<32>},
    {"straight_64", 128, 0, straight<64>},
    {"straight_256", 128, 0, straight<256>},
    {"straight_1024", 128, 0, straight<1024>},
    {"sum", 128, 0, sum},
    {"mean", 128, 0, mean},
    {"mean_64", 64, 0, mean},
    {"mean_256", 256, 0, mean},
};

struct Chain {
  GeneratedKernel kernel;
  std::vector<std::vector<float>> inputs;
};
constexpr size_t counter_input = 1;

constexpr size_t probe_input = 3, probe_words = 8;

// VARIANTS_SAME runs one function for every launch: each reads the start
// input and writes the output, so the chain's code is one function's, and
// every launch adds one to the counter.
const bool same = std::getenv("VARIANTS_SAME") != nullptr;

Chain make_chain(const Variant &v, int stages, bool probe) {
  Chain c;
  const int grid = elements / v.block;
  std::vector<float> start(elements), in(elements);
  for (int i = 0; i < elements; ++i) start[i] = float(i % 97) * 0.25f;
  for (int i = 0; i < elements; ++i) in[i] = float((i * 7) % 13) - 5.5f;
  c.inputs = {start, {0.0f}, in};
  if (probe) c.inputs.push_back(std::vector<float>(size_t(stages) * grid * probe_words * 2 + grid));
  GeneratedKernel &k = c.kernel;
  k.backend = genType::CUDA;
  k.kernel_name = v.name;
  std::string params;
  auto bind = [&](BufferRole role, int numel) {
    const size_t at = k.bindings.size();
    k.bindings.push_back({at, role, Dtype::FLOAT, {numel}, size_t(numel), size_t(numel) * 4, nullptr});
    params += std::string(params.empty() ? "" : ", ") + (role == BufferRole::Input ? "const float *p" : "float *p") +
              std::to_string(at);
  };
  for (const auto &input : c.inputs) bind(BufferRole::Input, int(input.size()));
  for (int s = 0; s + 1 < stages && !same; ++s) bind(BufferRole::Scratch, elements);
  bind(BufferRole::Output, elements);
  const size_t first = c.inputs.size();
  for (int s = 0; s < stages; ++s) {
    const std::string name = k.kernel_name + "_stage_" + std::to_string(same ? stages - 1 : s);
    const size_t from = s == 0 || same ? 0 : first + s - 1, to = same ? first : first + s;
    std::string body = v.body("p" + std::to_string(from), "p" + std::to_string(to), std::to_string(v.block));
    // With one function for every launch, a launch finds its probe slot from
    // a ticket each block takes; launches run one after another.
    const std::string slot = same ? "(atomicAdd((unsigned *)(p3 + " + std::to_string(stages * grid * probe_words * 2) +
                                        ") + blockIdx.x, 1u) % " + std::to_string(stages) + ") * " + std::to_string(grid)
                                  : std::to_string(s * grid);
    if (probe)
      body = "  unsigned long long *q = (unsigned long long *)p3;\n  if (threadIdx.x == 0) q += (" + slot + " + blockIdx.x) * " +
             std::to_string(probe_words) + ";\n  unsigned long long t;\n"
             "  if (threadIdx.x == 0) { q[1] = clock64(); asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); q[3] = t; }\n" +
             body +
             "  __syncthreads();\n  if (threadIdx.x == 0) { unsigned sm; asm(\"mov.u32 %0, %%smid;\" : \"=r\"(sm)); q[0] = sm;"
             " q[2] = clock64(); asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); q[4] = t; }\n";
    if (s + 1 == stages || same) body += "  if (blockIdx.x == 0 && threadIdx.x == 0) ((float *)p1)[0] += 1.0f;\n";
    // VARIANTS_REVERSE defines the stages last first, which NVRTC lays out
    // first stage lowest.
    const std::string function = "extern \"C\" __global__ void " + name + "(" + params + ") {\n" + body + "}\n";
    if (!same || s + 1 == stages) k.source = std::getenv("VARIANTS_REVERSE") ? function + k.source : k.source + function;
    // VARIANTS_PAD puts a kernel of about 2 KiB of code, which no launch
    // runs, between each two stages in the loaded image.
    if (std::getenv("VARIANTS_PAD"))
      k.source += "extern \"C\" __global__ void pad_" + std::to_string(s) + "(float *p) {\n  float x = p[threadIdx.x];\n"
                  "#pragma unroll\n  for (int k = 0; k < 64; ++k) x = x * 0.999f + 0.001f;\n  p[threadIdx.x] = x;\n}\n";
    KernelLaunch l{};
    l.entry_name = name;
    l.grid_x = grid;
    l.block_x = v.block;
    l.shared_bytes = v.dynamic_shared;
    l.output_numel = same && s + 1 < stages ? 0 : elements;
    l.destination_buffer = to;
    l.read_buffers = from < 2 ? std::vector<size_t>{from, 2} : std::vector<size_t>{2, from};
    k.launches.push_back(l);
  }
  return c;
}

std::vector<char> cubin_of(const std::string &source) {
  nvrtcProgram p;
  if (nvrtcCreateProgram(&p, source.c_str(), "chain.cu", 0, nullptr, nullptr) != NVRTC_SUCCESS) fail("nvrtcCreateProgram");
  int major = 0, minor = 0;
  CUdevice device;
  cu(cuDeviceGet(&device, 0), "cuDeviceGet");
  cu(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "cuDeviceGetAttribute");
  cu(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "cuDeviceGetAttribute");
  const std::string arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
  const char *options[] = {arch.c_str(), "--fmad=false", "--ftz=false", "--prec-div=true", "--std=c++11"};
  if (nvrtcCompileProgram(p, 5, options) != NVRTC_SUCCESS) {
    size_t bytes = 0;
    nvrtcGetProgramLogSize(p, &bytes);
    std::string log(bytes, '\0');
    nvrtcGetProgramLog(p, log.data());
    fail("nvrtcCompileProgram: " + log);
  }
  size_t bytes = 0;
  nvrtcGetCUBINSize(p, &bytes);
  std::vector<char> cubin(bytes);
  nvrtcGetCUBIN(p, cubin.data());
  nvrtcDestroyProgram(&p);
  return cubin;
}

struct Pushed {
  explicit Pushed(CUcontext c) { cu(cuCtxPushCurrent(c), "cuCtxPushCurrent"); }
  ~Pushed() {
    CUcontext ignored;
    cuCtxPopCurrent(&ignored);
  }
};

struct Path {
  std::function<void()> call;
  std::function<std::vector<float>()> output;
  std::function<float()> counter;
  std::function<void()> poison, zero;
  std::function<std::vector<std::uint64_t>()> probes;
};
const std::vector<float> nans(elements, std::numeric_limits<float>::quiet_NaN());

struct Libcuda {
  CUcontext context = nullptr;
  CUmodule module = nullptr;
  CUstream stream = nullptr;
  std::vector<CUdeviceptr> buffers;
  CUgraph graph = nullptr;
  CUgraphExec exec = nullptr;
  size_t probe_bytes = 0;

  explicit Libcuda(const Chain &c) {
    if (c.inputs.size() > probe_input) probe_bytes = c.inputs[probe_input].size() * 4;
    cu(cuInit(0), "cuInit");
    CUdevice device;
    cu(cuDeviceGet(&device, 0), "cuDeviceGet");
    if (std::getenv("VARIANTS_BLOCKING_SYNC"))
      cu(cuDevicePrimaryCtxSetFlags(device, CU_CTX_SCHED_BLOCKING_SYNC), "cuDevicePrimaryCtxSetFlags");
    cu(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
    Pushed p(context);
    const std::vector<char> cubin = cubin_of(c.kernel.source);
    cu(cuModuleLoadData(&module, cubin.data()), "cuModuleLoadData");
    for (const auto &b : c.kernel.bindings) {
      CUdeviceptr ptr;
      cu(cuMemAlloc(&ptr, b.byte_size), "cuMemAlloc");
      buffers.push_back(ptr);
    }
    for (size_t i = 0; i < c.inputs.size(); ++i)
      cu(cuMemcpyHtoD(buffers[i], c.inputs[i].data(), c.inputs[i].size() * 4), "cuMemcpyHtoD");
    cu(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
    std::vector<void *> params;
    for (CUdeviceptr &b : buffers) params.push_back(&b);
    cu(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture");
    for (const auto &l : c.kernel.launches) {
      CUfunction f;
      cu(cuModuleGetFunction(&f, module, l.entry_name.c_str()), "cuModuleGetFunction");
      cu(cuLaunchKernel(f, l.grid_x, 1, 1, l.block_x, 1, 1, l.shared_bytes, stream, params.data(), nullptr), "cuLaunchKernel");
    }
    cu(cuStreamEndCapture(stream, &graph), "cuStreamEndCapture");
    cu(cuGraphInstantiate(&exec, graph, 0), "cuGraphInstantiate");
  }
  ~Libcuda() {
    cuCtxPushCurrent(context);
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);
    for (CUdeviceptr b : buffers) cuMemFree(b);
    cuStreamDestroy(stream);
    cuModuleUnload(module);
    CUcontext ignored;
    cuCtxPopCurrent(&ignored);
    cuDevicePrimaryCtxRelease(0);
  }
  void copy(void *to, CUdeviceptr from, size_t bytes) {
    Pushed p(context);
    cu(cuMemcpyDtoHAsync(to, from, bytes, stream), "cuMemcpyDtoHAsync");
    cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
  }
  void fill(CUdeviceptr to, const void *from, size_t bytes) {
    Pushed p(context);
    cu(cuMemcpyHtoDAsync(to, from, bytes, stream), "cuMemcpyHtoDAsync");
    cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
  }
  Path path() {
    return {[this] {
              Pushed p(context);
              cu(cuGraphLaunch(exec, stream), "cuGraphLaunch");
              cu(cuStreamSynchronize(stream), "cuStreamSynchronize");
            },
            [this] {
              std::vector<float> v(elements);
              copy(v.data(), buffers.back(), elements * 4);
              return v;
            },
            [this] {
              float v = 0;
              copy(&v, buffers[counter_input], 4);
              return v;
            },
            [this] { fill(buffers.back(), nans.data(), elements * 4); },
            [this] {
              static const float v = 0;
              fill(buffers[counter_input], &v, 4);
            },
            [this] {
              std::vector<std::uint64_t> v(probe_bytes / 8);
              copy(v.data(), buffers[probe_input], probe_bytes);
              return v;
            }};
  }
};

struct Nerve {
  NerveContext context = NerveContext::create();
  NerveKernel kernel;
  std::vector<NerveDeviceBuffer> inputs;
  std::vector<NerveDeviceInput> bound;
  NerveDeviceBuffer out;

  explicit Nerve(const Chain &c) : kernel(compile(c)), out(context.allocate({elements})) {
    for (const auto &v : c.inputs) {
      inputs.push_back(context.allocate({int(v.size())}));
      inputs.back().upload(v);
    }
    for (size_t i = 0; i < inputs.size(); ++i) bound.push_back({i, &inputs[i]});
  }
  NerveKernel compile(const Chain &c) {
    NerveOptions options;
    options.context = context;
    return NerveKernel::compile(c.kernel, options);
  }
  Path path() {
    return {[this] {
              kernel.run_device(bound, out);
              auto device = nerve_detail::ProgramAccess::state(context);
              std::lock_guard lock(device->mutex);
              device->drain();
            },
            [this] {
              std::vector<float> v(elements);
              out.download(v);
              return v;
            },
            [this] {
              std::vector<float> v(1);
              inputs[counter_input].download(v);
              return v[0];
            },
            [this] { out.upload(nans); }, [this] { inputs[counter_input].upload(std::vector<float>{0.0f}); },
            [this] {
              std::vector<float> v(inputs.at(probe_input).numel());
              inputs[probe_input].download(v);
              std::vector<std::uint64_t> words(v.size() / 2);
              std::memcpy(words.data(), v.data(), v.size() * 4);
              return words;
            }};
  }
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Per path: the mean block's cycles and ns, the SM clock they imply, how
// many SMs a launch used and the most blocks one SM ran, and the mean time
// from a launch's last block ending to the next launch's first block starting.
void report_probes(const Variant &v, int stages, const char *name, const std::vector<std::uint64_t> &q) {
  const int grid = elements / v.block;
  double cycles = 0, ns = 0, gaps = 0, spans = 0, sms = 0, most = 0;
  std::uint64_t last_end = 0;
  for (int s = 0; s < stages; ++s) {
    std::vector<int> per_sm(256);
    std::uint64_t first = ~0ull, end = 0;
    for (int b = 0; b < grid; ++b) {
      const std::uint64_t *w = &q[(size_t(s) * grid + b) * probe_words];
      cycles += double(w[2] - w[1]), ns += double(w[4] - w[3]);
      ++per_sm.at(w[0]);
      first = std::min(first, w[3]), end = std::max(end, w[4]);
    }
    sms += double(std::count_if(per_sm.begin(), per_sm.end(), [](int k) { return k > 0; }));
    most = std::max(most, double(*std::max_element(per_sm.begin(), per_sm.end())));
    spans += double(end - first);
    if (s) gaps += double(first) - double(last_end);
    last_end = end;
  }
  double marked[3] = {};
  for (int s = 0; s < stages; ++s)
    for (int b = 0; b < grid; ++b) {
      const std::uint64_t *w = &q[(size_t(s) * grid + b) * probe_words];
      for (int m = 0; m < 3; ++m)
        if (w[5 + m]) marked[m] += double(w[5 + m] - w[1]);
    }
  const double blocks = double(stages) * grid;
  if (marked[2])
    std::printf("%-12s %-14s cycles from the block's start to the first, middle and last operation: %.0f, %.0f, %.0f\n", v.name,
                name, marked[0] / blocks, marked[1] / blocks, marked[2] / blocks);
  std::printf("%-12s %-14s block %7.0f cycles %7.0f ns  %5.0f MHz  %4.1f SMs per launch, at most %.0f blocks on one  "
              "launch %6.0f ns  gap to the next %5.0f ns\n",
              v.name, name, cycles / blocks, ns / blocks, cycles / ns * 1000, sms / stages, most, spans / stages,
              stages > 1 ? gaps / (stages - 1) : 0.0);
}

// With VARIANTS_READ_GPU_MEMORY set, a host thread reads a word of GPU memory
// through Nerve's write-combined mapping for as long as the variant runs.
struct GpuReader {
  std::atomic<bool> stop{false};
  std::thread thread;
  explicit GpuReader(const NerveContext &context) {
    if (!std::getenv("VARIANTS_READ_GPU_MEMORY")) return;
    auto device = nerve_detail::ProgramAccess::state(context);
    nerve_detail::Control control;
    {
      std::lock_guard lock(device->mutex);
      control = device->take_control(64, 64);
    }
    thread = std::thread([this, control] {
      const volatile std::uint32_t *word = reinterpret_cast<const volatile std::uint32_t *>(control.host);
      while (!stop.load(std::memory_order_relaxed)) (void)*word;
    });
  }
  ~GpuReader() {
    stop = true;
    if (thread.joinable()) thread.join();
  }
};

void alone(const Variant &v, int stages, const std::string &who) {
  const Chain c = make_chain(v, stages, true);
  std::optional<Nerve> nerve;
  std::optional<Libcuda> libcuda;
  if (who == "nerve") nerve.emplace(c);
  else if (who == "libcuda") libcuda.emplace(c);
  else fail("VARIANTS_ALONE is nerve or libcuda");
  Path p = nerve ? nerve->path() : libcuda->path();
  p.poison(), p.zero();
  auto mark = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "trace_mark"));
  auto dump = reinterpret_cast<void (*)(const char *)>(dlsym(RTLD_DEFAULT, "trace_dump"));
  for (int k = 0; k + 1 < 2 * warmup; ++k) p.call();
  if (mark) mark();
  p.call();
  if (dump) dump((who + ": " + v.name).c_str());
  const std::vector<float> out = p.output();
  if (std::any_of(out.begin(), out.end(), [](float x) { return std::isnan(x); })) fail(std::string(v.name) + ": " + who + " wrote NaN");
  if (p.counter() != float(2 * warmup * (same ? stages : 1))) fail(std::string(v.name) + ": " + who + " missed calls");
  report_probes(v, stages, (who + " alone").c_str(), p.probes());
}

void run(const Variant &v, int stages, bool probe) {
  if (const char *who = std::getenv("VARIANTS_ALONE"); probe && who) return alone(v, stages, who);
  const Chain c = make_chain(v, stages, probe);
  Nerve nerve(c);
  GpuReader reader(nerve.context);
  Libcuda libcuda(c);
  Path paths[] = {nerve.path(), libcuda.path()};
  const char *names[] = {"nerve", "libcuda graph"};
  auto check = [&](const std::string &when, int counted) {
    const std::vector<float> a = paths[0].output(), b = paths[1].output();
    if (std::any_of(b.begin(), b.end(), [](float x) { return std::isnan(x); })) fail(std::string(v.name) + when + ": libcuda wrote NaN");
    if (std::memcmp(a.data(), b.data(), a.size() * 4)) fail(std::string(v.name) + when + ": Nerve's result differs from libcuda's");
    for (int i = 0; i < 2; ++i)
      if (paths[i].counter() != float(counted * (same ? stages : 1)))
        fail(std::string(v.name) + when + ": " + names[i] + " counted " + std::to_string(paths[i].counter()) + " of " +
             std::to_string(counted) + " calls");
  };
  for (Path &p : paths) p.poison(), p.zero();
  for (int k = 0; k < warmup; ++k)
    for (Path &p : paths) p.call();
  check(", warm-up", warmup);
  if (probe) {
    for (int i = 0; i < 2; ++i) {
      paths[i].zero();
      for (int k = 0; k < warmup; ++k) paths[i].call();
      report_probes(v, stages, names[i], paths[i].probes());
    }
    check(", probe", warmup);
    return;
  }
  std::vector<double> us[2];
  for (int r = 0; r < rounds; ++r) {
    for (int i = 0; i < 2; ++i) {
      paths[i].poison(), paths[i].zero();
      const auto start = std::chrono::steady_clock::now();
      for (int k = 0; k < calls; ++k) paths[i].call();
      us[i].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / calls);
    }
    check(", round " + std::to_string(r), calls);
  }
  const double a = median(us[0]), b = median(us[1]);
  std::printf("%-12s block %4d  nerve %8.2f us  libcuda graph %8.2f us  difference %6.2f us, %5.3f us per launch\n", v.name,
              v.block, a, b, a - b, (a - b) / stages);
  std::fflush(stdout);
}
}

// Chases pointers through L2 (ld.global.cg) in three places: Nerve's control
// memory, where its code, descriptors and constant buffers live; a buffer of
// the same size; and a 16 MiB buffer, which Nerve maps with 2 MiB pages. Each
// is walked twice; the second pass shows the L2 latency plus any miss in the
// address translation, which a 4 KiB step makes once per page.
int latency(int step) {
  constexpr int bytes = 2 << 20;
  const int hops = bytes / step;
  auto context = NerveContext::create();
  auto device = nerve_detail::ProgramAccess::state(context);
  nerve_detail::Control control;
  nerve_detail::Memory data, huge;
  {
    std::lock_guard lock(device->mutex);
    control = device->take_control(bytes, 4096);
    data = device->allocate(bytes);
    huge = device->allocate(16 << 20);
  }
  auto chain = [&](std::uint64_t base) {
    std::vector<std::uint64_t> words(bytes / 8);
    for (int i = 0; i < hops; ++i) words[size_t(i) * step / 8] = base + std::uint64_t((i * 37 + 1) % hops) * step;
    return words;
  };
  const std::uint64_t bases[] = {control.address, data.address, huge.address};
  {
    std::lock_guard lock(device->mutex);
    const auto in_control = chain(control.address);
    std::memcpy(control.host, in_control.data(), bytes);
    _mm_sfence();
    device->caches_stale = true;
    device->upload(data.address, chain(data.address).data(), bytes);
    device->upload(huge.address, chain(huge.address).data(), bytes);
  }
  GeneratedKernel k;
  k.backend = genType::CUDA;
  k.kernel_name = "chase";
  k.bindings.push_back({0, BufferRole::Input, Dtype::FLOAT, {6}, 6, 24, nullptr});
  k.bindings.push_back({1, BufferRole::Output, Dtype::FLOAT, {8}, 8, 32, nullptr});
  k.source = "extern \"C\" __global__ void chase(const float *p0, float *p1) {\n"
             "  const unsigned long long *start = (const unsigned long long *)p0;\n"
             "  unsigned long long a = 0, sink = 0;\n"
             "  for (int where = 0; where < 3; ++where)\n"
             "    for (int pass = 0; pass < 2; ++pass) {\n"
             "      a = start[where];\n"
             "      const long long t0 = clock64();\n"
             "      for (int i = 0; i < " + std::to_string(hops) + "; ++i) asm volatile(\"ld.global.cg.u64 %0, [%0];\" : \"+l\"(a));\n"
             "      const long long t1 = clock64();\n"
             "      sink += a;\n"
             "      if (pass) p1[where] = float(t1 - t0) / " + std::to_string(hops) + ".0f;\n"
             "    }\n"
             "  p1[3] = float(sink & 1);\n}\n";
  KernelLaunch l{};
  l.entry_name = "chase", l.grid_x = 1, l.block_x = 1, l.output_numel = 8, l.destination_buffer = 1, l.read_buffers = {0};
  k.launches.push_back(l);
  NerveOptions options;
  options.context = context;
  auto kernel = NerveKernel::compile(k, options);
  auto starts = context.allocate({6});
  std::vector<float> addresses(6);
  std::memcpy(addresses.data(), bases, sizeof bases);
  starts.upload(addresses);
  auto out = context.allocate({8});
  std::vector<NerveDeviceInput> inputs = {{0, &starts}};
  for (int run = 0; run < 2; ++run) {
    kernel.run_device(inputs, out);
    std::vector<float> cycles(8);
    out.download(cycles);
    std::printf("step %d, run %d: cycles per load: control memory %.0f, a 2 MiB buffer %.0f, a 16 MiB buffer %.0f\n", step, run,
                cycles[0], cycles[1], cycles[2]);
  }
  std::lock_guard lock(device->mutex);
  device->give_control(control);
  device->release(data);
  device->release(huge);
  return 0;
}

int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "latency") return latency(std::atoi(argv[2]));
    if (argc < 2) {
      std::fprintf(stderr, "usage: variants <stages> [variant...]\n");
      return 2;
    }
    const bool probe = std::string(argv[1]) == "probe";
    if (probe) ++argv, --argc;
    if (argc < 2) fail("probe needs a stage count");
    const int stages = std::atoi(argv[1]);
    if (stages < 1) fail("a chain needs a stage");
    const std::vector<std::string> only(argv + 2, argv + argc);
    int ran = 0;
    for (const Variant &v : variants)
      if (only.empty() || std::find(only.begin(), only.end(), v.name) != only.end()) run(v, stages, probe), ++ran;
    if (ran != int(only.empty() ? std::size(variants) : only.size())) fail("an unknown variant was named");
    std::printf("every round of every variant matched libcuda's result bit for bit from a poisoned output, and both "
                "counted every call\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
  }
}
